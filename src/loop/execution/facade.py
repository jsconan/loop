"""Bind and execute shell requests behind one authorization facade."""

from __future__ import annotations

import json
import logging
import math
import os
import pwd
import re
import shlex
import stat
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Generator, Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from urllib.parse import urlsplit
from uuid import uuid4

from .. import constants
from ..command_authorities import command_authorities
from ..errors import Problem, log_problem
from ..interaction import prompt_with_context
from ..models import SandboxOutputPath
from ..permissions import (
    Action,
    ApprovalChoice,
    Decision,
    ProcessBoundary,
    ProcessTarget,
    match_git_mutation,
)
from ..permissions.protection import (
    is_private_component,
    is_protected_external_read,
    write_file_state,
)
from ..sandbox_catalog import SANDBOX_OPTIONS
from ..session.models import SessionExecutionConflictError
from ..telemetry import telemetry_trace_event
from ..utils import (
    ProcessCapture,
    VirtualPath,
    cached_content_continuation,
    cached_path,
    content_owner,
    open_selected_file,
    parse_content_cursor,
    retained_output_search_call,
    ripgrep_path,
)
from ..utils.content import _ContentSpool
from ..utils.network import MAX_ORIGIN_REVIEWS, normalize_egress_origin
from ..utils.process import render_terminal_text
from .coordinator import (
    CommandExecutionCoordinator,
    HostCommandExecutor,
    HostCommandRequest,
    LocalHostCommandExecutor,
    command_deadline,
)
from .jobs import (
    JOB_CLOSE_SECONDS,
    JOB_RETENTION_SECONDS,
    MAX_ACTIVE_JOBS,
    MAX_RETAINED_JOBS,
    CommandJob,
    CommandJobs,
)
from .runtime_discovery import (
    WorkspaceExecutableLink,
    discover_makefile_commands,
    discover_scratch_shell_source,
    linked_project_installations,
    selected_workspace_executable,
    workspace_command_source,
    workspace_shell_programs,
    wrapped_command_source,
)
from .sandbox import (
    CommandProcessResult,
    DirectoryIdentity,
    SandboxBackend,
    SandboxCapability,
    SandboxOutcome,
    SandboxRequest,
    path_search_roots,
    resolve_host_executable,
    select_sandbox_backend,
)
from .sandbox.constants import (
    HOME_ENVIRONMENT_VARIABLE,
    LANG_ENVIRONMENT_VARIABLE,
    MINIMAL_SYSTEM_PATH,
    OUTPUT_DIRECTORY_ENVIRONMENT_VARIABLE,
    PATH_ENVIRONMENT_VARIABLE,
    SYSTEM_LOCALE,
    TEMP_ENVIRONMENT_VARIABLE,
    TMP_ENVIRONMENT_VARIABLE,
    TMPDIR_ENVIRONMENT_VARIABLE,
    WORKSPACE_ROOT_ENVIRONMENT_VARIABLE,
    XDG_CACHE_HOME_ENVIRONMENT_VARIABLE,
)
from .sandbox.contracts import resolve_selected_executable as _selected_executable
from .sandbox.diagnostics import PERMISSION_FAILURE

if TYPE_CHECKING:
    from ..permissions import AuthorizationResult
    from ..tooling import ToolContext

_LOGGER = logging.getLogger(__name__)
_CLOSING_EXCERPT_BYTES = 256


def _command_paths(context: ToolContext) -> VirtualPath:
    """Use captured command roots when available, otherwise read the current roots."""
    return context.command_paths or context.instructions_manager.virtual_paths


def _command_authority_objects(context: ToolContext) -> tuple[object, ...]:
    """Use actual authority identities when a dispatcher supplied owner-thread proxies."""
    if context.command_authorities is not None:
        return context.command_authorities
    return context.permission_manager, context.instructions_manager


def _nonzero_exit_problem(tool_name: str, output: dict, *, user_command: bool) -> Problem:
    """Expose the same recorded evidence and retained streams on either execution backend."""
    streams = {
        name: output[name]["handle"]
        for name in ("stdout", "stderr")
        if output[name].get("next_cursor")
    }
    if streams:
        if not user_command and len(streams) > 1:
            offer = retained_output_search_call(tuple(streams))
            closing = _distinct_closing_line(output, streams)
            if closing is not None:
                channel = closing["stream"]
                if "preceding_line" in closing:
                    output = {**output, "distinct_closing_line": closing}
                elif output[channel].get("middle_excerpts"):
                    output = {
                        **{name: data for name, data in output.items() if name != channel},
                        channel: output[channel],
                        "distinct_closing_line": closing,
                    }
                else:
                    output = {channel: output[channel], **output, "distinct_closing_line": closing}
                    offer["guidance"] = (
                        "Activate any matching unloaded skill first. For a missing cause of the "
                        "highlighted outcome, use a phrase copied from distinct_closing_line.text "
                        "as the query when that excerpt is present."
                    )
            else:
                sampled = {
                    name: output[name] for name in streams if output[name].get("middle_excerpts")
                }
                output = {**sampled, **output}
        else:
            offer = {
                name: retained_output_search_call(
                    handle,
                    reference=None if user_command else name,
                    default=True,
                )
                for name, handle in streams.items()
            }
        output = {**output, "output_search": offer}
    return Problem(
        code="process.nonzero_exit",
        title="Command failed",
        detail=f"Command exited with code {output['exit_code']}.",
        operation=tool_name,
        metadata=output,
    )


def _distinct_closing_line(output: dict, streams: dict[str, str]) -> dict[str, str] | None:
    """Surface a distinct ending tied to nearby or sampled records from its stream."""
    distinct: list[tuple[str, str, str]] = []
    linked: list[tuple[str, str, str]] = []
    for name in streams:
        content = output[name].get("tail", {}).get("content", "").rstrip()
        preceding, separator, closing = content.rpartition("\n")
        words = set(pairwise(re.findall(r"\w+", closing.casefold())))
        if not separator or not words:
            return None
        if not _echoes_preview_lines(words, output[name]["content"], preceding):
            distinct.append((name, preceding, closing))
            for sample in output[name].get("middle_excerpts", ()):
                text = sample["content"]
                if words.intersection(pairwise(re.findall(r"\w+", text.casefold()))):
                    linked.append((name, closing, text))
                    break
    if len(linked) == 1:
        ((name, closing, middle),) = linked
        excerpt = {"stream": name, "text": closing}
        with_middle = {"stream": name, "middle_excerpt": middle, "text": closing}
        if len(json.dumps(with_middle).encode()) <= _CLOSING_EXCERPT_BYTES:
            return with_middle
    elif len(distinct) == 1:
        ((name, preceding, closing),) = distinct
        if output[name].get("middle_excerpts"):
            return None
        earlier, _, adjacent = preceding.rpartition("\n")
        words = set(pairwise(re.findall(r"\w+", adjacent.casefold())))
        excerpt = {"stream": name, "text": closing}
        if not _echoes_preview_lines(words, output[name]["content"], earlier):
            if not earlier or not adjacent:
                return None
            excerpt = {"stream": name, "preceding_line": adjacent, "text": closing}
    else:
        return None
    return excerpt if len(json.dumps(excerpt).encode()) <= _CLOSING_EXCERPT_BYTES else None


def _echoes_preview_lines(words: set[tuple[str, str]], head: str, earlier_tail: str) -> bool:
    """Find a phrase repeated on complete lines at either displayed edge."""
    complete_lines = head.rpartition("\n")[0].split("\n") + earlier_tail.partition("\n")[2].split(
        "\n",
    )
    occurrences = Counter(
        phrase
        for line in complete_lines
        for phrase in words.intersection(pairwise(re.findall(r"\w+", line.casefold())))
    )
    return any(count > 1 for count in occurrences.values())


def _review_command_origin(
    context: ToolContext,
    tool_id: str,
    origin: str,
    revision: int,
    expired: Callable[[], bool],
) -> bool:
    """Settle a living command's destination with its current interactive owner."""
    permissions = context.permission_manager
    active = context.interaction
    policy = permissions.sandbox_origin_review_policy(tool_id, origin, revision)
    selected = None
    if policy.decision is Decision.ASK:
        full = False
        while not expired():
            choices, index = permissions.sandbox_origin_review_choices(policy, full=full)
            intro = f"Command requests access to {origin}."
            if full:
                intro += f"\n{policy.reason}"
                intro += (
                    "\nSaving this exact origin rule makes general network requests from this "
                    "command tool ineligible while the rule applies."
                )
            answer = prompt_with_context(
                active,
                "Allow this origin?",
                choices=choices,
                index=index,
                expired=expired,
                intro=intro,
                recorded_question=f"Allow access to {origin}?",
                offer_message=True,
            )
            if answer == "details":
                full = not full
                continue
            selected = (
                answer
                if isinstance(answer, ApprovalChoice) and answer in choices
                else ApprovalChoice.DENY
            )
            break
    if expired():
        return False
    result = permissions.settle_sandbox_origin_review(
        tool_id,
        origin,
        revision,
        selected,
        expired=expired,
    )
    if result.source in {"egress_transition", "persistence"}:
        active.warning(result.reason)
    return result.decision is Decision.ALLOW


@contextmanager
def _bound_origin_reviewer(
    context: ToolContext,
    job: CommandJob,
    origin_requested: threading.Event,
) -> Generator[Callable[[str, int, threading.Event], bool] | None]:
    """Record native policy decisions after the transport has relinquished its lease."""
    if job.origin_review_tool is None:
        yield None
        return
    authority = context.egress_authority
    permissions = context.permission_manager
    settle = authority.settle_origin if authority else permissions.settle_sandbox_origin_review
    record = authority.record_origin if authority else permissions.record_sandbox_origin_review
    lock = threading.Lock()
    allowed: dict[tuple[str, int], AuthorizationResult] = {}
    denied: dict[tuple[str, int], AuthorizationResult] = {}
    open_for_recording = True

    def review(origin: str, revision: int, stopping: threading.Event) -> bool:
        """Resolve standing policy without persistence or user input on the broker thread."""
        origin_requested.set()
        if stopping.is_set():
            return False
        result = settle(
            context.tool_name,
            origin,
            revision,
            None,
            defer_review=True,
            expired=stopping.is_set,
        )
        if result is None:
            return job.request_origin_review(origin, revision, stopping)
        approved = result.decision is Decision.ALLOW
        decisions = allowed if approved else denied
        key = (origin, revision)
        with lock:
            if not open_for_recording or stopping.is_set():
                return False
            if key not in decisions:
                if len(decisions) >= MAX_ORIGIN_REVIEWS:
                    return False
                decisions[key] = result
        return approved

    try:
        yield review
    finally:
        with lock:
            open_for_recording = False
        for result in (*allowed.values(), *denied.values()):
            record(result)


class WorkspaceScriptInterpreters(NamedTuple):
    """Carry discovered interpreters, forwarding and selected workspace links.

    Args:
        interpreters (tuple[str, ...]): Selected interpreter spellings.
        handled_arguments (frozenset[str]): Names used only as programs or discarded by
            a literal launcher, excluded from local script hints.
        workspace_links (tuple[WorkspaceExecutableLink, ...]): Bound selected links.
    """

    interpreters: tuple[str, ...]
    handled_arguments: frozenset[str]
    workspace_links: tuple[WorkspaceExecutableLink, ...]


_MAX_EXECUTABLE_GRANTS = 128
_MAX_EXECUTABLE_SYMLINKS = 40
_MAX_INDIRECT_PATH_ENTRIES = 1024
_MAX_INTERPRETER_LINE_BYTES = 4096
_MAX_RETURNED_DENIAL_CANDIDATES = 4
_WRITE_DENIAL_OPERATIONS = frozenset(
    {"file-write-create", "file-write-data", "file-write-unlink", "unlink"},
)
# Match whole quoted paths or absolute tokens bounded by common diagnostic separators.
_PERMISSION_PATH_REFERENCE = re.compile(
    r"""'[^']*'|"[^"]*"|‘[^’]*’|(?<![^\s(:])/[^\s:'"‘’()]+(?=$|:(?:\s|$)|\))""",
)
_SERIAL_FALLBACK = re.compile(
    r"\b(?:fall(?:ing)? back to serial|(?:operate|run|execute|continue)\w* in serial mode)\b",
    re.IGNORECASE,
)
_NETWORK_FAILURE = re.compile(
    r"\b(?:could not resolve (?:host|proxy)|error resolving DNS|"
    r"name or service not known|nodename nor servname provided|"
    r"temporary failure in name resolution|network is unreachable)\b",
    re.IGNORECASE,
)
_PROXY_FAILURE = re.compile(
    r"\b(?:proxy connect(?:ion)? (?:error|failed)|error connecting to (?:\w+ )?proxy|"
    r"tunnel connection failed|could not connect to (?:the )?proxy|"
    r"missing dependencies for SOCKS support)\b",
    re.IGNORECASE,
)
_TEMPORARY_FILE_FAILURE = re.compile(
    r"\b(?:cannot|could not|failed to) create (?:a )?(?:temp|temporary) (?:file|directory)\b",
    re.IGNORECASE,
)
_HTTP_URL = re.compile(r"""https?://[^\s<>"'`(),]+""", re.IGNORECASE)
_MAX_REPORTED_ORIGINS = 4
_HOST_AUTHORITY_NOTICE = (
    "The sandbox restrictions did not apply. The command ran with the host user's "
    "authority, subject to independent OS and outer-environment restrictions. "
    "A further request may repeat effects."
)
# Keep generated interpreter lines within the shortest supported native limit.
_MAX_PORTABLE_SHEBANG_PREFIX_BYTES = 127
_FORWARDING_SHELL_HEADER = os.fsencode(f"#!{constants.SHELL_COMMAND_PATH}\n")
_FORWARDING_SHELL_PATH = os.fsencode(constants.SHELL_COMMAND_PATH)
_SAFE_FORWARDING_SHELL_ARGUMENT = re.compile(rb"(?:[ \t]+(?:-[efu]+|--))?")
_SAFE_FORWARDING_SHELL_ARGUMENTS = re.compile(rb"(?:[ \t]+-[efu]+)*(?:[ \t]+--)?")
_LITERAL_SHELL_WORD = (
    rb"""(?:[^ \t\r\n\x00;&|()<>'"\\$`*?\[\]{}~#]|'[^'\n\x00]*'|"[^"$`\\\n\x00]*")+"""
)
_LITERAL_FORWARDING_EXEC = re.compile(
    rb"exec[ \t]+("
    + _LITERAL_SHELL_WORD
    + rb"(?:[ \t]+"
    + _LITERAL_SHELL_WORD
    + rb""")*)([ \t]+"\$(?:@|\{@\})")?""",
)
_ENV_SHEBANG = re.compile(
    rb"[ \t]*/usr/bin/env[ \t]+(?:([A-Za-z0-9_./][A-Za-z0-9_./+-]*)"
    rb"|-S[ \t]+([A-Za-z0-9_./][A-Za-z0-9_./+-]*)(?:[ \t]+[A-Za-z0-9_./+=:-]+)*)",
)


def _reported_egress_origins(result: CommandProcessResult) -> list[str]:
    """Extract bounded HTTP(S) origin hints without retaining request paths or credentials."""
    origins: dict[str, None] = {}
    for output in (result.stderr, result.stdout):
        for match in _HTTP_URL.finditer(output):
            try:
                url = urlsplit(match[0])
                host = url.hostname
                if host is None or url.username is not None or url.password is not None:
                    continue
                if ":" in host:
                    host = f"[{host}]"
                port = url.port
                suffix = "" if port in (None, 443 if url.scheme == "https" else 80) else f":{port}"
                origin = normalize_egress_origin(f"{url.scheme}://{host}{suffix}")
            except ValueError:
                continue
            origins[origin] = None
            if len(origins) == _MAX_REPORTED_ORIGINS:
                return list(origins)
    return list(origins)


@dataclass(frozen=True)
class ExecutableGrant:
    """Bind a discovered tool to its workspace, PATH, and filesystem identities.

    Args:
        name (str): Executable name looked up on PATH.
        workspace (Path | None): Workspace identity when a caller supplied one.
        cwd (Path): Working directory used to resolve relative PATH entries.
        relative_path (bool): Whether the grant's PATH snapshot depends on cwd.
        path_value (str): Bound PATH value used for lookup.
        spelling (Path): Executable path as found on PATH.
        resolved (Path): Canonical executable target.
        roots (tuple[DirectoryIdentity, ...]): Bound installation read roots.
        identity (tuple[int, int]): Executable device and inode.
        opt_aliases (tuple[tuple[Path, int, int, Path], ...]): Bound package aliases.
        managed_package (bool): Whether all roots have verified installed-package metadata.
    """

    name: str
    workspace: Path | None
    cwd: Path
    relative_path: bool
    path_value: str
    spelling: Path
    resolved: Path
    roots: tuple[DirectoryIdentity, ...]
    identity: tuple[int, int]
    opt_aliases: tuple[tuple[Path, int, int, Path], ...]
    managed_package: bool


def _redact_denial_observation(
    record: str,
    redact: Callable[[str], str],
    display: Callable[[str], str],
) -> str:
    """Hide a protected or undisclosed denial resource before path rendering."""
    if len(tuple(re.finditer(r"\bdeny\(\d+\) \S+", record))) > 1:
        return "<ambiguous sandbox denial>"
    match = re.search(r"\bdeny\(\d+\) \S+ (.+)$", record)
    if match is None:
        match = re.match(r"\S+ (.+)$", record)
    resource = match.group(1) if match else record
    if is_protected_external_read(Path(resource)):
        record = record[: match.start(1)] + "<protected>" if match else "<protected sandbox denial>"
    elif match and Path(resource).is_absolute():
        record = record[: match.start(1)] + display(resource)
    return redact(record)


def _denial_operation_target(observation: str) -> tuple[str | None, str | None]:
    """Extract only a bounded native denial operation and resource from rendered evidence."""
    match = re.fullmatch(
        r"(?:[0-9]+ duplicate reports? for )?"
        r"Sandbox: [^\r\n]*? deny\(\d+\) ([A-Za-z0-9_-]{1,64}) (.+)",
        observation,
    )
    if match is None:
        match = re.fullmatch(r"apparmor-([A-Za-z0-9_-]{1,64}) (.+)", observation)
    if match is None:
        match = re.fullmatch(r"((?:file|network|process)-[A-Za-z0-9_-]{1,56}) (.+)", observation)
    if match is None:
        return None, None
    return match.group(1), match.group(2)


def _host_fallback_reason(
    backend: SandboxBackend,
    request: SandboxRequest,
    result: CommandProcessResult,
) -> str | None:
    """Corroborate a permission failure with a non-startup native denial of the same path."""
    if result.cleanup_verified is False:
        return None
    if result.outcome in {SandboxOutcome.DENIED, SandboxOutcome.UNAVAILABLE}:
        return result.failure_context if not result.possible_effects else None
    if (
        result.outcome is not SandboxOutcome.COMPLETED
        or not 0 < result.exit_code < 126
        or result.diagnostic_source == "unknown"
    ):
        return None
    classify = _backend_method(backend, "classify_denial_candidates")
    if classify is None:
        return None
    failure_lines = tuple(
        line
        for stream in (result.stderr, result.stdout)
        for line in stream.splitlines()
        if PERMISSION_FAILURE.search(line)
    )
    if not failure_lines:
        return None
    records, _ = classify(result.observed_denial)
    for record, startup_match in records:
        if startup_match or record.endswith("…"):
            continue
        operation, target = _denial_operation_target(record)
        if not target or not target.startswith("/"):
            continue
        path = Path(target)
        if (
            ".." in path.parts
            or any(is_private_component(part) for part in path.parts)
            or request.denies_path(path)
            or (
                path.is_relative_to(request.workspace)
                and request.protected_paths.protects_write_file(path.relative_to(request.workspace))
            )
        ):
            continue
        spellings = {target, f"'{target}'", f'"{target}"', f"‘{target}’"}
        if any(
            reference.group() in spellings
            for line in failure_lines
            for reference in _PERMISSION_PATH_REFERENCE.finditer(line)
        ):
            return f"The output reports a permission error at {json.dumps(target)} ({operation})."
    return None


def _interrupted_effect_notice(boundary: str) -> str:
    """Explain that another execution may repeat an interrupted attempt's effects."""
    return (
        f"The {boundary} attempt may already have had effects and was not retried. "
        "Inspect captured output and state before another attempt; another attempt may repeat "
        "effects."
    )


def _write_retry_candidates(
    request: SandboxRequest,
    context: ToolContext,
    denials: list[dict],
) -> list[str] | None:
    """Return eligible fixed files, or None when a denial suggests generated siblings."""
    prefix = f"{VirtualPath.WORKSPACE}/"
    candidates = []
    generated_names: dict[tuple[Path, str], str] = {}
    for denial in denials:
        target = denial.get("target", "")
        if (
            denial["classification"] != "unclassified"
            or denial.get("operation") not in _WRITE_DENIAL_OPERATIONS
            or not target.startswith(prefix)
        ):
            continue
        path = request.workspace / target.removeprefix(prefix)
        if (
            path == request.workspace
            or not path.is_relative_to(request.workspace)
            or path in request.write_files
            or any(path.is_relative_to(root) for root in request.write_roots)
            or request.protected_paths.protects_write_file(path.relative_to(request.workspace))
            or request.denies_path(path)
        ):
            continue
        if denial["operation"] == "file-write-create" and any(
            path.parent == granted.parent
            and path.name.startswith((f"{granted.name}.", f"{granted.name}-"))
            for granted in request.write_files
        ):
            return None
        try:
            if context.permission_manager.sandbox_write_root_limit(request.workspace, (path,)):
                continue
            state = write_file_state(path)
        except OSError, RuntimeError, ValueError:
            continue
        if state is None and denial["operation"] == "file-write-create":
            # An absent entry may be a directory or a generated name that will change.
            stem = re.match(r"\.?[^.-]+(?=[.-])", path.name)
            if stem is not None:
                first_name = generated_names.setdefault((path.parent, stem.group()), path.name)
                if first_name != path.name:
                    return None
            continue
        candidates.append(target)
    return list(dict.fromkeys(candidates))


def _automatic_executable_identities(
    names: tuple[str, ...],
    path_value: str,
    cwd: Path,
    *,
    trusted_owners: tuple[int, ...] | None = None,
) -> tuple[tuple[str, Path, Path, int, int], ...]:
    """Bind safe exact executable files found in the request's live PATH roots."""
    roots = path_search_roots({PATH_ENVIRONMENT_VARIABLE: path_value}, cwd)
    if trusted_owners is None:
        trusted_owners = (os.getuid(),)
    identities = []
    for name in dict.fromkeys(names[: constants.MAX_COMMAND_PATH_COUNT]):
        if "/" in name:
            continue
        try:
            match = resolve_host_executable(name, path_value, cwd)
        except OSError, RuntimeError, ValueError:
            continue
        if match is None:
            continue
        spelling, resolved = match
        root = next(
            (
                canonical
                for path, canonical in roots
                if spelling.is_relative_to(path) and resolved.is_relative_to(canonical)
            ),
            None,
        )
        if root is None:
            continue
        if is_protected_external_read(spelling) or is_protected_external_read(resolved):
            continue
        try:
            root_details = root.stat()
            details = resolved.stat()
        except OSError:
            continue
        if root_details.st_uid not in trusted_owners:
            continue
        if root_details.st_mode & constants.OTHER_WRITE_MODE_BIT:
            continue
        if (
            root_details.st_mode & constants.GROUP_WRITE_MODE_BIT
            and root_details.st_gid != os.getgid()
        ):
            continue
        if details.st_uid not in trusted_owners:
            continue
        if details.st_mode & constants.GROUP_AND_OTHER_WRITE_MODE_MASK:
            continue
        if details.st_nlink != 1:
            continue
        identities.append((name, spelling, resolved, details.st_dev, details.st_ino))
    return tuple(identities)


def _indirect_approved_executable_names(
    path_value: str,
    cwd: Path,
    roots: tuple[Path, ...],
    system_roots: tuple[Path, ...],
) -> tuple[str, ...]:
    """Find bounded PATH symlinks whose executable targets are already requested."""
    if not roots:
        return ()
    path_roots = path_search_roots({PATH_ENVIRONMENT_VARIABLE: path_value}, cwd)
    ordered = sorted(
        path_roots,
        key=lambda pair: any(pair[1].is_relative_to(root) for root in system_roots),
    )
    names = []
    remaining = _MAX_INDIRECT_PATH_ENTRIES
    prefixes = tuple(str(root).rstrip(os.sep) + os.sep for root in roots)
    for spelling, canonical in ordered:
        if is_protected_external_read(spelling) or is_protected_external_read(canonical):
            continue
        try:
            with os.scandir(spelling) as entries:
                for entry in entries:
                    remaining -= 1
                    if entry.is_symlink():
                        try:
                            resolved = os.path.realpath(entry.path, strict=True)
                            if any(
                                resolved.startswith(prefix) for prefix in prefixes
                            ) and os.path.isfile(resolved):
                                for earlier, _ in path_roots:
                                    selected = earlier / entry.name
                                    if selected.is_file() and os.access(selected, os.X_OK):
                                        if selected == Path(entry.path):
                                            names.append(entry.path)
                                        break
                        except OSError, RuntimeError:
                            pass
                    if remaining == 0 or len(names) == constants.MAX_COMMAND_PATH_COUNT:
                        return tuple(sorted(set(names)))
        except OSError:
            continue
    return tuple(sorted(set(names)))


def _workspace_script_interpreters(
    names: tuple[str, ...],
    path_value: str,
    cwd: Path,
    workspace: Path,
    *,
    may_read: Callable[[Path], bool],
    first_arguments: tuple[str, ...] = (),
    allow_path_lookup: bool = True,
    links_only: bool = False,
) -> WorkspaceScriptInterpreters:
    """Find bounded workspace selections, interpreter chains, and forwarded arguments."""
    interpreters = []
    eligible = set()
    workspace_links = []
    handled_arguments = set()
    pending = deque(
        (name, first_arguments if index == 0 else ())
        for index, name in enumerate(dict.fromkeys(names[: constants.MAX_COMMAND_PATH_COUNT]))
    )
    seen = set()
    while pending and len(seen) < constants.MAX_COMMAND_PATH_COUNT:
        name, arguments = pending.popleft()
        if (name, arguments) in seen:
            continue
        seen.add((name, arguments))
        try:
            match = _selected_executable(name, path_value, cwd)
            if match is None:
                continue
            spelling, script = match
            local = spelling.is_relative_to(workspace)
            workspace_file = script.is_relative_to(workspace)
            # A permitted target cannot make a denied launcher or interpreter eligible.
            if local and (".." in spelling.parts or not may_read(spelling)):
                continue
            if workspace_file and spelling != script and not may_read(script):
                continue
            # A script can name an interpreter already checked as a launcher argument.
            eligible.add(name)
            if local and not workspace_file:
                details = script.stat()
                if stat.S_ISREG(details.st_mode) and details.st_nlink == 1:
                    workspace_links.append(
                        WorkspaceExecutableLink(name, *match, details.st_dev, details.st_ino),
                    )
            if links_only or not workspace_file:
                continue
            before = script.lstat()
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                continue
            descriptor = open_selected_file(workspace, script, (before.st_dev, before.st_ino))
            try:
                bound = os.fstat(descriptor)
                if not stat.S_ISREG(bound.st_mode) or bound.st_nlink != 1 or not may_read(script):
                    continue
                content = os.read(descriptor, _MAX_INTERPRETER_LINE_BYTES)
                forwarded = None
                forwarded_arguments = ()
                argument = arguments[0] if arguments else None
                line, separator, _ = content[2:].partition(b"\n")
                env = _ENV_SHEBANG.fullmatch(line) if content.startswith(b"#!") else None
                selected_interpreter = None
                group = 1 if env is not None and env.group(1) is not None else 2
                if env is not None and env.end(group) < _MAX_PORTABLE_SHEBANG_PREFIX_BYTES:
                    selected = os.fsdecode(env.group(group))
                    if "/" in selected or allow_path_lookup:
                        selected_interpreter = selected
                forwarding_shell = content.startswith(_FORWARDING_SHELL_HEADER)
                if (
                    not forwarding_shell
                    and separator
                    and len(line) < _MAX_PORTABLE_SHEBANG_PREFIX_BYTES
                    and line.startswith(_FORWARDING_SHELL_PATH)
                ):
                    forwarding_shell = (
                        _SAFE_FORWARDING_SHELL_ARGUMENT.fullmatch(
                            line[len(_FORWARDING_SHELL_PATH) :],
                        )
                        is not None
                    )
                body = content.partition(b"\n")[2].strip()
                # Normalize only shell word separators for discovery; retain the original source.
                body = re.sub(rb"^exec[ \t]+", b"exec ", body, count=1)
                if (
                    not forwarding_shell
                    and env is not None
                    and selected_interpreter is not None
                    and separator
                    and len(line) < _MAX_PORTABLE_SHEBANG_PREFIX_BYTES
                    and body.startswith((b"exec ", b"exec\t"))
                    and _SAFE_FORWARDING_SHELL_ARGUMENTS.fullmatch(line[env.end(group) :])
                    is not None
                ):
                    try:
                        shell = _selected_executable(selected_interpreter, path_value, cwd)
                        forwarding_shell = bool(
                            shell and shell[1] == Path(constants.SHELL_COMMAND_PATH).resolve(),
                        )
                    except OSError, RuntimeError, ValueError:
                        pass
                if forwarding_shell:
                    latest = os.fstat(descriptor)
                    if (
                        len(content) == bound.st_size
                        and len(content) < _MAX_INTERPRETER_LINE_BYTES
                        and (bound.st_size, bound.st_mtime_ns, bound.st_ctime_ns)
                        == (latest.st_size, latest.st_mtime_ns, latest.st_ctime_ns)
                    ):
                        if (
                            argument
                            and not argument.startswith("-")
                            and body
                            in {
                                b'exec "$1"',
                                b'exec "${1}"',
                                b'exec "$@"',
                                b'exec "${@}"',
                            }
                        ):
                            forwarded = argument
                            if body in {b'exec "$@"', b'exec "${@}"'}:
                                forwarded_arguments = arguments[1:]
                            # The same word can still name a script passed to that program.
                            if argument not in forwarded_arguments:
                                handled_arguments.add(argument)
                        elif (
                            argument
                            and not argument.startswith("-")
                            and body
                            in {
                                b'exec "./$1"',
                                b'exec "./${1}"',
                            }
                        ):
                            forwarded = f"./{argument}"
                            handled_arguments.add(argument)
                        else:
                            literal = _LITERAL_FORWARDING_EXEC.fullmatch(body)
                            if literal:
                                words = shlex.split(os.fsdecode(literal.group(1)))
                                if words[0] and not words[0].startswith("-"):
                                    forwarded = words[0]
                                    if literal.group(2):
                                        forwarded_arguments = (*words[1:], *arguments)
                                    else:
                                        forwarded_arguments = tuple(words[1:])
                                        handled_arguments.update(arguments)
            finally:
                os.close(descriptor)
            if forwarded is not None and ("/" in forwarded or allow_path_lookup):
                pending.append((forwarded, forwarded_arguments))
            if not content.startswith(b"#!"):
                continue
            if not separator and len(content) == _MAX_INTERPRETER_LINE_BYTES:
                continue
            interpreter = line.lstrip(b" \t").split(b" ", 1)[0].split(b"\t", 1)[0]
            if interpreter.startswith(b"/") and b"\0" not in interpreter:
                absolute = os.fsdecode(interpreter)
                interpreters.append(absolute)
                if Path(absolute).is_relative_to(workspace):
                    pending.append((absolute, ()))
                else:
                    eligible.add(absolute)
                if selected_interpreter is not None:
                    interpreters.append(selected_interpreter)
                    pending.append((selected_interpreter, ()))
        except OSError, RuntimeError, ValueError:
            continue
    return WorkspaceScriptInterpreters(
        tuple(name for name in dict.fromkeys(interpreters) if name in eligible),
        frozenset(handled_arguments),
        tuple(workspace_links),
    )


def _executable_directory_links(
    names: tuple[str, ...],
    path_value: str,
    cwd: Path,
    roots: tuple[Path, ...] = (),
    excluded_roots: tuple[Path, ...] = (),
    workspace: Path | None = None,
) -> Iterator[tuple[Path, Path, Path]]:
    """Trace executable directory links and selected workspace file links."""
    for name in dict.fromkeys(names[: constants.MAX_COMMAND_PATH_COUNT]):
        try:
            match = _selected_executable(name, path_value, cwd)
            if (
                match is None
                or match[0] == match[1]
                or roots
                and not any(match[1].is_relative_to(root) for root in roots)
                or any(match[1].is_relative_to(root) for root in excluded_roots)
            ):
                continue
            candidate = match[0]
            for _ in range(_MAX_EXECUTABLE_SYMLINKS):
                link = next(
                    (
                        part
                        for part in reversed((candidate, *candidate.parents))
                        if part.is_symlink()
                    ),
                    None,
                )
                if link is None:
                    break
                suffix = candidate.relative_to(link)
                link = link.parent.resolve(strict=True) / link.name
                target = link.resolve(strict=True)
                if target.is_dir():
                    yield link, target, match[1]
                elif (
                    workspace is not None
                    and ".." not in match[0].parts
                    and match[0].is_relative_to(workspace)
                    and link == match[0]
                    and target.is_file()
                ):
                    yield link, target.parent, match[1]
                value = link.readlink()
                destination = value if value.is_absolute() else link.parent / value
                candidate = destination / suffix
        except OSError, RuntimeError, ValueError:
            continue


def _external_directory_alias(
    link: Path,
    roots: tuple[Path, ...],
    workspace: Path,
    system_roots: tuple[Path, ...],
) -> bool:
    """Check whether a separate mount spelling is useful and outside private paths."""
    return (
        not link.is_relative_to(workspace)
        and not any(link.is_relative_to(root) for root in (*roots, *system_roots))
        and not Path.home().resolve().is_relative_to(link.parent)
        and not is_protected_external_read(link)
    )


def _approved_executable_aliases(
    names: tuple[str, ...],
    path_value: str,
    cwd: Path,
    roots: tuple[Path, ...],
    workspace: Path,
    system_roots: tuple[Path, ...],
) -> tuple[Path, ...]:
    """Find selected executable directory links into already requested read roots."""
    if not roots:
        return ()
    aliases = []
    for link, target, _ in _executable_directory_links(names, path_value, cwd, roots):
        try:
            if any(target.is_relative_to(root) for root in roots) and _external_directory_alias(
                link,
                roots,
                workspace,
                system_roots,
            ):
                aliases.append(link)
        except OSError, RuntimeError, ValueError:
            continue
    return tuple(dict.fromkeys(aliases))


def _interpreter_runtime_roots(
    names: tuple[str, ...],
    path_value: str,
    cwd: Path,
    workspace: Path,
    covered_roots: tuple[Path, ...],
    runtime_roots: tuple[Path, ...],
) -> tuple[Path, ...]:
    """Propose directory-link targets that contain a selected interpreter."""
    candidates = {}
    home = None
    for link, target, executable in _executable_directory_links(
        names,
        path_value,
        cwd,
        excluded_roots=covered_roots,
        workspace=workspace,
    ):
        if (
            not executable.is_relative_to(target)
            or target.is_relative_to(workspace)
            or workspace.is_relative_to(target)
            or any(root.is_relative_to(target) for root in runtime_roots)
            or is_protected_external_read(link)
            or is_protected_external_read(target)
            or is_protected_external_read(executable)
        ):
            continue
        try:
            details = executable.stat()
        except OSError:
            continue
        if not stat.S_ISREG(details.st_mode) or details.st_nlink != 1:
            continue
        if home is None:
            try:
                home = Path(pwd.getpwuid(os.getuid()).pw_dir).resolve(strict=True)
                home_details = home.stat()
            except KeyError, OSError, RuntimeError, ValueError:
                return ()
            if not stat.S_ISDIR(home_details.st_mode) or home_details.st_uid != os.getuid():
                return ()
        if home.is_relative_to(target):
            continue
        current = candidates.get(executable)
        if current is None or len(target.parts) < len(current[0].parts):
            candidates[executable] = (target, details.st_dev, details.st_ino)
    verified = []
    for executable, (target, device, inode) in candidates.items():
        try:
            details = executable.stat()
        except OSError:
            continue
        if (
            stat.S_ISREG(details.st_mode)
            and details.st_nlink == 1
            and (details.st_dev, details.st_ino) == (device, inode)
        ):
            verified.append(target)
    return tuple(dict.fromkeys(verified))


def _backend_method(backend: SandboxBackend, name: str) -> Callable | None:
    """Bind an optional backend method only when its class actually defines it."""
    return getattr(backend, name) if callable(getattr(type(backend), name, None)) else None


def _sandbox_search_path(context: ToolContext) -> str:
    """Use the same effective search path for lookup and command binding."""
    path = context.settings.sandbox_environment.get(
        PATH_ENVIRONMENT_VARIABLE,
        os.environ.get(PATH_ENVIRONMENT_VARIABLE, MINIMAL_SYSTEM_PATH),
    )
    if isinstance(path, str):
        return path
    raise ValueError("Sandbox PATH must be a literal string.")


class CommandExecutionService:
    """Own request binding and sandbox/host execution for registered command tools.

    Args:
        backend (SandboxBackend): Platform sandbox selected by the composition root.
        host_executor (HostCommandExecutor): Supervisor for separately approved host retries.
    """

    _backend: SandboxBackend
    _host_executor: HostCommandExecutor
    _executable_grants: dict[str, ExecutableGrant]
    _jobs: CommandJobs
    _backend_lock: threading.Lock
    _backend_condition: threading.Condition
    _active_backend_uses: int
    _closing: bool
    _backend_closed: bool

    def __init__(self, backend: SandboxBackend, host_executor: HostCommandExecutor) -> None:
        self._backend = backend
        self._host_executor = host_executor
        self._executable_grants = {}
        self._jobs = CommandJobs()
        self._backend_lock = threading.Lock()
        self._backend_condition = threading.Condition(self._backend_lock)
        self._active_backend_uses = 0
        self._closing = False
        self._backend_closed = False

    @contextmanager
    def _backend_lease(self) -> Generator[bool]:
        """Keep the selected backend alive for one public operation."""
        with self._backend_lock:
            available = not self._closing
            if available:
                self._active_backend_uses += 1
        try:
            yield available
        finally:
            if available:
                with self._backend_condition:
                    self._active_backend_uses -= 1
                    if (
                        self._closing
                        and self._active_backend_uses == 0
                        and not self._backend_closed
                    ):
                        try:
                            self._backend.close()
                        except Exception as error:  # noqa: BLE001 - preserve the command result.
                            log_problem(
                                _LOGGER,
                                Problem(
                                    code="sandbox.backend_cleanup_failed",
                                    title="Sandbox cleanup failed",
                                    detail="The native backend could not close "
                                    "after command settlement.",
                                    operation="run_command",
                                ),
                                error,
                            )
                        else:
                            self._backend_closed = True
                    self._backend_condition.notify_all()

    def refresh_backend(self) -> None:
        """Reselect native authority after an approved sandbox setup change.

        Rebuild the backend against the current installed generation, discard grants bound to the
        previous backend, and close its resources after the replacement is ready. Wait for
        concurrent admission to finish selection and refuse replacement while any operation
        still uses the current backend.

        Raises:
            RuntimeError: The service is closing or an active operation still depends on the
                current backend.
        """
        with self._backend_lock:
            if self._closing or self._active_backend_uses or self._jobs.has_active():
                raise RuntimeError(
                    "Cannot refresh the native sandbox while command execution is active.",
                )
            replacement = select_sandbox_backend()
            previous = self._backend
            self._backend = replacement
            self._executable_grants.clear()
            previous.close()

    @property
    def backend_capabilities(self) -> frozenset[SandboxCapability]:
        """Expose the selected native backend's qualified feature set.

        Returns:
            frozenset[SandboxCapability]: Qualified capabilities declared by the backend,
                or empty for an invalid declaration.
        """
        capabilities = self._backend.capabilities
        return capabilities if isinstance(capabilities, frozenset) else frozenset()

    @property
    def backend_options(self) -> tuple[str, ...]:
        """Identify optional authorities the selected backend can enforce.

        Returns:
            tuple[str, ...]: Backend-owned keys available for sandbox command requests.
        """
        options = getattr(self._backend, "backend_options", ())
        return options if isinstance(options, tuple) else ()

    @property
    def requestable_backend_capabilities(self) -> frozenset[SandboxCapability]:
        """Expose supported requests, including optional features qualified only after approval.

        Returns:
            frozenset[SandboxCapability]: Requestable features; this does not authorize launch.
        """
        optional = getattr(self._backend, "requestable_capabilities", frozenset())
        return self.backend_capabilities | (
            optional if isinstance(optional, frozenset) else frozenset()
        )

    @property
    def backend_capability_guidance(self) -> dict[str, str]:
        """Return native-owned instructions for the supported capability transport.

        Returns:
            dict[str, str]: Capability names mapped to immediately usable command instructions.
        """
        guidance = getattr(self._backend, "capability_guidance", {})
        return dict(guidance) if isinstance(guidance, dict) else {}

    @classmethod
    def for_host(cls) -> CommandExecutionService:
        """Compose trusted built-in execution boundaries for the current host.

        Returns:
            CommandExecutionService: Native-probed sandbox and separate host supervisor.
        """
        return cls(select_sandbox_backend(), LocalHostCommandExecutor())

    def resolve_executable(
        self,
        context: ToolContext,
        name: str | list[str],
        cwd: str = ".",
    ) -> dict:
        """Look up host tools and offer bound sandbox read references.

        Args:
            context (ToolContext): Invocation context and model path boundary.
            name (str | list[str]): One name or a bounded list of names to inspect on host PATH.
            cwd (str): Workspace working directory used to resolve relative PATH entries.

        Returns:
            dict: One lookup result, or ordered results under ``executables`` for a list.

        Raises:
            ValueError: If the name or PATH cannot be searched safely.
            RuntimeError: Native execution service has closed.
        """
        with self._backend_lease() as available:
            if not available:
                raise RuntimeError("Native execution service is closed.")
            path_value = _sandbox_search_path(context)
            workspace = (
                Path(_command_paths(context).resolve(VirtualPath.WORKSPACE)).resolve()
                if context.instructions_manager is not None
                else None
            )
            if context.instructions_manager is not None:
                candidate = Path(cwd)
                if (
                    not candidate.is_absolute()
                    or cwd == VirtualPath.WORKSPACE
                    or cwd.startswith(f"{VirtualPath.WORKSPACE}/")
                ):
                    candidate = Path(_command_paths(context).resolve(cwd))
                try:
                    lookup_cwd = candidate.resolve(strict=True)
                except (OSError, RuntimeError) as exc:
                    raise ValueError("Executable lookup working directory is unavailable.") from exc
            else:
                lookup_cwd = Path(cwd)
                if not lookup_cwd.is_absolute():
                    lookup_cwd = Path.cwd() / lookup_cwd
                try:
                    lookup_cwd = lookup_cwd.resolve(strict=True)
                except (OSError, RuntimeError) as exc:
                    raise ValueError("Executable lookup working directory is unavailable.") from exc
            if not lookup_cwd.is_dir() or (
                workspace is not None and not lookup_cwd.is_relative_to(workspace)
            ):
                raise ValueError(
                    "Executable lookup working directory must be inside the workspace.",
                )
            if isinstance(name, list):
                if (
                    not name
                    or len(name) > constants.MAX_COMMAND_PATH_COUNT
                    or not all(isinstance(item, str) for item in name)
                ):
                    raise ValueError(
                        "Executable lookup requires between 1 and "
                        f"{constants.MAX_COMMAND_PATH_COUNT} names.",
                    )
                for item in name:
                    resolve_host_executable(item, path_value, lookup_cwd)
                return {
                    "executables": [self.resolve_executable(context, item, cwd) for item in name],
                }
            result, grant = self._discover_executable(
                context,
                name,
                path_value,
                lookup_cwd,
                workspace,
                policy_reads=self._sandbox_path_reads(context, workspace or lookup_cwd)[0],
            )
            if grant is None:
                return result
            reference = uuid4().hex
            if len(self._executable_grants) >= _MAX_EXECUTABLE_GRANTS:
                self._executable_grants.pop(next(iter(self._executable_grants)))
            self._executable_grants[reference] = grant
            result["grant_reference"] = reference
            if context.instructions_manager is None:
                result["candidate_read_roots"] = [str(item.path) for item in grant.roots]
            result["grant_note"] = (
                "Pass grant_reference as executable_grant to run_command to bind this system alias."
                if not grant.roots
                else (
                    "Pass grant_reference as executable_grant to run_command. Verified installed "
                    "package roots are available without a separate prompt; other tool folders "
                    "require an additional-read approval. Manual read roots and other expanded "
                    "capabilities also require approval. "
                    "If this tool starts another external executable, look up that executable "
                    "and pass both references as a list; keep the command inside the sandbox."
                )
            )
            return result

    def _discover_executable(
        self,
        context: ToolContext,
        name: str,
        path_value: str,
        lookup_cwd: Path,
        workspace: Path | None,
        *,
        match: tuple[Path, Path] | None = None,
        optional_metadata: bool = False,
        policy_reads: tuple[Path, ...] = (),
    ) -> tuple[dict, ExecutableGrant | None]:
        """Discover one executable without publishing or evicting a lookup reference."""
        if match is None:
            match = resolve_host_executable(name, path_value, lookup_cwd)
        if match is None:
            return {"name": name, "status": "absent_from_host_path"}, None
        spelling, resolved = match
        relative_path = any(not Path(item).is_absolute() for item in path_value.split(os.pathsep))
        system_roots = getattr(self._backend, "system_read_roots", ())
        if not isinstance(system_roots, tuple):
            system_roots = ()
        readable = all(
            any(path.is_relative_to(root) for root in (*system_roots, *policy_reads))
            for path in (spelling, resolved)
        ) or (workspace is not None and resolved.is_relative_to(workspace))
        result = {
            "name": name,
            "status": "installed_on_host",
            "path": context.display_path(spelling),
            "resolved_path": context.display_path(resolved),
            "sandbox_access": "default_read" if readable else "external_read_grant_required",
        }
        if readable:
            alias_checker = _backend_method(self._backend, "system_executable_requires_alias")
            try:
                needs_alias = (
                    not optional_metadata
                    and spelling != resolved
                    and alias_checker is not None
                    and all(
                        any(path.is_relative_to(root) for root in system_roots)
                        for path in (spelling, resolved)
                    )
                    and alias_checker(spelling, resolved, workspace or lookup_cwd, policy_reads)
                )
            except OSError, ValueError:
                result["sandbox_access"] = "external_grant_unavailable"
                return result, None
            if not needs_alias:
                result["grant_note"] = (
                    "This executable is already readable. Run the command with executable_grant "
                    "omitted or null."
                )
                return result, None
            result["sandbox_access"] = "executable_grant_required"
        if is_protected_external_read(resolved):
            result["sandbox_access"] = "protected_external_path"
            return result, None
        resolver = getattr(self._backend, "installed_tool_roots", None)
        optional_resolver = _backend_method(self._backend, "installed_runtime_roots")
        if readable:
            installation = ((), ())
        elif optional_metadata and callable(optional_resolver):
            installation = optional_resolver(resolved)
        else:
            installation = resolver(resolved) if callable(resolver) else ((resolved.parent,), ())
        if installation is None:
            result["sandbox_access"] = "external_grant_unavailable"
            return result, None
        roots, opt_aliases = (
            installation
            if isinstance(installation, tuple) and len(installation) == 2
            else ((resolved.parent,), ())
        )
        if any(is_protected_external_read(item) for item in roots):
            result["sandbox_access"] = "protected_external_path"
            return result, None
        try:
            identities = tuple(DirectoryIdentity.capture(item) for item in roots)
            details = resolved.stat()
        except OSError, ValueError:
            result["sandbox_access"] = "external_grant_unavailable"
            return result, None
        grant = ExecutableGrant(
            name=name,
            workspace=workspace,
            cwd=lookup_cwd,
            relative_path=relative_path,
            path_value=path_value,
            spelling=spelling,
            resolved=resolved,
            roots=identities,
            identity=(details.st_dev, details.st_ino),
            opt_aliases=opt_aliases,
            managed_package=bool(roots)
            and callable(getattr(self._backend, "managed_tool_root", None))
            and all(self._backend.managed_tool_root(item) is True for item in roots),
        )
        return result, grant

    def _executable_read_roots(
        self,
        grant: ExecutableGrant,
        workspace: Path,
        path_value: str,
        cwd: Path,
    ) -> tuple[Path, ...]:
        """Resolve an executable grant only while its host identity remains current."""
        name = grant.name
        bound_workspace = grant.workspace
        bound_cwd = grant.cwd
        cwd_bound = grant.relative_path
        bound_path = grant.path_value
        spelling = grant.spelling
        resolved = grant.resolved
        identities = grant.roots
        identity = grant.identity
        opt_aliases = grant.opt_aliases
        if (
            (bound_workspace is not None and bound_workspace != workspace)
            or bound_path != path_value
            or (cwd_bound and bound_cwd != cwd)
        ):
            raise ValueError("Executable grant context changed; look up the tool again.")
        match = resolve_host_executable(name, path_value, cwd)
        try:
            details = resolved.stat()
        except OSError as exc:
            raise ValueError("Executable grant target changed; look up the tool again.") from exc
        if (
            match != (spelling, resolved)
            or (details.st_dev, details.st_ino) != identity
            or not all(item.is_current() for item in identities)
        ):
            raise ValueError("Executable grant identity changed; look up the tool again.")
        if grant.managed_package and not all(
            self._backend.managed_tool_root(item.path) is True for item in identities
        ):
            raise ValueError("Installed package verification changed; look up the tool again.")
        for alias, device, inode, target in opt_aliases:
            try:
                alias_details = alias.lstat()
                if (alias_details.st_dev, alias_details.st_ino) != (device, inode) or alias.resolve(
                    strict=True,
                ) != target:
                    raise ValueError("Executable alias changed; look up the tool again.")
            except OSError as exc:
                raise ValueError("Executable alias changed; look up the tool again.") from exc
        return tuple(item.path for item in identities)

    def _discover_tool_grants(
        self,
        context: ToolContext,
        names: tuple[str, ...],
        workspace: Path,
        cwd: Path,
        path_value: str,
        *,
        policy_reads: tuple[Path, ...] = (),
    ) -> dict[str, ExecutableGrant]:
        """Find a single candidate grant for each directly or indirectly selected tool."""
        grants = {}
        bound_workspace = workspace if context.instructions_manager is not None else None
        for name in dict.fromkeys(names):
            if "/" in name or name in {".", ".."}:
                continue
            try:
                match = resolve_host_executable(name, path_value, cwd)
            except ValueError:
                continue
            if match is None:
                continue
            _, grant = self._discover_executable(
                context,
                name,
                path_value,
                cwd,
                bound_workspace,
                match=match,
                optional_metadata=True,
                policy_reads=policy_reads,
            )
            if grant is not None:
                grants[name] = grant
        return grants

    def _sandbox_path_reads(
        self,
        context: ToolContext,
        workspace: Path,
        excluded: tuple[Path, ...] = (),
        *,
        requested_writes: tuple[Path, ...] = (),
    ) -> tuple[tuple[Path, ...], int]:
        """Get read-only command scope from policy for this native platform."""
        if context.permission_manager is None:
            return (), 0
        installed = _backend_method(self._backend, "installed_read_roots")
        native = getattr(self._backend, "system_read_roots", ())
        return context.permission_manager.sandbox_path_read_roots(
            workspace,
            installed() if installed is not None else (),
            (*excluded, *(native if isinstance(native, tuple) else ())),
            context.tool_name,
            requested_writes=requested_writes,
        )

    def close(self) -> None:
        """Stop new admission and close the backend when its last native user settles."""
        with self._backend_lock:
            self._closing = True
        jobs_settled = self._jobs.close()
        deadline = time.monotonic() + JOB_CLOSE_SECONDS
        with self._backend_condition:
            while self._active_backend_uses:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._backend_condition.wait(remaining)
            can_close = self._active_backend_uses == 0
            if can_close and not self._backend_closed:
                self._backend.close()
                self._backend_closed = True
        if not jobs_settled or not can_close:
            log_problem(
                _LOGGER,
                Problem(
                    code="command_job.cleanup_uncertain",
                    title="Command cleanup uncertain",
                    detail="An active command did not settle within the shutdown cleanup budget.",
                    operation="run_command",
                ),
            )
            return

    @staticmethod
    def _job_owner(context: ToolContext) -> str:
        """Bind a continuation to the selected session's live scratch directory."""
        root = (
            dict(_command_paths(context).command_roots()).get(VirtualPath.TEMPORARY)
            if context.instructions_manager is not None
            else None
        )
        if root is None and context.permission_manager is not None:
            root = context.permission_manager.temporary_directory
        if root is None:
            raise ValueError("Session scratch identity is unavailable.")
        path = Path(root).resolve(strict=True)
        if context.session_manager is not None and path != Path(
            context.session_manager.temporary_directory,
        ).resolve(strict=True):
            raise ValueError("Session scratch identity differs from its owner.")
        return content_owner(path)

    def _job_disclosure_denial(
        self,
        context: ToolContext,
        owner: str,
        title: str,
    ) -> Problem | None:
        """Withhold a collected job result if its session scratch owner changed."""
        try:
            if self._job_owner(context) == owner:
                return None
        except OSError, ValueError:
            pass
        return Problem(
            code="command_job.unavailable",
            title=title,
            detail="Session scratch identity changed during this operation.",
            operation=context.tool_name,
        )

    def has_active_jobs(self) -> bool:
        """Check whether any command worker is still active.

        Returns:
            bool: Whether an active worker still owns a command.
        """
        return self._jobs.has_active()

    def inspect_command_jobs(self, context: ToolContext) -> dict | Problem:
        """List only the selected session's retained command handles.

        Args:
            context (ToolContext): Current registry-bound session identity.

        Returns:
            dict | Problem: Owned job states and process-wide resource ceilings.
        """
        try:
            owner = self._job_owner(context)
        except OSError, ValueError:
            return Problem(
                code="command_job.unavailable",
                title="Command jobs unavailable",
                detail="Session scratch identity is unavailable.",
                operation=context.tool_name,
            )
        jobs = self._jobs.inspect(owner, user_command=context.user_command)
        if denial := self._job_disclosure_denial(context, owner, "Command jobs unavailable"):
            return denial
        return {
            "jobs": jobs,
            "limits": {
                "active_jobs": MAX_ACTIVE_JOBS,
                "retained_jobs": MAX_RETAINED_JOBS,
                "retention_seconds": JOB_RETENTION_SECONDS,
            },
        }

    def poll_command_job(
        self,
        context: ToolContext,
        handle: str,
        wait_seconds: float | None = None,
        stdout_cursor: str | None = None,
        stderr_cursor: str | None = None,
    ) -> dict | Problem:
        """Wait for one session-owned command and return available output pages.

        Args:
            context (ToolContext): Current registry-bound session identity.
            handle (str): Opaque handle returned by the original command call.
            wait_seconds (float | None): Maximum wait for completion, or None for the
                configured poll default; capped at ``command_max_wait_seconds``.
            stdout_cursor (str | None): Cursor returned by the prior stdout page, or None to start
                at the beginning of that stream.
            stderr_cursor (str | None): Cursor returned by the prior stderr page, or None to start
                at the beginning of that stream.

        Returns:
            dict | Problem: Command status and bounded stream pages with any cursor errors, or a
                refusal if the job or its wait is unavailable.
        """
        try:
            owner = self._job_owner(context)
        except OSError, ValueError:
            return Problem(
                code="command_job.unavailable",
                title="Command job unavailable",
                detail="Session scratch identity is unavailable.",
                operation=context.tool_name,
            )
        job = self._jobs.get(owner, handle, user_command=context.user_command)
        if isinstance(job, Problem):
            return job
        if wait_seconds is None:
            wait_seconds = context.settings.command_default_poll_wait_seconds
        review_origin = (
            partial(_review_command_origin, context, job.origin_review_tool)
            if job.origin_review_tool is not None and context.interaction is not None
            else None
        )
        try:
            result = job.poll(
                wait_seconds,
                max_wait_seconds=context.settings.command_max_wait_seconds,
                stdout_cursor=stdout_cursor,
                stderr_cursor=stderr_cursor,
                cancellation_event=context.cancellation_event,
                **({"review_origin": review_origin} if review_origin is not None else {}),
            )
        except ValueError as error:
            return Problem(
                code="command_job.invalid_poll",
                title="Invalid command job poll",
                detail=str(error),
                operation=context.tool_name,
            )
        if denial := self._job_disclosure_denial(context, owner, "Command job unavailable"):
            return denial
        host = (
            self._review_job_host_fallback(context, job, after_handoff=True)
            if wait_seconds > 0 and "cursor_errors" not in result
            else job.host_result
        )
        if host is None:
            return result
        if denial := self._job_disclosure_denial(context, owner, "Command job unavailable"):
            return denial
        if isinstance(host, dict):
            return {**host, "handle": handle, "terminal": False, "status": "complete"}
        return host

    def _review_job_host_fallback(
        self,
        context: ToolContext,
        job: CommandJob,
        *,
        after_handoff: bool,
    ) -> dict | Problem | None:
        """Pin current authorities before the foreground call services a pending host review."""
        permissions = context.permission_manager
        if (
            not job.host_approval_pending
            or permissions is None
            or getattr(context.interaction, "supports_fresh_host_approval", False) is not True
        ):
            return job.host_result
        manager = context.session_manager
        authorities = _command_authority_objects(context)
        with ExitStack() as storage:
            try:
                with context.command_admission() if context.command_admission else nullcontext():
                    storage.enter_context(
                        manager.interaction_execution()
                        if manager is not None
                        else (context.standalone_execution or permissions.standalone_execution)(),
                    )
                    storage.callback(command_authorities.reserve((self, *authorities)).release)
            except OSError, ValueError, SessionExecutionConflictError:
                return Problem(
                    code="command_job.unavailable",
                    title="Command job unavailable",
                    detail="Session scratch ownership is unavailable.",
                    operation=context.tool_name,
                )
            if denial := self._job_disclosure_denial(context, job.owner, "Command job unavailable"):
                return denial
            return self._jobs.review_host_fallback(job, context, after_handoff=after_handoff)

    def read_command_output(
        self,
        context: ToolContext,
        handle: str,
        stream: str,
        cursor: str | None = None,
        max_bytes: int = constants.MAX_TOOL_CONTENT_BYTES,
    ) -> dict | Problem:
        """Read currently captured command text immediately from one owned stream.

        Args:
            context (ToolContext): Current registry-bound session identity.
            handle (str): Opaque handle returned by the original command call.
            stream (str): Captured ``stdout`` or ``stderr`` stream name.
            cursor (str | None): Opaque continuation cursor, or None to start at byte zero.
            max_bytes (int): Maximum UTF-8 bytes returned in this page.

        Returns:
            dict | Problem: One available text page and a cursor for later output, or a refusal.
        """
        try:
            owner = self._job_owner(context)
        except OSError, ValueError:
            return Problem(
                code="command_job.unavailable",
                title="Command output unavailable",
                detail="Session scratch identity is unavailable.",
                operation=context.tool_name,
            )
        job = self._jobs.get(owner, handle, user_command=context.user_command)
        if isinstance(job, Problem):
            cached = cached_path(handle, user_command=context.user_command)
            if cached is not None and cached[1] in (f"command {stream}", f"host command {stream}"):
                try:
                    selected, offset, backward = (
                        parse_content_cursor(cursor) if cursor is not None else (handle, 0, False)
                    )
                except ValueError:
                    pass
                else:
                    if selected == handle:
                        continuation = cached_content_continuation(
                            handle,
                            offset,
                            backward=backward,
                        )
                        return job.model_copy(
                            update={
                                "operation": context.tool_name,
                                "detail": "This handle identifies cached command output. "
                                "Use next_tool_call to continue at the same position.",
                                "metadata": {"next_tool_call": continuation["next_tool_call"]},
                            },
                        )
            return job.model_copy(
                update={
                    "operation": context.tool_name,
                    "detail": job.detail + " For cached output from a completed command, "
                    "use the exact next_tool_call from the stream result.",
                },
            )
        try:
            result = job.read_output(stream, cursor, max_bytes)
        except ValueError as error:
            return Problem(
                code="command_output.invalid_read",
                title="Invalid command output read",
                detail=str(error),
                operation=context.tool_name,
            )
        return self._job_disclosure_denial(context, owner, "Command output unavailable") or result

    def cancel_command_job(self, context: ToolContext, handle: str) -> dict | Problem:
        """Request cancellation of one owned job without claiming cleanup is complete.

        Args:
            context (ToolContext): Current registry-bound session identity.
            handle (str): Opaque handle returned by the original command call.

        Returns:
            dict | Problem: Current state with cancellation requested, or a safe refusal.
        """
        try:
            owner = self._job_owner(context)
        except OSError, ValueError:
            return Problem(
                code="command_job.unavailable",
                title="Command job unavailable",
                detail="Session scratch identity is unavailable.",
                operation=context.tool_name,
            )
        job = self._jobs.get(owner, handle, user_command=context.user_command)
        if isinstance(job, Problem):
            return job
        job.cancel()
        return job.inspect()

    def control_command_terminal(
        self,
        context: ToolContext,
        handle: str,
        action: str,
        content: str | None = None,
        rows: int | None = None,
        columns: int | None = None,
    ) -> dict | Problem:
        """Apply one bounded control to an owned terminal without recording input.

        Args:
            context (ToolContext): Current registry-bound session identity.
            handle (str): Original interactive job handle.
            action (str): Write, resize, EOF, interrupt, or close action.
            content (str | None): Text supplied only for write.
            rows (int | None): Height supplied only for resize.
            columns (int | None): Width supplied only for resize.

        Returns:
            dict | Problem: Current or closed job state, or a bounded refusal.
        """
        try:
            owner = self._job_owner(context)
        except OSError, ValueError:
            return Problem(
                code="command_terminal.unavailable",
                title="Interactive terminal unavailable",
                detail="Session scratch identity is unavailable.",
                operation=context.tool_name,
            )
        job = self._jobs.get(owner, handle, user_command=context.user_command)
        if isinstance(job, Problem):
            return job
        if not job.terminal:
            return Problem(
                code="command_terminal.unavailable",
                title="Interactive terminal unavailable",
                detail="This handle does not own an interactive terminal.",
                operation=context.tool_name,
            )
        try:
            if action == "write" and content is not None and rows is None and columns is None:
                job.write_terminal(content)
            elif (
                action == "resize" and content is None and rows is not None and columns is not None
            ):
                job.resize_terminal(rows, columns)
            elif action == "eof" and content is None and rows is None and columns is None:
                job.terminal_eof()
            elif action == "interrupt" and content is None and rows is None and columns is None:
                job.terminal_interrupt()
            elif action == "close" and content is None and rows is None and columns is None:
                return self._jobs.close_terminal(owner, handle, user_command=context.user_command)
            else:
                raise ValueError("Interactive terminal action arguments are invalid.")
        except (TypeError, ValueError) as error:
            return Problem(
                code="command_terminal.invalid_control",
                title="Invalid terminal control",
                detail=str(error),
                operation=context.tool_name,
            )
        return job.inspect()

    def run_trusted_search(
        self,
        arguments: tuple[str, ...],
        descriptors: tuple[int, ...],
        deadline: float,
    ) -> ProcessCapture | None:
        """Run installed ripgrep with fixed argv and selected read descriptors only.

        Args:
            arguments (tuple[str, ...]): Fixed ripgrep options, query, and fd paths.
            descriptors (tuple[int, ...]): Preopened selected files that may be read.
            deadline (float): Absolute monotonic search deadline.

        Returns:
            ProcessCapture | None: Bounded native result, or None for safe in-process fallback.

        Raises:
            OSError: Installed-tool dependency metadata cannot be read.
            RuntimeError: Trusted runtime path authority is invalid.
            ValueError: Installed-tool metadata access is vetoed.
        """
        with self._backend_lease() as available:
            if not available:
                return None
            runner = getattr(self._backend, "run_read_only_argv", None)
            if not callable(runner):
                return None
            try:
                executable = Path(ripgrep_path())
                executable = executable.resolve(strict=True)
                if executable.stat().st_nlink != 1:
                    return None
            except OSError, RuntimeError, ValueError:
                return None
            try:
                roots = self._backend.system_read_roots
            except (OSError, ValueError) as error:
                raise RuntimeError("Native search runtime authority is invalid.") from error
            trusted = any(executable.is_relative_to(root) for root in roots)
            if not trusted:
                optional_resolver = _backend_method(self._backend, "installed_runtime_roots")
                installation = (
                    optional_resolver(executable)
                    if callable(optional_resolver)
                    else self._backend.installed_tool_roots(executable)
                )
                if installation is None:
                    return None
                roots, _ = installation
                trusted = bool(roots) and all(
                    self._backend.managed_tool_root(root) is True for root in roots
                )
            if not trusted:
                return None
            return runner(executable, arguments, descriptors, deadline)

    def _denial_recovery(
        self,
        context: ToolContext,
        request: SandboxRequest,
        operations: set[str],
        result: CommandProcessResult,
        *,
        live_origin_review: bool,
    ) -> dict[str, object]:
        """Explain reviewable options based on command output and native observations."""
        recovery: dict[str, object] = {}
        output_streams = (result.stderr, result.stdout)
        if (
            result.outcome is SandboxOutcome.COMPLETED
            and result.exit_code != 0
            and not request.network
            and any(
                _NETWORK_FAILURE.search(output)
                or (request.egress_origins or live_origin_review)
                and _PROXY_FAILURE.search(output)
                for output in output_streams
            )
        ):
            if live_origin_review:
                guidance = (
                    "The command used live origin review. Check the destination decision, "
                    "proxy support, and client timeout. A remembered approval can apply to "
                    "a later command if the original client stopped waiting."
                )
            elif request.egress_origins:
                guidance = (
                    "The command had scoped egress. Check that the program uses the configured "
                    "proxy and that every required destination was approved."
                )
            else:
                guidance = (
                    "The command ran without an outbound grant. For verification with prepared "
                    "inputs, use the project's supported offline operation or reuse installed "
                    "inputs. A locked dependency list can still cause downloads."
                )
                if SandboxCapability.MEDIATED_EGRESS in self.requestable_backend_capabilities:
                    guidance += (
                        " If retrieval is required, use a client compatible with the advertised "
                        "proxy and request the required HTTP(S) origins in egress_origins. Verify "
                        "origins reported by the command against the task or project configuration "
                        "before requesting approval."
                    )
                guidance += " Use fetch_file to download exact HTTPS files for offline use."
            if transport := self.backend_capability_guidance.get(SandboxCapability.MEDIATED_EGRESS):
                guidance += " " + transport
            recovery["network"] = guidance
            if SandboxCapability.MEDIATED_EGRESS in self.requestable_backend_capabilities and (
                origins := _reported_egress_origins(result)
            ):
                recovery["reported_origins"] = origins
        if any(_TEMPORARY_FILE_FAILURE.search(output) for output in output_streams):
            recovery["temporary_storage"] = (
                "The command reported a temporary file or directory error. The attempt already "
                "provides private temporary storage through TMPDIR. Check that the selected "
                "runtime honors its temporary-directory setting. If it requires a fixed shared "
                "directory, use an approved compatible runtime."
            )
        reported_fallback = result.outcome is SandboxOutcome.COMPLETED and any(
            _SERIAL_FALLBACK.search(line) and PERMISSION_FAILURE.search(line)
            for output in output_streams
            if _SERIAL_FALLBACK.search(output)
            for line in output.splitlines()
        )
        if reported_fallback:
            recovery["parallel_fallback"] = (
                "The command reported falling back to serial execution after a permission error. "
                "Report the degraded execution even if the command succeeded."
            )
        matching = tuple(
            name
            for name in self.backend_options
            if name not in request.backend_options
            and (
                SANDBOX_OPTIONS.get(name, {}).get("denial_operation") in operations
                or reported_fallback
                and SANDBOX_OPTIONS.get(name, {}).get("parallel_fallback") is True
            )
        )
        try:
            services = (
                context.permission_manager.requestable_sandbox_options(matching) if matching else ()
            )
        except OSError, RuntimeError, ValueError:
            # The live policy owner may have closed while a detached command was settling.
            services = ()
        if services:
            recovery["runtime_services"] = {
                "available": list(services),
                "arguments_to_merge": {
                    "runtime_services": [*request.backend_options, *services],
                },
                "guidance": (
                    "A zero exit can accompany degraded execution. Report any observed fallback. "
                    "If the service is required and replay is safe, merge the relevant "
                    "runtime_services into the original request for approval."
                ),
            }
        return recovery

    def _run_command_attempt(
        self,
        context: ToolContext,
        request: SandboxRequest,
        redact: Callable[[str], str],
        display_path: Callable[[str], str],
        *,
        job: CommandJob,
        has_pipeline: bool,
        prepared_access: bool = False,
        skill_snapshot: tuple[tuple[str, Path, str], ...] = (),
        prelaunch_failure: CommandProcessResult | None = None,
        reason: str | None = None,
        admission_cancellation_event: threading.Event | None = None,
        review_host_fallback: bool = False,
    ) -> dict | Problem:
        """Execute one bound request and render its output and diagnostics."""
        coordinator = CommandExecutionCoordinator(
            self._backend,
            self._host_executor,
            context.permission_manager,
            context.interaction,
            **({"host_audit": context.audit_host_detached} if context.audit_host_detached else {}),
            host_recovery_revision=lambda: None,
            host_fallback_revision=context.host_fallback_revision_detached,
            start_activity=context.start_activity,
        )
        reason_argument = {"reason": reason} if reason is not None else {}
        invalidated = False
        invalidate = context.invalidate_detached or context.invalidate_instructions
        admit_skills = (
            context.admit_skills_detached or context.instructions_manager.admit_command_skills
            if skill_snapshot
            else None
        )

        def sandbox_admitted() -> bool | str | None:
            """Commit job admission only while the selected command authority is current."""
            if (
                context.sandbox_admission_check is not None
                and (refusal := context.sandbox_admission_check()) is not None
            ):
                return refusal
            if admit_skills is not None:
                return admit_skills(skill_snapshot, job.admitted)
            job.admitted()
            return None

        origin_requested = threading.Event()

        def fallback_reason(admitted: SandboxRequest, result: CommandProcessResult) -> str | None:
            """Preserve the network scope once the sandbox uses live origin review."""
            if origin_requested.is_set():
                return None
            return _host_fallback_reason(self._backend, admitted, result)

        try:
            output_sizes = job.output_sizes()
            with _bound_origin_reviewer(context, job, origin_requested) as review_origin:
                attempt = coordinator.run_sandboxed(
                    request,
                    context.tool_name,
                    prelaunch_failure=prelaunch_failure,
                    execution_timeout=context.settings.command_job_runtime_limit_seconds,
                    cancellation_event=context.cancellation_event,
                    admission_cancellation_event=admission_cancellation_event,
                    on_admitted=sandbox_admitted,
                    prepared_access=prepared_access,
                    sandbox_admission=context.sandbox_attempt_detached,
                    output_observer=job.publish,
                    host_fallback=fallback_reason if review_host_fallback else None,
                    **({"terminal_input": job.next_terminal_frame} if job.terminal else {}),
                    **(
                        {"egress_authority": context.egress_authority}
                        if context.egress_authority is not None
                        and (
                            request.egress_origins
                            or request.ingress_port is not None
                            or review_origin
                        )
                        else {}
                    ),
                    **({"review_origin": review_origin} if review_origin is not None else {}),
                    **reason_argument,
                )
            if attempt.result is not None:
                job.capture_result_output(attempt.result, output_sizes)
            possible_effects = attempt.result is not None and (
                attempt.result.outcome is SandboxOutcome.COMPLETED
                or attempt.result.possible_effects
            )
            if possible_effects:
                invalidated = True
                invalidate()
        except BaseException as exc:
            if not invalidated:
                try:
                    invalidate()
                except BaseException as invalidation_error:
                    raise exc from invalidation_error
            raise
        if attempt.result is None:
            return Problem(
                code="tool.denied",
                title="Tool call denied",
                detail="Command approval was denied. The command did not run. Do not retry.",
                operation=context.tool_name,
            )
        result = attempt.result
        offer = attempt.offer
        if offer is not None and offer.harness_review:
            host_offer = offer
            transfer_offer = coordinator.handoff_host_offer(offer)
            approved_authorities = _command_authority_objects(context)

            def review_host(live: ToolContext, previous: dict | Problem) -> dict | Problem:
                """Resolve the same offer through the foreground waiter's live authority."""
                sandbox_result = previous.metadata if isinstance(previous, Problem) else previous
                if any(
                    current is not approved
                    for current, approved in zip(
                        _command_authority_objects(live),
                        approved_authorities,
                        strict=True,
                    )
                ):
                    return Problem(
                        code="tool.denied",
                        title="Host retry did not run",
                        detail="The command's session authority changed. Stop this operation.",
                        operation=host_offer.tool_id,
                        metadata=sandbox_result,
                    )
                reviewer = CommandExecutionCoordinator(
                    self._backend,
                    self._host_executor,
                    live.permission_manager,
                    live.interaction,
                    start_activity=live.start_activity,
                )
                transfer_offer(reviewer)
                cancellation = job.cancellation_signal(
                    live.cancellation_event,
                    follow_handoff=False,
                )
                host = self._capture_host_result(
                    replace(live, tool_name=host_offer.tool_id, user_command=job.user_only),
                    partial(
                        reviewer.retry_host_command,
                        host_offer,
                        host_offer.request,
                        execution_timeout=job.runtime_limit_seconds,
                        cancellation_event=cancellation,
                        on_authorized=(
                            partial(admit_skills, skill_snapshot, lambda: None)
                            if admit_skills is not None
                            else None
                        ),
                    ),
                    owner=job.owner,
                    redact=redact,
                )
                if host is None:
                    return Problem(
                        code="tool.denied",
                        title="Host retry did not run",
                        detail="The host retry was not authorized. Stop this operation.",
                        operation=host_offer.tool_id,
                        metadata=sandbox_result,
                    )
                metadata = host.metadata if isinstance(host, Problem) else host
                metadata["sandbox_attempt"] = {
                    "outcome": attempt.result.outcome.value,
                    "exit_code": attempt.result.exit_code,
                    "possible_effects": possible_effects,
                    "diagnostics": sandbox_result["sandbox_diagnostics"],
                    "output_handles": job.output_handles(),
                }
                return host

            job.offer_host_fallback(review_host)
        boundary = "sandbox"
        if request.terminal:
            result = replace(
                result,
                stdout=render_terminal_text(result.stdout),
                stderr=render_terminal_text(result.stderr),
            )
        observed_denial = attempt.result.observed_denial
        denial_candidates = []
        startup_baseline = "not_checked"
        if observed_denial and attempt.result.outcome is SandboxOutcome.COMPLETED:
            classify = (
                _backend_method(self._backend, "classify_denial_candidates")
                if attempt.result.diagnostic_source != "unknown"
                else None
            )
            if callable(classify):
                records, startup_baseline = classify(observed_denial)
            else:
                records = ((observed_denial, False),)
                startup_baseline = "unavailable"
            rendered_records = tuple(
                (
                    _redact_denial_observation(record, redact, display_path),
                    startup_match,
                    record.endswith("…"),
                )
                for record, startup_match in records
            )
            telemetry_trace_event(
                "sandbox.unattributed_denial",
                payload_factory=lambda selected=rendered_records: {
                    "observed_denials": [record for record, _, _ in selected],
                    "source": attempt.result.diagnostic_source,
                },
                attempt_id=request.attempt_id,
            )
            denial_candidates = []
            for record, startup_match, truncated in rendered_records[
                :_MAX_RETURNED_DENIAL_CANDIDATES
            ]:
                operation, target = (
                    _denial_operation_target(record)
                    if attempt.result.diagnostic_source != "unknown"
                    else (None, None)
                )
                candidate = {
                    "observation": record,
                    "classification": (
                        "also_observed_in_successful_startup_probe"
                        if startup_match
                        else "unclassified"
                    ),
                    "attribution": "unknown",
                    "truncated": truncated,
                }
                if operation is not None:
                    candidate["operation"] = operation
                if target is not None and not truncated:
                    candidate["target"] = target
                denial_candidates.append(candidate)
            observed_denial = ""
        collection = attempt.result.diagnostic_status
        if (
            collection == "unknown"
            and getattr(type(self._backend), "denial_observation_supported", None) is False
        ):
            collection = "unavailable"
        exit_status = {"scope": "shell"}
        if has_pipeline:
            exit_status.update(
                pipeline_stages="unobserved",
                guidance=(
                    "The shell can return zero after an earlier pipeline stage failed. "
                    "Read the retained output and report any failure. For checks, run the "
                    "producer directly or explicitly use a shell with pipeline failure detection."
                ),
            )
        elif result.exit_code in (126, 127):
            exit_status["guidance"] = (
                "If the shell could not find or start a program, use resolve_executable with "
                "the program name to check availability and required read access before retrying."
            )
        failed = result.outcome is SandboxOutcome.COMPLETED and result.exit_code != 0
        output = {
            "boundary": boundary,
            "exit_code": result.exit_code,
            **({"exit_status": exit_status} if result.outcome is SandboxOutcome.COMPLETED else {}),
            "write_scope": {
                "roots": [redact(str(root)) for root in request.write_roots],
                "files": [redact(str(path)) for path in request.write_files],
                "guidance": (
                    f'"${OUTPUT_DIRECTORY_ENVIRONMENT_VARIABLE}" is private output '
                    "for this command. "
                    "The listed roots and files record its additional write grants from "
                    "write_roots and write_files."
                ),
            },
            "lifecycle": {
                "cancel_requested": bool(
                    context.cancellation_event and context.cancellation_event.is_set(),
                ),
                "main_process": "exited"
                if result.outcome is SandboxOutcome.COMPLETED
                else "unknown",
                "descendant_cleanup": "verified_absent"
                if result.cleanup_verified is True
                else "uncertain"
                if result.outcome is SandboxOutcome.COMPLETED or result.possible_effects
                else "not_started",
            },
            "stdout": job.stream_result("stdout", result.stdout_discarded, include_middle=failed),
            "stderr": job.stream_result("stderr", result.stderr_discarded, include_middle=failed),
            "sandbox_diagnostics": {
                "outcome": attempt.result.outcome.value,
                "exit_code": attempt.result.exit_code,
                "possible_effects": possible_effects,
                "detail": redact(attempt.result.detail) if attempt.result.detail else None,
                "collection": collection,
                "source": (
                    attempt.result.diagnostic_source
                    if observed_denial or denial_candidates
                    else "unknown"
                ),
                "observed_denial": redact(observed_denial) if observed_denial else None,
                "cause": "unknown",
                "denial_candidates": denial_candidates,
                "startup_denial_baseline": startup_baseline,
                "observations_may_be_incomplete": True,
            },
        }
        if request.terminal:
            output["terminal_output"] = "escaped-controls"
        operations = {
            item["operation"]
            for item in denial_candidates
            if item["classification"] == "unclassified"
            and not item["truncated"]
            and "operation" in item
        }
        recovery = self._denial_recovery(
            context,
            request,
            operations,
            result,
            live_origin_review=review_origin is not None,
        )
        if recovery:
            output["sandbox_diagnostics"]["recovery"] = recovery
        if (
            result.outcome is SandboxOutcome.COMPLETED
            and result.exit_code != 0
            and (
                any(
                    item.get("operation") in _WRITE_DENIAL_OPERATIONS
                    and item["classification"] == "unclassified"
                    and item.get("target", "").startswith(
                        (f"{VirtualPath.WORKSPACE}/", f"{VirtualPath.TEMPORARY}/", "<protected>"),
                    )
                    for item in denial_candidates
                )
                or not recovery
                and (
                    PERMISSION_FAILURE.search(result.stderr)
                    or PERMISSION_FAILURE.search(result.stdout)
                )
            )
        ):
            candidates = (
                _write_retry_candidates(request, context, denial_candidates)
                if SandboxCapability.WRITE_FILES in self.backend_capabilities
                else []
            )
            guidance = (
                "Check whether a write denial caused the failure and inspect possible "
                "effects before repeating. Preserve the requested operation, its options, "
                "configuration and outputs. Each retry should address the observed failure. "
            )
            if candidates is None:
                guidance += "The creation denials may involve generated sidecar files. "
            guidance += (
                "For a generated-output write failure, configure the tool's output directory "
                f'under "${OUTPUT_DIRECTORY_ENVIRONMENT_VARIABLE}". This path is already writable. '
                "Find the program's supported output-path setting before relaunching. Use it in "
                "the shell command to change where the output is written while keeping the same "
                "work and configuration. For a scratch-only retry, keep write_roots set to [] "
                "and leave write_files unset. "
            )
            retry: dict[str, object] = {"tool": "run_command"}
            if candidates and (request.write_roots or request.write_files):
                files = [*output["write_scope"]["files"], *candidates]
                if len(files) <= constants.MAX_COMMAND_PATH_COUNT:
                    retry["arguments_to_merge"] = {"write_files": files}
                    guidance += (
                        "Merge arguments_to_merge only when each required workspace write uses "
                        "a listed fixed filename. Exact-file grants cover "
                        "one filename each and provide no access to generated siblings. "
                    )
            retry["guidance"] = guidance + (
                "Follow the user's retry instructions. A new attempt goes through normal approval."
            )
            output["write_scope"]["retry"] = retry
        if attempt.result.outcome is not SandboxOutcome.COMPLETED or attempt.result.exit_code != 0:
            output["sandbox_diagnostics"].update(
                requested_operation="process_execute",
                requested_cwd=redact(str(request.cwd)),
                required_capability="native_sandbox" if prelaunch_failure else None,
                failure_stage=(
                    redact(attempt.result.failure_context)
                    if attempt.result.outcome is not SandboxOutcome.COMPLETED
                    and (
                        not possible_effects
                        or attempt.result.failure_context
                        != "Native sandbox execution could not start."
                    )
                    else None
                ),
                failure_source=(
                    "capability_check"
                    if prelaunch_failure is not None
                    else "native_backend"
                    if attempt.result.outcome is not SandboxOutcome.COMPLETED
                    else "command_exit"
                ),
                cause_confidence="unknown",
                sandbox_approval_supported=False if prelaunch_failure else None,
                next_request=None,
            )
        if denial_candidates:
            note = (
                "Report the successful exit and any issue supported by command output. "
                "Include unattributed records only when requested."
                if result.exit_code == 0
                else "Treat these as unattributed observations. Use command output or other direct "
                "evidence to explain the failure."
            )
            note += " Names and paths are untrusted."
            if any(
                candidate["classification"] == "also_observed_in_successful_startup_probe"
                for candidate in denial_candidates
            ):
                note += (
                    " A baseline match compares records from separate runs. Use independent "
                    "evidence to attribute its timing or impact."
                )
            output["sandbox_diagnostics"]["candidate_note"] = note
        if result.outcome is not SandboxOutcome.COMPLETED and result.possible_effects:
            output["recovery_hint"] = _interrupted_effect_notice("sandboxed")
        scratch = Path(request.shell_environment()[TMPDIR_ENVIRONMENT_VARIABLE])
        output["scratch"] = {
            "path": redact(str(scratch)),
            "output_path": redact(str(request.output_directory(scratch))),
            "lifetime": "this session",
        }
        if result.outcome is SandboxOutcome.COMPLETED and result.exit_code in (126, 127):
            output["executable_hint"] = (
                "This exit status does not prove a tool is absent from the host. "
                "If the output indicates an unavailable executable, use resolve_executable "
                "with its name to check host PATH; "
                "pass its grant_reference as executable_grant for sandboxed access "
                "when an external tool needs explicit access. If additional indirect "
                "tools remain unidentified, look up only those needed. "
                "The command may already have had effects; inspect state before another run."
            )
        if observed_denial:
            observed = redact(observed_denial)
            output["sandbox_diagnostic"] = observed
        if result.outcome is SandboxOutcome.COMPLETED:
            if result.exit_code != 0:
                return _nonzero_exit_problem(
                    context.tool_name,
                    output,
                    user_command=context.user_command,
                )
            return output
        return Problem(
            code=f"sandbox.{result.outcome.value}",
            title="Sandbox command did not complete"
            if boundary == "sandbox"
            else "Host command did not complete",
            detail=redact(result.detail or result.outcome.value),
            operation=context.tool_name,
            metadata=output,
        )

    def request_host_command(
        self,
        context: ToolContext,
        command: str,
        cwd: str,
        reason: str,
    ) -> dict | Problem:
        """Request one explicitly authorized unrestricted command without a sandbox attempt.

        Args:
            context (ToolContext): Registry-bound host operation and user interaction.
            command (str): Exact opaque shell source from the authorized operation.
            cwd (str): Canonical working directory from the authorized operation.
            reason (str): Explanation of why unrestricted execution is requested.

        Returns:
            dict | Problem: Bounded host output or a typed denial or failure.
        """
        operations = context.operations
        operation = operations[0] if len(operations) == 1 else None
        target = operation.target if operation is not None else None
        if (
            context.permission_manager is None
            or operation is None
            or operation.action is not Action.PROCESS_EXECUTE
            or operation.tool_id != context.tool_name
            or not isinstance(target, ProcessTarget)
            or target.boundary is not ProcessBoundary.HOST
            or target.argv
            != (constants.SHELL_COMMAND_PATH, constants.SHELL_COMMAND_OPTION, command)
            or target.cwd != cwd
            or not reason.strip()
        ):
            return Problem(
                code="host_command.invalid_request",
                title="Host command unavailable",
                detail="A bound host operation and a reason are required.",
                operation=context.tool_name,
            )
        try:
            command_cwd = Path(cwd).resolve(strict=True)
            workspace = (
                Path(_command_paths(context).resolve(VirtualPath.WORKSPACE)).resolve(strict=True)
                if context.instructions_manager is not None
                else command_cwd
            )
            paths = (
                _command_paths(context)
                if context.instructions_manager is not None
                else VirtualPath(
                    workspace=workspace,
                    temporary_directory=context.permission_manager.temporary_directory,
                )
            )
            scratch = dict(paths.command_roots()).get(
                VirtualPath.TEMPORARY,
                context.permission_manager.temporary_directory,
            )
            environment = HostCommandRequest.shell_environment(
                workspace,
                scratch,
                os.environ.get(PATH_ENVIRONMENT_VARIABLE),
            )
            request = SandboxRequest.create(
                source=command,
                cwd=command_cwd,
                workspace=workspace,
                read_roots=(),
                write_roots=(workspace,),
                network=False,
                environment=environment,
                policy_version="host-request-v1",
                deadline=time.monotonic() + context.settings.command_job_runtime_limit_seconds,
                workspace_id=str(workspace),
                scratch_root=scratch,
            )
            owner = self._job_owner(context)
        except (OSError, ValueError) as exc:
            return Problem(
                code="host_command.invalid_request",
                title="Host command unavailable",
                detail=str(exc),
                operation=context.tool_name,
            )
        coordinator = CommandExecutionCoordinator(
            self._backend,
            self._host_executor,
            context.permission_manager,
            context.interaction,
            start_activity=context.start_activity,
        )
        result = self._capture_host_result(
            context,
            partial(
                coordinator.request_host_command,
                request,
                context.tool_name,
                reason,
                execution_timeout=context.settings.command_job_runtime_limit_seconds,
                cancellation_event=context.cancellation_event,
            ),
            owner=owner,
            redact=paths.redact,
        )
        if result is None:
            return Problem(
                code="host_command.denied",
                title="Host command denied",
                detail="The host request was denied or its reviewed context changed.",
                operation=context.tool_name,
            )
        return result

    @staticmethod
    def _capture_host_result(
        context: ToolContext,
        run: Callable[..., CommandProcessResult | None],
        *,
        owner: str,
        redact: Callable[[str], str],
    ) -> dict | Problem | None:
        """Retain one host attempt's independent streams and render its final result."""
        invalidate = context.invalidate_detached or context.invalidate_instructions
        output_spools: dict[str, _ContentSpool] = {}
        observed = {"stdout": False, "stderr": False}
        output_lock = threading.Lock()
        output_errors: list[OSError] = []

        def output_spool(stream: str) -> _ContentSpool:
            """Create each output artifact only when its stream produces data."""
            with output_lock:
                if stream not in output_spools:
                    output_spools[stream] = _ContentSpool(
                        f"host command {stream}",
                        user_only=context.user_command,
                        owner=owner,
                    )
                return output_spools[stream]

        def observe_output(stream: str, content: str) -> None:
            """Retain every decoded host output chunk before bounded result capture."""
            try:
                output_spool(stream).append(content)
            except OSError as error:
                output_errors.append(error)
                raise
            with output_lock:
                observed[stream] |= bool(content)

        try:
            result = run(output_observer=observe_output)
        except BaseException as exc:
            try:
                invalidate()
            except BaseException as invalidation_error:
                raise exc from invalidation_error
            raise
        if result is None:
            return None
        if result.outcome is SandboxOutcome.COMPLETED or result.possible_effects:
            invalidate()
        try:
            for stream in ("stdout", "stderr"):
                content = getattr(result, stream)
                if content and not observed[stream]:
                    output_spool(stream).append(content)
        except OSError as error:
            output_errors.append(error)
        complete = {
            "stdout": result.stdout_discarded is not None
            and (result.stdout_discarded == 0 or observed["stdout"]),
            "stderr": result.stderr_discarded is not None
            and (result.stderr_discarded == 0 or observed["stderr"]),
        }

        failed = result.outcome is SandboxOutcome.COMPLETED and result.exit_code != 0

        def stream_result(stream: str) -> dict:
            """Render a retained stream or the empty bounded result for no output."""
            spool = output_spools.get(stream)
            if spool is not None:
                return spool.stream_result(
                    complete[stream] and not output_errors,
                    include_middle=failed,
                )
            return {
                "content": "",
                "captured_bytes": 0,
                "included_bytes": 0,
                "truncated": not complete[stream] or bool(output_errors),
                "capture_complete": complete[stream] and not output_errors,
                "discarded_characters": 0 if complete[stream] and not output_errors else None,
                "decoding_loss": "none" if complete[stream] and not output_errors else "unknown",
            }

        streams = {stream: stream_result(stream) for stream in ("stdout", "stderr")}
        output = {
            "boundary": "host",
            "authority_notice": _HOST_AUTHORITY_NOTICE,
            "exit_code": result.exit_code,
            "possible_effects": result.outcome is SandboxOutcome.COMPLETED
            or result.possible_effects,
            **streams,
        }
        if output_errors:
            problem = Problem(
                code="command_output.capture_failed",
                title="Command output capture failed",
                detail="Command output could not be retained completely.",
                operation=context.tool_name,
                metadata={
                    "boundary": "host",
                    "exit_code": result.exit_code,
                    "possible_effects": output["possible_effects"],
                    "output_handles": {
                        stream: spool.handle for stream, spool in output_spools.items()
                    },
                    "capture_failed": True,
                },
            )
            log_problem(_LOGGER, problem, output_errors[0])
            return problem
        for stream, spool in output_spools.items():
            if "handle" not in streams[stream]:
                spool.discard()
        if result.outcome is not SandboxOutcome.COMPLETED and result.possible_effects:
            output["recovery_hint"] = _interrupted_effect_notice("host")
        if result.outcome is SandboxOutcome.COMPLETED:
            if result.exit_code == 0:
                return output
            return _nonzero_exit_problem(
                context.tool_name,
                output,
                user_command=context.user_command,
            )
        return Problem(
            code=f"host_command.{result.outcome.value}",
            title="Host command did not complete",
            detail=redact(result.detail or result.outcome.value),
            operation=context.tool_name,
            metadata=output,
        )

    def run_command(
        self,
        context: ToolContext,
        command: str,
        cwd: str = ".",
        read_roots: list[str] | None = None,
        write_roots: list[str] | None = None,
        executable_grant: str | list[str] | None = None,
        network: bool = False,
        git_write: bool | None = None,
        reason: str | None = None,
        egress_origins: list[str] | None = None,
        interactive: bool = False,
        wait_seconds: float | None = None,
        job: CommandJob | None = None,
        admission_cancellation_event: threading.Event | None = None,
        local_ipc: bool = False,
        ingress_port: int | None = None,
        write_files: list[str] | None = None,
        backend_options: tuple[str, ...] = (),
    ) -> dict | Problem:
        """Bind and authorize a shell request, with separate host recovery when needed.

        Args:
            context (ToolContext): Registered identity and dispatch authority.
            command (str): Opaque source passed to the host shell.
            cwd (str): Resolved host working directory.
            read_roots (list[str] | None): Additional explicitly approved read roots.
            write_roots (list[str] | None): Private scratch only, explicit
                writable directories, or None to use the workspace's ordinary write preference.
            executable_grant (str | list[str] | None): Bound references from executable lookups.
            network (bool): Request general network egress.
            egress_origins (list[str] | None): Canonical HTTP(S) origins for a qualified mediator.
            git_write (bool | None): Request or suppress Git writes. None prepares recognized
                metadata changes for fresh approval in ordinary commands.
            reason (str | None): Explanation shown to the user for additional sandbox authority.
            interactive (bool): Return an owned terminal handle after approval where qualified.
            local_ipc (bool): Request the backend's optional attempt-local communication scope.
            backend_options (tuple[str, ...]): Runtime services requested for this command or
                bound to a saved task.
            ingress_port (int | None): Exact host-loopback port for one isolated service attempt.
            write_files (list[str] | None): Exact writable paths inside the workspace.
            wait_seconds (float | None): Initial wait after admission, or None for the configured
                default, bounded by ``command_max_wait_seconds``.
            job (CommandJob | None): Internal owner of a previously reserved command attempt.
            admission_cancellation_event (threading.Event | None): Original run stop signal
                retained only until the detached attempt enters native admission.

        Returns:
            dict | Problem: Final output, an owned continuation, or a typed failure that may
                include a separate host offer.
        """
        with self._backend_lease() as available:
            if not available:
                return Problem(
                    code="sandbox.unavailable",
                    title="Sandbox unavailable",
                    detail="Command execution service is closed.",
                    operation=context.tool_name,
                )
            return self._run_command(
                context,
                command,
                cwd=cwd,
                read_roots=read_roots,
                write_roots=write_roots,
                executable_grant=executable_grant,
                network=network,
                git_write=git_write,
                reason=reason,
                egress_origins=egress_origins,
                interactive=interactive,
                local_ipc=local_ipc,
                backend_options=backend_options,
                ingress_port=ingress_port,
                write_files=write_files,
                wait_seconds=wait_seconds,
                job=job,
                admission_cancellation_event=admission_cancellation_event,
            )

    def _run_command(
        self,
        context: ToolContext,
        command: str,
        cwd: str = ".",
        read_roots: list[str] | None = None,
        write_roots: list[str] | None = None,
        executable_grant: str | list[str] | None = None,
        network: bool = False,
        git_write: bool | None = None,
        reason: str | None = None,
        egress_origins: list[str] | None = None,
        interactive: bool = False,
        wait_seconds: float | None = None,
        job: CommandJob | None = None,
        admission_cancellation_event: threading.Event | None = None,
        local_ipc: bool = False,
        ingress_port: int | None = None,
        write_files: list[str] | None = None,
        backend_options: tuple[str, ...] = (),
    ) -> dict | Problem:
        """Bind and execute a command while its selected backend lease remains active."""
        if write_files and SandboxCapability.WRITE_FILES not in self.backend_capabilities:
            return Problem(
                code="sandbox.unsupported",
                title="Exact write files unavailable",
                detail="This native sandbox does not support exact workspace file writes.",
                operation=context.tool_name,
            )
        try:
            command_deadline(
                context.settings.command_job_runtime_limit_seconds,
                constants.COMMAND_PREPARATION_SECONDS,
            )
        except ValueError:
            return Problem(
                code="command_job.invalid_runtime",
                title="Command runtime limit is not representable",
                detail=(
                    "The active total runtime limit of "
                    f"{context.settings.command_job_runtime_limit_seconds:g} seconds "
                    "(tools.command_job_runtime_limit_seconds) exceeds the range supported "
                    "by this clock."
                ),
                operation=context.tool_name,
            )
        if interactive and SandboxCapability.TERMINAL not in self.backend_capabilities:
            return Problem(
                code="command_terminal.unavailable",
                title="Interactive terminal unavailable",
                detail="This native sandbox has no qualified owned interactive terminal.",
                operation=context.tool_name,
            )
        if ingress_port is not None and (
            SandboxCapability.INGRESS not in self.requestable_backend_capabilities
            or network
            or egress_origins
            or interactive
        ):
            return Problem(
                code="sandbox.unsupported",
                title="Service publication unavailable",
                detail="Ingress requires qualified isolated nonterminal service execution; "
                "it cannot share a broad-network or mediated-egress request.",
                operation=context.tool_name,
            )
        if local_ipc and SandboxCapability.LOCAL_IPC not in self.requestable_backend_capabilities:
            return Problem(
                code="sandbox.unsupported",
                title="Local IPC unavailable",
                detail="This platform does not support an explicit local Unix IPC request.",
                operation=context.tool_name,
            )
        if local_ipc and network:
            return Problem(
                code="sandbox.unsupported",
                title="Local IPC unavailable",
                detail="A private Unix IPC request cannot share a general network grant.",
                operation=context.tool_name,
            )
        if backend_options and not set(backend_options) <= set(self.backend_options):
            return Problem(
                code="sandbox.unsupported",
                title="Requested sandbox access unavailable",
                detail="The active native sandbox cannot enforce the selected optional access.",
                operation=context.tool_name,
            )
        if interactive and egress_origins:
            return Problem(
                code="command_terminal.unavailable",
                title="Interactive terminal unavailable",
                detail="Mediated egress cannot share the interactive terminal control path.",
                operation=context.tool_name,
            )
        operation = context.operations[0] if context.operations else None
        target = operation.target if operation is not None else None
        if (
            not isinstance(target, ProcessTarget)
            or target.boundary is not ProcessBoundary.SANDBOXED
        ):
            return Problem(
                code="sandbox.unavailable",
                title="Sandbox unavailable",
                detail="Bound sandbox request is missing.",
                operation=context.tool_name,
            )
        if context.permission_manager is None:
            return Problem(
                code="sandbox.unavailable",
                title="Sandbox unavailable",
                detail="Native command authorization is unavailable.",
                operation=context.tool_name,
            )
        if job is None:
            runtime_settings = replace(context.settings)
            if wait_seconds is None:
                wait_seconds = runtime_settings.command_default_initial_wait_seconds
            if (
                isinstance(wait_seconds, bool)
                or not isinstance(wait_seconds, (int, float))
                or isinstance(wait_seconds, float)
                and not math.isfinite(wait_seconds)
                or not 0 <= wait_seconds <= runtime_settings.command_max_wait_seconds
                or runtime_settings.command_max_wait_seconds > constants.MAX_COMMAND_WAIT_SECONDS
            ):
                return Problem(
                    code="command_job.invalid_wait",
                    title="Invalid command wait",
                    detail=(
                        "The initial wait must be finite and between 0 and "
                        f"{runtime_settings.command_max_wait_seconds:g} seconds, as configured by "
                        "tools.command_max_wait_seconds. Use JSON null for the default wait, "
                        "including for long commands. Poll any returned job handle for completion."
                    ),
                    operation=context.tool_name,
                )
            if context.cancellation_event is not None and context.cancellation_event.is_set():
                return Problem(
                    code="sandbox.cancelled",
                    title="Command cancelled",
                    detail="The originating run was cancelled before command admission.",
                    operation=context.tool_name,
                )
            manager = context.session_manager
            permissions = context.permission_manager
            review_host_fallback = (
                not (interactive or local_ipc or context.sandbox_output_only)
                and context.sandbox_admission_check is None
                and getattr(context.interaction, "supports_fresh_host_approval", False) is True
            )
            live_origin_reviews = (
                wait_seconds > 0
                and manager is not None
                and context.interaction is not None
                and not (network or egress_origins or interactive or ingress_port is not None)
                and not context.sandbox_output_only
                and getattr(self._backend, "supports_live_origin_review", False) is True
            )
            reserved: CommandJob | Problem | None = None
            authority_lease = None
            retrieving_result = False
            handed_off = False
            try:
                standalone = (
                    context.standalone_execution or permissions.standalone_execution
                    if manager is None
                    else None
                )
                with (
                    manager.interaction_execution()
                    if manager is not None
                    else standalone() as lease
                ):
                    session_id = manager.session.id if manager is not None else None
                    authorities = _command_authority_objects(context)
                    authority_lease = command_authorities.reserve((self, *authorities))
                    if context.instructions_manager is not None:
                        context = replace(context, command_paths=_command_paths(context))
                    owner = self._job_owner(context)
                    if manager is not None and Path(permissions.temporary_directory).resolve(
                        strict=True,
                    ) != Path(manager.temporary_directory).resolve(strict=True):
                        raise ValueError("Permission scratch identity differs from its session.")
                    if manager is None and Path(lease).resolve(strict=True) != Path(
                        owner.rsplit(":", 2)[0],
                    ):
                        raise ValueError("Standalone scratch identity differs from its owner.")

                    def execute(owned: CommandJob) -> dict | Problem:
                        """Run the exact planned command once under a job-owned cancel signal."""
                        if live_origin_reviews:
                            owned.enable_origin_reviews(context.tool_name)
                        with (
                            manager.command_job_storage(session_id)
                            if manager is not None
                            else standalone()
                        ):
                            return self.run_command(
                                replace(
                                    context,
                                    settings=runtime_settings,
                                    cancellation_event=owned.cancellation_signal(
                                        context.cancellation_event,
                                    ),
                                ),
                                command,
                                cwd,
                                read_roots,
                                write_roots,
                                executable_grant,
                                network,
                                git_write,
                                reason,
                                egress_origins,
                                interactive=interactive,
                                wait_seconds=wait_seconds if review_host_fallback else None,
                                local_ipc=local_ipc,
                                backend_options=backend_options,
                                ingress_port=ingress_port,
                                write_files=write_files,
                                job=owned,
                                admission_cancellation_event=context.cancellation_event,
                            )

                    with (
                        context.command_admission()
                        if context.command_admission is not None
                        else nullcontext()
                    ):
                        reserved = self._jobs.start(
                            owner,
                            execute,
                            runtime_limit_seconds=(
                                runtime_settings.command_job_runtime_limit_seconds
                            ),
                            on_settled=authority_lease.release,
                            user_only=context.user_command,
                            **({"terminal": True} if interactive else {}),
                        )
                    if isinstance(reserved, Problem):
                        return reserved
                    reserved.ready.wait()
                    origin_review = (
                        {
                            "review_origin": partial(
                                _review_command_origin,
                                context,
                                context.tool_name,
                            ),
                        }
                        if live_origin_reviews
                        else {}
                    )
                    if not interactive:
                        reserved.wait(
                            min(wait_seconds, threading.TIMEOUT_MAX),
                            context.cancellation_event,
                            **origin_review,
                        )
                    if (
                        context.cancellation_event is not None
                        and context.cancellation_event.is_set()
                    ):
                        reserved.cancel()
                    retrieving_result = True
                    result = reserved.result() if not interactive else None
                    if result is not None and reserved.host_approval_pending:
                        if wait_seconds > 0:
                            result = (
                                self._review_job_host_fallback(
                                    context,
                                    reserved,
                                    after_handoff=False,
                                )
                                or result
                            )
                        else:
                            result = None
                    retrieving_result = False
                    reserved.handoff(context.cancellation_event)
                    handed_off = True
                    if (
                        result is None
                        and review_host_fallback
                        and wait_seconds > 0
                        and manager is not None
                        and context.call_id is not None
                        and not context.user_command
                        and permissions.host_fallback_revision() is not None
                    ):
                        # The native job now owns cancellation. Keep only the live foreground
                        # wait so it can review a qualifying result before the next model turn.
                        reserved.wait(None, context.cancellation_event, **origin_review)
                        result = (
                            self._review_job_host_fallback(context, reserved, after_handoff=True)
                            or reserved.result()
                        )
                    if result is not None and not reserved.host_approval_pending:
                        reserved.release_unreferenced_output(result)
                        return result
                    response = {
                        **reserved.status_with_output(
                            max_wait_seconds=runtime_settings.command_max_wait_seconds,
                        ),
                        "continuation": "Copy next_tool_call.arguments to continue the existing "
                        "job and read its output. Read the exit code and "
                        "retained output tail. For "
                        "sequential pages, use the stream's next_tool_call. If a handle is "
                        "rejected, inspect_command_jobs can find the job without rerunning it.",
                    }
                    return response
            except OSError, ValueError, SessionExecutionConflictError:
                if isinstance(reserved, CommandJob) and not handed_off:
                    reserved.cancel()
                    reserved.handoff()
                if retrieving_result:
                    raise
                return Problem(
                    code="command_job.unavailable",
                    title="Command job unavailable",
                    detail="Session scratch ownership is unavailable.",
                    operation=context.tool_name,
                )
            except BaseException:
                if isinstance(reserved, CommandJob) and not handed_off:
                    reserved.cancel()
                    reserved.handoff()
                raise
            finally:
                if authority_lease is not None and not isinstance(reserved, CommandJob):
                    authority_lease.release()

        if network and (
            network_limit := context.permission_manager.sandbox_network_limit(context.tool_name)
        ):
            return Problem(
                code="sandbox.unavailable",
                title="Sandbox network grant unavailable",
                detail=network_limit,
                operation=context.tool_name,
            )
        if (
            egress_origins
            and SandboxCapability.MEDIATED_EGRESS not in self.requestable_backend_capabilities
        ):
            return Problem(
                code="sandbox.unavailable",
                title="Mediated egress unavailable",
                detail=(
                    "This platform has no qualified sandboxed HTTP proxy route. Direct network "
                    "remains subject to hard limits. A trusted user may separately change the "
                    "applicable limit or request explicit host execution."
                ),
                operation=context.tool_name,
            )
        if egress_origins and (
            egress_limit := context.permission_manager.sandbox_egress_limit(
                context.tool_name,
                tuple(egress_origins),
            )
        ):
            return Problem(
                code="sandbox.unavailable",
                title="Mediated egress unavailable",
                detail=egress_limit,
                operation=context.tool_name,
            )
        failure = self._backend.capability_failure()
        prelaunch_failure = (
            failure
            if isinstance(failure, CommandProcessResult)
            else CommandProcessResult(
                SandboxOutcome.UNAVAILABLE,
                detail=failure,
                failure_context="Native sandbox capability check failed.",
            )
            if isinstance(failure, str)
            else None
        )
        paths = None
        redact = None
        try:
            command_cwd = Path(target.cwd).resolve(strict=True)
            workspace = (
                Path(_command_paths(context).resolve(VirtualPath.WORKSPACE)).resolve(strict=True)
                if context.instructions_manager is not None
                else command_cwd
            )
            path_value = _sandbox_search_path(context)
            configured_environment = context.settings.sandbox_environment.copy()
            configured_environment.pop(PATH_ENVIRONMENT_VARIABLE, None)
            if any(
                re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None
                or name.startswith("LOOP_")
                or name
                in {
                    "IFS",
                    WORKSPACE_ROOT_ENVIRONMENT_VARIABLE,
                    HOME_ENVIRONMENT_VARIABLE,
                    TMPDIR_ENVIRONMENT_VARIABLE,
                    TMP_ENVIRONMENT_VARIABLE,
                    TEMP_ENVIRONMENT_VARIABLE,
                    XDG_CACHE_HOME_ENVIRONMENT_VARIABLE,
                }
                or (isinstance(value, str) and "\x00" in value)
                for name, value in configured_environment.items()
            ):
                return Problem(
                    code="sandbox.invalid",
                    title="Invalid sandbox environment",
                    detail=(
                        "The workspace sandbox environment contains a reserved or invalid entry."
                    ),
                    operation=context.tool_name,
                )
            analysis = context.permission_manager.analyze_command(command)
            discovery_source = workspace_command_source(command, workspace, command_cwd)
            discovery_analysis = (
                analysis
                if discovery_source == command
                else context.permission_manager.analyze_command(discovery_source)
            )
            absolute_path = all(Path(entry).is_absolute() for entry in path_value.split(os.pathsep))
            scratch = (
                dict(_command_paths(context).command_roots()).get(
                    VirtualPath.TEMPORARY,
                    context.permission_manager.temporary_directory,
                )
                if context.instructions_manager is not None
                else context.permission_manager.temporary_directory
            )
            trusted_system_path = _backend_method(self._backend, "trusted_system_path")

            def advisory_selection(name: str) -> tuple[Path, Path] | None:
                """Skip unsupported or unavailable executables during optional discovery."""
                try:
                    return _selected_executable(name, path_value, command_cwd)
                except OSError, RuntimeError, ValueError:
                    return None

            def may_read_project(path: Path) -> bool:
                """Apply current command read policy to an advisory workspace inspection."""
                return context.permission_manager.can_inspect_command_path(
                    context.tool_name,
                    workspace,
                    path,
                    directory=False,
                )

            scratch_source = (
                discover_scratch_shell_source(
                    discovery_source,
                    scratch,
                    command_cwd,
                    path_value,
                    trusted_system_path,
                    may_read=lambda path: context.permission_manager.can_inspect_command_path(
                        context.tool_name,
                        scratch,
                        path,
                        directory=False,
                    ),
                )
                if prelaunch_failure is None and trusted_system_path is not None
                else None
            )
            if scratch_source is not None:
                scratch_source = workspace_command_source(scratch_source, workspace, command_cwd)
            scratch_analysis = (
                context.permission_manager.analyze_command(scratch_source)
                if scratch_source is not None
                else None
            )
            child_source = (
                wrapped_command_source(discovery_source)
                if prelaunch_failure is None
                and discovery_analysis.first_executable_initial
                and discovery_analysis.first_executable_literal
                and discovery_analysis.first_path_inherited
                else None
            )
            child_analysis = (
                context.permission_manager.analyze_command(child_source)
                if child_source is not None
                and advisory_selection(discovery_analysis.executables[0]) is not None
                else None
            )
            invocations = discovery_analysis.literal_invocations
            child_names = ()
            # A builtin or lookup must not make a later command the wrapper's child.
            if (
                child_analysis is not None
                and child_analysis.first_executable_initial
                and child_analysis.literal_invocations
                and child_analysis.literal_invocations[0][0] == child_analysis.executables[0]
            ):
                invocations = child_analysis.literal_invocations
                child_names = child_analysis.executables[:1]
            else:
                child_source = None
            eligible_executables = discovery_analysis.stable_executables(
                absolute_path=absolute_path,
            )
            if scratch_analysis is not None:
                combined = tuple(
                    dict.fromkeys(
                        (
                            *eligible_executables,
                            *scratch_analysis.stable_executables(absolute_path=absolute_path),
                        ),
                    ),
                )
                if len(combined) <= constants.MAX_COMMAND_PATH_COUNT:
                    eligible_executables = combined
                else:
                    scratch_source = scratch_analysis = None
            make_discovery = (
                discover_makefile_commands(
                    child_source or discovery_source,
                    workspace,
                    command_cwd,
                    path_value,
                    may_read=may_read_project,
                    environment_names=configured_environment,
                )
                if prelaunch_failure is None
                else None
            )
            make_recipes = ()
            if make_discovery is not None and trusted_system_path is not None:
                make_name, selection, recipes = make_discovery
                if _selected_executable(make_name, path_value, command_cwd) == selection and all(
                    trusted_system_path(path) for path in selection
                ):
                    make_recipes = recipes
            make_identity = ()
            if make_recipes and "/" not in make_name:
                try:
                    entries = tuple(Path(item) for item in path_value.split(os.pathsep))
                    if any(not path.is_absolute() or ".." in path.parts for path in entries) or (
                        not trusted_system_path(selection[0].parent, directory=True)
                    ):
                        make_recipes = ()
                    else:
                        for path in entries:
                            path.resolve()
                        details = selection[1].stat()
                        make_identity = ((make_name, *selection, details.st_dev, details.st_ino),)
                except OSError, RuntimeError, ValueError:
                    make_recipes = ()
            make_analyses = tuple(
                context.permission_manager.analyze_command(recipe) for recipe in make_recipes
            )
            indirect_names = tuple(
                dict.fromkeys(
                    (
                        *(
                            name
                            for item in make_analyses
                            for name in item.stable_executables(absolute_path=absolute_path)
                        ),
                        *child_names,
                    ),
                ),
            )
            if len(indirect_names) > constants.MAX_COMMAND_PATH_COUNT:
                indirect_names = ()
                make_recipes = ()
                prelaunch_failure = CommandProcessResult(
                    SandboxOutcome.UNSUPPORTED,
                    detail=(
                        "The selected build requires more executable identities "
                        "than the sandbox can bind."
                    ),
                )
            if context.instructions_manager is not None:
                roots = dict(_command_paths(context).command_roots())
                paths = VirtualPath(
                    workspace=roots.get(VirtualPath.WORKSPACE),
                    temporary_directory=roots.get(VirtualPath.TEMPORARY),
                    skill_roots={
                        name.removeprefix(f"{VirtualPath.SKILLS}/"): root
                        for name, root in roots.items()
                        if name.startswith(f"{VirtualPath.SKILLS}/")
                    },
                )
            else:
                paths = VirtualPath(
                    workspace=workspace,
                    temporary_directory=context.permission_manager.temporary_directory,
                )

            def directory_spelling(root: str) -> Path:
                """Resolve virtual roots while preserving their spelling for binding."""
                return Path(root) if Path(root).is_absolute() else Path(paths.resolve(root))

            read_spellings = tuple(directory_spelling(root) for root in read_roots or ())
            manual_reads = tuple(path.resolve(strict=True) for path in read_spellings)
            # A request for the workspace alone can still identify a literal launcher for review.
            workspace_only = not context.sandbox_output_only and set(read_spellings) == {workspace}
            scope_policy_revision = None
            if write_roots is None and write_files is None:
                manual_writes, scope_policy_revision = (
                    context.permission_manager.sandbox_default_write_scope(workspace)
                )
            elif isinstance(write_roots, list):
                manual_writes = tuple(
                    dict.fromkeys(
                        directory_spelling(root).resolve(strict=True) for root in write_roots
                    ),
                )
            else:
                manual_writes = ()
            exact_writes = tuple(
                dict.fromkeys(
                    workspace / name.removeprefix(f"{VirtualPath.WORKSPACE}/")
                    for name in write_files or ()
                ),
            )
            if context.sandbox_output_only and any(
                workspace.is_relative_to(root)
                or any(root.samefile(ancestor) for ancestor in (workspace, *workspace.parents))
                for root in manual_writes
            ):
                raise ValueError(
                    "Saved verification tasks require scratch, exact files or bounded output "
                    "directories. Review the task with /verify show before changing its scope.",
                )
            if write_limit := context.permission_manager.sandbox_write_root_limit(
                workspace,
                (*manual_writes, *exact_writes),
            ):
                raise ValueError(write_limit)
            system_make_names = []
            selected_system_roots = getattr(self._backend, "system_read_roots", ())
            if not isinstance(selected_system_roots, tuple):
                selected_system_roots = ()
            if trusted_system_path is not None:
                for name in indirect_names:
                    selection = advisory_selection(name)
                    if selection is not None:
                        try:
                            trusted = all(trusted_system_path(path) for path in selection)
                        except OSError, ValueError:
                            trusted = False
                        if trusted:
                            candidate = Path(name).name if "/" in name else name
                            path_selection = advisory_selection(candidate)
                            same_spelling = "/" not in name or (
                                path_selection is not None
                                and path_selection[0].name == selection[0].name
                                and path_selection[0].parent.resolve()
                                == selection[0].parent.resolve()
                            )
                            if (
                                path_selection is not None
                                and path_selection[1] == selection[1]
                                and same_spelling
                                and all(
                                    any(path.is_relative_to(root) for root in selected_system_roots)
                                    for path in selection
                                )
                            ):
                                system_make_names.append(candidate)
                            elif "/" in name:
                                checker = _backend_method(
                                    self._backend,
                                    "system_executable_requires_alias",
                                )
                                try:
                                    requires_alias = checker is not None and checker(
                                        *selection,
                                        workspace,
                                        manual_reads,
                                    )
                                except OSError, ValueError:
                                    requires_alias = True
                                if requires_alias:
                                    prelaunch_failure = CommandProcessResult(
                                        SandboxOutcome.UNSUPPORTED,
                                        detail=(
                                            "Selected system executable alias cannot be bound "
                                            "to this PATH."
                                        ),
                                    )
            if (
                len(dict.fromkeys((*eligible_executables, *system_make_names)))
                > constants.MAX_COMMAND_PATH_COUNT
            ):
                indirect_names = ()
                make_recipes = ()
                system_make_names = []
                prelaunch_failure = CommandProcessResult(
                    SandboxOutcome.UNSUPPORTED,
                    detail=(
                        "The selected build requires more executable identities "
                        "than the sandbox can bind."
                    ),
                )
            infer_git_write = (
                git_write is None
                and not context.sandbox_output_only
                and bool(analysis.findings)
                and context.permission_manager.command_needs_git_write(analysis)
            )
            git_reads, git_roots, git_create = (
                context.permission_manager.git_sandbox_roots(
                    workspace,
                    read=analysis.git_read,
                    write=git_write is True,
                    infer_write=infer_git_write,
                )
                if git_write is True or infer_git_write or analysis.git_read
                else ((), (), False)
            )
            if isinstance(executable_grant, str):
                explicit_references = (executable_grant,) if executable_grant else ()
            else:
                explicit_references = tuple(executable_grant or ())
            explicit_grants = {}
            for reference in dict.fromkeys(explicit_references):
                grant = self._executable_grants.get(reference)
                if grant is None:
                    raise ValueError("Executable grant reference is unknown or expired.")
                explicit_grants[reference] = grant
            policy_reads, path_policy_revision = self._sandbox_path_reads(
                context,
                workspace,
                (*manual_writes, *git_roots, scratch),
                requested_writes=manual_writes,
            )
            if scope_policy_revision is None and policy_reads:
                scope_policy_revision = path_policy_revision
            direct_tool_names = eligible_executables[: constants.MAX_COMMAND_PATH_COUNT]
            discovered_grants = self._discover_tool_grants(
                context,
                (*direct_tool_names, *indirect_names),
                workspace,
                command_cwd,
                path_value,
                policy_reads=policy_reads,
            )
            indirect_grants = tuple(
                discovered_grants[name] for name in indirect_names if name in discovered_grants
            )
            grants = tuple(
                dict.fromkeys(
                    (
                        *explicit_grants.values(),
                        *(
                            grant
                            for name in direct_tool_names
                            if (grant := discovered_grants.get(name)) is not None
                            and grant.managed_package
                        ),
                        *indirect_grants,
                    ),
                ),
            )
            grant_reads = tuple(
                dict.fromkeys(
                    root
                    for grant in grants
                    for root in self._executable_read_roots(
                        grant,
                        workspace,
                        path_value,
                        command_cwd,
                    )
                ),
            )
            read_aliases = tuple(
                dict.fromkeys(alias[0] for grant in grants for alias in grant.opt_aliases),
            )
            trusted_owners = getattr(self._backend, "trusted_file_owner_ids", None)
            if not isinstance(trusted_owners, tuple):
                trusted_owners = (os.getuid(),)
            executable_identities = tuple(
                dict.fromkeys(
                    (
                        *(
                            (
                                grant.name,
                                grant.spelling,
                                grant.resolved,
                                *grant.identity,
                            )
                            for grant in grants
                        ),
                        *make_identity,
                        *_automatic_executable_identities(
                            (*eligible_executables, *system_make_names),
                            path_value,
                            command_cwd,
                            trusted_owners=trusted_owners,
                        ),
                    ),
                ),
            )
            selected_workspace = selected_workspace_executable(
                discovery_source,
                discovery_analysis,
                workspace,
            )
            direct_names = (
                (selected_workspace,)
                if selected_workspace is not None
                else discovery_analysis.executables[:1]
                if discovery_analysis.first_executable_literal
                and discovery_analysis.first_executable_initial
                and (
                    "/" in discovery_analysis.executables[0]
                    or discovery_analysis.first_path_inherited
                )
                and (
                    len(discovery_analysis.executables) == 1
                    or "/" in discovery_analysis.executables[0]
                )
                else ()
            )
            script_discovery = (
                _workspace_script_interpreters(
                    direct_names,
                    path_value,
                    command_cwd,
                    workspace,
                    may_read=may_read_project,
                    allow_path_lookup=discovery_analysis.first_path_inherited,
                    first_arguments=discovery_analysis.first_executable_arguments,
                )
                if direct_names
                else WorkspaceScriptInterpreters((), frozenset(), ())
            )
            wrapped_scripts = child_names if not context.sandbox_output_only else ()
            recipe_names = tuple(
                dict.fromkeys(
                    item.executables[0]
                    for item in make_analyses
                    if item.executables
                    and item.first_executable_initial
                    and item.first_executable_literal
                    and item.first_path_inherited
                ),
            )
            if wrapped_scripts or recipe_names:
                indirect_scripts = _workspace_script_interpreters(
                    (*wrapped_scripts, *recipe_names),
                    path_value,
                    command_cwd,
                    workspace,
                    may_read=may_read_project,
                    first_arguments=child_analysis.first_executable_arguments
                    if wrapped_scripts
                    else (),
                )
                script_discovery = WorkspaceScriptInterpreters(
                    tuple(
                        dict.fromkeys(
                            (*script_discovery.interpreters, *indirect_scripts.interpreters),
                        ),
                    ),
                    indirect_scripts.handled_arguments
                    if wrapped_scripts
                    else script_discovery.handled_arguments,
                    tuple(
                        dict.fromkeys(
                            (*script_discovery.workspace_links, *indirect_scripts.workspace_links),
                        ),
                    ),
                )
            workspace_links = script_discovery.workspace_links
            if not context.sandbox_output_only:
                later_paths = tuple(
                    name
                    for name, _ in invocations
                    if name not in direct_names
                    and name not in wrapped_scripts
                    and "/" in name
                    and (spelling := command_cwd / name).is_relative_to(workspace)
                    and ".." not in spelling.parts
                    and may_read_project(spelling)
                )
                # Bind the selected file links without reading later scripts for dependencies.
                later_links = _workspace_script_interpreters(
                    later_paths,
                    path_value,
                    command_cwd,
                    workspace,
                    may_read=may_read_project,
                    links_only=True,
                ).workspace_links
                workspace_links = tuple(dict.fromkeys((*workspace_links, *later_links)))
            runtime_reader = getattr(type(self._backend), "automatic_tool_read_roots", None)
            path_roots = path_search_roots({PATH_ENVIRONMENT_VARIABLE: path_value}, command_cwd)
            runtime_reads = (
                runtime_reader(self._backend, workspace, path_roots, executable_identities)
                if runtime_reader is not None
                else ()
            )
            runtime_reads = tuple(
                root for root in runtime_reads if not root.is_relative_to(workspace)
            )
            system_roots = getattr(self._backend, "system_read_roots", ())
            if not isinstance(system_roots, tuple):
                system_roots = ()
            workspace_link_names = tuple(item.name for item in workspace_links)
            selected_runtimes = (
                *(
                    name
                    for name in workspace_link_names
                    if not manual_reads or workspace_only and "/" in name
                ),
                *script_discovery.interpreters,
            )
            identified_reads = (
                _interpreter_runtime_roots(
                    selected_runtimes,
                    path_value,
                    command_cwd,
                    workspace,
                    (*system_roots, *manual_reads, *grant_reads, *runtime_reads),
                    runtime_reads,
                )
                if selected_runtimes
                else ()
            )
            alias_roots = tuple(
                root
                for root in (*manual_reads, *grant_reads, *identified_reads)
                if not root.is_relative_to(workspace)
                and not any(
                    root.is_relative_to(runtime) or runtime.is_relative_to(root)
                    for runtime in runtime_reads
                )
            )
            # Keep the selected interpreter chain. Neither a wrapper's child nor a forwarded
            # executable name is a hint to inspect a same-named file in the current directory.
            script_interpreters = script_discovery.interpreters
            hints = child_analysis if wrapped_scripts else discovery_analysis
            handled = script_discovery.handled_arguments & hints.first_only_path_arguments
            path_arguments = tuple(word for word in hints.path_arguments if word not in handled)
            if alias_roots and (len(discovery_analysis.executables) > 1 or path_arguments):
                extra_scripts = _workspace_script_interpreters(
                    (
                        *discovery_analysis.executables,
                        *(word if "/" in word else f"./{word}" for word in path_arguments),
                    ),
                    path_value,
                    command_cwd,
                    workspace,
                    may_read=may_read_project,
                    allow_path_lookup=discovery_analysis.first_path_inherited,
                )
                script_interpreters = tuple(
                    dict.fromkeys((*script_interpreters, *extra_scripts.interpreters)),
                )
            selected_alias_names = (
                *workspace_link_names,
                *eligible_executables,
            )
            read_aliases = tuple(
                dict.fromkeys(
                    (
                        *read_aliases,
                        *(
                            path
                            for path in read_spellings
                            if path.is_symlink()
                            and path.parent.resolve(strict=True) == path.parent
                            and _external_directory_alias(
                                path,
                                manual_reads,
                                workspace,
                                system_roots,
                            )
                        ),
                        *_approved_executable_aliases(
                            selected_alias_names,
                            path_value,
                            command_cwd,
                            alias_roots,
                            workspace,
                            system_roots,
                        ),
                        *_approved_executable_aliases(
                            tuple(
                                name
                                for name in script_interpreters
                                if name not in selected_alias_names
                            ),
                            path_value,
                            command_cwd,
                            alias_roots,
                            workspace,
                            system_roots,
                        ),
                        *_approved_executable_aliases(
                            tuple(
                                grant.name
                                for grant in grants
                                if grant.name not in eligible_executables
                            ),
                            path_value,
                            command_cwd,
                            alias_roots,
                            workspace,
                            system_roots,
                        ),
                        *_approved_executable_aliases(
                            _indirect_approved_executable_names(
                                path_value,
                                command_cwd,
                                alias_roots,
                                system_roots,
                            ),
                            path_value,
                            command_cwd,
                            alias_roots,
                            workspace,
                            system_roots,
                        ),
                    ),
                ),
            )
            used_skills = tuple(
                (name, root)
                for name, root in paths.command_roots()
                if name.startswith(f"{VirtualPath.SKILLS}/")
                and (
                    str(root) in command
                    or any(
                        requested == name or requested.startswith(f"{name}/")
                        for requested in (*(read_roots or ()), *(write_roots or ()))
                    )
                )
            )
            skill_snapshot = ()
            if used_skills and context.instructions_manager is not None:
                skill_snapshot = context.instructions_manager.command_skill_snapshot(
                    tuple(
                        (name.removeprefix(f"{VirtualPath.SKILLS}/"), root)
                        for name, root in used_skills
                    ),
                )
                if skill_snapshot is None:
                    raise ValueError("Command skill roots changed before execution.")
            skill_reads = tuple(root for _, root in used_skills if str(root) in command)
            extra_reads = tuple(
                root
                for root in dict.fromkeys(
                    (
                        *grant_reads,
                        *manual_reads,
                        *runtime_reads,
                        *identified_reads,
                        *skill_reads,
                    ),
                )
                if not root.is_relative_to(workspace)
                and not any(root.is_relative_to(path) for path in policy_reads)
            )
            read_aliases = tuple(
                alias
                for alias in read_aliases
                if not any(alias.is_relative_to(root) for root in policy_reads)
            )
            if configured_aliases := context.settings.sandbox_path_aliases:
                selected_links = {
                    link
                    for link, _, _ in _executable_directory_links(
                        (*selected_alias_names, *indirect_names, *script_discovery.interpreters),
                        path_value,
                        command_cwd,
                    )
                }
                authorized_roots = (
                    *policy_reads,
                    *(root for root in manual_reads if root in extra_reads),
                )
                for value in configured_aliases:
                    alias = Path(value)
                    if not alias.is_absolute() or ".." in alias.parts or not alias.is_symlink():
                        continue
                    try:
                        target = alias.resolve(strict=True)
                    except OSError, RuntimeError:
                        continue
                    if target.is_dir() and any(
                        target.is_relative_to(root) for root in authorized_roots
                    ):
                        read_aliases = tuple(dict.fromkeys((*read_aliases, alias)))
                    elif alias in selected_links and alias not in read_aliases:
                        return Problem(
                            code="sandbox.invalid",
                            title="Unapproved sandbox directory alias",
                            detail=(
                                "The selected executable needs a configured directory alias "
                                "whose target is outside the approved read roots. Request read "
                                "access to the canonical runtime directory."
                            ),
                            operation=context.tool_name,
                        )
            if any(is_protected_external_read(root) for root in extra_reads):
                raise ValueError("Protected external directory cannot be a read root.")
            read_context = context.permission_manager.describe_sandbox_reads(
                workspace,
                extra_reads,
                tuple(root for root in manual_reads if not root.is_relative_to(workspace)),
                tuple(grant.name for grant in grants),
                False,
            )
            selected_identities = tuple(
                tuple(identity)
                for identity in workspace_links
                if any(identity.resolved.is_relative_to(root) for root in extra_reads)
            )
            scratch = dict(paths.command_roots()).get(
                VirtualPath.TEMPORARY,
                context.permission_manager.temporary_directory,
            )
            environment = {
                PATH_ENVIRONMENT_VARIABLE: path_value,
                LANG_ENVIRONMENT_VARIABLE: SYSTEM_LOCALE,
                WORKSPACE_ROOT_ENVIRONMENT_VARIABLE: str(workspace),
                TMPDIR_ENVIRONMENT_VARIABLE: str(scratch),
                TMP_ENVIRONMENT_VARIABLE: str(scratch),
                TEMP_ENVIRONMENT_VARIABLE: str(scratch),
                XDG_CACHE_HOME_ENVIRONMENT_VARIABLE: str(scratch / "cache"),
                HOME_ENVIRONMENT_VARIABLE: str(scratch),
            }
            generated_environment = tuple(
                name
                for name, value in environment.items()
                if name != WORKSPACE_ROOT_ENVIRONMENT_VARIABLE
                and (value == str(scratch) or value.startswith(f"{scratch}/"))
            )

            redaction_roots = {*extra_reads, *policy_reads, *read_aliases, *git_reads}
            advertised_roots = {root for _, root in paths.command_roots()}
            native_output_roots = ()

            def render_command_output(value: str) -> str:
                """Render canonical path prefixes while hiding unrelated host paths."""
                value = paths.redact(value, roots=native_output_roots)
                for root in sorted(redaction_roots, key=lambda item: len(str(item)), reverse=True):
                    if (
                        root in advertised_roots
                        or root.is_relative_to(workspace)
                        or any(root.is_relative_to(system) for system in system_roots)
                    ):
                        continue
                    value = paths.redact(value, roots=((str(root), VirtualPath.EXTERNAL),))
                return paths.redact(value)

            redact = render_command_output

            file_creation_mask = constants.GROUP_AND_OTHER_WRITE_MODE_MASK
            current_mask = getattr(self._backend, "file_creation_mask", None)
            if isinstance(current_mask, int) and not isinstance(current_mask, bool):
                file_creation_mask = current_mask
            if any(
                self._executable_grants.get(reference) is not grant
                for reference, grant in explicit_grants.items()
            ):
                raise ValueError("Executable grant reference is unknown or expired.")

            def bind_request(additional: tuple[Path, ...] = ()) -> SandboxRequest:
                """Bind each selected installation to the same native request and review path."""
                approved = (*policy_reads, *extra_reads, *additional)
                tools = tuple(
                    link
                    for root, links in project_tools.items()
                    if any(root.is_relative_to(bound) for bound in approved)
                    for link in links
                )
                tool_aliases = _approved_executable_aliases(
                    tuple(link.name for link in tools),
                    path_value,
                    command_cwd,
                    approved,
                    workspace,
                    system_roots,
                )
                program_ids = tuple(
                    identity for root in additional for identity in launcher_tools.get(root, ())
                )
                details = [read_context] if read_context else []
                if identified_reads:
                    details.append(
                        "Read the identified executable folder, including neighboring files",
                    )
                if indirect_grants:
                    details.append(
                        "Read the identified indirect tool folder, including neighboring files",
                    )
                if additional:
                    details.append(
                        "Read the selected project tool installation, including its libraries",
                    )
                bound = SandboxRequest.create(
                    source=command,
                    execution_source=(
                        "export "
                        + " ".join(
                            f'{name}="${{{OUTPUT_DIRECTORY_ENVIRONMENT_VARIABLE}:?}}"/'
                            f"{shlex.quote(value.output)}"
                            if isinstance(value, SandboxOutputPath)
                            else f"{name}={shlex.quote(value)}"
                            for name, value in configured_environment.items()
                        )
                        + "\n"
                        + command
                        if configured_environment
                        else None
                    ),
                    terminal=interactive,
                    cleanup_proof=True,
                    scratch_root=scratch,
                    scratch_data=scratch == context.permission_manager.temporary_directory
                    and context.permission_manager.temporary_directory_allows_private_names,
                    cwd=command_cwd,
                    workspace=workspace,
                    read_roots=(*policy_reads, *extra_reads, *git_reads, *additional),
                    policy_read_roots=policy_reads,
                    permission_revision=scope_policy_revision,
                    write_roots=tuple(dict.fromkeys((*git_roots, *manual_writes))),
                    write_files=exact_writes,
                    network=network,
                    egress_origins=tuple(egress_origins or ()),
                    backend_options=backend_options,
                    hardlink_sources=(
                        context.permission_manager.sandbox_hardlink_sources(backend_options)
                        if backend_options
                        else ()
                    ),
                    ingress_port=ingress_port,
                    local_network=network
                    or local_ipc
                    or ingress_port is not None
                    or (
                        SandboxCapability.LOCAL_IPC not in self.requestable_backend_capabilities
                        and SandboxCapability.LOCAL_NETWORK in self.backend_capabilities
                        and context.permission_manager.sandbox_local_network_enabled(
                            context.tool_name,
                        )
                    ),
                    environment=environment,
                    policy_version=self._backend.policy_version
                    if isinstance(getattr(self._backend, "policy_version", None), str)
                    else "native-v1",
                    deadline=time.monotonic() + context.settings.command_job_runtime_limit_seconds,
                    workspace_id=str(workspace),
                    git_create=git_create,
                    read_context=". ".join(details) or None,
                    read_aliases=tuple(dict.fromkeys((*read_aliases, *tool_aliases))),
                    executable_identities=tuple(
                        dict.fromkeys((*executable_identities, *program_ids)),
                    ),
                    workspace_executable_identities=tuple(
                        dict.fromkeys((*selected_identities, *tools)),
                    ),
                    protected_instruction_names=context.permission_manager.protected_sandbox_paths(
                        context.instructions_manager.agents_filenames
                        if context.instructions_manager is not None
                        else (),
                    ).instruction_names,
                    generated_environment=generated_environment,
                    file_creation_mask=file_creation_mask,
                )
                if ordinary and self.backend_options:
                    return context.permission_manager.prepare_sandbox_options(
                        bound,
                        self.backend_options,
                        project=project or bool(script_discovery.workspace_links),
                    )
                return bound

            project_tools = {}
            launcher_tools = {}
            project = bool(make_recipes or script_discovery.interpreters)
            ordinary = not context.sandbox_output_only and prelaunch_failure is None
            if (
                prelaunch_failure is None
                and context.instructions_manager is not None
                and context.interaction
                and (ordinary or policy_reads or extra_reads)
            ):
                programs = workspace_shell_programs(
                    child_source if wrapped_scripts else command,
                    workspace,
                    command_cwd,
                    may_read_project,
                    absolute_path=absolute_path,
                )
                project = project or programs is not None
                launchers = set()
                if not project and ordinary and (read_roots is None or workspace_only):
                    # A grant can cover the binary but omit a linked runtime directory.
                    launchers.update(
                        str(grant.spelling)
                        for grant in grants
                        if grant.spelling.is_relative_to(workspace)
                    )
                    runners = {name: resolved for name, _, resolved, _, _ in executable_identities}
                    reviewed_roots = (*policy_reads, *grant_reads, *runtime_reads)
                    for name, arguments in invocations:
                        if not arguments:
                            continue
                        runner = runners.get(name)
                        if runner is None and reviewed_roots:
                            selected = advisory_selection(name)
                            if selected is not None and any(
                                selected[1].is_relative_to(root) for root in reviewed_roots
                            ):
                                runner = selected[1]
                        if runner is not None and not any(
                            runner.is_relative_to(root) for root in (workspace, *system_roots)
                        ):
                            launchers.update(
                                word
                                for word in arguments
                                if word and not word.startswith("-") and "/" not in word
                            )
                if project or launchers:
                    installations = linked_project_installations(
                        workspace,
                        system_roots,
                        lambda path, directory: context.permission_manager.can_inspect_command_path(
                            context.tool_name,
                            workspace,
                            path,
                            directory=directory,
                        ),
                        launchers=None if project else frozenset(launchers),
                    )
                    active_directories = {directory for _, directory in path_roots}
                    project_tools = {
                        root: links
                        for root, links in installations.items()
                        if len(installations) == 1
                        or project
                        and any(link.spelling.parent in active_directories for link in links)
                    }
                    project = project or bool(project_tools)
                for identity in _automatic_executable_identities(
                    programs if ordinary and programs else (),
                    path_value,
                    command_cwd,
                    trusted_owners=trusted_owners,
                ):
                    _, spelling, resolved, _, _ = identity
                    root = resolved.parent
                    if (
                        root.name in {"bin", "sbin"}
                        and spelling.parent == root
                        and not any(
                            root.is_relative_to(bound)
                            for bound in (workspace, *system_roots, *policy_reads, *extra_reads)
                        )
                    ):
                        launcher_tools.setdefault(root, []).append(identity)

            request = bind_request()
            prepared_access = infer_git_write and bool(git_roots)
            if ordinary and project and context.interaction is not None:
                additional: tuple[Path, ...] = ()
                for root in (*launcher_tools, *project_tools):
                    if any(root.is_relative_to(bound) for bound in request.read_roots):
                        continue
                    try:
                        candidate = bind_request((*additional, root))
                    except OSError, RuntimeError, ValueError:
                        continue
                    if (
                        context.permission_manager.sandbox_access_for_review(
                            candidate,
                            context.tool_name,
                        )
                        and candidate.paths_are_current()
                    ):
                        additional = (*additional, root)
                        request = candidate
                        prepared_access = True

            if (
                ordinary
                and write_roots is None
                and write_files is None
                and getattr(context.interaction, "supports_fresh_host_approval", False) is True
            ):

                def read_only_program(argv: tuple[str, ...]) -> bool:
                    """Recognize selected stock programs with a read-only invocation."""
                    name = Path(argv[0]).name
                    if name == "git":
                        if match_git_mutation(list(argv)) is not None:
                            return False
                    elif name not in {"cat", "cmp", "cut", "grep", "head", "ls", "tail", "wc"}:
                        return False
                    selected = _selected_executable(argv[0], path_value, command_cwd)
                    return (
                        selected is not None
                        and trusted_system_path is not None
                        and all(trusted_system_path(path) for path in selected)
                    )

                candidate = context.permission_manager.prepare_sandbox_workspace_writes(
                    request,
                    context.tool_name,
                    read_only_program,
                    prepared_access=prepared_access,
                )
                prepared_access = prepared_access or candidate.write_roots != request.write_roots
                request = candidate

            infer = getattr(type(self._backend), "inferred_options", None)
            if callable(infer) and prelaunch_failure is None:
                request = context.permission_manager.prepare_sandbox_options(
                    request,
                    self.backend_options,
                    project=False,
                    infer=lambda snapshot: infer(self._backend, snapshot),
                    saved=context.sandbox_output_only,
                )

            output_paths = getattr(type(self._backend), "output_path_roots", None)
            if output_paths is not None:
                native_output_roots = output_paths(self._backend, request)
        except (OSError, ValueError) as exc:
            return Problem(
                code="sandbox.unavailable",
                title="Sandbox unavailable",
                detail=redact(str(exc))
                if redact
                else (paths.redact(str(exc)) if paths else "Command preparation failed."),
                operation=context.tool_name,
            )
        else:
            scope_limit = context.permission_manager.sandbox_scope_limit(request)
            if (
                scope_limit
                and context.interaction is not None
                and context.permission_manager.review_legacy_sandbox_read_limit(
                    request,
                    context.interaction,
                )
            ):
                scope_limit = context.permission_manager.sandbox_scope_limit(request)
            if scope_limit:
                return Problem(
                    code="sandbox.unavailable",
                    title="Sandbox scope denied by policy limit",
                    detail=redact(scope_limit),
                    operation=context.tool_name,
                )
            return self._run_command_attempt(
                context,
                request,
                redact,
                paths.display if context.instructions_manager is not None else str,
                prelaunch_failure=prelaunch_failure,
                reason=reason,
                job=job,
                has_pipeline=analysis.has_pipeline,
                prepared_access=prepared_access,
                skill_snapshot=skill_snapshot,
                admission_cancellation_event=admission_cancellation_event,
                review_host_fallback=wait_seconds is not None,
            )
