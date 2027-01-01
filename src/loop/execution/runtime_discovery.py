"""Discover statically selected shell and build entry points for executable binding."""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Callable, Collection
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from .. import constants
from ..permissions import CommandInspection, literal_shell_word, shell_tokens
from ..permissions.protection import is_protected_external_read
from ..utils import open_selected_file, open_selected_parent
from .sandbox.constants import (
    OUTPUT_DIRECTORY_ENVIRONMENT_VARIABLE,
    TMPDIR_ENVIRONMENT_VARIABLE,
    WORKSPACE_ROOT_ENVIRONMENT_VARIABLE,
)
from .sandbox.contracts import resolve_selected_executable

if TYPE_CHECKING:
    from ..permissions import CommandAnalysis

_MAX_METADATA_BYTES = 64 * 1024
_MAX_INSTALLATION_ENTRIES = 1024
_MAX_LAUNCHER_HEADER_BYTES = 4096
_MAX_MAKE_EXPANSION_DEPTH = 32
_MAKE_WORD = re.compile(r"[A-Za-z0-9_.-]+")
_MAKE_VARIABLE = r"[A-Za-z_][A-Za-z0-9_]*"
_MAKE_AUTOMATIC = r"[@<^+]"
_MAKE_REFERENCE_NAME = rf"{_MAKE_VARIABLE}|{_MAKE_AUTOMATIC}"
_MAKE_REFERENCE = re.compile(
    rf"\$(?:\(({_MAKE_REFERENCE_NAME})\)|\{{({_MAKE_REFERENCE_NAME})\}}|({_MAKE_AUTOMATIC}))",
)
_MAKE_ASSIGNMENT = re.compile(rf"({_MAKE_VARIABLE})[ \t]*(:=|=)[ \t]*(.*)")
_MAKE_CONTROL_VARIABLES = frozenset(
    {
        "BASHOPTS",
        "BASH_ENV",
        "ENV",
        "GNUMAKEFLAGS",
        "GPATH",
        "IFS",
        "MAKE",
        "MAKEFILES",
        "MAKEFLAGS",
        "MAKELEVEL",
        "MAKEOVERRIDES",
        "MFLAGS",
        "PATH",
        "SHELL",
        "SHELLOPTS",
        "VPATH",
    },
)
_REQUEST_PATH_NAMES = (
    f"{OUTPUT_DIRECTORY_ENVIRONMENT_VARIABLE}|{TMPDIR_ENVIRONMENT_VARIABLE}|"
    f"{WORKSPACE_ROOT_ENVIRONMENT_VARIABLE}"
)
_REQUEST_PATH_REFERENCE = re.compile(
    rf"\$(?:\{{(?:{_REQUEST_PATH_NAMES})\}}|(?:{_REQUEST_PATH_NAMES})(?![A-Za-z0-9_]))",
)


class WorkspaceExecutableLink(NamedTuple):
    """Bind a workspace executable spelling to its selected file identity.

    Args:
        name (str): Command spelling selected through PATH or a literal path.
        spelling (Path): Workspace path used to select the executable.
        resolved (Path): Canonical selected file.
        device (int): Device number of the selected file.
        inode (int): Inode number of the selected file.
    """

    name: str
    spelling: Path
    resolved: Path
    device: int
    inode: int


class MakefileDiscovery(NamedTuple):
    """Keep recipe hints with the launcher that justified inspecting the Makefile.

    Args:
        executable (str): Literal system make command as written.
        selection (tuple[Path, Path]): Selected launcher path and canonical executable.
        recipes (tuple[str, ...]): Supported recipe commands in prerequisite order.
    """

    executable: str
    selection: tuple[Path, Path]
    recipes: tuple[str, ...]


def linked_project_installations(
    workspace: Path,
    system_roots: tuple[Path, ...],
    may_inspect: Callable[[Path, bool], bool],
    *,
    launchers: Collection[str] | None = None,
) -> dict[Path, list[WorkspaceExecutableLink]]:
    """Identify external installations referenced by the project’s executable links.

    Args:
        workspace (Path): Canonical active checkout.
        system_roots (tuple[Path, ...]): Already visible native system paths.
        may_inspect (Callable[[Path, bool], bool]): Current permission to inspect a path.
            The second argument selects directory listing or file reading.
        launchers (Collection[str] | None): Literal child-command names or exact workspace
            executable paths. When supplied, offer only links identified by those launchers.

    Returns:
        dict[Path, list[WorkspaceExecutableLink]]: Candidate bin/lib installations with
            identity-bound executable spellings. Each new read scope requires review.
    """
    installations: dict[Path, list[WorkspaceExecutableLink]] = {}
    for name in workspace_tool_links(workspace, may_inspect, launchers=launchers):
        try:
            selected = resolve_selected_executable(name, "", workspace)
            if selected is None:
                continue
            spelling, executable = selected
            root = executable.parent.parent
            if (
                executable.parent.name != "bin"
                or root.is_relative_to(workspace)
                or workspace.is_relative_to(root)
                or Path.home().is_relative_to(root)
                or any(executable.is_relative_to(system) for system in system_roots)
                or is_protected_external_read(root)
                or not (root / "lib").is_dir()
            ):
                continue
            info = executable.stat()
            if info.st_nlink == 1 and stat.S_ISREG(info.st_mode):
                link = WorkspaceExecutableLink(name, spelling, executable, info.st_dev, info.st_ino)
                installations.setdefault(root, []).append(link)
        except OSError, RuntimeError, ValueError:
            continue
    return installations


def workspace_shell_programs(
    source: str,
    workspace: Path,
    cwd: Path,
    may_read: Callable[[Path], bool],
    *,
    absolute_path: bool,
) -> tuple[str, ...] | None:
    """Suggest literal programs selected by a readable project shell script.

    Suggestions only label possible installed executables for human review. Shell text can
    mention programs it never runs and it can choose other programs dynamically.

    Args:
        source (str): Direct or unwrapped command source, used only for discovery.
        workspace (Path): Canonical checkout root.
        cwd (Path): Native command working directory.
        may_read (Callable[[Path], bool]): Current permission to read the proposed script.
        absolute_path (bool): Whether every directory on the inherited PATH is absolute.

    Returns:
        tuple[str, ...] | None: Suggested names for a selected project script, or None
            when no readable project script was identified. A changed search environment
            prevents suggestions based on the inherited PATH.
    """
    try:
        tokens = shell_tokens(workspace_command_source(source, workspace, cwd))
        inherited_lookup = True
        while tokens:
            exporting = tokens[0].raw == "export"
            start = 1 if exporting else 0
            end = start
            while end < len(tokens) and (
                assignment := re.match(r"([a-zA-Z_][a-zA-Z0-9_]*)=", tokens[end].raw)
            ):
                if assignment[1] in {"PATH", "IFS", "ENV", "BASH_ENV"}:
                    inherited_lookup = False
                end += 1
            if exporting:
                if end == start or end == len(tokens) or tokens[end].raw not in {";", "&&", "\n"}:
                    return None
                tokens = tokens[end + 1 :]
            else:
                tokens = tokens[end:]
                break
        if not tokens or tokens[0].operator or not literal_shell_word(tokens[0].raw):
            return None
        selected = tokens[0].value
        explicit_shell = Path(selected).name in CommandInspection.SHELLS
        if explicit_shell:
            if (
                len(tokens) < 2
                or tokens[1].operator
                or tokens[1].value.startswith("-")
                or not literal_shell_word(tokens[1].raw)
            ):
                return None
            selected = tokens[1].value
        elif "/" not in selected:
            return None
        script = cwd / selected
        if (
            not script.is_relative_to(workspace)
            or ".." in script.parts
            or is_protected_external_read(script.relative_to(workspace))
        ):
            return None
        body = _read_workspace_file(workspace, script, may_read)
        if not body or not body.startswith(b"#!"):
            return None
        header, _, commands = body.partition(b"\n")
        words = header[2:].decode().split()
        if not words or Path(words[-1]).name not in CommandInspection.SHELLS:
            return None
        # An explicit shell reads the script directly. Otherwise only a plain shell or
        # a simple env launcher preserves the search environment we inspected.
        if not inherited_lookup or (
            not explicit_shell and words[:-1] not in ([], ["/usr/bin/env"], ["/usr/bin/env", "-S"])
        ):
            return ()
        analysis = CommandInspection().analyze(commands.decode())
        names = analysis.stable_executables(absolute_path=absolute_path)
        return tuple(name for name in names if _MAKE_WORD.fullmatch(name))[
            : constants.MAX_COMMAND_PATH_COUNT
        ]
    except OSError, RuntimeError, ValueError:
        return None


def _launcher_runtime(
    workspace: Path,
    launcher: Path,
    may_read: Callable[[Path], bool],
) -> tuple[bool, str | None]:
    """Identify an executable's own installation or its explicit absolute interpreter."""
    try:
        if not may_read(launcher) or not os.access(launcher, os.X_OK):
            return False, None
        details = launcher.lstat()
        if not stat.S_ISREG(details.st_mode):
            return False, None
        if details.st_nlink > 1:
            # A matching executable is an installation hint. Its contents cannot be
            # read here because another name for the same inode may be protected.
            return True, None
        content = _read_workspace_file(
            workspace,
            launcher,
            may_read,
            prefix_bytes=_MAX_LAUNCHER_HEADER_BYTES,
        )
    except OSError, RuntimeError, ValueError:
        return False, None
    if not content:
        return False, None
    if not content.startswith(b"#!"):
        return True, None
    line, boundary, _ = content.partition(b"\n")
    if not boundary and len(content) == _MAX_LAUNCHER_HEADER_BYTES:
        return False, None
    words = line[2:].split(maxsplit=1)
    return False, os.fsdecode(words[0]) if words and words[0].startswith(b"/") else None


def workspace_tool_links(
    workspace: Path,
    may_inspect: Callable[[Path, bool], bool],
    *,
    launchers: Collection[str] | None = None,
) -> tuple[str, ...]:
    """Find linked executables in immediate project tool installations without running them.

    Inspect only the conventional bin directory of each immediate project directory.
    An incomplete or oversized inventory supplies no candidates. A candidate only identifies
    a tool installation for review and does not authorize reading its contents.

    Args:
        workspace (Path): Canonical active checkout.
        may_inspect (Callable[[Path, bool], bool]): Current permission to inspect a path.
            The second argument selects directory listing or file reading.
        launchers (Collection[str] | None): When supplied, select links named directly by
            name or absolute path, used as interpreters, or beside a named executable.

    Returns:
        tuple[str, ...]: Absolute executable link spellings in deterministic order.
    """
    limit = constants.MAX_COMMAND_PATH_COUNT
    if not may_inspect(workspace, True):
        return ()
    links: set[str] = set()
    identified = set(launchers or ())

    def may_read(path: Path) -> bool:
        """Check workspace file policy before reading a candidate launcher."""
        return may_inspect(path, False)

    try:
        with os.scandir(workspace) as children:
            entries = tuple(islice(children, limit + 1))
            if len(entries) > limit:
                return ()
            directories = [entry.name for entry in entries if entry.is_dir(follow_symlinks=False)]
        for child in sorted(directories):
            directory = workspace / child / "bin"
            if not may_inspect(directory, True):
                continue
            try:
                with open_selected_parent(directory) as parent:
                    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY | os.O_CLOEXEC
                    descriptor = os.open(directory.name, flags, dir_fd=parent)
            except FileNotFoundError, NotADirectoryError, PermissionError:
                continue
            installation_links = set()
            installation_selected = False
            try:
                with os.scandir(descriptor) as entries:
                    for count, entry in enumerate(entries):
                        if count >= _MAX_INSTALLATION_ENTRIES:
                            return ()
                        linked = entry.is_symlink()
                        if linked:
                            installation_links.add(str(directory / entry.name))
                            if len(links) + len(installation_links) > limit:
                                return ()
                        if launchers is not None and entry.name in launchers:
                            path = directory / entry.name
                            if linked:
                                identified.add(str(path))
                            elif entry.is_file(follow_symlinks=False):
                                installation, interpreter = _launcher_runtime(
                                    workspace,
                                    path,
                                    may_read,
                                )
                                installation_selected |= installation
                                if (
                                    interpreter is not None
                                    and Path(interpreter).parent == directory
                                ):
                                    identified.add(interpreter)
            finally:
                os.close(descriptor)
            links.update(installation_links)
            if installation_selected:
                identified.update(installation_links)
        selected = links if launchers is None else links & identified
        return tuple(sorted(link for link in selected if may_read(Path(link))))
    except OSError, RuntimeError:
        return ()


def workspace_command_source(source: str, workspace: Path, cwd: Path) -> str:
    """Return the command after a verified no-op workspace ``cd``, if present.

    Args:
        source (str): Original shell source, which remains unchanged for execution.
        workspace (Path): Canonical workspace root bound to ``WORKSPACE_ROOT``.
        cwd (Path): Canonical initial working directory.

    Returns:
        str: The remaining source when the initial directory change is provably a no-op,
            otherwise the original source.
    """
    try:
        tokens = shell_tokens(source)
        if len(tokens) < 4 or tokens[0].raw != "cd":
            return source
        index = 1
        if tokens[index].value == "--" and literal_shell_word(tokens[index].raw):
            index += 1
        if index + 2 >= len(tokens):
            return source
        destination, separator = tokens[index : index + 2]
        if separator.value not in {";", "&&", "\n"} or not separator.operator:
            return source
        if destination.raw in {'"$WORKSPACE_ROOT"', '"${WORKSPACE_ROOT}"'} or (
            destination.raw in {"$WORKSPACE_ROOT", "${WORKSPACE_ROOT}"}
            and not any(character.isspace() or character in "*?[" for character in str(workspace))
        ):
            target = workspace
        elif (
            not destination.operator
            and literal_shell_word(destination.raw)
            and destination.value
            and all(part == "." for part in destination.value.split("/") if part)
            and not destination.value.startswith("/")
        ):
            target = cwd
        else:
            return source
        return source[tokens[index + 2].start :] if target == cwd else source
    except ValueError:
        return source


def selected_workspace_executable(
    source: str,
    analysis: CommandAnalysis,
    workspace: Path,
) -> str | None:
    """Resolve a direct executable using only the bound workspace variable spelling.

    Args:
        source (str): Original shell source, retained unchanged for execution.
        analysis (CommandAnalysis): Parsed first executable and literal-selection status.
        workspace (Path): Canonical directory bound to ``WORKSPACE_ROOT``.

    Returns:
        str | None: Exact workspace executable path, or None for ambiguous expansion.
    """
    if (
        not analysis.first_executable_initial
        or analysis.first_executable_literal
        or not analysis.executables
    ):
        return None
    name = analysis.executables[0]
    try:
        tokens = shell_tokens(source)
    except ValueError:
        return None
    for token in tokens:
        if not token.operator and token.value == name:
            raw = token.raw
            break
        variable, separator, _ = token.value.partition("=")
        if (
            token.operator
            or not literal_shell_word(token.raw)
            or not separator
            or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", variable) is None
            or variable in {"WORKSPACE_ROOT", "IFS"}
        ):
            return None
    else:
        return None
    quoted = ('"$WORKSPACE_ROOT"/', '"${WORKSPACE_ROOT}"/')
    fully_quoted = ('"$WORKSPACE_ROOT/', '"${WORKSPACE_ROOT}/')
    unquoted = ("$WORKSPACE_ROOT/", "${WORKSPACE_ROOT}/")
    prefix = next(
        (item for item in (*quoted, *fully_quoted, *unquoted) if raw.startswith(item)),
        None,
    )
    if prefix is None:
        return None
    suffix = raw[len(prefix) :]
    if prefix in fully_quoted:
        if not suffix.endswith('"'):
            return None
        suffix = suffix[:-1]
    relative = Path(suffix)
    if (
        not suffix
        or re.fullmatch(r"[A-Za-z0-9_./@+-]+", suffix) is None
        or relative.is_absolute()
        or ".." in relative.parts
        or prefix in unquoted
        and any(char in str(workspace) for char in " \t\r\n*?[]")
    ):
        return None
    return str(workspace / relative)


def wrapped_command_source(source: str) -> str | None:
    """Identify a literal child of a simple timing or timeout command for approval discovery.

    Args:
        source (str): Unmodified shell source after any verified no-op workspace change.

    Returns:
        str | None: Original source beginning at the literal child, or None when ambiguous.
    """
    try:
        tokens = shell_tokens(source)
    except ValueError:
        return None
    index = CommandInspection.timed_child_index([token.value for token in tokens[:3]])
    if index is None:
        return None
    child = tokens[index]
    if (
        any(token.operator or not literal_shell_word(token.raw) for token in tokens[: index + 1])
        or child.value in {"command", "exec"}
        or Path(child.value).is_absolute()
        or ".." in Path(child.value).parts
        or re.match(r"[A-Za-z_][A-Za-z0-9_]*=", child.value) is not None
    ):
        return None
    return source[child.start :]


def discover_scratch_shell_source(
    source: str,
    scratch: Path,
    cwd: Path,
    path_value: str,
    trusted_shell: Callable[[Path], bool],
    *,
    may_read: Callable[[Path], bool],
) -> str | None:
    """Read an unambiguously selected session shell script for advisory tool discovery.

    Args:
        source (str): Original command or its verified no-op workspace suffix.
        scratch (Path): Bound session temporary directory.
        cwd (Path): Original command working directory.
        path_value (str): Inherited PATH used to select the shell interpreter.
        trusted_shell (Callable[[Path], bool]): Validate a selected system shell path.
        may_read (Callable[[Path], bool]): Apply current policy before reading the script.

    Returns:
        str | None: Stable bounded UTF-8 script source, or None when selection is ambiguous.
    """
    try:
        tokens = shell_tokens(source)
        if len(tokens) < 2 or tokens[0].operator or tokens[1].operator:
            return None
        shell, argument = tokens[:2]
        if (
            not literal_shell_word(shell.raw)
            or Path(shell.value).name not in CommandInspection.SHELLS
        ):
            return None
        value = argument.value
        if argument.raw not in (value, f'"{value}"'):
            return None
        prefix = next((item for item in ("$TMPDIR/", "${TMPDIR}/") if value.startswith(item)), None)
        if prefix is None:
            return None
        suffix = value[len(prefix) :]
        if not suffix or any(char in suffix for char in "$`*?[]{}\\\n\r\x00"):
            return None
        relative = Path(suffix)
        if relative.is_absolute() or ".." in relative.parts or is_protected_external_read(relative):
            return None
        selected = resolve_selected_executable(shell.value, path_value, cwd)
        if selected is None or not all(trusted_shell(path) for path in selected):
            return None
    except PermissionError:
        raise
    except OSError, RuntimeError, ValueError:
        return None
    try:
        content = _read_workspace_file(scratch, scratch / relative, may_read)
    except PermissionError:
        raise
    except OSError:
        return None
    try:
        if content is None or not content.startswith(b"#!"):
            return None
        header, separator, body = content.partition(b"\n")
        if not separator:
            return None
        interpreter = os.fsdecode(header[2:].strip())
        if not interpreter.startswith("/") or any(char.isspace() for char in interpreter):
            return None
        if Path(interpreter).resolve(strict=True) != selected[1]:
            return None
        source = body.decode("utf-8")
        tokens = shell_tokens(source)
        if any(
            "`" in token.raw
            or token.raw in CommandInspection.SHELL_KEYWORDS | {"function", "(", ")", "<<", "<<-"}
            for token in tokens
        ):
            return None
        return source
    except OSError, RuntimeError, ValueError:
        return None


def _select_system_make(name: str, path_value: str, cwd: Path) -> tuple[Path, Path] | None:
    """Find the selected executable if it resolves to the platform's system make."""
    try:
        selected = resolve_selected_executable(name, path_value, cwd)
        if selected is not None and selected[1] == Path("/usr/bin/make").resolve(strict=True):
            return selected
    except OSError, RuntimeError, ValueError:
        pass
    return None


def _makefile_shadowed(cwd: Path) -> bool:
    """Reject a higher-priority makefile, allowing case-insensitive aliases of the same file."""
    alternate = cwd / "makefile"
    if _exists(cwd / "GNUmakefile"):
        return True
    if not _exists(alternate):
        return False
    try:
        return alternate.is_symlink() or not alternate.samefile(cwd / "Makefile")
    except OSError:
        return True


def _make_assignment_is_static(raw: str) -> bool:
    """Keep Loop-owned path references inside a quoted assignment during discovery."""
    if literal_shell_word(raw):
        return True
    _, _, value = raw.partition("=")
    if value[:1] != '"' or value[-1:] != '"':
        return False
    if '"' in value[1:-1]:
        return False
    return literal_shell_word(_REQUEST_PATH_REFERENCE.sub("path", raw))


def discover_makefile_commands(
    source: str,
    workspace: Path,
    cwd: Path,
    path_value: str,
    *,
    may_read: Callable[[Path], bool],
    environment_names: Collection[str] = (),
) -> MakefileDiscovery | None:
    """Suggest statically expanded recipes from a narrowly recognized system make invocation.

    Args:
        source (str): Original command source, never executed for discovery.
        workspace (Path): Canonical workspace containing the makefile.
        cwd (Path): Canonical directory in which make will run.
        path_value (str): Inherited PATH used to identify the selected make executable.
        may_read (Callable[[Path], bool]): Apply current policy before reading the recipe.
        environment_names (Collection[str]): Variables added to the command environment,
            excluding the separately bound PATH.

    Returns:
        MakefileDiscovery | None: Selected system launcher and candidate recipes, or None
            when selection is ambiguous or there are no supported candidates. Simple local
            assignments and known automatic variables are expanded for discovery only.

    Raises:
        PermissionError: An access check vetoes opening the selected makefile.
    """
    if not _MAKE_CONTROL_VARIABLES.isdisjoint(environment_names):
        return None
    source = workspace_command_source(source, workspace, cwd)
    if len(source) > 2 * constants.MAX_COMMAND_PATH_LENGTH or "\r" in source:
        return None
    try:
        inspection = CommandInspection()
        tokens = shell_tokens(source)
        boundary = next(
            (
                index
                for index, token in enumerate(tokens)
                if token.operator and token.value in {";", "\n", "&&", "||", "|"}
            ),
            None,
        )
        if boundary is not None:
            separator = tokens[boundary].value
            remainder = tokens[boundary + 1 :]
            if separator == "|":
                expecting_command = True
                for token in remainder:
                    if token.operator and token.value == "|" and not expecting_command:
                        expecting_command = True
                    elif (
                        token.operator
                        or not literal_shell_word(token.raw)
                        or not token.value
                        or expecting_command
                        and (
                            token.raw in CommandInspection.SHELL_KEYWORDS | {"!"}
                            or re.match(r"[A-Za-z_][A-Za-z0-9_]*=", token.value) is not None
                        )
                    ):
                        return None
                    else:
                        expecting_command = False
                if expecting_command:
                    return None
            else:
                following = next((token for token in remainder if token.value != "\n"), None)
                if following is None:
                    if separator in {"&&", "||"}:
                        return None
                elif (
                    following.operator
                    or following.raw in CommandInspection.SHELL_KEYWORDS
                    or not literal_shell_word(following.raw)
                ):
                    return None
            source = source[: tokens[boundary].start]
            tokens = tokens[:boundary]
        analysis = inspection.analyze(source)
        for index, token in enumerate(tokens):
            if token.operator and (
                token.value not in {"<", ">", ">>", "<>", ">|", "<&", ">&"}
                or index + 1 >= len(tokens)
                or tokens[index + 1].operator
                or not literal_shell_word(tokens[index + 1].raw)
                or (
                    tokens[index + 1].value not in {"0", "1", "2", "-"}
                    if token.value in {"<&", ">&"}
                    else tokens[index + 1].value != "/dev/null"
                )
            ):
                return None
        words, _ = inspection.strip_redirections(tokens, ())
    except ValueError:
        return None
    arguments = analysis.first_executable_arguments
    if (
        not analysis.executables
        or not analysis.first_executable_initial
        or not analysis.first_executable_literal
        or not analysis.first_path_inherited
        or len(arguments) != 1
        or len(words) < 2
        or words[-2].value != analysis.executables[0]
        or words[-1].value != arguments[0]
        or any(
            word.value.partition("=")[0] in _MAKE_CONTROL_VARIABLES
            or not _make_assignment_is_static(word.raw)
            for word in words[:-2]
        )
        or arguments[0].startswith("-")
        or _MAKE_WORD.fullmatch(arguments[0]) is None
        or not cwd.is_relative_to(workspace)
        or is_protected_external_read(cwd.relative_to(workspace))
        or (selection := _select_system_make(analysis.executables[0], path_value, cwd)) is None
        or _makefile_shadowed(cwd)
    ):
        return None
    makefile = cwd / "Makefile"
    if not _exists(makefile):
        return None
    content = _read_workspace_file(workspace, makefile, may_read)
    if content is not None and (recipes := _makefile_recipes(content, arguments[0])):
        return MakefileDiscovery(analysis.executables[0], selection, recipes)
    return None


def _makefile_recipes(content: bytes, target: str) -> tuple[str, ...]:
    """Collect simple phony recipes after bounded, side-effect-free make expansion."""
    variables: dict[str, tuple[str, bool]] = {}
    rules: dict[str, tuple[tuple[str, ...], list[str]]] = {}
    phony: set[str] = set()
    commands: list[str] = []
    visiting: set[str] = set()
    visited: set[str] = set()
    remaining = _MAX_METADATA_BYTES

    def expand(source: str, automatic: dict[str, str], depth: int = 0) -> str:
        """Resolve only explicit make bindings in the current expansion context."""
        if depth >= _MAX_MAKE_EXPANSION_DEPTH:
            raise ValueError("Make variable nesting exceeds the discovery bound.")

        def substitute(match: re.Match[str]) -> str:
            """Charge both the reference and the expanded text to the shared work budget."""
            nonlocal remaining
            name = match[1] or match[2] or match[3]
            if name in automatic:
                value = automatic[name]
            else:
                value, recursive = variables[name]
                if recursive:
                    value = expand(value, automatic, depth + 1)
            remaining -= 1 + len(value)
            if remaining < 0:
                raise ValueError("Make expansion exceeds the discovery work budget.")
            return value

        return _MAKE_REFERENCE.sub(substitute, source)

    def visit(name: str) -> bool:
        """Visit an explicit, acyclic phony rule in prerequisite order."""
        if name in visited:
            return True
        if name in visiting or name not in phony or name not in rules:
            return False
        visiting.add(name)
        prerequisites, recipes = rules[name]
        if not all(visit(item) for item in prerequisites):
            return False
        automatic = {
            "@": name,
            "<": prerequisites[0] if prerequisites else "",
            "^": " ".join(dict.fromkeys(prerequisites)),
            "+": " ".join(prerequisites),
        }
        for raw in recipes:
            recipe = expand(raw, automatic).lstrip(" \t@+-")
            if (
                len(commands) >= constants.MAX_COMMAND_PATH_COUNT
                or not recipe
                or any(char in recipe for char in "\\$`;&|<>\n")
            ):
                return False
            if any(token.operator for token in shell_tokens(recipe)):
                return False
            commands.append(recipe)
        visiting.remove(name)
        visited.add(name)
        return True

    current = None
    try:
        for line in content.decode("utf-8").replace("\r\n", "\n").split("\n"):
            if line.endswith("\\") or "\x00" in line or "\r" in line:
                return ()
            if line.startswith("\t"):
                if current is None:
                    return ()
                rules[current][1].append(line[1:])
                continue
            line = line.lstrip(" \t")
            if not line or line.startswith("#"):
                continue
            if "\\" in line or "#" in line:
                return ()
            if assignment := _MAKE_ASSIGNMENT.fullmatch(line):
                name, operator, value = assignment.groups()
                if name in _MAKE_CONTROL_VARIABLES or "$" in _MAKE_REFERENCE.sub("", value):
                    return ()
                variables[name] = (value, True) if operator == "=" else (expand(value, {}), False)
                current = None
                continue
            name, separator, prerequisites = line.rstrip(" \t").partition(":")
            prerequisites = prerequisites.lstrip(" \t")
            parts = tuple(re.split(r"[ \t]+", prerequisites)) if prerequisites else ()
            if not separator or any(_MAKE_WORD.fullmatch(part) is None for part in parts):
                return ()
            if name == ".PHONY":
                phony.update(parts)
                current = None
                continue
            if (
                _MAKE_WORD.fullmatch(name) is None
                or name.startswith(".")
                or name in {"Makefile", "makefile", "GNUmakefile"}
                or name in rules
                or len(rules) >= constants.MAX_COMMAND_PATH_COUNT
            ):
                return ()
            current = name
            rules[name] = (parts, [])

        return tuple(commands) if visit(target) else ()
    except KeyError, ValueError:
        return ()


def _read_workspace_file(
    workspace: Path,
    path: Path,
    may_read: Callable[[Path], bool],
    *,
    prefix_bytes: int | None = None,
) -> bytes | None:
    """Read bounded metadata or a stable prefix without following workspace path components."""
    if not may_read(path):
        return None
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        return None
    if prefix_bytes is None and before.st_size > _MAX_METADATA_BYTES:
        return None
    descriptor = open_selected_file(workspace, path, (before.st_dev, before.st_ino))
    try:
        bound = os.fstat(descriptor)
        if not may_read(path):
            return None
        content = os.read(descriptor, prefix_bytes or _MAX_METADATA_BYTES + 1)
        latest = os.fstat(descriptor)
        if len(content) > _MAX_METADATA_BYTES or (
            bound.st_size,
            bound.st_mtime_ns,
            bound.st_ctime_ns,
        ) != (latest.st_size, latest.st_mtime_ns, latest.st_ctime_ns):
            return None
        return content
    finally:
        os.close(descriptor)


def _exists(path: Path) -> bool:
    """Treat an inaccessible or dangling configuration path as present."""
    try:
        path.lstat()
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return True
