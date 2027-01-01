"""Inspect bound Linux roots before constructing protected mounts or executing command source.

This primitive supplies protected entries, private masks, writable ancestor mountpoints,
read-only hardlink mounts and exact identity-bound external executable files. Its trusted caller
must apply the qualified narrow namespace and filename policy and close host descriptors before
payload entry. It does not launch a backend.
"""

from __future__ import annotations

import errno
import fcntl
import os
import resource
import stat
import struct
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Generator, Iterable
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from itertools import chain, islice
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from .... import constants
from ....constants import GIT_DIRECTORY
from ....permissions.protection import (
    DirectoryTopology,
    HardlinkInventory,
    IncompleteHardlinkAliases,
    LinkBatchVerifier,
    is_environment_value,
    is_private_component,
    is_protected_external_read,
    open_alias_directory,
)
from ....sandbox_catalog import (
    hardlink_source_paths,
    hardlink_sources_within_roots,
    temporary_hardlink_sources,
)
from ..constants import TMPDIR_ENVIRONMENT_VARIABLE
from .alias_hints import AliasDirectoryHints, LinkWitness, review_scope
from .constants import (
    NATIVE_ALIAS_PATH,
    NATIVE_CONVENTIONAL_TMP_PATH,
    NATIVE_PROJECTED_LINKS_PATH,
    NATIVE_SCRATCH_PATH,
    SESSION_CONVENTIONAL_TMP_NAME,
)
from .host import protected_path
from .mountinfo import MINIMUM_MOUNTINFO_FIELDS, read_mountinfo

if TYPE_CHECKING:
    from ..contracts import SandboxRequest

_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_ACCESS_ACL = "system.posix_acl_access"
_POINTER_BYTES = struct.calcsize("P")
_COMPACT_HARDLINK_MOUNTS_ABOVE = 128
_PREFERRED_HARDLINK_MOUNTS = 16
_BUBBLEWRAP_MAX_OPTIONS_AND_ARGUMENTS = 9_000
_HARDLINK_BIND_ARGUMENTS = 3  # --ro-bind-fd, descriptor, target
_HARDLINK_BIND_ARGUMENT_BYTES = len("--ro-bind-fd") + 2 * (_POINTER_BYTES + 1)
_INODE_IDENTITY = struct.Struct("=QQ")
_SHARED_DEPENDENCIES = ("shared_dependencies",)


class OutputIgnoreGuards(NamedTuple):
    """Keep exact and recursive ignore-file denials for an approved output view."""

    parents: tuple[Path, ...]
    closed_subtrees: tuple[Path, ...]


class PathInspection(NamedTuple):
    """Keep the verified filesystem view until the launcher pins its mounts."""

    protected: tuple[Path, ...]
    private: tuple[Path, ...]
    anchors: tuple[Path, ...]
    hardlinked: dict[str, os.stat_result]
    directory_authorities: dict[Path, tuple[int, ...]]
    ignore_guards: OutputIgnoreGuards | None = None


def _check_deadline(deadline: float) -> None:
    """Refuse continued preparation after the bound command deadline."""
    if time.monotonic() >= deadline:
        raise TimeoutError("Linux path preparation exceeded the command deadline.")


def _read_child_directories(parent: Path) -> tuple[Path, ...]:
    """Read only direct children for the speculative compiler input."""
    with (
        open_alias_directory(parent, _DIRECTORY_FLAGS) as descriptor,
        os.scandir(descriptor) as entries,
    ):
        return tuple(
            parent / entry.name for entry in entries if entry.is_dir(follow_symlinks=False)
        )


def output_ignore_guards(
    request: SandboxRequest,
    child_directories: Callable[[Path], tuple[Path, ...]] = _read_child_directories,
) -> OutputIgnoreGuards | None:
    """Guard existing output trees while allowing sidecars inside new child trees.

    AppArmor denials cannot be reopened by another allow rule. Keep exact guards along
    the path to a narrower output directory and recursive guards on the other existing
    branches. Current tools have no authority over paths outside their write grants.

    Args:
        request (SandboxRequest): Approved workspace and directory write authority.
        child_directories (Callable[[Path], tuple[Path, ...]]): Verified child-directory
            names, or the shallow compiler preview which must be checked before use.

    Returns:
        OutputIgnoreGuards | None: Exact parent directories and closed subtrees, or None
            when the recursive workspace guard applies.
    """
    if not request.write_roots:
        return None
    protection = request.protected_paths
    workspace = request.workspace
    writable = tuple(
        root
        for root in request.write_roots
        if root.is_relative_to(workspace)
        and not protection.protects_directory(root.relative_to(workspace))
    )
    if not writable:
        return None
    parents = set()
    for root in (*writable, request.cwd):
        if not any(
            root.is_relative_to(grant) for grant in writable
        ) or protection.protects_directory(root.relative_to(workspace)):
            continue
        parents.update(
            parent
            for parent in (root, *root.parents)
            if any(parent.is_relative_to(grant) for grant in writable)
        )
    closed = {workspace / GIT_DIRECTORY}
    for parent in parents:
        _check_deadline(request.deadline)
        closed.update(child for child in child_directories(parent) if child not in parents)
    return OutputIgnoreGuards(tuple(sorted({workspace, *parents})), tuple(sorted(closed)))


def payload_path(path: Path, scratch: Path) -> Path:
    """Map a private scratch path into its request-local namespace.

    Args:
        path (Path): Bound host path.
        scratch (Path): This request's private host scratch directory.

    Returns:
        Path: Stable namespace path beneath scratch, or the unchanged external path.
    """
    parts, scratch_parts = path.parts, scratch.parts
    size = len(scratch_parts)
    if parts[:size] == scratch_parts:
        return NATIVE_SCRATCH_PATH.joinpath(*parts[size:])
    return path


def conventional_tmp_available(
    request: SandboxRequest,
    scratch: Path,
    *,
    runtime_roots: tuple[Path, ...] = (),
) -> bool:
    """Check whether a session-private conventional temporary mount avoids other authority.

    Args:
        request (SandboxRequest): Bound request and its approved path identities.
        scratch (Path): Bound physical session scratch directory.
        runtime_roots (tuple[Path, ...]): Authenticated system runtime roots.

    Returns:
        bool: Whether the separate session subtree can safely occupy the conventional path.
    """
    if not request.session_scratch or not request.scratch_data or request.scratch_root != scratch:
        return False
    temporary = NATIVE_CONVENTIONAL_TMP_PATH
    physical = temporary.resolve()
    candidates = (
        request.workspace,
        request.cwd,
        scratch,
        *request.read_roots,
        *request.write_roots,
        *request.read_aliases,
        *(path for pair in request.path_roots for path in pair),
        *(
            path
            for _, spelling, resolved, _, _ in request.executable_identities
            for path in (spelling, resolved)
        ),
        *runtime_roots,
    )
    return not any(
        path.is_relative_to(root) or root.is_relative_to(path)
        for path in candidates
        for root in (temporary, physical)
    )


@contextmanager
def _conventional_tmp_source(
    request: SandboxRequest,
    scratch: Path,
) -> Generator[tuple[Path, int, tuple[int, ...]]]:
    """Create and pin the exact private session subtree without following links."""
    path = scratch / SESSION_CONVENTIONAL_TMP_NAME
    with ExitStack() as opened:
        parent = os.open(scratch, _DIRECTORY_FLAGS)
        opened.callback(os.close, parent)
        if not request.directory_matches_descriptor(scratch, parent):
            raise ValueError("Session scratch changed before temporary preparation.")
        try:
            os.mkdir(path.name, mode=constants.PRIVATE_DIRECTORY_MODE, dir_fd=parent)
        except FileExistsError:
            pass
        descriptor = os.open(path.name, _DIRECTORY_FLAGS, dir_fd=parent)
        opened.callback(os.close, descriptor)
        details = os.fstat(descriptor)
        current = path.lstat()
        if (
            not stat.S_ISDIR(details.st_mode)
            or details.st_uid != os.getuid()
            or stat.S_IMODE(details.st_mode) != constants.PRIVATE_DIRECTORY_MODE
            or (details.st_dev, details.st_ino) != (current.st_dev, current.st_ino)
            or path.resolve(strict=True) != path
        ):
            raise ValueError("Session temporary subtree is not a private real directory.")
        for acl in (_ACCESS_ACL, "system.posix_acl_default"):
            try:
                value = os.getxattr(descriptor, acl)
            except OSError as error:
                if error.errno not in (errno.ENODATA, errno.ENOTSUP):
                    raise
            else:
                if value:
                    raise ValueError("Session temporary subtree has an extended access list.")
        state = _source_state(details)
        if any(_source_state(latest) != state for latest in (os.fstat(descriptor), path.lstat())):
            raise ValueError("Session temporary subtree changed during inspection.")
        yield path, descriptor, state


def _argument_size(value: str | Path) -> int:
    """Count a native argument's encoded bytes, terminator and pointer."""
    return len(os.fsencode(value)) + 1 + _POINTER_BYTES


@dataclass(frozen=True)
class MountBudget:
    """Represent the remaining resources for one native launch.

    Args:
        argument_bytes (int): Bytes available after the fixed launch arguments and environment.
        free_descriptors (tuple[int, ...]): Available descriptor counts by decimal width.
        fixed_duplicates (int): Additional descriptors needed for repeated fixed bind sources.
        transient_descriptors (int): Slots needed after binding, including native process setup.
        argument_slots (int): Remaining Bubblewrap arguments after fixed setup and command.
    """

    argument_bytes: int
    free_descriptors: tuple[int, ...]
    fixed_duplicates: int
    transient_descriptors: int
    argument_slots: int

    @classmethod
    def measure(
        cls,
        arguments: tuple[str, ...],
        environment: dict[str, str],
        repeated: tuple[str, ...],
        transient_descriptors: int,
    ) -> MountBudget:
        """Measure the fixed launch after its source descriptors are pinned.

        Args:
            arguments (tuple[str, ...]): Complete fixed native argv, including argv[0].
            environment (dict[str, str]): Exact native process environment.
            repeated (tuple[str, ...]): Fixed argv descriptor numbers that will be replaced
                with duplicates.
            transient_descriptors (int): Additional slots required by later setup operations.

        Returns:
            MountBudget: Available argument bytes, argument slots and descriptor slots.

        Raises:
            OSError: The kernel cannot report the receiver's descriptor or argument usage.
        """
        used_bytes = (
            sum(map(_argument_size, arguments))
            + sum(_argument_size(f"{key}={value}") for key, value in environment.items())
            + len(os.fsencode(arguments[0]))
            + 1  # Linux also copies the executed filename onto the argument stack.
            - sum(map(len, repeated))
        )

        limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        occupied = {int(name) for name in os.listdir("/proc/self/fd")}
        # The receiver owns preparation on one thread. The closed enumeration descriptor
        # occupied the lowest free slot, as does this brief probe.
        probe = os.open(os.devnull, os.O_RDONLY | os.O_CLOEXEC)
        os.close(probe)
        occupied.discard(probe)
        widths = Counter(len(str(descriptor)) for descriptor in occupied if descriptor < limit)
        free = []
        first, stop = 0, 10
        while first < limit:
            free.append(min(stop, limit) - first - widths[len(free) + 1])
            first, stop = stop, stop * 10
        return cls(
            os.sysconf("SC_ARG_MAX") - used_bytes,
            tuple(free),
            len(repeated),
            transient_descriptors,
            _BUBBLEWRAP_MAX_OPTIONS_AND_ARGUMENTS - (len(arguments) - 1),
        )

    def fits(self, descriptors: int, argument_bytes: int) -> bool:
        """Check a candidate set of additional read-only mounts against native limits.

        Args:
            descriptors (int): New descriptor numbers, including one for each mirrored bind.
            argument_bytes (int): Encoded mount arguments excluding the descriptor digits.

        Returns:
            bool: Whether all mounts, fixed duplicates and later setup fit.
        """
        if descriptors * _HARDLINK_BIND_ARGUMENTS > self.argument_slots:
            return False
        remaining = self.fixed_duplicates + descriptors
        if remaining + self.transient_descriptors > sum(self.free_descriptors):
            return False
        for width, available in enumerate(self.free_descriptors, start=1):
            used = min(remaining, available)
            argument_bytes += width * used
            remaining -= used
        return argument_bytes <= self.argument_bytes


def _hardlink_cost(path: str, scratch_prefix: str) -> tuple[int, int]:
    """Count mount arguments and descriptors for the original path and any scratch mirror."""
    source = _HARDLINK_BIND_ARGUMENT_BYTES + _argument_size(path)
    if path.startswith(scratch_prefix):
        native = f"{NATIVE_SCRATCH_PATH}/{path[len(scratch_prefix) :]}"
        return 2, source + _HARDLINK_BIND_ARGUMENT_BYTES + _argument_size(native)
    return 1, source


def _hardlink_mount_sources(
    files: tuple[str, ...],
    scratch: Path,
    request: SandboxRequest,
    budget: MountBudget,
) -> tuple[Path, ...]:
    """Prefer individual mounts and compact large plans without enclosing explicit writes."""
    deadline = request.deadline
    scratch_prefix = str(scratch) + "/"
    count = size = 0
    parents: dict[str, tuple[int, int]] = {}
    for spelling in files:
        _check_deadline(deadline)
        descriptors, arguments = _hardlink_cost(spelling, scratch_prefix)
        count += descriptors
        size += arguments
        parent = os.path.dirname(spelling)
        before_count, before_size = parents.get(parent, (0, 0))
        parents[parent] = before_count + descriptors, before_size + arguments
    individual_fits = budget.fits(count, size)
    if individual_fits and count <= _COMPACT_HARDLINK_MOUNTS_ABOVE:
        return tuple(map(Path, files))
    if not budget.fits(0, 0):
        raise ValueError("Linux fixed launch arguments or descriptors exceed native limits.")

    grants = (*request.write_roots, scratch, *request.write_files)
    blocked = {str(ancestor) for grant in grants for ancestor in (grant, *grant.parents)}
    workspace_prefix = str(request.workspace) + "/"
    narrow_roots = tuple(f"{root}/" for root in request.write_roots if root != request.workspace)
    initial_count, initial_size = count, size

    def compact(maximum: int, *, for_latency: bool) -> tuple[Path, ...] | None:
        """Use the narrowest sufficient groups under the selected write and mount limits."""
        count, size = initial_count, initial_size
        totals: dict[str, tuple[int, int]] = {}
        for parent, cost in parents.items():
            _check_deadline(deadline)
            if parent in blocked or (
                for_latency
                and (not parent.startswith(workspace_prefix) or parent.startswith(narrow_roots))
            ):
                continue
            totals[parent] = cost
        direct = totals.copy() if for_latency else {}
        # Accumulate subtree costs once per directory, even when many files share one parent.
        for path in tuple(totals):
            _check_deadline(deadline)
            parent = os.path.dirname(path)
            while parent not in blocked and parent not in totals:
                totals[parent] = (0, 0)
                parent = os.path.dirname(parent)
        for path in sorted(totals, key=lambda path: path.count("/"), reverse=True):
            _check_deadline(deadline)
            parent = os.path.dirname(path)
            if parent in totals:
                descriptors, arguments = totals[path]
                before_count, before_size = totals[parent]
                totals[parent] = before_count + descriptors, before_size + arguments

        # Children precede their ancestors, including branches with the same initial count.
        # Store subtree totals instead of copying every leaf name into its ancestors.
        savings: dict[str, tuple[int, int]] = {}
        # A latency group must follow the same directory entry as its covered file mounts if
        # another command moves the directory. A deeper linked file needs its own parent mount.
        candidates = (
            path for path in totals if not for_latency or direct.get(path) == totals[path]
        )
        for parent in sorted(
            candidates,
            key=lambda path: (totals[path][0], -path.count("/"), path.split("/")),
        ):
            _check_deadline(deadline)
            previous_count, previous_size = totals[parent]
            descriptors, arguments = _hardlink_cost(parent, scratch_prefix)
            if previous_count <= descriptors:
                continue
            saved_count = previous_count - descriptors
            saved_bytes = previous_size - arguments
            savings[parent] = saved_count, saved_bytes
            count -= saved_count
            size -= saved_bytes
            if count <= maximum and budget.fits(count, size):
                break
            if not for_latency:
                ancestor = os.path.dirname(parent)
                while ancestor not in blocked:
                    before_count, before_size = totals[ancestor]
                    totals[ancestor] = before_count - saved_count, before_size - saved_bytes
                    ancestor = os.path.dirname(ancestor)
        else:
            # Keep a useful reduction even when independent mounts set a higher floor.
            if (
                not for_latency
                or count > max(_COMPACT_HARDLINK_MOUNTS_ABOVE, initial_count // 2)
                or not budget.fits(count, size)
            ):
                return None
            maximum = count

        # A larger merge can make an earlier merge redundant. Reopen a subtree into its
        # narrower mounts when the selected launch budget can afford the difference.
        selected = set(savings)

        def covered_by_ancestor(directory: str) -> bool:
            """Look for a selected parent within this branch of the launch plan."""
            parent = os.path.dirname(directory)
            while parent not in blocked:
                if parent in selected:
                    return True
                parent = os.path.dirname(parent)
            return False

        for directory, (extra_count, extra_size) in reversed(savings.items()):
            _check_deadline(deadline)
            if (
                count + extra_count <= maximum
                and (for_latency or not covered_by_ancestor(directory))
                and budget.fits(count + extra_count, size + extra_size)
            ):
                selected.remove(directory)
                count += extra_count
                size += extra_size
        groups = (
            selected
            if for_latency
            else {directory for directory in selected if not covered_by_ancestor(directory)}
        )
        prefixes = tuple(f"{directory}/" for directory in groups)
        covered = {
            parent for parent in parents if parent in groups or f"{parent}/".startswith(prefixes)
        }
        kept = (path for path in files if os.path.dirname(path) not in covered)
        return tuple(sorted(map(Path, chain(kept, groups))))

    if initial_count > _COMPACT_HARDLINK_MOUNTS_ABOVE:
        preferred = compact(_PREFERRED_HARDLINK_MOUNTS, for_latency=True)
        if preferred is not None:
            return preferred
    if individual_fits:
        return tuple(map(Path, files))
    necessary = compact(initial_count, for_latency=False)
    if necessary is None:
        raise ValueError("Linux writable hardlinks exceed the native argument or open-file limit.")
    return necessary


def _validate_root(root: Path, request: SandboxRequest) -> os.stat_result:
    """Validate each explicit scope, including roots covered by the shared walk."""
    original = root.lstat()
    if not stat.S_ISDIR(original.st_mode) or root.resolve(strict=True) != root:
        raise ValueError("Linux path root is not a real directory.")
    if is_protected_external_read(root) and not (
        request.session_scratch
        and str(root) == request.shell_environment().get(TMPDIR_ENVIRONMENT_VARIABLE)
    ):
        raise ValueError("Linux path root includes private data.")
    if root != request.scratch_root and any(
        is_environment_value(part)
        for part in (
            root.relative_to(request.workspace) if root.is_relative_to(request.workspace) else root
        ).parts
    ):
        raise ValueError("Linux path root includes environment values.")
    return original


def _inspect_data_view(
    request: SandboxRequest,
    roots: tuple[Path, ...],
    scratch: Path,
    alias_hints: AliasDirectoryHints | None,
    *,
    advisory: bool,
    defer_writable_aliases: bool,
    projected_workspace: bool,
    closing_links: LinkBatchVerifier | None,
) -> tuple[
    set[Path],
    dict[Path, bool],
    set[Path],
    dict[str, os.stat_result],
    dict[Path, tuple[int, ...]],
    OutputIgnoreGuards | None,
]:
    """Classify entries in the alias walk and retain only mounts and relevant link evidence."""
    protection = request.protected_paths
    protected_names = frozenset((*protection.instruction_names, *protection.files))
    control_entry = protection.named_entry_guard(request.workspace)
    git_granted = request.git_create or request.workspace / GIT_DIRECTORY in request.write_roots
    scratch_data_root = request.scratch_root if request.scratch_data else None
    scratch_prefix = f"{scratch_data_root}/" if scratch_data_root is not None else ""
    root_set = set(roots)
    denied_roots = frozenset((*request.hard_denied_paths, *request.protected_host_roots))
    denied_names = {root.name for root in denied_roots}
    denied_prefixes = tuple(str(root).rstrip("/") + "/" for root in denied_roots)
    scratch_mount_prefix = str(scratch).rstrip("/") + "/"
    protected: set[Path] = set()
    private: dict[Path, bool] = {}
    private_prefixes: tuple[str, ...] = ()
    anchors: set[Path] = set()
    sensitive: set[str] = set()
    # Changes below scratch require a fresh capture, which rebuilds this index.
    scratch_inodes: set[tuple[int, int]] = set()
    stack: list[tuple[Path, list[tuple[Path, bool, bool]]]] = []
    classified_parent: Path | None = None
    parent_can_be_denied = False
    restricted_parent = False
    workspace_scope = False
    scratch_parent = False

    def observe(walk_root: Path, parent: Path, name: str, details: os.stat_result) -> None:
        """Apply all active grant scopes to this one physical entry observation."""
        nonlocal classified_parent, parent_can_be_denied, restricted_parent, workspace_scope
        nonlocal scratch_parent
        while stack and stack[-1][0] != parent:
            stack.pop()
        scopes = stack[-1][1] if stack else [(walk_root, False, False)]
        directory = stat.S_ISDIR(details.st_mode)
        if parent != classified_parent:
            classified_parent = parent
            prefix = str(parent).rstrip("/") + "/"
            parent_can_be_denied = prefix.startswith(denied_prefixes)
            restricted_parent = any(protected or private for _, protected, private in scopes)
            workspace_scope = any(root == request.workspace for root, _, _ in scopes)
            scratch_parent = prefix.startswith(scratch_mount_prefix)
        if scratch_parent and stat.S_ISREG(details.st_mode) and details.st_nlink > 1:
            scratch_inodes.add((details.st_dev, details.st_ino))
        private_name = is_private_component(name)
        if (
            not restricted_parent
            and not parent_can_be_denied
            and name not in denied_names
            and not private_name
            and not (workspace_scope and control_entry(parent, name))
        ):
            # Ordinary children inherit all current scopes. Only a nested grant or a
            # policy boundary changes them. Physical alias checks still run for every name.
            if directory:
                path = parent / name
                stack.append(
                    (path, [*scopes, (path, False, False)] if path in root_set else scopes),
                )
            return
        path = parent / name
        regular = stat.S_ISREG(details.st_mode)
        shared = regular and details.st_nlink > 1
        denied = (parent_can_be_denied or path in denied_roots) and request.denies_path(path)
        children = []
        for root, protected_parent, private_parent in scopes:
            is_protected = protected_parent
            if not is_protected and root == request.workspace:
                is_protected = (
                    name in protected_names
                    if git_granted and parent == root and name == GIT_DIRECTORY.as_posix()
                    else control_entry(parent, name)
                )
            is_private = private_parent or denied or (root != scratch_data_root and private_name)
            if is_protected or is_private:
                if stat.S_ISLNK(details.st_mode) and not (
                    private_parent and request.denies_path(parent)
                ):
                    raise ValueError("Linux protected or private entry is a symlink.")
                if shared:
                    sensitive.add(str(path))
            new_protected = is_protected and not protected_parent
            new_private = is_private and not private_parent
            if new_protected:
                protected.add(path)
            if new_private:
                if not (directory or regular):
                    raise ValueError("Linux private entry has an unsafe type.")
                private[path] = directory
            if new_protected or new_private:
                anchor = path if directory else parent
                while anchor != root:
                    anchors.add(anchor)
                    anchor = anchor.parent
            if directory:
                children.append((root, is_protected, is_private))
        if directory:
            if path in root_set:
                children.append((path, False, False))
            stack.append((path, children))

    def visible(path: str) -> bool:
        """Check whether missing peer evidence is needed for this name."""
        return not path.startswith(private_prefixes)

    def session_data(path: str) -> bool:
        """Check whether a name shares the private session's bound data authority."""
        return path.startswith(scratch_prefix)

    def missing_names() -> set[str]:
        """Select incomplete and visible groups that can use external witnesses."""
        return {
            path
            for names, _, complete, details in inventory.groups()
            if not complete
            and not (scratch_prefix and (details.st_dev, details.st_ino) in scratch_inodes)
            for path in names
            if visible(path)
        }

    def scan(
        directories: frozenset[str] | None,
        *,
        first_link_only: bool = False,
    ) -> tuple[frozenset[str], bool]:
        """Rebuild mount classification and look up peers within the selected directories."""
        nonlocal classified_parent, private_prefixes
        protected.clear()
        private.clear()
        anchors.clear()
        sensitive.clear()
        scratch_inodes.clear()
        stack.clear()
        classified_parent = None
        complete = inventory.scan(roots, observe, first_link_only=first_link_only)
        private_prefixes = tuple(f"{path}/" for path, directory in private.items() if directory)
        if request.hardlink_sources and (missing := missing_names()):
            return (
                _inspect_external_aliases(
                    request,
                    roots,
                    inventory,
                    missing.__contains__,
                    directories,
                ),
                complete,
            )
        return frozenset(), complete

    discovered: frozenset[str] = frozenset()

    def incomplete_group(
        path: str,
        details: os.stat_result,
        topology: DirectoryTopology | None = None,
    ) -> IncompleteHardlinkAliases:
        """Report the same missing name evidence to the review and admission callers."""
        if topology is None:
            topology = inventory.directory_topology(scratch) if advisory else ()
        return IncompleteHardlinkAliases(
            "Some links have names outside the verified scope or in protected data.",
            witness=(Path(path), details),
            topology=topology,
        )

    def review_candidate() -> None:
        """Finish a live incomplete witness without granting any native file authority."""
        for names, count, complete, details in inventory.groups():
            if (details.st_dev, details.st_ino) in scratch_inodes:
                break
            exposed = next((name for name in islice(names, count) if visible(name)), None)
            if exposed is None:
                continue
            if sensitive and not sensitive.isdisjoint(names):
                break
            if not complete:
                topology = inventory.confirm_advisory_group(details)
                if topology is not None:
                    raise incomplete_group(exposed, details, topology)
                break

    def snapshot() -> None:
        """Check the advisory candidate or rebuild the complete, verified data view."""
        nonlocal discovered
        if advisory and not request.hardlink_sources:
            discovered, complete = scan(None, first_link_only=True)
            review_candidate()
            if complete:
                return
        preferred = alias_hints.directories if alias_hints is not None else frozenset()
        discovered, _ = scan(preferred or None)
        if advisory:
            review_candidate()

    writable_prefixes = (*(f"{root}/" for root in request.write_roots), scratch_mount_prefix)
    projected_prefix = f"{request.workspace}/" if projected_workspace else None

    def verified_by_mount(path: str) -> bool:
        """Leave only visible writable names for the later read-only mount's inode check."""
        return (
            not path.startswith(scratch_mount_prefix)
            and path.startswith(writable_prefixes)
            and path not in sensitive
            and visible(path)
            and (projected_prefix is None or not path.startswith(projected_prefix))
        )

    hardlinked = {}
    review_witness = None
    with HardlinkInventory.open(
        request.deadline,
        scratch,
        guarded_entry=request.inventory_entry_guard(roots),
        reusable_rename=request.inventory_rename_guard(roots),
        closing_links=closing_links,
    ) as inventory:
        inventory.capture(
            snapshot,
            verify_at_binding=verified_by_mount
            if defer_writable_aliases and request.write_roots
            else None,
        )
        for names, count, complete, details in inventory.groups():
            view = tuple(islice(names, count))
            if scratch_prefix and (details.st_dev, details.st_ino) in scratch_inodes:
                session_names = sum(session_data(path) for path in view)
                if not complete or session_names != len(names):
                    raise ValueError("Session scratch contains a shared inode outside its scope.")
                if any(path in sensitive or request.denies_path(Path(path)) for path in names):
                    raise ValueError("Linux hardlinked file aliases protected or private data.")
                # Every name has the same verified private session data authority.
                continue
            exposed = tuple(path for path in view if visible(path))
            if not exposed:
                continue
            protected_group = sensitive and any(path in sensitive for path in names)
            if protected_group and (complete or advisory):
                raise ValueError("Linux hardlinked file aliases protected or private data.")
            if not complete:
                raise incomplete_group(exposed[0], details)
            if (
                alias_hints is not None
                and review_witness is None
                and count < len(names)
                and exposed[0].startswith(f"{request.workspace}/")
            ):
                review_witness = LinkWitness.observe(
                    Path(exposed[0]),
                    details,
                    inventory.directory_topology(scratch),
                )
            if request.write_roots or (details.st_dev, details.st_ino) in scratch_inodes:
                hardlinked.update(
                    (path, details) for path in exposed if path.startswith(writable_prefixes)
                )
        if alias_hints is not None:
            alias_hints.store(discovered)
            alias_hints.update_review_witness(review_scope(request), review_witness)
        directories = inventory.directory_authorities() if hardlinked else {}
        ignore_guards = (
            None
            if advisory
            else output_ignore_guards(
                request,
                inventory.child_directories,
            )
        )
    hardlinked = dict(sorted(hardlinked.items()))
    return protected, private, anchors, hardlinked, directories, ignore_guards


def _hardlink_mounts(
    roots: tuple[Path, ...],
    sources: tuple[Path, ...],
) -> frozenset[tuple[str, ...]]:
    """Track mount boundaries and refuse a metadata source on an aliased subtree."""
    mounts = set()
    for fields in read_mountinfo():
        if len(fields) < MINIMUM_MOUNTINFO_FIELDS or "-" not in fields:
            raise ValueError("Ambiguous Linux hardlink source mount authority.")
        mount = Path(fields[4])
        if (
            mount != Path("/")
            and fields[3] != "/"
            and any(source.is_relative_to(mount) for source in sources)
        ):
            raise ValueError("Linux hardlink source has a mounted alias.")
        if any(mount.is_relative_to(root) for root in (*roots, *sources)):
            mounts.add(tuple(fields))
    return frozenset(mounts)


def require_temporary_hardlink_root(path: Path, details: os.stat_result) -> None:
    """Authenticate the Linux directory that contains optional private metadata sources.

    Args:
        path (Path): Fixed host temporary directory declared by the Linux backend.
        details (os.stat_result): No-follow metadata for the candidate directory.

    Raises:
        ValueError: The directory lacks administrator-owned sticky authority.
        OSError: Required host metadata is unavailable.
    """
    required = stat.S_ISVTX | stat.S_IWOTH
    if (
        not stat.S_ISDIR(details.st_mode)
        or details.st_uid != 0
        or details.st_mode & required != required
        or path.resolve(strict=True) != path
        or protected_path(path.parent, directory=True) != path.parent
    ):
        raise ValueError("Linux temporary hardlink metadata requires a protected sticky root.")


def _inspect_external_aliases(
    request: SandboxRequest,
    roots: tuple[Path, ...],
    inventory: HardlinkInventory,
    relevant: Callable[[str], bool],
    directories: frozenset[str] | None,
) -> frozenset[str]:
    """Verify unresolved visible links against the approved metadata scope."""
    sources = request.hardlink_sources
    uid, gid = os.getuid(), os.getgid()
    accounts = hardlink_source_paths(_SHARED_DEPENDENCIES, "linux")
    (temporary,) = temporary_hardlink_sources(_SHARED_DEPENDENCIES, "linux")
    temporary_name, temporary_prefix = str(temporary), f"{temporary}/"
    scoped_sources = (*accounts, temporary)
    scoped_source_names = frozenset(map(str, scoped_sources))
    protection = request.protected_paths
    protected_names = frozenset((*protection.instruction_names, *protection.files))
    protected_suffixes = tuple(f"/{name}" for name in protection.directories)
    denied_paths = frozenset(
        str(path) for path in (*request.hard_denied_paths, *request.protected_host_roots)
    )
    denied_descendants = tuple(path.rstrip("/") + "/" for path in denied_paths)

    def control_entry(path: str) -> bool:
        """Check the final name and directory patterns at the current traversal position."""
        return path.rsplit("/", 1)[-1] in protected_names or path.endswith(protected_suffixes)

    def controlled(details: os.stat_result) -> bool:
        """Check owner and effective write access, including the POSIX ACL group mask."""
        return details.st_uid in (uid, 0) and not (
            details.st_mode & constants.GROUP_AND_OTHER_WRITE_MODE_MASK
        )

    def private_temporary_directory(details: os.stat_result) -> bool:
        """Require ordinary callers to have no access to the first temporary subtree."""
        return (
            stat.S_ISDIR(details.st_mode)
            and details.st_uid == uid
            and stat.S_IMODE(details.st_mode) == constants.PRIVATE_DIRECTORY_MODE
        )

    def is_temporary_source(path: Path) -> bool:
        """Preserve the existing account checks even if the account home is under /tmp."""
        return path.is_relative_to(temporary) and not any(
            path.is_relative_to(account) for account in accounts
        )

    def is_filesystem_source(path: Path) -> bool:
        """Identify a metadata-only source beyond the existing account and temporary scopes."""
        return all(not path.is_relative_to(root) for root in scoped_sources)

    def temporary_child(path: str) -> bool:
        """Distinguish direct children from names inside a qualified private branch."""
        return (
            temporary_walk
            and path.startswith(temporary_prefix)
            and "/" not in path[len(temporary_prefix) :]
        )

    def no_access_acl(descriptor: int) -> bool:
        """Require a successful absence check for the pinned Linux directory."""
        try:
            os.getxattr(descriptor, _ACCESS_ACL)
        except OSError as error:
            return error.errno == errno.ENODATA
        return False

    def require_controlled_source(source: Path, details: os.stat_result) -> None:
        """Check original source authority again when starting a metadata walk."""
        if (
            source.resolve(strict=True) != source
            or not stat.S_ISDIR(details.st_mode)
            or request.denies_path(source)
            or any(control_entry(str(path)) for path in (source, *source.parents))
        ):
            raise ValueError("Linux hardlink source is not an owner-controlled account directory.")
        if is_filesystem_source(source):
            if details.st_mode & constants.OTHER_WRITE_MODE_BIT:
                raise ValueError("Linux filesystem hardlink source is world-writable.")
            return
        if is_temporary_source(source):
            if source == temporary:
                require_temporary_hardlink_root(temporary, details)
                return
            require_temporary_hardlink_root(temporary, temporary.lstat())
            branch = temporary / source.relative_to(temporary).parts[0]
            with open_alias_directory(branch, _DIRECTORY_FLAGS) as descriptor:
                if not private_temporary_directory(os.fstat(descriptor)) or not no_access_acl(
                    descriptor,
                ):
                    raise ValueError("Linux temporary hardlink source is not private.")
        if details.st_uid != uid or not controlled(details):
            raise ValueError("Linux hardlink source is not an owner-controlled account directory.")
        for directory in source.parents:
            parent = directory.lstat()
            if not controlled(parent) and not (
                parent.st_uid == 0 and parent.st_mode & stat.S_ISVTX
            ):
                raise ValueError("Linux hardlink source has unsafe account ancestry.")

    for source in sources:
        require_controlled_source(source, source.lstat())
    mounts = _hardlink_mounts(roots, sources)
    mounted_paths = {fields[4] for fields in mounts} - set(map(str, sources))
    owner_only: list[str] = []
    temporary_walk = False
    filesystem_walk = False

    def denied_peer(path: str, details: os.stat_result, source_root: bool) -> bool:
        """Apply policy and stop at native mount boundaries, including mounted files."""
        nonlocal temporary_walk, filesystem_walk
        directory = stat.S_ISDIR(details.st_mode)
        # A fresh source walk must establish its own ancestor evidence.
        if source_root:
            source = Path(path)
            require_controlled_source(source, details)
            temporary_walk = is_temporary_source(source)
            filesystem_walk = is_filesystem_source(source)
            owner_only.clear()
        if directory:
            # Leaves are checked while their admitted parent is still being enumerated.
            while owner_only and not path.startswith(owner_only[-1]):
                owner_only.pop()
        if path in mounted_paths or control_entry(path):
            return True
        if (path in denied_paths or path.startswith(denied_descendants)) and request.denies_path(
            Path(path),
        ):
            return True
        if filesystem_walk:
            # Broader sources witness existing names of an admitted inode. They are never
            # mounted. Keep the separately qualified account and temporary walks independent.
            if directory:
                return path in scoped_source_names or bool(
                    details.st_mode & constants.OTHER_WRITE_MODE_BIT,
                )
            return details.st_uid != uid or bool(details.st_mode & constants.OTHER_WRITE_MODE_BIT)
        if temporary_child(path) and not private_temporary_directory(details):
            return True
        if source_root and temporary_walk and path == temporary_name:
            return False
        # A same-account, same-group name may supply metadata. The closed census checks
        # every witness, and the launcher never mounts a metadata source.
        if (details.st_uid not in (0, uid) or (not owner_only and not controlled(details))) and (
            details.st_uid != uid
            or details.st_gid != gid
            or details.st_mode & constants.OTHER_WRITE_MODE_BIT
        ):
            return True
        if directory and not details.st_mode & (stat.S_IXGRP | stat.S_IXOTH):
            owner_only.append(path.rstrip("/") + "/")
        return False

    def qualify_directory(path: str, descriptor: int, details: os.stat_result) -> bool:
        """Check that the pinned group-write authority has no extended access list."""
        if temporary_child(path):
            return no_access_acl(descriptor)
        if filesystem_walk:
            return not details.st_mode & stat.S_IWGRP or no_access_acl(descriptor)
        return (
            (temporary_walk and path == temporary_name)
            or bool(owner_only)
            or controlled(details)
            or no_access_acl(descriptor)
        )

    discovered = inventory.search(
        sources,
        denied_peer,
        qualify_directory=qualify_directory,
        relevant=relevant,
        directories=directories,
    )
    if mounted_paths:
        # Inventory gives canonical spellings. Compare component boundaries without
        # constructing a Path for each name and mount pair in a large package store.
        mount_prefixes = tuple(path.rstrip("/") + "/" for path in mounted_paths)
        for names, visible, complete, _ in inventory.groups():
            if (
                complete
                and visible < len(names)
                and any(name in mounted_paths or name.startswith(mount_prefixes) for name in names)
            ):
                raise ValueError("Linux shared dependency has a mounted alias.")
    if _hardlink_mounts(roots, sources) != mounts:
        raise ValueError("Linux hardlink source mounts changed.")
    return discovered


def prepare_paths(
    request: SandboxRequest,
    scratch: Path,
    *,
    runtime_roots: tuple[Path, ...] = (),
    alias_hints: AliasDirectoryHints | None = None,
    advisory: bool = False,
    defer_writable_aliases: bool = False,
    projected_workspace: bool = False,
    closing_links: LinkBatchVerifier | None = None,
) -> PathInspection:
    """Inspect all approved roots and return deterministic protected mount preparation inputs.

    Scan the workspace, scratch and additional read/write roots, including protected subtrees.
    Collect multiply linked regular files for read-only bind mounts, preserving reads and
    execution while preventing writes through those paths. Refuse visible hardlinks that alias a
    protected or private file or whose alias set is incomplete. If a visible group is incomplete,
    the authorized account home may supply missing names without becoming a mount. Conceal
    hardlinks already under private directory masks without denying an unrelated command. Skip
    ordinary symlinks while rejecting symlinks within protected/private entries. Return ancestor
    directories for self-bind mountpoints so
    protected entries cannot escape through relocation; their unrelated contents retain the
    approved write semantics. Future protected filenames still require the production filename
    policy. Explicit top-level Git authority does not exempt nested Git, instructions, controls or
    private data. Only an optional advisory hint store may be updated.

    Args:
        request (SandboxRequest): Approved command with current canonical and alias identities
            and its execution deadline. Opaque source is never inspected or executed.
        scratch (Path): Live private real directory bound as the request's TMPDIR.
        runtime_roots (tuple[Path, ...]): Already authenticated read-only runtime roots. Exact
            duplicate read grants retain their runtime treatment; workspace/write roots do not.
        alias_hints (AliasDirectoryHints | None): Advisory native peer directories to try first.
        advisory (bool): Allow a live unresolved witness to trigger optional review during
            discovery. Every successful mount plan still requires the complete closing check.
        defer_writable_aliases (bool): Let the native mount owner finish the exact check for
            visible aliases with read-only mounts. All external, private and scratch evidence
            is still checked here.
        projected_workspace (bool): Verify workspace aliases in the closing census for projection.
        closing_links (LinkBatchVerifier | None): Original installed exact link batch verifier.

    Returns:
        PathInspection: Sorted protected entries, private mask targets, ancestor mountpoints,
            linked files and the expected authority of their directories. The caller must bind
            and revalidate each mount source before launch.

    Raises:
        ValueError: Request/scratch authority is stale or unsafe, a hardlink aliases a protected
            or private file, a private/protected symlink or
            unsafe private type is found, or a directory changes during scan.
        TimeoutError: Preparation reaches the approved execution deadline.
        OSError: A required root, entry or no-follow descriptor cannot be inspected.
    """
    _check_deadline(request.deadline)
    if not request.paths_are_current():
        raise ValueError("Linux approved path authority changed.")
    if any(path.is_relative_to(scratch) for path in request.write_files):
        raise ValueError("Linux exact file scopes cannot overlap the writable scratch view.")
    details = scratch.lstat()
    if (
        request.shell_environment().get(TMPDIR_ENVIRONMENT_VARIABLE) != str(scratch)
        or not stat.S_ISDIR(details.st_mode)
        or details.st_uid != os.getuid()
        or stat.S_IMODE(details.st_mode) != constants.PRIVATE_DIRECTORY_MODE
    ):
        raise ValueError("Linux scratch is not a bound private directory.")
    roots = tuple(
        dict.fromkeys(
            (
                request.workspace,
                *(root for root in request.read_roots if root not in runtime_roots),
                *request.write_roots,
                scratch,
            ),
        ),
    )
    if request.hardlink_sources and (
        request.permission_revision is None
        or not hardlink_sources_within_roots(
            request.hardlink_sources,
            hardlink_source_paths(
                _SHARED_DEPENDENCIES,
                "linux",
                include_temporary=True,
                include_filesystem=True,
            ),
        )
    ):
        raise ValueError("Unapproved Linux hardlink source.")
    initial_roots = {root: _validate_root(root, request) for root in roots}
    protected, private, anchors, hardlinked, directories, ignore_guards = _inspect_data_view(
        request,
        roots,
        scratch,
        alias_hints,
        advisory=advisory,
        defer_writable_aliases=defer_writable_aliases,
        projected_workspace=projected_workspace,
        closing_links=closing_links,
    )
    directory_masks = {path for path, directory in private.items() if directory}

    def is_concealed(path: Path) -> bool:
        """Check whether a directory mask prevents every access to this descendant."""
        return not directory_masks.isdisjoint(path.parents)

    required_paths = (
        request.cwd,
        *roots,
        *request.write_files,
        *request.read_aliases,
        *request.read_alias_targets,
        *(
            path
            for _, spelling, resolved, _, _ in (
                *request.executable_identities,
                *request.workspace_executable_identities,
            )
            for path in (spelling, resolved)
        ),
    )
    if any(path in directory_masks or is_concealed(path) for path in required_paths):
        raise ValueError("A required Linux sandbox path is inside a denied directory.")

    for root, original in initial_roots.items():
        _check_deadline(request.deadline)
        if not os.path.samestat(original, root.lstat()):
            raise ValueError("Linux path root changed during preparation.")
    if not request.paths_are_current():
        raise ValueError("Linux approved path authority changed.")
    _check_deadline(request.deadline)
    return PathInspection(
        tuple(sorted(path for path in protected if path not in private and not is_concealed(path))),
        tuple(sorted(path for path in private if not is_concealed(path))),
        tuple(sorted(path for path in anchors if not is_concealed(path))),
        hardlinked,
        directories,
        ignore_guards,
    )


def _source_state(details: os.stat_result) -> tuple[int, ...]:
    """Bind a mount source to its inode, authority and change timestamps, excluding atime."""
    return (
        details.st_dev,
        details.st_ino,
        details.st_mode,
        details.st_uid,
        details.st_gid,
        details.st_nlink,
        details.st_mtime_ns,
        details.st_ctime_ns,
    )


def _bind_sources(
    paths: Iterable[Path],
    opened: ExitStack,
    deadline: float,
    *,
    hardlinks: dict[str, os.stat_result] | None = None,
    directory_authorities: dict[Path, tuple[int, ...]] | None = None,
) -> dict[Path, int]:
    """Pin mount sources by stable no-follow identities under the caller's lifetime."""
    path_flag = getattr(os, "O_PATH", None)
    if path_flag is None:
        raise OSError(errno.ENOTSUP, "Linux inode-bound mount preparation requires O_PATH.")
    descriptors, identities = {}, {}
    for path in paths:
        _check_deadline(deadline)
        expected = hardlinks.get(str(path)) if hardlinks is not None else None
        linked = expected is not None
        if expected is None:
            expected = path.lstat()
            if directory_authorities is not None and (
                _source_state(expected)[:5] != directory_authorities.get(path)
            ):
                raise ValueError("Linux grouped hardlink directory changed before binding.")
            if (
                not (stat.S_ISDIR(expected.st_mode) or stat.S_ISREG(expected.st_mode))
                or stat.S_ISREG(expected.st_mode)
                and expected.st_nlink != 1
                or directory_authorities is None
                and path.resolve(strict=True) != path
            ):
                raise ValueError("Linux mount source is not a real directory or single-link file.")
        descriptor = os.open(path, path_flag | os.O_NOFOLLOW | os.O_CLOEXEC)
        opened.callback(os.close, descriptor)
        state = _source_state(expected)
        # Hardlink mounts have census evidence for their file or directory authority.
        # The closing pass checks both the held descriptor and its name before use.
        if (
            not linked
            and directory_authorities is None
            and _source_state(os.fstat(descriptor)) != state
        ):
            raise ValueError("Linux mount source changed during binding.")
        descriptors[path] = descriptor
        identities[path] = state
    for path, descriptor in descriptors.items():
        _check_deadline(deadline)
        for latest in (path.lstat(), os.fstat(descriptor)):
            if _source_state(latest) != identities[path]:
                raise ValueError("Linux bound mount source changed.")
        if (
            hardlinks is not None
            and str(path) in hardlinks
            and os.readlink(f"/proc/self/fd/{descriptor}") != str(path)
        ):
            raise ValueError("Linux hardlink mount source is not canonical.")
    return descriptors


def _verify_grouped_links(
    view: PathInspection,
    descriptors: dict[Path, int],
    deadline: float,
) -> None:
    """Keep the closing name and inode fence for links covered by directory mounts."""
    groups = {str(path): path for path in descriptors if str(path) not in view.hardlinked}
    if not groups:
        return
    mounted = set(map(str, descriptors))
    grouped = {}
    for spelling, expected in view.hardlinked.items():
        _check_deadline(deadline)
        if spelling not in mounted:
            parent, _, name = spelling.rpartition("/")
            grouped.setdefault(parent, []).append((name, expected))
    for spelling, leaves in grouped.items():
        parent = groups.get(spelling)
        if parent is not None:
            pinned = nullcontext(descriptors[parent])
        else:
            parent = Path(spelling)
            group = next(path for path in parent.parents if str(path) in groups)
            pinned = open_alias_directory(
                parent.relative_to(group),
                _DIRECTORY_FLAGS,
                descriptors[group],
            )
        with pinned as fd:
            authority = view.directory_authorities.get(parent)
            if _source_state(os.fstat(fd))[:5] != authority:
                raise ValueError("Linux grouped hardlink parent changed before binding.")
            for name, expected in leaves:
                _check_deadline(deadline)
                latest = os.stat(name, dir_fd=fd, follow_symlinks=False)
                if _source_state(latest) != _source_state(expected):
                    raise ValueError("Linux grouped hardlink changed before binding.")
            if spelling not in groups and (
                os.readlink(f"/proc/self/fd/{fd}") != str(parent)
                or _source_state(parent.lstat())[:5] != authority
            ):
                raise ValueError("Linux grouped hardlink parent is no longer canonical.")
    for path in groups.values():
        descriptor = descriptors[path]
        if (
            os.readlink(f"/proc/self/fd/{descriptor}") != str(path)
            or _source_state(path.lstat())[:5] != view.directory_authorities[path]
        ):
            raise ValueError("Linux grouped hardlink directory is no longer canonical.")


@contextmanager
def bind_paths(
    request: SandboxRequest,
    scratch: Path,
    *,
    runtime_roots: tuple[Path, ...] = (),
    projected_workspace: bool = False,
    closing_links: LinkBatchVerifier | None = None,
) -> Generator[tuple[PathInspection, dict[Path, int]]]:
    """Inspect approved paths and pin the fixed mount sources for native setup.

    The caller must bind the selected hardlink sources after measuring the launch budget.
    Fixed descriptors close on every exit. Private target descriptors pin types for the masks.

    Args:
        request (SandboxRequest): Approved command authority and execution deadline.
        scratch (Path): Live private directory bound as the request's TMPDIR.
        runtime_roots (tuple[Path, ...]): Already authenticated read-only runtime roots passed
            to data-root inspection without exempting workspace or write authority.
        projected_workspace (bool): Verify projected workspace aliases before retaining mounts.
        closing_links (LinkBatchVerifier | None): Original installed exact link batch verifier.

    Yields:
        tuple[PathInspection, dict[Path, int]]: Protected paths, masks and hardlink candidates,
            together with the fixed root, metadata, protected and mask-target descriptors.

    Raises:
        ValueError: Request authority is unsafe or stale, an alias is unsafe or incomplete,
            or a fixed mount source changes or has an unsafe type.
        TimeoutError: Preparation reaches the approved command deadline.
        OSError: Linux O_PATH is unavailable or a required source cannot be inspected or opened.
    """
    with (
        AliasDirectoryHints.open(request.workspace, request.hardlink_sources)
        if request.hardlink_sources
        else nullcontext(None)
    ) as alias_hints:
        inventories = prepare_paths(
            request,
            scratch,
            runtime_roots=runtime_roots,
            alias_hints=alias_hints,
            defer_writable_aliases=True,
            projected_workspace=projected_workspace,
            closing_links=closing_links,
        )
    sources = dict.fromkeys(
        (
            request.workspace,
            *request.read_roots,
            *request.write_roots,
            *(path.parent for path in request.write_files),
            scratch,
            *(canonical for _, canonical in request.path_roots),
            *(alias.parent for alias in request.read_aliases),
            *(path for inventory in inventories[:3] for path in inventory),
        ),
    )
    with ExitStack() as opened:
        descriptors = _bind_sources(sources, opened, request.deadline)
        if not request.paths_are_current():
            raise ValueError("Linux approved path authority changed.")
        _check_deadline(request.deadline)
        yield inventories, descriptors


@contextmanager
def mount_arguments(
    request: SandboxRequest,
    scratch: Path,
    *,
    measure: Callable[[tuple[str, ...]], MountBudget],
    empty_mask: int | None = None,
    skip_path_roots: tuple[Path, ...] = (),
    skip_executable_roots: tuple[Path, ...] = (),
    runtime_roots: tuple[Path, ...] = (),
    observe_ignore_guards: Callable[[OutputIgnoreGuards | None], None] | None = None,
    projected_workspace: bool = False,
    closing_links: LinkBatchVerifier | None = None,
) -> Generator[tuple[tuple[str, ...], tuple[int, ...], SandboxRequest, int]]:
    """Prepare descriptor-backed request mounts without granting native launch authority.

    Bind approved roots at their canonical spellings, outer roots before nested roots. A path
    under any approved write root or private scratch remains writable. Exact-file parents also
    need writable mounts for creation and deletion; only the independently enforced filename
    layer grants writes within those parents. Other roots and ancestors are read-only. Bind
    the fresh host scratch at its original spelling for trusted identity
    checks and at a stable namespace path for payload access. Apply ancestor mountpoints before
    hardlink and protected read-only binds, then hide private directories with empty tmpfs
    mounts and private regular files with the supplied empty inode. Mirror restrictive scratch
    overlays. Workspaces below scratch retain their read-only role. Refuse whole-filesystem
    or home binds and read aliases whose target is absent from this request view. For eligible fresh
    session scratch, create and pin a private conventional temporary subtree, with its contents
    retained as part of the session working directory. Existing grants
    that overlap the conventional destination keep their original view. The filename layer still
    protects future names. Group large sets of hardlink mounts for launch latency or available
    argument and descriptor space, while preserving explicit write roots and files.

    The caller must authenticate the helper and immutable mask-control inode, provide reviewed
    runtime/proc/device/control mounts and namespace/network setup, enforce the filename policy,
    and close every setup descriptor before source entry. Returned arguments are only a request
    filesystem fragment; they contain no shell source, capabilities or launch operation.

    Args:
        request (SandboxRequest): Current approved roots, read aliases and execution deadline.
        scratch (Path): Live private directory bound as the request's TMPDIR.
        measure (Callable[[tuple[str, ...]], MountBudget]): Measure the whole launch once the
            fixed request arguments and descriptors are ready.
        empty_mask (int | None): Caller-authenticated read-only empty regular-file descriptor
            for private file masks. Required only when such targets exist. The original descriptor
            remains caller-owned; this context duplicates and owns its mount-source descriptor.
        skip_path_roots (tuple[Path, ...]): Request PATH spellings already supplied by an
            authenticated runtime mount, whose duplicate directory mounts and aliases are omitted.
        skip_executable_roots (tuple[Path, ...]): Authenticated runtime roots that already supply
            named executable files, so no duplicate exact-file mount is needed.
        runtime_roots (tuple[Path, ...]): Authenticated read-only runtime roots whose exact
            duplicates are omitted from the data census, and which must not overlap the
            optional conventional temporary mount. Workspace and write roots remain scanned.
        observe_ignore_guards (Callable[[OutputIgnoreGuards | None], None] | None): Receive
            the verified ignore-file protection before the prepared profile can be used.
        projected_workspace (bool): Protect verified workspace inodes through the view worker.
        closing_links (LinkBatchVerifier | None): Original installed exact link batch verifier.

    Yields:
        tuple[tuple[str, ...], tuple[int, ...], SandboxRequest, int]: Bubblewrap mount arguments,
            held descriptors, the mounted request with masked PATH roots removed, and the number
            of read-only directory groups. Private mask source descriptors stay private.

    Raises:
        ValueError: Request/source authority is unsafe or stale, a root covers the filesystem or
            home, a reserved namespace destination overlaps another grant, a skipped PATH root is
            not bound to the request, an alias target is outside the bound view, an executable
            source changes, a temporary subtree is unsafe, a mask is missing or unsafe, or
            the complete plan cannot fit the available native arguments and descriptors.
        TimeoutError: Preparation reaches the approved command deadline.
        OSError: Linux O_PATH is unavailable or source/mask descriptors cannot be inspected.
    """
    file_parents = {path.parent for path in request.write_files}
    roots = {request.workspace, *request.read_roots, *request.write_roots, *file_parents, scratch}
    skipped_paths = set(skip_path_roots)
    path_roots = tuple(
        (spelling, canonical)
        for spelling, canonical in request.path_roots
        if spelling not in skipped_paths
    )
    if not skipped_paths <= {spelling for spelling, _ in request.path_roots}:
        raise ValueError("Linux skipped PATH roots are not bound to this request.")
    metadata = {canonical for _, canonical in request.path_roots} | {
        alias.parent for alias in request.read_aliases
    }
    mounted_metadata = {canonical for _, canonical in path_roots} | {
        alias.parent for alias in request.read_aliases
    }
    home = Path.home().resolve(strict=True)
    if any(root == Path("/") or home.is_relative_to(root) for root in roots | metadata):
        raise ValueError("Linux request mounts cannot expose the whole filesystem or home.")
    aliases = {
        **{alias: alias.resolve(strict=True) for alias in request.read_aliases},
    }
    if any(
        path == reserved or path.is_relative_to(reserved) or reserved.is_relative_to(path)
        for path in (*roots, *metadata, *aliases, *aliases.values())
        for reserved in (NATIVE_SCRATCH_PATH, NATIVE_ALIAS_PATH)
    ):
        raise ValueError("Reserved native namespace destination overlaps another mount.")
    if any(not any(target.is_relative_to(root) for root in roots) for target in aliases.values()):
        raise ValueError("Linux request alias target is outside the mounted view.")
    with ExitStack() as owned:
        if not request.paths_are_current():
            raise ValueError("Linux approved path authority changed.")
        conventional = (
            owned.enter_context(_conventional_tmp_source(request, scratch))
            if conventional_tmp_available(request, scratch, runtime_roots=runtime_roots)
            else None
        )
        temporary_state = conventional[2] if conventional else None
        inventories, descriptors = owned.enter_context(
            bind_paths(
                request,
                scratch,
                runtime_roots=runtime_roots,
                projected_workspace=projected_workspace,
                closing_links=closing_links,
            ),
        )
        if observe_ignore_guards is not None:
            observe_ignore_guards(inventories.ignore_guards)
        protected, private, anchors, hardlinked = inventories[:4]
        arguments, scratch_mounts, inherited = [], [], set()

        def mount(option: str, descriptor: int, path: Path) -> None:
            """Preserve each pinned mount and its scratch mirror, including restrictive overlays."""
            arguments.extend((option, str(descriptor), str(path)))
            native = payload_path(path, scratch)
            if native != path:
                scratch_mounts.extend((option, str(descriptor), str(native)))

        writable = (*request.write_roots, scratch)
        for path in sorted(mounted_metadata - roots):
            mount("--ro-bind-fd", descriptors[path], path)
            inherited.add(descriptors[path])
        for path in sorted(
            roots | (set(anchors) - set(private)),
            key=lambda path: (len(path.parts), str(path)),
        ):
            _check_deadline(request.deadline)
            option = (
                "--bind-fd"
                if (path in file_parents or any(path.is_relative_to(root) for root in writable))
                and not (
                    request.workspace.is_relative_to(scratch)
                    and path.is_relative_to(request.workspace)
                    and not any(path.is_relative_to(root) for root in request.write_roots)
                )
                else "--ro-bind-fd"
            )
            mount(option, descriptors[path], path)
            inherited.add(descriptors[path])
        if conventional is not None:
            temporary_path, temporary_descriptor, _ = conventional
            mount("--bind-fd", temporary_descriptor, temporary_path)
            inherited.add(temporary_descriptor)
        host_overlay_index = len(arguments)
        scratch_overlay_index = len(scratch_mounts)
        for path in protected:
            _check_deadline(request.deadline)
            mount("--ro-bind-fd", descriptors[path], path)
            inherited.add(descriptors[path])
        mask_descriptor = None
        masked_directories = []
        for path in private:
            _check_deadline(request.deadline)
            if stat.S_ISDIR(os.fstat(descriptors[path]).st_mode):
                masked_directories.append(path)
                arguments.extend(("--tmpfs", str(path), "--remount-ro", str(path)))
                native = payload_path(path, scratch)
                if native != path:
                    scratch_mounts.extend(("--tmpfs", str(native), "--remount-ro", str(native)))
            else:
                if mask_descriptor is None:
                    if empty_mask is None:
                        raise ValueError("Linux private file masks require an empty control inode.")
                    mask_descriptor = os.dup(empty_mask)
                    owned.callback(os.close, mask_descriptor)
                    details = os.fstat(mask_descriptor)
                    if (
                        not stat.S_ISREG(details.st_mode)
                        or details.st_size != 0
                        or details.st_nlink != 1
                        or fcntl.fcntl(mask_descriptor, fcntl.F_GETFL) & os.O_ACCMODE != os.O_RDONLY
                    ):
                        raise ValueError("Linux private file mask control inode is unsafe.")
                mount("--ro-bind-fd", mask_descriptor, path)
                inherited.add(mask_descriptor)
        for spelling, canonical in path_roots:
            if spelling != canonical and not any(
                spelling.is_relative_to(root) for root in roots | metadata
            ):
                arguments.extend(("--symlink", str(canonical), str(spelling)))
        arguments.extend(("--dir", str(NATIVE_SCRATCH_PATH)))
        scratch_overlay_index += len(arguments)
        arguments.extend(scratch_mounts)
        inherited.add(descriptors[scratch])
        if conventional is not None:
            temporary_path, temporary_descriptor, _ = conventional
            if any(
                _source_state(details) != temporary_state
                for details in (os.fstat(temporary_descriptor), temporary_path.lstat())
            ):
                raise ValueError("Session temporary subtree changed during binding.")
            arguments.extend(
                (
                    "--dir",
                    str(NATIVE_CONVENTIONAL_TMP_PATH),
                    "--bind-fd",
                    str(temporary_descriptor),
                    str(NATIVE_CONVENTIONAL_TMP_PATH),
                ),
            )
        executable_mounts = set()
        for _, spelling, resolved, device, inode in request.executable_identities:
            if resolved in executable_mounts:
                continue
            if any(resolved.is_relative_to(root) for root in (*roots, *skip_executable_roots)):
                continue
            path_root = next(
                (canonical for _, canonical in path_roots if resolved.is_relative_to(canonical)),
                None,
            )
            if path_root is None:
                raise ValueError("Linux executable target is outside the mounted PATH roots.")
            root_details = path_root.stat()
            if (
                not stat.S_ISDIR(root_details.st_mode)
                or root_details.st_uid not in (0, os.getuid())
                or root_details.st_mode & constants.OTHER_WRITE_MODE_BIT
                or root_details.st_mode & constants.GROUP_WRITE_MODE_BIT
                and root_details.st_gid != os.getgid()
            ):
                raise ValueError("Linux executable PATH root is unsafe.")
            path_flag = getattr(os, "O_PATH", None)
            if path_flag is None:
                raise OSError(errno.ENOTSUP, "Linux executable pinning requires O_PATH.")
            if (
                spelling.resolve(strict=True) != resolved
                or resolved.resolve(strict=True) != resolved
            ):
                raise ValueError("Linux executable path changed during binding.")
            before = resolved.lstat()
            descriptor = os.open(resolved, path_flag | os.O_NOFOLLOW | os.O_CLOEXEC)
            owned.callback(os.close, descriptor)
            bound = os.fstat(descriptor)
            latest = resolved.lstat()
            if (
                not stat.S_ISREG(bound.st_mode)
                or (bound.st_dev, bound.st_ino) != (device, inode)
                or bound.st_nlink != 1
                or bound.st_uid not in (0, os.getuid())
                or bound.st_mode & constants.GROUP_AND_OTHER_WRITE_MODE_MASK
                or _source_state(before) != _source_state(bound)
                or _source_state(latest) != _source_state(bound)
                or spelling.resolve(strict=True) != resolved
            ):
                raise ValueError("Linux executable changed during binding.")
            arguments.extend(("--ro-bind-fd", str(descriptor), str(resolved)))
            inherited.add(descriptor)
            executable_mounts.add(resolved)
        if mask_descriptor is not None and (
            _source_state(os.fstat(mask_descriptor)) != _source_state(details)
            or os.fstat(mask_descriptor).st_size != 0
        ):
            raise ValueError("Linux private file mask control inode changed.")
        if projected_workspace:
            # The worker can replace a local name without editing the shared inode. Keep native
            # mounts for all spellings outside the projected workspace.
            prefix = f"{request.workspace}/"
            projected = sorted(
                {
                    (details.st_dev, details.st_ino)
                    for path, details in hardlinked.items()
                    if path.startswith(prefix)
                },
            )
            hardlinked = {
                path: details for path, details in hardlinked.items() if not path.startswith(prefix)
            }
            inventories = inventories._replace(hardlinked=hardlinked)
            stream = owned.enter_context(tempfile.TemporaryFile())
            data = b"".join(_INODE_IDENTITY.pack(*identity) for identity in projected)
            if stream.write(data) != len(data):
                raise OSError("Projected hardlink identity write was incomplete.")
            stream.seek(0)
            arguments.extend(
                ("--ro-bind-data", str(stream.fileno()), str(NATIVE_PROJECTED_LINKS_PATH)),
            )
            inherited.add(stream.fileno())
        hardlink_sources = _hardlink_mount_sources(
            tuple(hardlinked),
            scratch,
            request,
            measure(tuple(arguments)),
        )
        additional = _bind_sources(
            hardlink_sources,
            owned,
            request.deadline,
            hardlinks=hardlinked,
            directory_authorities=inventories.directory_authorities,
        )
        _verify_grouped_links(inventories, additional, request.deadline)
        hardlink_mounts, hardlink_mirrors = [], []
        for path in hardlink_sources:
            _check_deadline(request.deadline)
            descriptor = additional[path]
            inherited.add(descriptor)
            hardlink_mounts.extend(("--ro-bind-fd", str(descriptor), str(path)))
            native = payload_path(path, scratch)
            if native != path:
                hardlink_mirrors.extend(("--ro-bind-fd", str(descriptor), str(native)))
        arguments[scratch_overlay_index:scratch_overlay_index] = hardlink_mirrors
        arguments[host_overlay_index:host_overlay_index] = hardlink_mounts
        if not request.paths_are_current():
            raise ValueError("Linux approved path authority changed.")
        _check_deadline(request.deadline)
        yield (
            tuple(arguments),
            tuple(sorted(inherited)),
            request.without_hidden_search_paths(tuple(masked_directories)),
            sum(path not in hardlinked for path in hardlink_sources),
        )
