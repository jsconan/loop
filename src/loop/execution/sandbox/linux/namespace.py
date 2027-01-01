"""Own fixed namespace and descriptor-filter arguments while keeping sources alive.

This owner starts no process and grants no command authority. The trusted launcher must supply
original authenticated helper and control mounts and the fixed bootstrap entry.
"""

from __future__ import annotations

import os
import stat
import tempfile
import time
from collections.abc import Callable, Generator, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from ....permissions.protection import is_protected_external_read
from .constants import NATIVE_RUNTIME_PATH
from .host import protected_path, runtime_read_files, runtime_read_roots
from .paths import MountBudget, mount_arguments

if TYPE_CHECKING:
    from ....permissions.protection import LinkBatchVerifier
    from ..contracts import SandboxRequest
    from .paths import OutputIgnoreGuards

_SYSTEM_ALTERNATIVES = Path("/etc/alternatives")
_MAX_SYSTEM_ALIAS_HOPS = 40
_SHARED_MEMORY_CAPACITY = 8 * 1024 * 1024
_RUNTIME_DIRECTORY_CAPACITY = 64 * 1024 * 1024


def _normalize_alias_target(link: Path, value: Path) -> Path:
    """Refuse to collapse a parent traversal across a still-unresolved symlink."""
    raw = value if value.is_absolute() else link.parent / value
    current = Path(raw.anchor)
    for component in raw.parts[1:]:
        if component == "..":
            if current.is_symlink():
                raise ValueError("System alias crosses an unresolved symlink parent.")
            current = current.parent
        else:
            current /= component
    return current


def _runtime_executable_aliases(
    request: SandboxRequest,
    runtime_roots: tuple[tuple[Path, Path], ...],
) -> tuple[tuple[Path, Path], ...]:
    """Recreate only missing links for selected, authenticated system executables."""
    roots = tuple(dict.fromkeys(path for pair in runtime_roots for path in pair))
    identities = request.executable_identities
    if not isinstance(identities, tuple):
        return ()
    aliases = []
    for _, spelling, resolved, device, inode in identities:
        if not all(
            any(path.is_relative_to(root) for root in roots) for path in (spelling, resolved)
        ):
            continue
        if protected_path(spelling, allow_root_owned_hardlinks=True) != resolved:
            raise ValueError("Native system executable authority changed.")
        details = resolved.stat()
        if (details.st_dev, details.st_ino) != (device, inode):
            raise ValueError("Native system executable identity changed.")
        current = spelling
        visited = set()
        for _ in range(_MAX_SYSTEM_ALIAS_HOPS + 1):
            link = next(
                (part for part in reversed((current, *current.parents)) if part.is_symlink()),
                None,
            )
            if link is None:
                if current.resolve(strict=True) != resolved:
                    raise ValueError("Native system executable alias target changed.")
                break
            if current in visited:
                raise ValueError("Native system executable alias is cyclic.")
            visited.add(current)
            value = link.readlink()
            target = _normalize_alias_target(link, value)
            remainder = current.relative_to(link)
            if not any(target.is_relative_to(root) for root in roots) and not any(
                target.is_relative_to(root)
                for root in (request.workspace, *request.read_roots, *request.write_roots)
            ):
                if target.parent != _SYSTEM_ALTERNATIVES or is_protected_external_read(target):
                    raise ValueError("Selected system executable alias is unavailable.")
                target_directory = target.is_dir()
                canonical = protected_path(
                    target,
                    directory=target_directory,
                    allow_root_owned_hardlinks=not target_directory,
                )
                if not any(canonical.is_relative_to(root) for root in roots):
                    raise ValueError("Native system executable alias is unsafe.")
                aliases.append((target, canonical))
                target = canonical
            current = target / remainder
        else:
            raise ValueError("Native system executable alias exceeds its bound.")
    return tuple(dict.fromkeys(aliases))


def _runtime_path_alias_mounts(
    request: SandboxRequest,
    runtime_roots: tuple[tuple[Path, Path], ...],
    runtime_files: tuple[Path, ...],
    scratch: Path,
    extra_aliases: tuple[tuple[Path, Path], ...] = (),
) -> tuple[tuple[Path, ...], tuple[str, ...]]:
    """Recreate aliases for authenticated runtime PATHs and selected system executables."""
    runtime_paths = tuple(dict.fromkeys(path for pair in runtime_roots for path in pair))

    def inside_runtime(path: Path) -> bool:
        """Return whether a path is already present in an authenticated runtime tree."""
        return any(path.is_relative_to(root) for root in runtime_paths)

    candidates = tuple(
        (spelling, canonical)
        for spelling, canonical in request.path_roots
        if inside_runtime(spelling) and inside_runtime(canonical)
    )
    if not candidates and not extra_aliases:
        return (), ()

    request_directories = {request.workspace, *request.read_roots, *request.write_roots, scratch}
    aliases: dict[Path, Path] = {}
    covered = []
    for spelling, canonical in candidates:
        path_aliases = {}
        eligible = True
        for link in reversed((spelling, *spelling.parents)):
            if not link.is_symlink():
                continue
            value = link.readlink()
            target = _normalize_alias_target(link, value)
            resolved = link.resolve(strict=True)
            if target.resolve(strict=True) != resolved:
                raise ValueError("Native runtime PATH link changed during binding.")
            if not inside_runtime(resolved):
                eligible = False
                break
            if inside_runtime(target):
                continue
            authenticated = protected_path(target, directory=True)
            if authenticated != resolved:
                raise ValueError("Native runtime PATH target authority differs.")
            if any(
                target == mounted
                or target.is_relative_to(mounted)
                or mounted.is_relative_to(target)
                for mounted in (
                    *runtime_files,
                    *request_directories,
                    *(alias.parent for alias in request.read_aliases),
                    *(
                        path
                        for other_spelling, path in request.path_roots
                        if other_spelling != spelling
                    ),
                )
            ):
                raise ValueError("Native runtime PATH alias overlaps another mount.")
            path_aliases[target] = authenticated
        if not eligible:
            continue
        covered.append((spelling, canonical))
        for target, resolved in path_aliases.items():
            previous = aliases.get(target)
            if previous is not None and previous != resolved:
                raise ValueError("Native runtime PATH aliases have conflicting targets.")
            aliases[target] = resolved

    for alias, target in extra_aliases:
        if any(
            alias == mounted or alias.is_relative_to(mounted) or mounted.is_relative_to(alias)
            for mounted in (
                *runtime_files,
                *request_directories,
                *(alias_path.parent for alias_path in request.read_aliases),
                *(path for _, path in request.path_roots),
            )
        ):
            raise ValueError("Native system executable alias overlaps another mount.")
        aliases[alias] = target

    if not covered and not aliases:
        return (), ()
    covered_spellings = {spelling for spelling, _ in covered}
    request_directories.update(
        canonical for spelling, canonical in request.path_roots if spelling not in covered_spellings
    )
    request_directories.update(alias.parent for alias in request.read_aliases)

    if any(
        left != right and (left.is_relative_to(right) or right.is_relative_to(left))
        for index, left in enumerate(aliases)
        for right in tuple(aliases)[index + 1 :]
    ):
        raise ValueError("Native runtime PATH aliases overlap.")

    available_directories = {Path("/")}
    directory_mounts = (*runtime_paths, *request_directories)
    for directory in directory_mounts:
        available_directories.update(directory.parents)
        available_directories.add(directory)
    for file in runtime_files:
        available_directories.update(file.parents)

    arguments = []
    for target, resolved in sorted(
        aliases.items(),
        key=lambda item: (len(item[0].parts), str(item[0])),
    ):
        for parent in reversed(target.parents):
            if parent in available_directories or inside_runtime(parent):
                continue
            arguments.extend(("--dir", str(parent)))
            available_directories.add(parent)
        arguments.extend(("--symlink", str(resolved), str(target)))
    return tuple(covered_spellings), tuple(arguments)


def _bind_descriptor_indices(arguments: tuple[str, ...]) -> Iterator[int]:
    """Find descriptor arguments in the trusted Bubblewrap portion of argv."""
    for index, value in enumerate(arguments):
        if value in ("--bind-fd", "--ro-bind-fd"):
            yield index + 1


@contextmanager
def namespace_arguments(
    request: SandboxRequest,
    scratch: Path,
    *,
    empty_mask: int,
    executable: str,
    bootstrap: tuple[str, ...],
    environment: dict[str, str],
    transient_descriptors: int,
    descriptor_program: Callable[[], bytes],
    settle_preparation: Callable[[], object] | None = None,
    observe_ignore_guards: Callable[[OutputIgnoreGuards | None], None] | None = None,
    projected_workspace: bool = False,
    closing_links: LinkBatchVerifier | None = None,
) -> Generator[tuple[tuple[str, ...], tuple[int, ...], SandboxRequest, int]]:
    """Keep fixed isolated setup arguments and inherited source/filter descriptors owned.

    Use the fixed launcher arguments and environment to measure the mount budget. Resolve live
    protected symlink targets needed by PATH roots already covered by native runtime mounts. Isolate
    user, mount, PID and IPC views, map the ordinary caller to namespace zero, create a new session,
    die with the parent and drop all capabilities. Isolate network unless explicitly granted.
    Pin protected runtime spellings and canonical destinations with read-only O_PATH mounts, and
    pin named external executables by identity at their exact PATH target. Then add proc/dev and
    the bound cwd without exposing the host root. Sources and filter remain alive through the
    trusted launch context and close on every exit. Bootstrap capability
    additions and control mounts require their separately authenticated trusted owner.
    A command may start only after enforcing policy entry and closure of setup descriptors.

    Args:
        request (SandboxRequest): Already authorized, current shared request and original deadline.
        scratch (Path): Private real scratch bound as the request's TMPDIR.
        empty_mask (int): Original authenticated read-only empty control inode descriptor.
        executable (str): Exact authenticated Bubblewrap executable spelling.
        bootstrap (tuple[str, ...]): Fixed control mounts, bootstrap executable and arguments
            appended by the trusted launcher. Control descriptors must already be open.
        environment (dict[str, str]): Exact environment for the native helper.
        transient_descriptors (int): Slots for later preparation and launch operations.
        descriptor_program (Callable[[], bytes]): Retrieve the independently prepared native
            descriptor policy for this authorized request.
        settle_preparation (Callable[[], object] | None): Wait for concurrent fixed preparation
            to release transient descriptors before measuring the mount budget.
        observe_ignore_guards (Callable[[OutputIgnoreGuards | None], None] | None): Receive
            filename protection from the verified view for final profile binding.
        projected_workspace (bool): Bind verified workspace hardlinks to the native view worker.
        closing_links (LinkBatchVerifier | None): Original installed exact link batch verifier.

    Yields:
        tuple[tuple[str, ...], tuple[int, ...], SandboxRequest, int]: Fixed Bubblewrap arguments,
            owned descriptors, the mounted request and the number of read-only directory groups.

    Raises:
        ValueError: Filesystem/request authority or native filter generation is invalid.
        TimeoutError: The original preparation deadline expires.
        OSError: Source/filter authority, descriptor I/O or resource preparation fails.
    """
    with ExitStack() as runtime, tempfile.TemporaryFile() as stream:
        runtime_mounts, runtime_descriptors = [], []
        runtime_bindings = []
        path_flag = getattr(os, "O_PATH", None)
        if path_flag is None:
            raise OSError("Runtime mount preparation requires Linux O_PATH.")
        for spelling in runtime_read_roots():
            canonical = protected_path(spelling, directory=True)
            before = canonical.stat()
            descriptor = os.open(canonical, path_flag | os.O_NOFOLLOW | os.O_CLOEXEC)
            runtime.callback(os.close, descriptor)
            bound = os.fstat(descriptor)
            if (
                not stat.S_ISDIR(bound.st_mode)
                or (bound.st_dev, bound.st_ino, bound.st_mode, bound.st_uid, bound.st_gid)
                != (before.st_dev, before.st_ino, before.st_mode, before.st_uid, before.st_gid)
                or protected_path(spelling, directory=True) != canonical
                or canonical.stat() != before
            ):
                raise ValueError("Native runtime directory changed during binding.")
            runtime_mounts.extend(("--ro-bind-fd", str(descriptor), str(canonical)))
            if spelling != canonical:
                runtime_mounts.extend(("--symlink", str(canonical), str(spelling)))
            runtime_descriptors.append(descriptor)
            runtime_bindings.append((spelling, canonical))
        file_bindings = runtime_read_files(deadline=request.deadline)
        for spelling, authority in file_bindings:
            descriptor = runtime.enter_context(authority.open_verified(deadline=request.deadline))
            runtime_mounts.extend(("--ro-bind-fd", str(descriptor), str(spelling)))
            runtime_descriptors.append(descriptor)
        covered_paths, runtime_aliases = _runtime_path_alias_mounts(
            request,
            tuple(runtime_bindings),
            tuple(path for path, _ in file_bindings),
            scratch,
            _runtime_executable_aliases(request, tuple(runtime_bindings)),
        )
        runtime_mounts.extend(runtime_aliases)
        prefix = (
            "--unshare-user",
            "--uid",
            "0",
            "--gid",
            "0",
            "--unshare-pid",
            "--unshare-ipc",
            "--new-session",
            "--die-with-parent",
            "--cap-drop",
            "ALL",
            *(("--unshare-net",) if not request.network else ()),
            *runtime_mounts,
        )
        suffix = (
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--size",
            str(_SHARED_MEMORY_CAPACITY),
            "--perms",
            "0700",
            "--tmpfs",
            "/dev/shm",
            "--size",
            str(_RUNTIME_DIRECTORY_CAPACITY),
            "--perms",
            "0700",
            "--tmpfs",
            str(NATIVE_RUNTIME_PATH),
            "--chdir",
            str(request.cwd),
            "--seccomp",
            str(stream.fileno()),
        )

        def measure(mounts: tuple[str, ...]) -> MountBudget:
            """Account for all fixed argv, including pending duplicate source descriptors."""
            if settle_preparation is not None:
                settle_preparation()
            native = (*prefix, *mounts, *suffix, *bootstrap)
            seen = set()
            repeated = []
            for index in _bind_descriptor_indices(native):
                descriptor = native[index]
                if descriptor in seen:
                    repeated.append(descriptor)
                seen.add(descriptor)
            return MountBudget.measure(
                (executable, *native),
                environment,
                tuple(repeated),
                transient_descriptors,
            )

        with mount_arguments(
            request,
            scratch,
            empty_mask=empty_mask,
            measure=measure,
            skip_path_roots=covered_paths,
            skip_executable_roots=tuple(canonical for _, canonical in runtime_bindings),
            runtime_roots=tuple(dict.fromkeys(path for pair in runtime_bindings for path in pair)),
            observe_ignore_guards=observe_ignore_guards,
            projected_workspace=projected_workspace,
            closing_links=closing_links,
        ) as (mounts, sources, mounted_request, grouped):
            data = descriptor_program()
            if stream.write(data) != len(data):
                raise OSError("Namespace descriptor filter write was incomplete.")
            stream.seek(0)
            if time.monotonic() >= request.deadline:
                raise TimeoutError("Namespace preparation request deadline expired.")
            arguments = (*prefix, *mounts, *suffix)
            inherited = (*runtime_descriptors, *sources, stream.fileno())
            distinct = list(arguments)
            seen: set[int] = set()
            duplicates = []
            for index in _bind_descriptor_indices(arguments):
                descriptor = int(arguments[index])
                if descriptor in seen:
                    duplicate = os.dup(descriptor)
                    runtime.callback(os.close, duplicate)
                    distinct[index] = str(duplicate)
                    duplicates.append(duplicate)
                seen.add(descriptor)
            arguments = tuple(distinct)
            inherited = (*inherited, *duplicates)
            yield arguments, inherited, mounted_request, grouped
