"""Import reviewed macOS scratch into an independently bound working generation."""

import os
import shutil
import stat
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .. import constants
from ..session import SQLiteSessionStore
from ..session.store import WorkingDirectoryBinding
from ..telemetry import telemetry_audit
from ..utils import copy_darwin_file_data, filesystem_uuid, new_uuid, open_private_directory
from ..workspace import WorkspaceRepository
from .maintenance import _Entry, _workspace_data
from .paths import ApplicationPaths

_NOFOLLOW = os.O_NOFOLLOW | os.O_CLOEXEC
type _SourceIdentity = tuple[int, int, int, int, str | None]


@dataclass(frozen=True, slots=True)
class ScratchRecovery:
    """Pin one copy candidate for explicit owner review under the application lease.

    Args:
        workspace (Path | str): Verified workspace location or retained workspace identifier.
        session_id (str): Session owning the legacy binding.
        source (Path): Candidate working files selected for review.
        namespace (Path): Approved private scratch namespace.
        identity (_SourceIdentity): Observed namespace, generation and files inodes,
            current device and filesystem UUID.
        database (_Entry): Reviewed session database.
        store (SQLiteSessionStore): Owner of the session binding.
        binding (WorkingDirectoryBinding): Original binding to compare when committing a copy.
    """

    workspace: Path | str
    session_id: str
    source: Path
    namespace: Path
    identity: _SourceIdentity
    database: _Entry
    store: SQLiteSessionStore
    binding: WorkingDirectoryBinding

    @classmethod
    def discover(
        cls,
        paths: ApplicationPaths,
        root: Path,
        *,
        scope: Literal["workspace", "user"],
        session_id: str | None,
    ) -> Generator[ScratchRecovery]:
        """Find legacy device mismatches in registered workspaces without changing storage.

        Args:
            paths (ApplicationPaths): Effective application storage.
            root (Path): Discovered checkout for workspace scope.
            scope (str): Current workspace or user's registered workspace storage.
            session_id (str | None): Select a single session ID when provided.

        Yields:
            ScratchRecovery: An owner-private candidate with the recorded inode and a fresh
                volume identifier. Its original volume cannot be authenticated.

        Raises:
            ValueError: A workspace identifier or session database is unverified.
            OSError: The registry or session database cannot be located safely.
            sqlite3.Error: The registry or session database cannot be read.
        """
        if _Entry.capture(paths.workspace_catalog) is None:
            return
        locations = WorkspaceRepository(paths.workspace_catalog).maintenance_locations(
            selected_root=root if scope == "workspace" else None,
        )
        selected: dict[str, Path | None] = {}
        for identity, location in locations:
            if (scope == "user" or location == root) and (
                location is not None or identity not in selected
            ):
                selected[identity] = location
        for workspace_id, location in selected.items():
            database_path = (
                _workspace_data(paths, workspace_id) / constants.SESSION_DATABASE_FILENAME
            )
            if (database := _Entry.capture(database_path)) is None:
                continue
            roots = (
                paths.scratch_namespaces
                if location is None
                else paths.for_workspace(workspace_id, location).scratch_roots
            )
            store = SQLiteSessionStore(database_path, workspace_id=workspace_id)
            for owner, binding in store.working_directory_bindings():
                if (
                    binding.retired
                    or binding.volume_uuid is not None
                    or (session_id is not None and owner != session_id)
                ):
                    continue
                namespace = binding.external_root(roots)
                if namespace is None:
                    continue
                source = Path(binding.generation)
                try:
                    with _open_source(namespace, source) as (_, _, observed):
                        _, _, inode, device, volume_uuid = observed
                except OSError, ValueError:
                    # The normal binding checks continue to fail for unverified sources.
                    continue
                if binding.has_legacy_device_mismatch(device, inode, volume_uuid):
                    yield cls(
                        location or workspace_id,
                        owner,
                        source,
                        namespace,
                        observed,
                        database,
                        store,
                        binding,
                    )

    def apply(self) -> None:
        """Copy the approved source and commit a new binding without modifying the original.

        Raises:
            OSError: Private storage could not be opened, copied or flushed.
            ValueError: The reviewed source or binding changed, or data cannot be copied safely.
            sqlite3.Error: The existing session database cannot be read or written.
        """
        self.database.revalidate()
        with _open_source(self.namespace, self.source) as (root, source, current):
            if current != self.identity:
                raise ValueError("The scratch directory changed after review.")
            _, _, _, device, source_volume = current
            anchor = (self.namespace, root)
            generation = self.namespace / new_uuid().hex
            destination = generation / "files"
            os.mkdir(generation.name, constants.PRIVATE_DIRECTORY_MODE, dir_fd=root)
            try:
                with (
                    open_private_directory(generation, anchor=anchor, readable=True) as parent,
                    open_private_directory(
                        destination,
                        create=True,
                        anchor=(generation, parent),
                        readable=True,
                    ) as target,
                ):
                    _copy_directory(source, target, self.source)
                    with _open_source(self.namespace, self.source) as (_, _, after_copy):
                        if after_copy != current:
                            raise ValueError("The scratch directory changed during recovery.")
                    details = os.fstat(target)
                    volume_uuid = filesystem_uuid(target)
                    if (details.st_dev, volume_uuid) != (device, source_volume):
                        raise ValueError("The recovery destination changed volume.")
                    original = WorkingDirectoryBinding(
                        str(self.source),
                        device,
                        self.binding.inode,
                        volume_uuid=source_volume,
                    )
                    os.fsync(parent)
                    os.fsync(root)
                    replacement = WorkingDirectoryBinding(
                        str(destination),
                        details.st_dev,
                        details.st_ino,
                        volume_uuid=volume_uuid,
                    )
                self.database.revalidate()
            except BaseException:
                shutil.rmtree(generation.name, dir_fd=root)
                raise
            # Keep the completed copy if the outcome of an interrupted commit is unknown.
            if not self.store.replace_working_directory(
                self.session_id,
                self.binding,
                replacement,
                source=original,
            ):
                shutil.rmtree(generation.name, dir_fd=root)
                raise ValueError("The session binding changed after review.")
        telemetry_audit("session.working_directory.recovered", session_id=self.session_id)


@contextmanager
def _open_source(
    namespace: Path,
    source: Path,
) -> Generator[tuple[int, int, _SourceIdentity]]:
    """Hold the real, private scratch ancestry and identify the current volume."""
    with (
        open_private_directory(namespace, readable=True) as root,
        open_private_directory(source.parent, anchor=(namespace, root)) as generation,
        open_private_directory(source, anchor=(source.parent, generation), readable=True) as files,
    ):
        base, parent, leaf = (os.fstat(fd) for fd in (root, generation, files))
        if len({base.st_dev, parent.st_dev, leaf.st_dev}) != 1:
            raise ValueError("Scratch recovery cannot cross a filesystem mount.")
        yield (
            root,
            files,
            (
                base.st_ino,
                parent.st_ino,
                leaf.st_ino,
                leaf.st_dev,
                filesystem_uuid(files),
            ),
        )


def _revision(details: os.stat_result) -> tuple[int, ...]:
    """Identify an entry and its observed revision without using access time."""
    return (
        details.st_dev,
        details.st_ino,
        details.st_mode,
        details.st_uid,
        details.st_nlink,
        details.st_size,
        details.st_mtime_ns,
        details.st_ctime_ns,
    )


def _copy_directory(source: int, target: int, path: Path) -> None:
    """Copy a private tree by descriptor, leaving link targets outside the operation."""
    before = os.fstat(source)
    with os.scandir(source) as entries:
        for entry in entries:
            _copy_entry(source, target, path / entry.name, before.st_dev)
    copy_darwin_file_data(source, target, directory=True)
    if _revision(os.fstat(source)) != _revision(before):
        raise ValueError(f"Scratch storage changed during recovery at {str(path)!r}.")
    os.fsync(target)


def _copy_entry(source: int, target: int, path: Path, device: int) -> None:
    """Copy one owned entry and reject changed, multiply linked or special data."""
    name = path.name
    before = os.stat(name, dir_fd=source, follow_symlinks=False)
    if before.st_dev != device or before.st_uid != os.getuid():
        raise ValueError(f"Scratch recovery found an unowned or mounted entry at {str(path)!r}.")
    if stat.S_ISLNK(before.st_mode):
        os.symlink(os.readlink(name, dir_fd=source), name, dir_fd=target)
    else:
        directory = stat.S_ISDIR(before.st_mode)
        if not directory and (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1):
            raise ValueError(
                f"Scratch recovery cannot copy a hard link or special file at {str(path)!r}.",
            )
        flags = _NOFOLLOW | os.O_RDONLY | (os.O_DIRECTORY if directory else os.O_NONBLOCK)
        with ExitStack() as opened:
            selected = os.open(name, flags, dir_fd=source)
            opened.callback(os.close, selected)
            if _revision(os.fstat(selected)) != _revision(before):
                raise ValueError(f"Scratch storage changed during recovery at {str(path)!r}.")
            if directory:
                os.mkdir(name, constants.PRIVATE_DIRECTORY_MODE, dir_fd=target)
                output = os.open(name, _NOFOLLOW | os.O_DIRECTORY | os.O_RDONLY, dir_fd=target)
                opened.callback(os.close, output)
                _copy_directory(selected, output, path)
            else:
                output = os.open(
                    name,
                    _NOFOLLOW | os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                    constants.PRIVATE_FILE_MODE,
                    dir_fd=target,
                )
                opened.callback(os.close, output)
                copy_darwin_file_data(selected, output, directory=False)
                os.fchmod(output, before.st_mode & 0o777)
                os.utime(output, ns=(before.st_atime_ns, before.st_mtime_ns))
                os.fsync(output)
    if _revision(os.stat(name, dir_fd=source, follow_symlinks=False)) != _revision(before):
        raise ValueError(f"Scratch storage changed during recovery at {str(path)!r}.")
