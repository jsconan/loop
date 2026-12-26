"""Plan explicit application storage maintenance against verified local ownership."""

import errno
import fcntl
import os
import pwd
import shutil
import sqlite3
import stat
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import UUID

from .. import constants
from ..configuration import ConfigurationManager
from ..execution.sandbox import find_host_mount_within
from ..permissions import PermissionManager, SQLitePermissionAudit
from ..session import SQLiteSessionStore
from ..session.store import WorkingDirectoryBinding
from ..telemetry import SQLiteTelemetryAdapter
from ..utils import (
    PathIdentityChangedError,
    filesystem_uuid,
    open_private_directory,
    open_selected_parent,
    walk_tree,
)
from ..workspace import WorkspaceRepository
from .paths import ApplicationPaths, contains_directory

_SQLITE_FILES = ("", "-wal", "-shm", "-journal")
_MAX_STATUS_ENTRIES = 100_000


class ApplicationMaintenanceRequested(Exception):
    """Request offline maintenance after the launcher closes the current runtime.

    Args:
        arguments (tuple[str, ...]): Validated maintenance CLI arguments.
        paths (ApplicationPaths): Effective profile from the running application.
        root (Path): Active workspace root, which may differ from the launch directory.
    """

    arguments: tuple[str, ...]
    paths: ApplicationPaths
    root: Path

    def __init__(self, arguments: tuple[str, ...], paths: ApplicationPaths, root: Path) -> None:
        super().__init__("Application maintenance requested")
        self.arguments = arguments
        self.paths = paths
        self.root = root


@contextmanager
def application_lease(*, exclusive: bool = False) -> Generator[None]:
    """Keep cooperating Loop sessions and offline maintenance from overlapping.

    Lock the account home directory's inode so different storage overrides share one lease
    and no lock file survives a purge. The kernel releases the lease when the process exits.

    Args:
        exclusive (bool): Require immediate exclusive access for offline changes.

    Yields:
        None: Control while the account lease is held.

    Raises:
        BlockingIOError: A conflicting Loop process is active.
        OSError: The account lease cannot be opened.
    """
    home = Path(pwd.getpwuid(os.getuid()).pw_dir).resolve(strict=True)
    descriptor = os.open(home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        fcntl.flock(descriptor, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        yield
    finally:
        os.close(descriptor)


@dataclass(frozen=True, slots=True)
class _Entry:
    """Pin one storage entry and its containing directory before review."""

    path: Path
    parent_identity: tuple[int, int]
    identity: tuple[int, int]
    directory: bool
    empty_only: bool = False

    @classmethod
    def capture(
        cls,
        path: Path,
        *,
        directory: bool = False,
        empty_only: bool = False,
    ) -> _Entry | None:
        """Bind an owned file or directory, refusing aliases and unexpected types."""
        try:
            with open_selected_parent(path) as parent:
                details = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
                base = os.fstat(parent)
        except FileNotFoundError:
            return None
        directory = directory or empty_only
        expected = stat.S_ISDIR if directory else stat.S_ISREG
        if (
            details.st_uid != os.getuid()
            or not expected(details.st_mode)
            or (not directory and details.st_nlink != 1)
        ):
            raise ValueError(f"Unverified Loop storage entry at {path}.")
        return cls(
            path,
            (base.st_dev, base.st_ino),
            (details.st_dev, details.st_ino),
            directory,
            empty_only,
        )

    def revalidate(self) -> None:
        """Check that the reviewed entry still names the same application-owned object."""
        if self.capture(self.path, directory=self.directory, empty_only=self.empty_only) != self:
            raise ValueError(f"Storage changed after review at {self.path}.")

    def remove(self) -> None:
        """Revalidate the reviewed entry before deleting it without following aliases."""
        with open_selected_parent(self.path, self.parent_identity) as parent:
            details = os.stat(self.path.name, dir_fd=parent, follow_symlinks=False)
            expected = stat.S_ISDIR if self.directory else stat.S_ISREG
            if (
                (details.st_dev, details.st_ino) != self.identity
                or details.st_uid != os.getuid()
                or not expected(details.st_mode)
                or (not self.directory and details.st_nlink != 1)
            ):
                raise ValueError(f"Storage changed after review at {self.path}.")
            if self.empty_only:
                try:
                    os.rmdir(self.path.name, dir_fd=parent)
                except OSError as error:
                    if error.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                        raise
            elif self.directory:
                mounted = find_host_mount_within(self.path)
                if mounted is not None:
                    raise ValueError(f"Loop cleanup cannot cross a filesystem mount at {mounted}.")
                self.revalidate()
                shutil.rmtree(self.path.name, dir_fd=parent)
            else:
                os.unlink(self.path.name, dir_fd=parent)


def _family(path: Path, *suffixes: str) -> Iterable[Path]:
    """Select the fixed names associated with an application storage file."""
    return (path.with_name(path.name + suffix) for suffix in suffixes)


def _empty_containers(paths: set[Path]) -> Generator[_Entry | None]:
    """Select containers for pruning with children before parents."""
    for path in sorted(paths, key=lambda path: (-len(path.parts), path)):
        yield _Entry.capture(path, empty_only=True)


type _Capture = Callable[..., _Entry | None]


def _settings(path: Path, capture: _Capture) -> Generator[_Entry | None]:
    """Select settings, locks, recovery backups, and interrupted writes."""
    yield capture(path)
    yield capture(path.with_name("." + path.name + ".lock"))
    yield from map(capture, ConfigurationManager.staged_write_paths(path))
    for backup in sorted(path.parent.glob(f".{path.name}.backup-*")):
        yield capture(backup, directory=True)


def _policies(path: Path, capture: _Capture) -> Generator[_Entry | None]:
    """Select remembered permissions and the policy owner's companion files."""
    yield from map(capture, _family(path, "", ".lock", ".tmp", ".reset-pending"))
    yield from map(capture, sorted(path.parent.glob(f"{path.name}.*.bak")))


def _logs(path: Path, capture: _Capture) -> Generator[_Entry | None]:
    """Select an active operational log and its numbered archives."""
    yield from map(capture, _family(path, "", ".lock"))
    for sibling in sorted(path.parent.glob(f"{path.name}.*")):
        if sibling.suffix[1:].isascii() and sibling.suffix[1:].isdecimal():
            yield capture(sibling)


def _workspace_data(paths: ApplicationPaths, identity: str) -> Path:
    """Derive a registry-owned directory from a canonical workspace identifier."""
    if str(UUID(identity)) != identity:
        raise ValueError("Unverified workspace identity in the Loop registry.")
    return paths.data_root / "workspaces" / identity


def _scratch(
    store: SQLiteSessionStore,
    roots: tuple[Path, ...],
    warnings: list[str] | None,
    known: set[Path],
) -> Generator[_Entry]:
    """Select only externally stored working generations with a verified durable binding."""
    for _, binding in store.working_directory_bindings(include_recovery_sources=True):
        path = Path(binding.generation)
        if not path.is_absolute():
            continue
        try:
            if binding.external_root(roots) is None:
                raise ValueError("An external session storage binding falls outside Loop scratch.")
            known.add(path.parent)
            generation = _Entry.capture(path.parent, empty_only=True)
            if generation is None:
                continue
            directory = _Entry.capture(path, directory=True)
            if directory is not None:
                with open_private_directory(path) as descriptor:
                    details = os.fstat(descriptor)
                    if (
                        directory.identity != (details.st_dev, details.st_ino)
                        or directory.parent_identity != generation.identity
                        or not binding.matches(
                            details.st_dev,
                            details.st_ino,
                            filesystem_uuid(descriptor),
                        )
                    ):
                        raise ValueError(f"Session storage identity changed at {str(path)!r}.")
        except (OSError, ValueError) as error:
            if warnings is None:
                raise
            warnings.append(str(error))
            continue
        if directory is not None:
            yield directory
        yield generation


def _report_unregistered_scratch(
    roots: tuple[Path, ...],
    known: set[Path],
    warnings: list[str],
) -> None:
    """Identify scratch excluded from user totals without granting removal authority."""
    for root in dict.fromkeys(roots):
        limited = False
        count = 0
        try:
            with (
                open_private_directory(root, readable=True) as descriptor,
                os.scandir(descriptor) as entries,
            ):
                for index, entry in enumerate(entries):
                    if index == _MAX_STATUS_ENTRIES:
                        limited = True
                        break
                    generation = root / entry.name
                    if (
                        generation not in known
                        and WorkingDirectoryBinding.namespace_for(generation / "files", (root,))
                        is not None
                        and entry.is_dir(follow_symlinks=False)
                    ):
                        count += 1
        except FileNotFoundError:
            continue
        except OSError, ValueError:
            warnings.append(f"Could not inspect scratch namespace {str(root)!r}.")
            continue
        if count:
            qualifier = "at least " if limited else ""
            warnings.append(
                f"Excluded {qualifier}{count:,} scratch generation(s) without a binding in the "
                f"selected profile at {str(root)!r}.",
            )
        if limited:
            warnings.append(
                f"Scratch inventory stopped after {_MAX_STATUS_ENTRIES:,} "
                f"entries at {str(root)!r}.",
            )


@dataclass(frozen=True, slots=True)
class StoragePlan:
    """Describe data selected by an offline cleanup or reset.

    Args:
        entries (tuple[_Entry, ...]): Existing Loop-owned targets in application cleanup order.
        workspace_ids (tuple[str, ...]): Workspace registry entries to purge after owned storage.
        repository (WorkspaceRepository): Owner of the workspace registry.
        shared_databases (tuple[tuple[_Entry, Callable[[Path, str], None]], ...]): Verified shared
            databases and the owners that can remove records by workspace identity.
        catalog (_Entry | None): The registry whose identities selected the cleanup targets.
        policy_registrations (tuple[tuple[str, str, Path], ...]): Scope, identity and policy
            path for enrollments to clear after a reset that retains the catalog.
    """

    entries: tuple[_Entry, ...]
    workspace_ids: tuple[str, ...]
    repository: WorkspaceRepository
    shared_databases: tuple[tuple[_Entry, Callable[[Path, str], None]], ...] = ()
    catalog: _Entry | None = None
    policy_registrations: tuple[tuple[Literal["workspace", "user"], str, Path], ...] = ()

    @classmethod
    def build(
        cls,
        paths: ApplicationPaths,
        root: Path,
        *,
        scope: Literal["workspace", "user"],
        purge: bool,
    ) -> StoragePlan:
        """Collect supported targets without creating Loop state.

        Args:
            paths (ApplicationPaths): Effective application storage.
            root (Path): Discovered checkout to select when the scope is workspace.
            scope (str): Current workspace or current user's configured storage locations.
            purge (bool): Include sessions, scratch, and workspace registrations.

        Returns:
            StoragePlan: An identity-bound selection suitable for preview and cleanup.
        """
        return cls._build(paths, root, scope=scope, purge=purge)

    @classmethod
    def report_usage(
        cls,
        paths: ApplicationPaths,
        root: Path,
        *,
        scope: Literal["workspace", "user"],
    ) -> tuple[int, bool, tuple[str, ...]]:
        """Report observed storage and explain excluded entries without authorizing removal.

        Args:
            paths (ApplicationPaths): Effective application storage.
            root (Path): Discovered checkout for workspace scope.
            scope (str): Current workspace or user's configured storage locations.

        Returns:
            tuple[int, bool, tuple[str, ...]]: Observed bytes, completeness, and warnings.
        """
        warnings: list[str] = []
        try:
            inventory = cls._build(paths, root, scope=scope, purge=True, warnings=warnings)
        except PathIdentityChangedError:
            warnings.append("A storage path changed during inspection.")
            return 0, False, tuple(warnings)
        except (OSError, ValueError) as error:
            warnings.append(f"Could not inspect selected storage ({type(error).__name__}).")
            return 0, False, tuple(warnings)
        size, complete = inventory.usage()
        return size, complete and not warnings, tuple(warnings)

    @classmethod
    def _build(
        cls,
        paths: ApplicationPaths,
        root: Path,
        *,
        scope: Literal["workspace", "user"],
        purge: bool,
        warnings: list[str] | None = None,
    ) -> StoragePlan:
        """Collect targets, permitting exclusions only for an inventory that cannot be applied."""

        def capture(path: Path, *, directory: bool = False) -> _Entry | None:
            """Exclude an invalid entry from status while keeping parent verification strict."""
            try:
                return _Entry.capture(path, directory=directory)
            except ValueError:
                if warnings is None:
                    raise
                warnings.append(f"Could not verify Loop storage at {str(path)!r}.")
                return None

        catalog = capture(paths.workspace_catalog)
        repository = WorkspaceRepository(paths.workspace_catalog)
        selected_root = root if scope == "workspace" else None
        try:
            locations = (
                repository.maintenance_locations(selected_root=selected_root)
                if catalog is not None
                else ()
            )
        except sqlite3.Error:
            if warnings is None:
                raise
            warnings.append(
                f"Could not inspect workspace registrations in {str(paths.workspace_catalog)!r}.",
            )
            locations = ()
        protected = {root, *(location for _, location in locations if location is not None)}
        selected_ids = {
            identity for identity, location in locations if scope == "user" or location == root
        }
        selected_roots = {
            location
            for identity, location in locations
            if identity in selected_ids and location is not None
        }
        if scope == "workspace":
            selected_roots.add(root)
        candidates = []
        containers: set[Path] = set()
        policy_registrations: list[tuple[Literal["workspace", "user"], str, Path]] = []
        scratch_roots = paths.scratch_namespaces
        known_scratch: set[Path] = set()
        for identity in sorted(selected_ids):
            directory = _workspace_data(paths, identity)
            if purge:
                target = capture(directory, directory=True)
                if target is not None:
                    sessions = directory / constants.SESSION_DATABASE_FILENAME
                    if capture(sessions) is not None:
                        store = SQLiteSessionStore(sessions, workspace_id=identity)
                        try:
                            candidates.extend(
                                _scratch(store, scratch_roots, warnings, known_scratch),
                            )
                        except sqlite3.Error:
                            if warnings is None:
                                raise
                            warnings.append(
                                f"Could not inspect session bindings in {str(sessions)!r}.",
                            )
                    candidates.append(target)
            else:
                policy = directory / constants.PERMISSIONS_FILENAME
                candidates.extend(_policies(policy, capture))
                policy_registrations.append(("workspace", identity, policy))

        profile_roots = {paths.configuration_root, paths.data_root, paths.state_root}
        for location in sorted(selected_roots):
            local = location / constants.APP_DIRECTORY
            if local != paths.configuration_root:
                candidates.extend(_settings(local / constants.APP_CONFIGURATION_FILENAME, capture))
                candidates.extend(_policies(local / constants.PERMISSIONS_FILENAME, capture))
            if purge:
                candidates.extend(_legacy_data(local, paths, capture))
                if warnings is None and local not in profile_roots:
                    containers.add(local)
        if scope == "user":
            candidates.extend(_settings(paths.user_configuration, capture))
            candidates.extend(_policies(paths.user_permissions, capture))
            if purge:
                workspace_data = paths.data_root / "workspaces"
                if capture(workspace_data, directory=True) is not None:
                    candidates.extend(
                        capture(staging, directory=True)
                        for staging in repository.staged_rekey_paths(workspace_data)
                    )
                candidates.extend(_logs(paths.operational_log, capture))
                for database in (paths.telemetry, paths.permissions_audit):
                    candidates.extend(map(capture, _family(database, *_SQLITE_FILES)))
                for staging in sorted(
                    paths.state_root.glob(
                        constants.TEMPORARY_DIRECTORY_PREFIX + "artifacts-*",
                    ),
                ):
                    candidates.append(capture(staging, directory=True))
                if warnings is None:
                    containers.add(workspace_data)
                    containers.update(scratch_roots, paths.default_profile_roots)
            elif catalog is not None:
                policy_registrations.append(("user", str(paths.data_root), paths.user_permissions))
            if warnings is not None:
                _report_unregistered_scratch(scratch_roots, known_scratch, warnings)
        # Scratch generations are pruned alongside their contents while the binding still exists.
        # Retain the workspace registry until its independent project folders have been pruned.
        catalog_containers = containers.intersection(paths.workspace_catalog.parents)
        candidates.extend(_empty_containers(containers - catalog_containers))
        if scope == "user" and purge:
            candidates.extend((capture(repository.rekey_lock_path), catalog))
            candidates.extend(map(capture, _family(paths.workspace_catalog, *_SQLITE_FILES[1:])))
        candidates.extend(_empty_containers(catalog_containers))
        targets = tuple(
            _protect_checkouts(
                dict.fromkeys(entry for entry in candidates if entry is not None),
                sorted(protected),
                warnings,
            ),
        )
        trees = {entry.path for entry in targets if entry.directory and not entry.empty_only}
        targets = tuple(entry for entry in targets if trees.isdisjoint(entry.path.parents))
        workspace_ids = tuple(sorted(selected_ids)) if purge and scope == "workspace" else ()
        shared_databases = ()
        if workspace_ids and warnings is None:
            shared_databases = tuple(
                (entry, prune)
                for path, prune in (
                    (paths.permissions_audit, SQLitePermissionAudit.purge_workspace),
                    (paths.telemetry, SQLiteTelemetryAdapter.purge_workspace),
                )
                if (entry := _Entry.capture(path)) is not None
            )
        return cls(
            targets,
            workspace_ids,
            repository,
            shared_databases,
            catalog,
            tuple(policy_registrations),
        )

    def remove(self, progress: Callable[[str], None] | None = None) -> None:
        """Apply the reviewed selection, leaving failed or changed targets for review.

        Args:
            progress (Callable[[str], None] | None): Receive the current operation before it
                starts, or omit to apply the plan without progress messages.
        """
        if self.catalog is not None:
            self.catalog.revalidate()
        for index, entry in enumerate(self.entries, 1):
            if progress is not None:
                progress(f"Removing storage {index}/{len(self.entries)} {str(entry.path)!r}")
            entry.remove()
        if self.catalog is not None and self.policy_registrations:
            if progress is not None:
                progress("Clearing the selected permission registrations")
            self.catalog.revalidate()
            PermissionManager.clear_saved_policy_registrations(
                self.catalog.path,
                self.policy_registrations,
            )
        for identity in self.workspace_ids:
            for entry, prune in self.shared_databases:
                if progress is not None:
                    progress(f"Removing workspace records from {str(entry.path)!r}")
                entry.revalidate()
                prune(entry.path, identity)
            if progress is not None:
                progress("Removing the workspace registration")
            self.repository.purge(identity)

    def usage(self) -> tuple[int, bool]:
        """Estimate allocated bytes, skipping entries that can no longer be verified.

        Returns:
            tuple[int, bool]: Observed allocated bytes and whether the bounded scan completed.
        """
        visited: set[tuple[int, int]] = set()
        size = 0
        complete = True
        scanned = 0
        for entry in self.entries:
            try:
                entry.revalidate()
                with closing(walk_tree(entry.path)) as tree:
                    for path in (entry.path,) if entry.empty_only else tree:
                        if scanned == _MAX_STATUS_ENTRIES:
                            return size, False
                        scanned += 1
                        details = path.lstat()
                        identity = details.st_dev, details.st_ino
                        if identity in visited:
                            continue
                        visited.add(identity)
                        size += details.st_blocks * 512
            except OSError, ValueError, PathIdentityChangedError:
                complete = False
        return size, complete


def _protect_checkouts(
    entries: Iterable[_Entry],
    roots: Sequence[Path],
    warnings: list[str] | None,
) -> Generator[_Entry]:
    """Keep directory removal outside the current and registered checkouts."""
    for entry in entries:
        if entry.directory:
            checkout = next(
                (root for root in roots if contains_directory(entry.path, root)),
                None,
            )
            if checkout is not None:
                if entry.empty_only:
                    continue
                detail = f"Loop storage {str(entry.path)!r} contains workspace {str(checkout)!r}."
                if warnings is None:
                    raise ValueError(detail)
                warnings.append(detail)
                continue
        yield entry


def _legacy_data(
    root: Path,
    paths: ApplicationPaths,
    capture: _Capture,
) -> Generator[_Entry | None]:
    """Select legacy workspace files while leaving current profile data to its owners."""
    sessions = root / constants.SESSION_DATABASE_FILENAME
    yield from map(capture, _family(sessions, *_SQLITE_FILES))
    for shared in (paths.workspace_catalog, paths.telemetry, paths.permissions_audit):
        if shared.parent != root:
            yield from map(capture, _family(root / shared.name, *_SQLITE_FILES))
    for name in (".central-storage-v1", "permissions-audit.jsonl"):
        yield capture(root / name)
    if paths.operational_log.parent != root:
        yield from _logs(root / paths.operational_log.name, capture)
