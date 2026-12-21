"""Resolve immutable application and workspace storage paths."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from os.path import samestat
from pathlib import Path

from platformdirs import PlatformDirs

from .. import constants


def contains_directory(root: Path, path: Path) -> bool:
    """Recognize containment by path spelling or existing directory identity.

    Args:
        root (Path): Possible containing directory.
        path (Path): Directory to test.

    Returns:
        bool: Whether the root is itself the path or one of its ancestors.

    Raises:
        OSError: An existing path's identity could not be inspected.
    """
    if path.is_relative_to(root):
        return True
    try:
        identity = root.stat()
    except FileNotFoundError:
        return False
    for candidate in (path, *path.parents):
        try:
            if samestat(identity, candidate.stat()):
                return True
        except FileNotFoundError:
            continue
    return False


@dataclass(frozen=True, slots=True)
class WorkspacePaths:
    """Describe storage belonging to one initialized workspace.

    Args:
        data (Path): UUID-scoped durable workspace data directory.
        configuration (Path): Project-local sparse configuration override.
        sessions (Path): Central session database.
        permissions (Path): Central permission policy.
        scratch_roots (tuple[Path, ...]): Eligible private namespaces, with compact paths first.
    """

    data: Path
    configuration: Path
    sessions: Path
    permissions: Path
    scratch_roots: tuple[Path, ...]


@dataclass(frozen=True, slots=True)
class ApplicationPaths:
    """Describe immutable platform-native application storage.

    Capture the home scratch namespace and default profile roots with the resolved paths.

    Args:
        configuration_root (Path): User-editable configuration directory.
        data_root (Path): Durable application data directory.
        state_root (Path): Operational application state directory.
    """

    configuration_root: Path
    data_root: Path
    state_root: Path
    session_scratch: Path = field(init=False, repr=False)
    default_profile_roots: frozenset[Path] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        for name in ("configuration_root", "data_root", "state_root"):
            path = Path(getattr(self, name)).expanduser()
            if not path.is_absolute():
                raise ValueError(f"Application {name.removesuffix('_root')} root must be absolute.")
            object.__setattr__(self, name, path.resolve())
        object.__setattr__(
            self,
            "session_scratch",
            Path.home().resolve() / f".{constants.APP_NAME}-scratch",
        )
        roots = {self.configuration_root, self.data_root, self.state_root}
        object.__setattr__(
            self,
            "default_profile_roots",
            frozenset(roots.intersection(self.default_roots())),
        )

    @classmethod
    def discover(cls, environment: Mapping[str, str] | None = None) -> ApplicationPaths:
        """Discover paths from explicit overrides and platform conventions.

        Args:
            environment (Mapping[str, str] | None): Environment source. Defaults to
                :data:`os.environ`.

        Returns:
            ApplicationPaths: Validated immutable application paths.

        Raises:
            ValueError: If an explicit override is relative.
        """
        values = os.environ if environment is None else environment
        config, data, state = cls.default_roots()
        return cls(
            cls._root(values, "LOOP_CONFIG_HOME", config),
            cls._root(values, "LOOP_DATA_HOME", data),
            cls._root(values, "LOOP_STATE_HOME", state),
        )

    @staticmethod
    def default_roots() -> tuple[Path, Path, Path]:
        """Return the native default profile locations before resolving aliases.

        Returns:
            tuple[Path, Path, Path]: Configuration, data, and state directories.
        """
        directories = PlatformDirs(constants.APP_NAME, appauthor=False, roaming=False)
        return directories.user_config_path, directories.user_data_path, directories.user_state_path

    @staticmethod
    def _root(environment: Mapping[str, str], variable: str, default: Path) -> Path:
        """Return one absolute environment override or its platform default."""
        value = environment.get(variable)
        if value is None or not value.strip():
            return Path(default)
        path = Path(value).expanduser()
        if not path.is_absolute():
            raise ValueError(f"{variable} must be an absolute path.")
        return path

    @property
    def user_configuration(self) -> Path:
        """Return the user configuration file.

        Returns:
            Path: Complete user configuration file.
        """
        return self.configuration_root / constants.APP_CONFIGURATION_FILENAME

    @property
    def user_permissions(self) -> Path:
        """Return the user-wide remembered-permission policy path.

        Returns:
            Path: User-owned YAML policy applied in every workspace.
        """
        return self.configuration_root / constants.PERMISSIONS_FILENAME

    @property
    def workspace_catalog(self) -> Path:
        """Return the workspace registry database.

        Returns:
            Path: Workspace registry database.
        """
        return self.data_root / constants.WORKSPACE_DATABASE_FILENAME

    @property
    def telemetry(self) -> Path:
        """Return the telemetry database.

        Returns:
            Path: Global telemetry database.
        """
        return self.state_root / constants.TELEMETRY_DATABASE_FILENAME

    @property
    def permissions_audit(self) -> Path:
        """Return the permission audit database.

        Returns:
            Path: Global permission audit database.
        """
        return self.state_root / constants.PERMISSIONS_AUDIT_FILENAME

    @property
    def operational_log(self) -> Path:
        """Return the operational log.

        Returns:
            Path: Global operational log.
        """
        return self.state_root / constants.OPERATIONAL_LOG_FILENAME

    @property
    def scratch_namespaces(self) -> tuple[Path, ...]:
        """List the profile's supported external session scratch namespaces.

        Returns:
            tuple[Path, ...]: Account and profile-specific scratch roots before workspace filtering.
        """
        return (self.session_scratch, self.data_root / "scratch")

    def workspace_storage_conflict(self, root: Path) -> str | None:
        """Check whether a checkout is disjoint from protected profile storage.

        Args:
            root (Path): Canonical workspace root.

        Returns:
            str | None: The conflicting path and remediation, if there is an overlap.
        """
        for storage in (
            self.configuration_root,
            self.data_root,
            self.state_root,
            self.session_scratch,
        ):
            if contains_directory(root, storage) or contains_directory(storage, root):
                return (
                    f"The workspace overlaps protected Loop storage at {str(storage)!r}. "
                    "Move the profile storage outside the checkout or select a disjoint workspace."
                )
        return None

    def for_workspace(self, workspace_id: str, root: Path | str) -> WorkspacePaths:
        """Derive immutable storage paths for an initialized workspace.

        Args:
            workspace_id (str): Durable identifier used as one safe path segment.
            root (Path | str): Canonical workspace root containing local overrides.

        Returns:
            WorkspacePaths: Paths owned by the identified workspace.

        Raises:
            ValueError: The identifier is invalid or no safe scratch namespace is available.
        """
        if not workspace_id or Path(workspace_id).name != workspace_id:
            raise ValueError("Workspace identifier must be a non-empty path segment.")
        checkout = Path(root).resolve()
        eligible = (
            scratch
            for scratch in self.scratch_namespaces
            if not contains_directory(checkout, scratch)
            and not contains_directory(scratch, checkout)
        )
        scratch_roots = tuple(
            sorted(eligible, key=lambda path: any(character.isspace() for character in str(path))),
        )
        if not scratch_roots:
            raise ValueError("Session scratch requires a private path outside the workspace.")
        data = self.data_root / "workspaces" / workspace_id
        return WorkspacePaths(
            data=data,
            configuration=checkout / constants.APP_DIRECTORY / constants.APP_CONFIGURATION_FILENAME,
            sessions=data / constants.SESSION_DATABASE_FILENAME,
            permissions=data / constants.PERMISSIONS_FILENAME,
            scratch_roots=scratch_roots,
        )
