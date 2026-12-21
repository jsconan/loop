"""Coordinate legacy artifact imports through their owning components."""

from __future__ import annotations

from pathlib import Path

from .. import constants
from ..permissions import SQLitePermissionAudit
from ..session import SQLiteSessionStore
from ..telemetry import SQLiteTelemetryAdapter, import_legacy_operational_log
from ..utils import YAMLError, dump_yaml, load_yaml
from ..workspace import Workspace
from .paths import ApplicationPaths, WorkspacePaths

_MIGRATION_MARKER = ".central-storage-v1"
_LEGACY_PERMISSIONS_AUDIT = "permissions-audit.jsonl"


def _legacy_source(source: Path, destination: Path) -> Path | None:
    """Select a former storage file that is distinct from the current profile destination."""
    if not source.is_file():
        return None
    try:
        if source.samefile(destination):
            return None
    except FileNotFoundError:
        pass
    return source


class ApplicationMigration:
    """Import legacy artifacts for one initialized workspace.

    Args:
        workspace (Workspace): Initialized workspace whose legacy directory is inspected.
        application_paths (ApplicationPaths): Central application destinations.
        workspace_paths (WorkspacePaths): Central workspace destinations.
        busy_timeout_ms (int): Maximum milliseconds to wait for centralized database locks.

    Raises:
        ValueError: If the workspace is not initialized or the timeout is not positive.
    """

    _application_paths: ApplicationPaths
    _legacy_root: Path
    _workspace: Workspace
    _workspace_paths: WorkspacePaths
    _busy_timeout_ms: int

    def __init__(
        self,
        workspace: Workspace,
        application_paths: ApplicationPaths,
        workspace_paths: WorkspacePaths,
        *,
        busy_timeout_ms: int = constants.DEFAULT_STORAGE_SQLITE_BUSY_TIMEOUT_MS,
    ) -> None:
        if workspace.id is None:
            raise ValueError("Application migration requires an initialized workspace.")
        if busy_timeout_ms <= 0:
            raise ValueError("SQLite busy timeout must be positive.")
        self._workspace = workspace
        self._legacy_root = workspace.root / constants.APP_DIRECTORY
        self._application_paths = application_paths
        self._workspace_paths = workspace_paths
        self._busy_timeout_ms = busy_timeout_ms

    @staticmethod
    def pending_workspace_policy(
        root: Path,
        destination: Path | None,
        *,
        user_policy: Path,
    ) -> Path | None:
        """Find a checkout policy still eligible for import.

        Args:
            root (Path): Workspace checkout root.
            destination (Path | None): Central policy path, or None before registration.
            user_policy (Path): Current user policy, which is outside the import scope.

        Returns:
            Path | None: The legacy source that would be considered for import, if any.
        """
        legacy = root / constants.APP_DIRECTORY
        if (legacy / _MIGRATION_MARKER).is_file() or (
            destination is not None and destination.exists()
        ):
            return None
        return _legacy_source(legacy / constants.PERMISSIONS_FILENAME, user_policy)

    def run(self) -> None:
        """Import legacy files once and mark the source after every import succeeds."""
        marker = self._legacy_root / _MIGRATION_MARKER
        if marker.is_file():
            return
        session_source = _legacy_source(
            self._legacy_root / constants.SESSION_DATABASE_FILENAME,
            self._workspace_paths.sessions,
        )
        policy_source = self.pending_workspace_policy(
            self._workspace.root,
            None,
            user_policy=self._application_paths.user_permissions,
        )
        telemetry_source = _legacy_source(
            self._legacy_root / constants.TELEMETRY_DATABASE_FILENAME,
            self._application_paths.telemetry,
        )
        audit_source = _legacy_source(
            self._legacy_root / _LEGACY_PERMISSIONS_AUDIT,
            self._application_paths.permissions_audit,
        )
        log_source = _legacy_source(
            self._legacy_root / constants.OPERATIONAL_LOG_FILENAME,
            self._application_paths.operational_log,
        )
        if not any((session_source, policy_source, telemetry_source, audit_source, log_source)):
            return

        if session_source is not None:
            SQLiteSessionStore(
                self._workspace_paths.sessions,
                workspace_id=self._workspace.id,
            ).import_legacy(session_source)
        if policy_source is not None and not self._workspace_paths.permissions.exists():
            self._copy_policy(policy_source)
        if telemetry_source is not None:
            telemetry = SQLiteTelemetryAdapter(
                self._application_paths.telemetry,
                workspace_id=self._workspace.id,
                busy_timeout_ms=self._busy_timeout_ms,
            )
            try:
                telemetry.import_legacy(telemetry_source)
                telemetry.flush()
            finally:
                telemetry.close()
        if audit_source is not None:
            SQLitePermissionAudit(
                self._application_paths.permissions_audit,
                busy_timeout_ms=self._busy_timeout_ms,
            ).import_legacy_jsonl(audit_source, workspace_id=self._workspace.id)
        if log_source is not None:
            import_legacy_operational_log(
                log_source,
                self._application_paths.operational_log,
                workspace_id=self._workspace.id,
            )
        try:
            marker.touch(mode=constants.PRIVATE_FILE_MODE, exist_ok=True)
            marker.chmod(constants.PRIVATE_FILE_MODE)
        except OSError:
            pass

    def _copy_policy(self, source: Path) -> None:
        """Import legacy permission policy without granting centrally enrolled host services."""
        destination = self._workspace_paths.permissions
        content = source.read_bytes()
        try:
            policy = load_yaml(content.decode("utf-8"))
        except UnicodeError, YAMLError:
            # The policy loader reports the original invalid input through its recovery path.
            policy = None
        if isinstance(policy, dict) and (
            "backend_options" in policy or "command_backend_options" in policy
        ):
            policy.update(backend_options=[], command_backend_options={})
            content = dump_yaml(policy).encode("utf-8")
        destination.parent.mkdir(mode=constants.PRIVATE_DIRECTORY_MODE, parents=True, exist_ok=True)
        with destination.open("xb") as output_file:
            output_file.write(content)
        destination.chmod(constants.PRIVATE_FILE_MODE)
