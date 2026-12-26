"""Present host diagnostics through the application and permission service owners."""

import asyncio
import sqlite3
from collections.abc import Callable
from pathlib import Path

from .. import constants
from ..application import ApplicationMigration
from ..application.doctor import Diagnostic, Doctor
from ..application.paths import ApplicationPaths
from ..configuration import ConfigurationManager
from ..execution.sandbox import SandboxCommands
from ..interaction import Interaction
from ..permissions import PermissionManager, PermissionNamespaceError
from ..permissions.managed import ManagedPolicyError, ManagedPolicyStore
from ..workspace import WorkspaceRepository


def diagnose(
    paths: ApplicationPaths,
    root: Path,
    sandbox: SandboxCommands,
    dotenv_routing: frozenset[str],
    *,
    offline: bool,
    review: Callable[[], Interaction | None] | None = None,
) -> int:
    """Display readiness and offer a native repair when requested.

    Args:
        paths (ApplicationPaths): Effective application storage.
        root (Path): Current workspace root.
        sandbox (SandboxCommands): Native installation owner.
        dotenv_routing (frozenset[str]): Backend routing keys supplied by local dotenv.
        offline (bool): Skip checking the configured backend over the network.
        review (Callable[[], Interaction | None] | None): Acquire a terminal interaction when
            a repair is available. The callable returns None when a terminal is unavailable.

    Returns:
        int: Zero for a ready environment or one for an unresolved error.
    """
    manager = ConfigurationManager(
        paths.user_configuration,
        root / constants.APP_DIRECTORY / constants.APP_CONFIGURATION_FILENAME,
        dotenv_routing=dotenv_routing,
    )
    try:
        manager.load()
    except OSError, ValueError:
        manager = None
    doctor = Doctor(manager, sandbox, lambda: _permission_storage(paths, root))
    findings, health = asyncio.run(doctor.inspect_async(offline=offline))
    for item in findings:
        print(f"{item.check} [{item.state}] {item.detail}")
    ready = health.state == "ready"
    if review is not None and health.repair is not None:
        interaction = review()
        if interaction is None:
            print("Native repair requires a real terminal.")
        else:
            ready = doctor.repair(health, interaction)
    return int(
        not ready or any(item.state == "error" for item in findings if item.check != "Sandbox"),
    )


def _permission_storage(paths: ApplicationPaths, root: Path) -> Diagnostic:
    """Inspect saved policy files and administrator authority without initializing namespaces."""
    try:
        if conflict := paths.workspace_storage_conflict(root):
            return Diagnostic("Permissions", "error", conflict)
        managed = ManagedPolicyStore().load() is not None
        catalog = paths.workspace_catalog
        user_saved = PermissionManager.verify_saved_policy(
            paths.user_permissions,
            scope="user",
            identity=str(paths.data_root),
            catalog=catalog,
        )
        repository = WorkspaceRepository(catalog)
        workspace_id = next(
            (
                identity
                for identity, path in repository.maintenance_locations(selected_root=root)
                if path == root
            ),
            None,
        )
        central_policy = (
            paths.for_workspace(workspace_id, root).permissions
            if workspace_id is not None
            else None
        )
        workspace_saved = central_policy is not None and PermissionManager.verify_saved_policy(
            central_policy,
            scope="workspace",
            identity=workspace_id,
            catalog=catalog,
        )
        if not workspace_saved:
            legacy_policy = ApplicationMigration.pending_workspace_policy(
                root,
                central_policy,
                user_policy=paths.user_permissions,
            )
            if legacy_policy is not None:
                workspace_saved = PermissionManager.verify_saved_policy(
                    legacy_policy,
                    scope="workspace",
                    identity=workspace_id,
                    catalog=catalog,
                )
    except ManagedPolicyError:
        return Diagnostic(
            "Permissions",
            "error",
            "Administrator policy needs administrator review.",
        )
    except PermissionNamespaceError as error:
        return Diagnostic(
            "Permissions",
            "error",
            f"{error.message} Inspect {error.path!r} before restarting.",
        )
    except OSError, ValueError, sqlite3.Error:
        return Diagnostic(
            "Permissions",
            "error",
            "Saved permissions cannot be verified. Check policy storage.",
        )
    detail = (
        "Saved policy is valid."
        if user_saved and workspace_saved
        else "Missing user or workspace policy files will use built-in defaults at startup."
    )
    if managed:
        detail += " Administrator policy is valid."
    return Diagnostic("Permissions", "ready", detail)
