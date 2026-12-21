"""Run the interactive loop application composition root."""

import asyncio
import logging
import os
import sys
from contextlib import ExitStack
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from . import constants
from .application import (
    ApplicationMigration,
    ApplicationPaths,
    ApplicationRuntime,
    RuntimeRollbackError,
)
from .application.maintenance import ApplicationMaintenanceRequested, application_lease
from .cli import run_maintenance
from .configuration import ConfigurationManager
from .errors import Problem, log_problem
from .interaction import ConsoleInteraction
from .permissions import PermissionNamespaceError
from .telemetry import set_telemetry
from .utils import ShutdownRequested, has_running_event_loop, register_shutdown_signals
from .workspace import (
    Workspace,
    WorkspaceRepository,
    WorkspaceSwitchRequested,
)

_LOGGER = logging.getLogger(__name__)
_BACKEND_ROUTING_ENVIRONMENT = (
    "BASE_URL",
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_CUSTOM_HEADERS",
    "OPENAI_ORG_ID",
    "OPENAI_PROJECT_ID",
    "HOME",
    "LOOP_CONFIG_HOME",
    "XDG_CONFIG_HOME",
    "ALL_PROXY",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "all_proxy",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "SSLKEYLOGFILE",
)


def _load_dotenv_routing() -> frozenset[str]:
    """Load existing dotenv settings and remember any file-supplied backend routing."""
    inherited = {name: os.environ.get(name) for name in _BACKEND_ROUTING_ENVIRONMENT}
    load_dotenv(find_dotenv(usecwd=True))
    return frozenset(name for name, value in inherited.items() if os.environ.get(name) != value)


def run_application() -> None:
    """Run the interactive application or an explicit host command.

    Raises:
        RuntimeError: If called while another event loop is running in this thread.
        SystemExit: With the exit status of an explicit host command or failed application run.
    """
    if has_running_event_loop():
        raise RuntimeError(
            "CLI run_application() cannot run inside an event loop; "
            "await run_application_async() instead.",
        )
    if len(sys.argv) > 1:
        raise SystemExit(run_maintenance(sys.argv[1:], _load_dotenv_routing))
    launch_environment = os.environ.copy()
    try:
        exit_code = asyncio.run(run_application_async())
    except ApplicationMaintenanceRequested as request:
        # Host maintenance inherits the original launch environment.
        for name in os.environ.keys() - launch_environment.keys():
            del os.environ[name]
        os.environ.update(launch_environment)
        raise SystemExit(
            run_maintenance(
                request.arguments,
                _load_dotenv_routing,
                selection=(request.paths, request.root),
            ),
        ) from None
    if exit_code:
        raise SystemExit(exit_code)


async def run_application_async() -> int:  # pylint: disable=too-many-branches
    """Compose, run, and release each workspace runtime before its event loop closes.

    Returns:
        int: Zero after a normal exit, or one if an active maintenance lease or fatal
            application failure prevented normal operation.

    Raises:
        ApplicationMaintenanceRequested: After closing the runtime and releasing the lease.
        RuntimeError: If conversation execution has not settled before runtime cleanup.
        TimeoutError: If telemetry cannot flush within its configured shutdown timeout.
        BaseException: The first owned-resource cleanup failure after every resource is tried.
        asyncio.CancelledError: After owned resource cleanup settles following cancellation.
    """
    interaction = None
    runtime = None
    lease = ExitStack()
    try:
        try:
            lease.enter_context(application_lease())
        except BlockingIOError:
            print("Loop maintenance is active. Retry after it completes.", file=sys.stderr)
            return 1
        dotenv_routing = _load_dotenv_routing()
        paths = ApplicationPaths.discover()
        workspace = Workspace.discover(Path.cwd())
        interaction = ConsoleInteraction()
        _check_workspace_storage(paths, workspace.root)
        repository = WorkspaceRepository(paths.workspace_catalog)
        workspace = repository.initialize(workspace)
        register_shutdown_signals()
        interaction.info(f"Hello from {constants.APP_NAME}!")
        while True:
            if runtime is None:
                runtime = await _build_runtime_async(
                    workspace,
                    paths,
                    repository,
                    interaction,
                    dotenv_routing,
                )
            try:
                await runtime.run_async()
            except WorkspaceSwitchRequested as request:
                previous = workspace
                try:
                    await runtime.close_async()
                    runtime = None
                    workspace = request.workspace
                    try:
                        _check_workspace_storage(paths, workspace.root)
                        runtime = await _build_runtime_async(
                            workspace,
                            paths,
                            repository,
                            interaction,
                            dotenv_routing,
                        )
                    except ShutdownRequested, RuntimeRollbackError:
                        raise
                    except Exception as error:  # noqa: BLE001  # pylint: disable=broad-except
                        workspace = previous
                        interaction.warning(
                            f"Workspace switch failed ({type(error).__name__}); restored "
                            f"workspace {previous.id}.",
                        )
                        runtime = await _build_runtime_async(
                            workspace,
                            paths,
                            repository,
                            interaction,
                            dotenv_routing,
                        )
                finally:
                    request.complete()
                continue
            break
    except ApplicationMaintenanceRequested:
        raise
    except EOFError, KeyboardInterrupt, ShutdownRequested:
        if runtime is not None:
            runtime.stop()
        if interaction is not None:
            interaction.info(f"\nStopping {constants.APP_NAME}. Goodbye!")
    except PermissionNamespaceError as error:
        problem = Problem.from_exception(
            error,
            code="permission.policy_recovery_required",
            title="Permission policy recovery required",
            severity="fatal",
            operation="startup",
        )
        log_problem(_LOGGER, problem, error)
        if interaction is not None:
            interaction.report(problem)
        return 1
    except Exception as error:  # noqa: BLE001  # pylint: disable=broad-except
        problem = Problem(
            code="internal.unexpected",
            title="Unexpected application error",
            detail="The application encountered an unexpected error and must stop.",
            severity="fatal",
            operation="main",
        )
        log_problem(_LOGGER, problem, error)
        if interaction is not None:
            interaction.report(problem)
        return 1
    finally:
        try:
            if runtime is not None:
                await runtime.close_async()
            else:
                set_telemetry(None)
        finally:
            lease.close()
    return 0


def _check_workspace_storage(paths: ApplicationPaths, root: Path) -> None:
    """Reject an overlapping workspace before runtime configuration or migration."""
    if conflict := paths.workspace_storage_conflict(root):
        raise PermissionNamespaceError(root, conflict)


async def _build_runtime_async(
    workspace: Workspace,
    paths: ApplicationPaths,
    repository: WorkspaceRepository,
    interaction: ConsoleInteraction,
    dotenv_routing: frozenset[str],
) -> ApplicationRuntime:
    """Build every workspace-owned service for one resolved identity."""
    workspace_paths = paths.for_workspace(workspace.id, workspace.root)
    configuration = ConfigurationManager(
        paths.user_configuration,
        workspace_paths.configuration,
        dotenv_routing=dotenv_routing,
    )
    settings = await configuration.load_interactively_async(interaction)
    ApplicationMigration(
        workspace,
        paths,
        workspace_paths,
        busy_timeout_ms=settings.telemetry.sqlite_busy_timeout_ms,
    ).run()
    return await ApplicationRuntime.create_interactively_async(
        workspace,
        paths,
        workspace_paths,
        settings,
        configuration,
        repository,
        interaction,
    )


if __name__ == "__main__":
    run_application()
