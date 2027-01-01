"""Compose and manage one configured application runtime."""

from __future__ import annotations

import asyncio
import inspect
import logging
import sqlite3
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Self

from ..backend import OpenAIBackend
from ..configuration import (
    CONFIG_ALLOW_DIRECT_HOST_EXECUTION_PATH,
    CONFIG_COMPACT_CHOICES_PATH,
    CONFIG_YOLO_PATH,
    ApplicationSettings,
    ConfigurationCommands,
    ConfigurationManager,
)
from ..conversation import ConversationCommands, ConversationRecoveryCommands, SessionController
from ..conversation.interaction import ApprovalInteraction
from ..errors import Problem, log_problem
from ..execution import CommandActivityEvent, CommandExecutionService
from ..execution.sandbox import SandboxCommands
from ..instructions import InstructionsManager
from ..interaction import AsyncInteractionInput, ConsoleInteraction, Interaction
from ..loop import Loop
from ..permissions import (
    PermissionLoadFailure,
    PermissionManager,
    PermissionNamespaceError,
    PermissionPresetError,
    SQLitePermissionAudit,
)
from ..session import SessionManager, SQLiteSessionStore
from ..telemetry import (
    SQLiteTelemetryAdapter,
    Telemetry,
    TelemetryClosedError,
    TelemetryRecord,
    configure_operational_logging,
    get_telemetry,
    set_telemetry,
    telemetry_activity,
)
from ..telemetry.logging import SafeRotatingFileHandler
from ..tooling import ToolRuntimeSettings
from ..tools import create_default_tool_registry
from ..utils import run_in_worker_async
from ..workspace import Workspace, WorkspaceCommands, WorkspaceRepository
from .benchmark import BenchmarkCommands
from .commands import ApplicationCommands
from .doctor import Doctor, permission_diagnostic
from .paths import ApplicationPaths, WorkspacePaths
from .verification import VerificationCommands

if TYPE_CHECKING:
    import httpx

_LOGGER = logging.getLogger(__name__)


class RuntimeRollbackError(RuntimeError):
    """Report that a failed runtime construction did not release all owned resources."""


class ApplicationRuntime:
    """Manage the assembled application and process-wide telemetry lifecycle.

    Args:
        loop (Loop): Fully assembled interactive application.
        telemetry (Telemetry): Application telemetry service.
        shutdown_timeout (float): Maximum seconds allowed for telemetry shutdown.
        logging_handler (logging.Handler | None): Owned process-global log handler.
        telemetry_adapter (SQLiteTelemetryAdapter | None): Owned SQLite persistence adapter, if any.
        cleanup_callbacks (list[Callable[[], object]] | None): Acquired-resource cleanup actions in
            acquisition order. Defaults to telemetry and optional logging cleanup.
        session_controller (SessionController | None): Optional responsive conversation owner.
            Defaults to the synchronous loop for interaction adapters without async input.
        console (ConsoleInteraction | None): Active terminal adapter for live display settings.
    """

    _loop: Loop
    _telemetry: Telemetry
    _telemetry_adapter: SQLiteTelemetryAdapter | None
    _shutdown_timeout: float
    _logging_handler: logging.Handler | None
    _cleanup_callbacks: list[Callable[[], object]]
    _closed: bool
    _session_controller: SessionController | None
    _console: ConsoleInteraction | None
    _startup_check: Callable[[], Awaitable[None]] | None

    def __init__(
        self,
        loop: Loop,
        telemetry: Telemetry,
        shutdown_timeout: float,
        *,
        logging_handler: logging.Handler | None = None,
        telemetry_adapter: SQLiteTelemetryAdapter | None = None,
        cleanup_callbacks: list[Callable[[], object]] | None = None,
        session_controller: SessionController | None = None,
        console: ConsoleInteraction | None = None,
    ) -> None:
        self._loop = loop
        self._session_controller = session_controller
        self._console = console
        self._telemetry = telemetry
        self._telemetry_adapter = telemetry_adapter
        self._shutdown_timeout = shutdown_timeout
        self._logging_handler = logging_handler
        if cleanup_callbacks is None:
            self._cleanup_callbacks = [self._close_owned_telemetry]
            if logging_handler is not None:
                self._cleanup_callbacks.insert(
                    0,
                    lambda: self._close_logging_handler(logging_handler),
                )
        else:
            self._cleanup_callbacks = cleanup_callbacks
        self._closed = False
        self._startup_check = None

    @classmethod
    async def create_interactively_async(
        cls,
        workspace: Workspace,
        paths: ApplicationPaths,
        workspace_paths: WorkspacePaths,
        settings: ApplicationSettings,
        configuration: ConfigurationManager,
        workspace_repository: WorkspaceRepository,
        interaction: Interaction,
    ) -> ApplicationRuntime:
        """Build a runtime, retrying construction after permission recovery.

        Args:
            workspace (Workspace): Initialized active workspace.
            paths (ApplicationPaths): Application storage paths.
            workspace_paths (WorkspacePaths): Workspace storage paths.
            settings (ApplicationSettings): Validated application settings.
            configuration (ConfigurationManager): Configuration owner.
            workspace_repository (WorkspaceRepository): Workspace registry owner.
            interaction (Interaction): User interaction service.

        Returns:
            ApplicationRuntime: Fully composed runtime.

        Raises:
            ShutdownRequested: If the user declines permission recovery.
            RuntimeRollbackError: If failed construction cannot be rolled back safely.
        """
        accepted_failures = ()
        recovery_defaults = {}
        while True:
            try:
                return cls.create(
                    workspace,
                    paths,
                    workspace_paths,
                    settings,
                    configuration,
                    workspace_repository,
                    interaction,
                    main_app=True,
                    accepted_preset_failures=accepted_failures,
                    recovery_defaults=recovery_defaults,
                )
            except (PermissionPresetError, PermissionNamespaceError) as error:
                exclude = await PermissionManager.recover_startup_async(
                    error,
                    interaction,
                    allow_defaults=(
                        isinstance(error, PermissionNamespaceError)
                        and Path(error.path)
                        in {workspace_paths.permissions, paths.user_permissions}
                    ),
                )
                if exclude and isinstance(error, PermissionPresetError):
                    accepted_failures = error.failures
                elif isinstance(error, PermissionNamespaceError) and exclude in {
                    "continue",
                    "reset",
                }:
                    recovery_defaults[Path(error.path)] = exclude

    @classmethod
    def create(
        cls,
        workspace: Workspace,
        paths: ApplicationPaths,
        workspace_paths: WorkspacePaths,
        settings: ApplicationSettings,
        configuration: ConfigurationManager,
        workspace_repository: WorkspaceRepository,
        interaction: Interaction,
        *,
        main_app: bool = False,
        accepted_preset_failures: tuple[PermissionLoadFailure, ...] = (),
        recovery_defaults: dict[Path, str] | None = None,
        instructions: InstructionsManager | None = None,
        async_client_factory: Callable[[], httpx.AsyncClient] | None = None,
    ) -> ApplicationRuntime:
        """Build a runtime from initialized workspace and application-owned references.

        Args:
            workspace (Workspace): Initialized active workspace.
            paths (ApplicationPaths): Immutable global application paths.
            workspace_paths (WorkspacePaths): Immutable active-workspace storage paths.
            settings (ApplicationSettings): Validated immutable application configuration.
            configuration (ConfigurationManager): Persistent configuration owner.
            workspace_repository (WorkspaceRepository): Owner of workspace registry operations.
            interaction (Interaction): User interaction service.
            main_app (bool): Enable direct main-app terminal management decisions; False
                (default) prevents library command dispatch from elevating.
            recovery_defaults (dict[Path, str] | None): Explicit startup recovery choices.
            accepted_preset_failures (tuple[PermissionLoadFailure, ...]): Preset failures
                explicitly acknowledged for this startup attempt.
            instructions (InstructionsManager | None): A caller-owned instruction scope. Defaults
                to normal project and user discovery.
            async_client_factory (Callable[[], httpx.AsyncClient] | None): Optional backend HTTP
                client factory for callers that observe or replay the wire exchange.

        Returns:
            ApplicationRuntime: Fully composed active runtime.

        Raises:
            ValueError: If the workspace has not been initialized.
            PermissionNamespaceError: If a trusted policy requires recovery before model work.
            RuntimeRollbackError: If policy recovery cannot retry because rollback failed.
        """
        if workspace.id is None:
            raise ValueError("Application runtime requires an initialized workspace.")
        console = interaction if isinstance(interaction, ConsoleInteraction) else None
        if console is not None:
            console.compact_choices = settings.app.compact_choices
        session_controller = (
            SessionController(interaction, input_mode=settings.conversation.input_mode)
            if isinstance(interaction, AsyncInteractionInput)
            else None
        )
        active_interaction = (
            session_controller.interaction if session_controller is not None else interaction
        )
        cleanup_callbacks = []
        try:
            root_logger = logging.getLogger()
            previous_logging_level = root_logger.level
            logging_handler = configure_operational_logging(
                paths.operational_log,
                level=settings.logging.level,
                max_bytes=settings.logging.max_bytes,
                backup_count=settings.logging.backup_count,
                workspace_id=workspace.id,
            )
            if logging_handler is not None:
                installed_logging_level = root_logger.level
                cleanup_callbacks.append(
                    lambda: cls._close_logging_handler(
                        logging_handler,
                        previous_level=previous_logging_level,
                        installed_level=installed_logging_level,
                    ),
                )
            backend = cls._create_backend(settings, async_client_factory=async_client_factory)
            cls._track_close(backend, cleanup_callbacks)
            audit = SQLitePermissionAudit(paths.permissions_audit)

            def write_usage_audit(records: tuple[TelemetryRecord, ...]) -> None:
                """Put minimized execution evidence alongside the permission audit."""
                try:
                    audit.append_batch(
                        workspace.id,
                        (
                            (
                                record.timestamp_ns,
                                record.event_name,
                                {
                                    **(
                                        {"session_id": record.session_id}
                                        if record.session_id is not None
                                        else {}
                                    ),
                                    **{
                                        key: value
                                        for key, value in record.attributes.items()
                                        if key != "workspace_id"
                                    },
                                },
                            )
                            for record in records
                            if record.signal == "audit"
                            and (
                                record.event_name.startswith("usage.")
                                or record.event_name in CommandActivityEvent
                            )
                        ),
                    )
                except Exception as error:  # noqa: BLE001  # pylint: disable=broad-exception-caught
                    log_problem(
                        _LOGGER,
                        Problem(
                            code="usage.audit_copy_failed",
                            title="Could not copy usage receipts to the audit log",
                            detail="The original receipts remain in the telemetry database.",
                            severity="warning",
                            operation="copy_usage_audit",
                        ),
                        error,
                    )

            telemetry_adapter = SQLiteTelemetryAdapter(
                paths.telemetry,
                workspace_id=workspace.id,
                busy_timeout_ms=settings.telemetry.sqlite_busy_timeout_ms,
                audit_writer=write_usage_audit,
            )
            adapter_tracked = cls._track_close(telemetry_adapter, cleanup_callbacks)
            telemetry = Telemetry(
                telemetry_adapter,
                queue_capacity=settings.telemetry.queue_capacity,
                batch_size=settings.telemetry.batch_size,
                flush_seconds=settings.telemetry.flush_seconds,
                workspace_id=workspace.id,
            )
            if adapter_tracked:
                cleanup_callbacks.pop()
            telemetry_close_index = len(cleanup_callbacks)
            cleanup_callbacks.append(
                lambda: cls._close_telemetry(telemetry, settings.telemetry.shutdown_timeout),
            )
            telemetry_restore_index = len(cleanup_callbacks)
            session_store = SQLiteSessionStore(
                workspace_paths.sessions,
                workspace_id=workspace.id,
                scratch_roots=workspace_paths.scratch_roots,
            )
            cls._track_close(session_store, cleanup_callbacks)
            permission_manager = PermissionManager(
                workspace.root,
                configuration_path=workspace_paths.permissions,
                user_configuration_path=paths.user_permissions,
                audit_path=paths.permissions_audit,
                protected_host_roots=(
                    paths.configuration_root,
                    paths.data_root,
                    paths.state_root,
                    paths.session_scratch,
                ),
                artifact_staging_parent=paths.state_root,
                workspace_id=workspace.id,
                namespace_catalog_path=paths.workspace_catalog,
                bootstrap_pristine_policy=True,
                recovery_defaults=recovery_defaults,
                user_namespace_identity=str(paths.data_root),
                interaction=active_interaction,
                accepted_preset_failures=accepted_preset_failures,
                yolo=settings.app.yolo,
                allow_direct_host_execution=settings.app.allow_direct_host_execution,
                allow_direct_host_fallback=settings.app.allow_direct_host_fallback,
                yolo_auto_approve_host_fallback=settings.app.yolo_auto_approve_host_fallback,
            )
            cls._track_close(permission_manager, cleanup_callbacks)
            permission_manager.require_policy_ready()
            for path, action in (recovery_defaults or {}).items():
                if action == "reset":
                    scope = "user" if path == paths.user_permissions else "workspace"
                    try:
                        backup = permission_manager.save_recovery_defaults(scope)
                    except OSError as error:
                        raise PermissionNamespaceError(
                            path,
                            "Could not archive or save defaults. Retry, repair the file, "
                            "or choose temporary defaults to leave it intact.",
                        ) from error
                    message = f"Saved default permission policy at {path}."
                    if backup is not None:
                        message += f" Original archived at {backup}."
                    active_interaction.info(message)
            active_interaction = ApprovalInteraction(active_interaction, permission_manager)
            if settings.app.yolo and permission_manager.yolo:
                active_interaction.warning(
                    "YOLO mode is active (source: "
                    f"{configuration.source_for(CONFIG_YOLO_PATH)}). Eligible requests will run "
                    "without confirmation. Explicit host commands require the separate trusted "
                    f"{CONFIG_ALLOW_DIRECT_HOST_EXECUTION_PATH} setting and run unrestricted when enabled.",
                )
                if permission_manager.yolo_auto_approve_host_fallback_enabled:
                    active_interaction.warning(
                        "Automatic YOLO host fallback is active. Eligible sandbox failures "
                        "can trigger an unrestricted host retry without prompting.",
                    )
            elif settings.app.yolo:
                active_interaction.warning(
                    "The saved YOLO setting is inactive because administrator policy prohibits "
                    "automatic approval. Explicit activation is required after policy permits it.",
                )
            execution_service = CommandExecutionService.for_host()
            refresh_native = getattr(execution_service, "refresh_backend", None)
            execution_tracked = cls._track_close(execution_service, cleanup_callbacks)
            tool_registry = create_default_tool_registry(
                interaction=active_interaction,
                permission_manager=permission_manager,
                settings=ToolRuntimeSettings(
                    user_agent=settings.web.user_agent,
                    sandbox_environment=settings.tools.sandbox_environment,
                    sandbox_path_aliases=settings.tools.sandbox_path_aliases,
                    **settings.tools.command_timing(),
                ),
                execution_service=execution_service,
            )
            if execution_tracked:
                cleanup_callbacks.pop()
            cls._track_close(tool_registry, cleanup_callbacks)
            session_manager = SessionManager(
                interaction=active_interaction,
                session_store=session_store,
                workspace_id=workspace.id,
            )

            def export_workspace() -> Workspace:
                """Resolve the current name of the workspace bound to this runtime."""
                try:
                    registered = workspace_repository.list_by_path(workspace.root)
                except (OSError, sqlite3.Error) as error:
                    log_problem(
                        _LOGGER,
                        Problem(
                            code="workspace.export_metadata_unavailable",
                            title="Could not refresh workspace metadata for export",
                            detail="The export uses the workspace metadata captured at startup.",
                            severity="warning",
                            operation="export_session",
                        ),
                        error,
                    )
                    return workspace
                if (
                    registered is not None
                    and registered.id == workspace.id
                    and registered.root == workspace.root
                ):
                    return registered
                return workspace

            loop = Loop.create_default(
                backend,
                interaction=active_interaction,
                tool_registry=tool_registry,
                working_directory=workspace.working_directory,
                instructions_manager=instructions
                or InstructionsManager.discover(
                    workspace.working_directory.resolve(),
                    workspace_id=workspace.id,
                    workspace_root=workspace.root,
                ),
                permission_manager=permission_manager,
                session_manager=session_manager,
                export_workspace=export_workspace,
                agent_name=settings.app.agent_name,
                model=settings.app.model,
                temperature=settings.app.temperature,
                reasoning_effort=settings.app.reasoning_effort,
                on_model_select=configuration.set_model_preference,
                stream=settings.app.stream,
                debug=settings.app.debug,
                compaction_mode=settings.app.compaction_mode,
                compaction_reserve_tokens=settings.app.compaction_reserve_tokens,
                prompt_on_recoverable_error=settings.app.prompt_on_recoverable_error,
                max_agent_turns=settings.app.max_agent_turns,
                run_control=session_controller.control if session_controller is not None else None,
                main_app=main_app,
                refresh_sandbox_backend=refresh_native,
                context_settings=settings.context,
            )
            cls._track_close(loop.command_manager, cleanup_callbacks)
            runtime = cls(
                loop,
                telemetry,
                settings.telemetry.shutdown_timeout,
                logging_handler=logging_handler,
                telemetry_adapter=telemetry_adapter,
                cleanup_callbacks=cleanup_callbacks,
                session_controller=session_controller,
                console=console,
            )
            cleanup_callbacks[telemetry_close_index] = runtime._close_owned_telemetry
            if session_controller is not None:
                session_controller.bind_session_manager(session_manager)
                loop.register_command_provider(ConversationCommands(session_controller))
                loop.register_command_provider(ConversationRecoveryCommands(loop))
                session_controller.bind_command_manager(loop.command_manager)
            configuration_commands = ConfigurationCommands(
                configuration,
                runtime.apply_configuration,
                runtime.apply_configuration_changes,
                apply_async=runtime.apply_configuration_async,
                apply_many_async=runtime.apply_configuration_changes_async,
                validate_yolo=permission_manager.validate_yolo_activation,
                yolo_active=lambda: permission_manager.yolo,
                yolo_gate=permission_manager.suspend_yolo_decisions,
                pending=loop.configuration_status,
                model_selection=loop.model_selection,
            )
            loop.register_command_provider(configuration_commands)
            loop.register_command_provider(
                BenchmarkCommands(
                    configuration,
                    loop.model_selection.active_preference,
                    lambda: loop.working_directory,
                ),
            )
            sandbox = SandboxCommands(main_app=main_app, refresh_backend=refresh_native)
            doctor = Doctor(
                configuration,
                sandbox,
                lambda: permission_diagnostic(permission_manager.policy_status()),
                qualified=lambda: bool(execution_service.backend_capabilities),
            )
            loop.register_command_provider(
                ApplicationCommands(
                    paths,
                    workspace_paths,
                    workspace,
                    doctor,
                    sandbox.health,
                    main_app=main_app,
                ),
            )
            loop.register_command_provider(WorkspaceCommands(workspace, workspace_repository))
            if main_app and settings.app.startup_diagnostics:
                runtime._startup_check = lambda: doctor.startup_async(interaction)
            loop.register_command_provider(
                VerificationCommands(
                    workspace_paths.data,
                    tool_registry,
                    loop.instructions_manager,
                ),
            )
            previous_telemetry = get_telemetry()
            set_telemetry(telemetry)
            cleanup_callbacks.append(lambda: cls._restore_telemetry(telemetry, previous_telemetry))
            telemetry_activity("application.started", severity="info", component="main")
            # Keep telemetry published through command cleanup and restore it before closing it.
            cleanup_callbacks.insert(telemetry_restore_index, cleanup_callbacks.pop())
            return runtime
        except BaseException as error:
            cleanup_succeeded = cls._cleanup(cleanup_callbacks, primary=error)
            if not cleanup_succeeded:
                raise RuntimeRollbackError(
                    "Runtime rollback failed; policy recovery cannot retry.",
                ) from error
            raise

    def __enter__(self) -> Self:
        return self

    @property
    def loop(self) -> Loop:
        """Return the owned conversation for programmatic session setup.

        Returns:
            Loop: The composed conversation and its application services.
        """
        return self._loop

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def run(self) -> None:
        """Run the composed loop through its native synchronous path.

        Raises:
            RuntimeError: If called from an active event loop.
            TypeError: If an agent run completes without metrics.
            KeyboardInterrupt: If the configured stop signal interrupts execution.
            WorkspaceSwitchRequested: If a command requests a workspace runtime rebuild.
        """
        self._loop.run()

    async def run_async(self) -> None:
        """Run the composed application through its async loop and session controller.

        Raises:
            RuntimeError: If the session controller has already run.
            BaseException: If the conversation or UI fails after owned execution settles.

        Returns:
            None: After the application exit command ends the conversation owner.
        """
        if self._startup_check is not None:
            check, self._startup_check = self._startup_check, None
            await check()
        if self._session_controller is None:
            await self._loop.run_async()
            return
        await self._session_controller.run_async(
            lambda receive: self._loop.run_async(input_source=receive),
            route_idle_commands=True,
        )

    def apply_configuration(self, path: str, settings: ApplicationSettings) -> str:
        """Apply one validated configuration change to the active runtime.

        Args:
            path (str): Changed dot-separated configuration path.
            settings (ApplicationSettings): Newly validated effective configuration.

        Returns:
            str: Whether the setting was applied now or requires restart.
        """
        if status := self._apply_local_settings((path,), settings).get(path):
            return status
        if self._refreshes_backend(path):
            self._replace_backend(settings)
            return "applied now"
        if (status := self._apply_interaction_setting(path, settings)) is not None:
            return status
        return self._loop.apply_runtime_settings(path, settings)

    async def apply_configuration_async(self, path: str, settings: ApplicationSettings) -> str:
        """Apply one configuration change through native async backend metadata APIs.

        Args:
            path (str): Changed dot-separated configuration path.
            settings (ApplicationSettings): Newly validated effective configuration.

        Returns:
            str: Whether the setting was applied now or requires restart.

        Raises:
            asyncio.CancelledError: If asynchronous model metadata lookup is cancelled.
        """
        if status := self._apply_local_settings((path,), settings).get(path):
            return status
        if self._refreshes_backend(path):
            await self._replace_backend_async(settings)
            return "applied now"
        if (status := self._apply_interaction_setting(path, settings)) is not None:
            return status
        return await self._loop.apply_runtime_settings_async(path, settings)

    def apply_configuration_changes(
        self,
        paths: tuple[str, ...],
        settings: ApplicationSettings,
    ) -> Mapping[str, str]:
        """Apply a set of changed configuration paths from one reload transaction.

        Args:
            paths (tuple[str, ...]): Effective configuration paths changed by the reload.
            settings (ApplicationSettings): Newly validated effective configuration.

        Returns:
            Mapping[str, str]: Per-path statuses describing whether each change was applied now.
        """
        statuses = self._apply_local_settings(paths, settings)
        if any(self._refreshes_backend(path) for path in paths):
            self._replace_backend(settings)
            statuses.update(
                {path: "applied now" for path in paths if self._refreshes_backend(path)},
            )
        statuses.update(
            {
                path: self.apply_configuration(path, settings)
                for path in paths
                if path not in statuses
            },
        )
        return statuses

    async def apply_configuration_changes_async(
        self,
        paths: tuple[str, ...],
        settings: ApplicationSettings,
    ) -> Mapping[str, str]:
        """Apply changed settings using async model metadata when the backend changes.

        Args:
            paths (tuple[str, ...]): Effective configuration paths changed by this reload.
            settings (ApplicationSettings): Newly validated effective configuration.

        Returns:
            Mapping[str, str]: Per-path statuses describing whether each change was applied now.

        Raises:
            asyncio.CancelledError: If asynchronous model metadata lookup is cancelled.
        """
        statuses = self._apply_local_settings(paths, settings)
        if any(self._refreshes_backend(path) for path in paths):
            await self._replace_backend_async(settings)
            statuses.update(
                {path: "applied now" for path in paths if self._refreshes_backend(path)},
            )
        for path in paths:
            if path not in statuses:
                statuses[path] = await self.apply_configuration_async(path, settings)
        return statuses

    def _apply_local_settings(
        self,
        paths: tuple[str, ...],
        settings: ApplicationSettings,
    ) -> dict[str, str]:
        """Apply process settings on their existing owners without restarting the runtime."""
        statuses = {}
        logging_paths = tuple(path for path in paths if path.startswith("logging."))
        if logging_paths:
            handler = self._logging_handler
            if isinstance(handler, SafeRotatingFileHandler):
                handler.reconfigure(
                    level=settings.logging.level,
                    max_bytes=settings.logging.max_bytes,
                    backup_count=settings.logging.backup_count,
                )
                logging.getLogger().setLevel(settings.logging.level)
                statuses.update(dict.fromkeys(logging_paths, "applied now"))
            else:
                statuses.update(
                    dict.fromkeys(logging_paths, "saved; operational logging unavailable"),
                )
        telemetry_paths = tuple(path for path in paths if path.startswith("telemetry."))
        if telemetry_paths:
            telemetry = settings.telemetry
            try:
                self._telemetry.configure(
                    queue_capacity=telemetry.queue_capacity,
                    batch_size=telemetry.batch_size,
                    flush_seconds=telemetry.flush_seconds,
                )
            except TelemetryClosedError:
                statuses.update(dict.fromkeys(telemetry_paths, "saved; telemetry unavailable"))
            else:
                self._shutdown_timeout = telemetry.shutdown_timeout
                statuses.update(dict.fromkeys(telemetry_paths, "applied now"))
                if self._telemetry_adapter is not None:
                    self._telemetry_adapter.set_busy_timeout(telemetry.sqlite_busy_timeout_ms)
                elif "telemetry.sqlite_busy_timeout_ms" in statuses:
                    statuses["telemetry.sqlite_busy_timeout_ms"] = (
                        "saved; SQLite telemetry unavailable"
                    )
        if "app.startup_diagnostics" in paths:
            statuses["app.startup_diagnostics"] = "saved; applies at startup"
        return statuses

    @staticmethod
    def _refreshes_backend(path: str) -> bool:
        """Keep a deferred file projection separate from client refreshes."""
        return path.startswith("backend.") and path != "backend.file_input_mode"

    def _apply_interaction_setting(self, path: str, settings: ApplicationSettings) -> str | None:
        """Route input and display settings to the active interaction owners."""
        if path == "conversation.input_mode":
            if self._session_controller is None:
                return "saved; restart required"
            self._session_controller.input_mode = settings.conversation.input_mode
            return "applied now"
        if path == CONFIG_COMPACT_CHOICES_PATH and self._console is not None:
            self._console.compact_choices = settings.app.compact_choices
            return "applied now"
        return None

    def _replace_backend(self, settings: ApplicationSettings) -> None:
        """Track a replacement backend before publishing it to the active loop."""
        backend = self._create_backend(settings)
        self._track_close(backend, self._cleanup_callbacks)
        self._loop.replace_backend(backend)
        self._loop.configure_context(settings)

    async def _replace_backend_async(self, settings: ApplicationSettings) -> None:
        """Track a replacement backend before publishing it through async restoration."""
        backend = self._create_backend(settings)
        self._track_close(backend, self._cleanup_callbacks)
        await self._loop.replace_backend_async(backend)
        self._loop.configure_context(settings)

    @staticmethod
    def _create_backend(
        settings: ApplicationSettings,
        *,
        async_client_factory: Callable[[], httpx.AsyncClient] | None = None,
    ) -> OpenAIBackend:
        """Construct the backend described by one effective settings snapshot."""
        return OpenAIBackend(
            base_url=settings.backend.base_url,
            default_model=settings.backend.default_model,
            api_key=settings.backend.api_key.get_secret_value(),
            context_window=settings.backend.context_window,
            file_input_mode=settings.backend.file_input_mode,
            structured_output_mode=settings.backend.structured_output_mode,
            structured_output_max_retries=settings.backend.structured_output_max_retries,
            max_retries=settings.backend.max_retries,
            request_timeout_seconds=settings.backend.request_timeout_seconds,
            max_generation_seconds=settings.backend.max_generation_seconds,
            max_response_chars=settings.backend.max_response_chars,
            max_output_tokens=settings.backend.max_output_tokens,
            repetition_detection=settings.backend.repetition_detection,
            repetition_penalty=settings.backend.repetition_penalty,
            repetition_min_pattern_size=settings.backend.repetition_min_pattern_size,
            repetition_max_pattern_size=settings.backend.repetition_max_pattern_size,
            repetition_min_count=settings.backend.repetition_min_count,
            hyperparameter_policy=settings.backend.hyperparameter_policy,
            retention_policy=settings.backend.retention_policy,
            async_client_factory=async_client_factory,
        )

    def stop(self) -> None:
        """Request graceful conversation shutdown and record the interruption."""
        if self._session_controller is not None:
            self._session_controller.stop()
        telemetry_activity("application.stopping", severity="info", reason="interrupted")

    def close(self) -> None:
        """Record shutdown and deterministically release every owned resource.

        Raises:
            RuntimeError: If conversation execution has not settled or async resources need
                ``close_async()``.
            TimeoutError: If telemetry cannot flush and shut down within its configured timeout.
            BaseException: The first resource-specific cleanup failure after all cleanup is tried.
        """
        if self._session_controller is not None and self._session_controller.running:
            raise RuntimeError(
                "Wait for conversation execution to settle before closing the runtime.",
            )
        if self._closed:
            return
        if any(
            getattr(self._close_owner(callback), "async_close_required", False)
            for callback in self._cleanup_callbacks
        ):
            raise RuntimeError("Await ApplicationRuntime.close_async() to close async resources.")
        self._closed = True
        callbacks, self._cleanup_callbacks = self._cleanup_callbacks, []
        try:
            telemetry_activity("application.stopped", severity="info", component="main")
        except BaseException as error:
            self._cleanup(callbacks, primary=error)
            self._logging_handler = None
            raise
        self._cleanup(callbacks)
        self._logging_handler = None

    async def close_async(self) -> None:
        """Release runtime resources after async work has settled and before its loop closes.

        Native async close methods run on their owning loop. Sync-only cleanup callbacks run on a
        bounded worker and settle before shutdown returns.

        Raises:
            RuntimeError: If conversation execution has not settled, an async resource belongs to
                another event loop, or bounded worker capacity is full.
            TimeoutError: If telemetry cannot flush within its configured timeout.
            BaseException: The first cleanup failure after every owned resource is tried.
            asyncio.CancelledError: After asynchronous resource cleanup settles.
        """
        if self._session_controller is not None and self._session_controller.running:
            raise RuntimeError(
                "Wait for conversation execution to settle before closing the runtime.",
            )
        if self._closed:
            return
        loop = asyncio.get_running_loop()
        for callback in self._cleanup_callbacks:
            resource = self._close_owner(callback)
            owner_loop = getattr(resource, "async_close_loop", None)
            if owner_loop is not None and owner_loop is not loop:
                raise RuntimeError("Await runtime cleanup on each async resource's owning loop.")
        self._closed = True
        callbacks, self._cleanup_callbacks = self._cleanup_callbacks, []
        try:
            telemetry_activity("application.stopped", severity="info", component="main")
        except BaseException as error:
            await self._cleanup_async(callbacks, primary=error)
            self._logging_handler = None
            raise
        await self._cleanup_async(callbacks)
        self._logging_handler = None

    @staticmethod
    def _track_close(resource: object, callbacks: list[Callable[[], object]]) -> bool:
        """Track an acquired resource exposing an explicit close operation."""
        close = getattr(resource, "close", None)
        if callable(close):
            callbacks.append(close)
            return True
        return False

    @staticmethod
    def _close_owner(callback: Callable[[], object]) -> object | None:
        """Identify a resource by its registered close method."""
        if inspect.ismethod(callback) and callback == getattr(callback.__self__, "close", None):
            return callback.__self__
        return None

    @staticmethod
    def _close_logging_handler(
        handler: logging.Handler,
        *,
        previous_level: int | None = None,
        installed_level: int | None = None,
    ) -> None:
        """Remove one owned handler and restore its root level when still current."""
        root_logger = logging.getLogger()
        root_logger.removeHandler(handler)
        if isinstance(handler, SafeRotatingFileHandler):
            installed_level = handler.level
        if (
            previous_level is not None
            and installed_level is not None
            and root_logger.level == installed_level
        ):
            root_logger.setLevel(previous_level)
        handler.close()

    def _close_owned_telemetry(self) -> None:
        """Close the active writer using its current shutdown timeout."""
        self._close_telemetry(self._telemetry, self._shutdown_timeout)

    @staticmethod
    def _restore_telemetry(telemetry: Telemetry, previous_telemetry: Telemetry | None) -> None:
        """Restore the prior facade only while this runtime still owns publication."""
        if get_telemetry() is telemetry:
            set_telemetry(previous_telemetry)

    @staticmethod
    def _close_telemetry(telemetry: Telemetry, timeout: float) -> None:
        """Flush and close telemetry, exposing an incomplete shutdown."""
        if not telemetry.close(timeout=timeout):
            raise TimeoutError(f"Telemetry did not shut down within {timeout} seconds.")

    @staticmethod
    def _cleanup(
        callbacks: list[Callable[[], object]],
        *,
        primary: BaseException | None = None,
    ) -> bool:
        """Run owned cleanup in reverse order without obscuring a primary failure."""
        cleanup_errors = []
        while callbacks:
            callback = callbacks.pop()
            try:
                callback()
            except BaseException as error:  # noqa: BLE001 - cleanup must survive cancellation
                cleanup_errors.append(error)
        if primary is not None:
            for error in cleanup_errors:
                primary.add_note(f"Runtime rollback also failed: {type(error).__name__}: {error}")
            return not cleanup_errors
        if cleanup_errors:
            first = cleanup_errors[0]
            for error in cleanup_errors[1:]:
                first.add_note(
                    f"Additional runtime cleanup failed: {type(error).__name__}: {error}",
                )
            raise first
        return True

    @classmethod
    async def _cleanup_async(
        cls,
        callbacks: list[Callable[[], object]],
        *,
        primary: BaseException | None = None,
    ) -> None:
        """Close async resources on their owner and settle sync cleanup on bounded workers."""
        cleanup_errors = []
        cancellation = None
        while callbacks:
            callback = callbacks.pop()
            try:
                resource = cls._close_owner(callback)
                close_async = getattr(resource, "close_async", None)
                if callable(close_async):
                    result = close_async()
                elif inspect.iscoroutinefunction(callback):
                    result = callback()
                else:
                    pending = asyncio.ensure_future(run_in_worker_async(callback))
                    while not pending.done():
                        try:
                            await asyncio.shield(pending)
                        except asyncio.CancelledError as error:
                            cancellation = cancellation or error
                    result = pending.result()
                if inspect.isawaitable(result):
                    pending = asyncio.ensure_future(result)
                    while not pending.done():
                        try:
                            await asyncio.shield(pending)
                        except asyncio.CancelledError as error:
                            cancellation = cancellation or error
                    pending.result()
            except BaseException as error:  # noqa: BLE001 - shutdown must try every owner
                cleanup_errors.append(error)
        if primary is not None:
            for error in cleanup_errors:
                primary.add_note(f"Runtime rollback also failed: {type(error).__name__}: {error}")
            if cancellation is not None:
                primary.add_note("Runtime cleanup completed after cancellation was requested.")
            return
        if cancellation is not None:
            for error in cleanup_errors:
                cancellation.add_note(
                    f"Runtime cleanup also failed: {type(error).__name__}: {error}",
                )
            raise cancellation
        if cleanup_errors:
            first = cleanup_errors[0]
            for error in cleanup_errors[1:]:
                first.add_note(
                    f"Additional runtime cleanup failed: {type(error).__name__}: {error}",
                )
            raise first
