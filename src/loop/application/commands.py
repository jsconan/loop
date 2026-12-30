"""Group application diagnostics, maintenance, and operational exports."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

from pydantic import BaseModel, Field
from rich.text import Text

from .. import constants
from ..commands import CommandArgumentError, CommandContext, CommandRegistration, CommandRemainder
from ..commands.utils import parse_model_arguments
from ..completion import (
    CommandCompletion,
    CompletionValue,
    SchemaCompletionProviderRegistration,
)
from ..execution.sandbox import SandboxHealth
from ..interaction import write_user_file_async
from ..permissions import SQLitePermissionAudit
from ..telemetry import get_telemetry
from ..utils import is_sqlite_storage_path
from ..workspace import Workspace
from .doctor import Doctor
from .maintenance import ApplicationMaintenanceRequested
from .paths import ApplicationPaths, WorkspacePaths
from .status import read_status, status_lines


class LogExportArguments(BaseModel):
    """Describe arguments accepted by application log exports.

    Args:
        destination (str | None): New JSONL export path.
        workspace_id (str | None): Workspace filter.
        start_ns (int | None): Inclusive start timestamp.
        end_ns (int | None): Inclusive end timestamp.
        severity (str | None): Log severity filter.
        event_name (str | None): Event-name filter.
        force (bool): Allow replacing an export file.
    """

    destination: Annotated[str | None, Field(description="New JSONL export path.")] = None
    workspace_id: Annotated[str | None, Field(description="Workspace filter.")] = None
    start_ns: Annotated[int | None, Field(description="Inclusive start timestamp.")] = None
    end_ns: Annotated[int | None, Field(description="Inclusive end timestamp.")] = None
    severity: Annotated[str | None, Field(description="Log severity filter.")] = None
    event_name: Annotated[str | None, Field(description="Event-name filter.")] = None
    force: Annotated[bool, Field(description="Allow replacing an export file.")] = False


class AuditExportArguments(BaseModel):
    """Describe arguments accepted by audit exports.

    Args:
        destination (str | None): New JSONL export path.
        workspace_id (str | None): Workspace filter.
        start_ns (int | None): Inclusive start timestamp.
        end_ns (int | None): Inclusive end timestamp.
        event_name (str | None): Event-name filter.
        session_id (str | None): Audit session filter.
        decision (str | None): Audit decision filter.
        force (bool): Allow replacing an export file.
    """

    destination: Annotated[str | None, Field(description="New JSONL export path.")] = None
    workspace_id: Annotated[str | None, Field(description="Workspace filter.")] = None
    start_ns: Annotated[int | None, Field(description="Inclusive start timestamp.")] = None
    end_ns: Annotated[int | None, Field(description="Inclusive end timestamp.")] = None
    event_name: Annotated[str | None, Field(description="Event-name filter.")] = None
    session_id: Annotated[str | None, Field(description="Audit session filter.")] = None
    decision: Annotated[str | None, Field(description="Audit decision filter.")] = None
    force: Annotated[bool, Field(description="Allow replacing an export file.")] = False


class _DoctorArguments(BaseModel):
    """Select the live diagnostic checks and whether to offer repair."""

    offline: Annotated[bool, Field(description="Skip the backend network probe.")] = False
    fix: Annotated[bool, Field(description="Offer a reviewed repair when available.")] = False


class _ScopedArguments(BaseModel):
    """Select the workspace or user profile for offline maintenance."""

    scope: Literal["workspace", "user"] = "workspace"


class _CleanupArguments(_ScopedArguments):
    """Select cleanup scope and whether to keep native setup."""

    keep_sandbox: Annotated[bool, Field(description="Keep native setup installed.")] = False


class _ResetArguments(_ScopedArguments):
    """Select reset scope and whether to purge data."""

    purge: Annotated[bool, Field(description="Also remove saved data.")] = False


class _InstallArguments(BaseModel):
    """Select whether to initialize settings without native setup."""

    skip_sandbox: Annotated[bool, Field(description="Initialize settings only.")] = False


class _UninstallArguments(BaseModel):
    """Select what to keep during offline uninstall."""

    purge: Annotated[bool, Field(description="Also remove saved data.")] = False
    keep_sandbox: Annotated[bool, Field(description="Keep native setup installed.")] = False


class _RecoveryArguments(_ScopedArguments):
    """Select the macOS scratch bindings to review."""

    session: Annotated[str | None, Field(description="Select an exact saved session ID.")] = None


_ACTIONS: dict[str, tuple[str, type[BaseModel]]] = {
    "dirs": ("Show application directories.", BaseModel),
    "status": ("Show installation and storage usage.", BaseModel),
    "doctor": ("Check the live application and offer reviewed repair.", _DoctorArguments),
    "audit": ("Export audit logs.", AuditExportArguments),
    "logs": ("Export application logs.", LogExportArguments),
    "cleanup": ("Close Loop and review offline cleanup.", _CleanupArguments),
    "reset": ("Close Loop and review an offline reset.", _ResetArguments),
    "install": ("Close Loop and initialize application setup.", _InstallArguments),
    "uninstall": ("Close Loop and review removal of Loop-managed setup.", _UninstallArguments),
    "recover": ("Close Loop and review legacy scratch recovery.", _RecoveryArguments),
}


class ApplicationCommands:
    """Expose application status, diagnostics, exports, and offline maintenance.

    Args:
        paths (ApplicationPaths): Immutable global application paths.
        workspace_paths (WorkspacePaths): Immutable active-workspace storage paths.
        workspace (Workspace): Active initialized workspace.
        doctor (Doctor): Live configuration, sandbox, permission, and provider diagnostics.
        sandbox_health (Callable[[], SandboxHealth]): Native installation inspection.
        main_app (bool): Whether the host launcher can perform offline maintenance on exit.
    """

    _paths: ApplicationPaths
    _workspace_paths: WorkspacePaths
    _workspace: Workspace
    _doctor: Doctor
    _sandbox_health: Callable[[], SandboxHealth]
    _main_app: bool

    def __init__(
        self,
        paths: ApplicationPaths,
        workspace_paths: WorkspacePaths,
        workspace: Workspace,
        doctor: Doctor,
        sandbox_health: Callable[[], SandboxHealth],
        *,
        main_app: bool = False,
    ) -> None:
        self._paths = paths
        self._workspace_paths = workspace_paths
        self._workspace = workspace
        self._doctor = doctor
        self._sandbox_health = sandbox_health
        self._main_app = main_app

    def get_commands(self) -> tuple[CommandRegistration, ...]:
        """Return the application command registration.

        Returns:
            tuple[CommandRegistration, ...]: The ``/app`` command.
        """
        return (
            CommandRegistration(
                self.app_async,
                name="app",
                completion=CommandCompletion(
                    values=tuple(
                        CompletionValue(action, description)
                        for action, (description, _) in _ACTIONS.items()
                    ),
                    children={
                        action: CommandCompletion(schema_provider="application_arguments")
                        for action in _ACTIONS
                    },
                ),
            ),
        )

    def get_completion_providers(self) -> tuple[SchemaCompletionProviderRegistration, ...]:
        """Return action-specific argument schemas.

        Returns:
            tuple[SchemaCompletionProviderRegistration, ...]: The application argument schema.
        """
        return (SchemaCompletionProviderRegistration("application_arguments", self._arguments),)

    @staticmethod
    def _arguments(tokens: tuple[str, ...]) -> type[BaseModel] | None:
        """Return only the argument schema for the selected application action."""
        if len(tokens) == 1 and tokens[0] in _ACTIONS:
            return _ACTIONS[tokens[0]][1]
        return None

    async def app_async(
        self,
        context: CommandContext,
        action: str = "dirs",
        arguments: Annotated[tuple[str, ...], CommandRemainder()] = (),
    ) -> None:
        """Show application status, diagnose issues, export records, or request maintenance.

        Args:
            context (CommandContext): Command-owned interaction and bounded worker.
            action (str): Application operation. Defaults to showing directories.
            arguments (tuple[str, ...]): Positional and named arguments for the selected action.

        Raises:
            CommandArgumentError: An action or its arguments are invalid or unavailable.
            ValidationError: One or more action arguments failed schema validation.
            ApplicationMaintenanceRequested: The user agreed to leave the runtime for maintenance.
        """
        model = self._arguments((action,))
        if model is None:
            raise CommandArgumentError(f"Unknown application operation {action!r}.")
        if model is BaseModel:
            if arguments:
                raise CommandArgumentError(f"The {action} operation does not accept arguments.")
            if action == "dirs":
                title = Text("Application directories for ")
                title.append(self._workspace.name or str(self._workspace.root), style="bold")
                title.append(":")
                rows = await context.run_blocking_async(self._directories)
                context.interaction.table(rows, title=title, columns=("name", "path"))
            else:
                report = await context.run_blocking_async(self._read_status)
                for line in status_lines(report):
                    context.interaction.info(line)
            return
        options = parse_model_arguments(model, arguments)
        if action == "doctor":
            await self._doctor.show_async(context.interaction, **options.model_dump())
        elif action in {"audit", "logs"}:
            await self._export_async(context, action, options.model_dump())
        else:
            await self._request_maintenance_async(context, action, options)

    def _read_status(self) -> dict:
        """Collect status for the current workspace in one bounded worker."""
        return read_status(self._paths, self._workspace.root, self._sandbox_health())

    async def _request_maintenance_async(
        self,
        context: CommandContext,
        action: str,
        options: BaseModel,
    ) -> None:
        """Obtain consent to close Loop before invoking the offline review."""
        cli_action = "clean" if action == "cleanup" else action
        if not self._main_app or context.interaction.supports_fresh_host_approval is not True:
            context.interaction.warning(
                f"Run loop {cli_action} from a host terminal after closing other Loop sessions.",
            )
            return
        if (
            await context.interaction.confirm_host_async(
                f"Close this Loop session and open terminal maintenance for {action}?",
            )
            is not True
        ):
            context.interaction.info("Continuing the current Loop session.")
            return
        arguments = [cli_action]
        for name, value in options.model_dump(exclude_defaults=True).items():
            flag = "--" + name.replace("_", "-")
            arguments.append(flag if value is True else f"{flag}={value}")
        raise ApplicationMaintenanceRequested(tuple(arguments), self._paths, self._workspace.root)

    async def _export_async(self, context: CommandContext, action: str, options: dict) -> None:
        """Choose an output path on the input owner and publish through the command worker."""
        destination = options.pop("destination")
        if destination is None:
            raise CommandArgumentError(f"The {action} operation requires a destination.")
        overwrite = options.pop("force")

        async def write_async(path: Path, replace: bool) -> bool:
            """Write one candidate and return whether audit records were fully flushed."""
            if action == "logs":
                await context.run_blocking_async(self._export_logs, path, force=replace, **options)
                return True
            return await context.run_blocking_async(
                self._export_audit,
                path,
                force=replace,
                **options,
            )

        try:
            published = await write_user_file_async(
                context.interaction,
                Path(destination),
                write_async,
                overwrite=overwrite,
                run_blocking=context.run_blocking_async,
            )
        except CommandArgumentError:
            raise
        except (OSError, ValueError) as error:
            raise CommandArgumentError(str(error)) from error
        if published is None:
            context.interaction.info(f"Export of {action} stopped.")
            return
        target, settled = published
        if not settled:
            context.interaction.warning(
                "Exported saved audit records. Some queued usage records could not be flushed.",
            )
        context.interaction.info(f"Exported {action} to {target}.")

    def _directories(self) -> tuple[dict[str, str], ...]:
        """Return resolved application and active workspace paths as table rows."""
        paths = self._paths
        return tuple(
            {"name": name, "path": str(path)}
            for name, path in (
                ("Configuration", paths.configuration_root),
                ("Data", paths.data_root),
                ("State", paths.state_root),
                ("User configuration", paths.user_configuration),
                ("Workspace registry", paths.workspace_catalog),
                ("Telemetry", paths.telemetry),
                ("Audit", paths.permissions_audit),
                ("Operational log", paths.operational_log),
                ("Active workspace ID", self._workspace.id),
                ("Workspace data", self._workspace_paths.data),
                ("Local override", self._workspace_paths.configuration),
            )
            if not isinstance(path, Path) or path.exists()
        )

    def _export_audit(self, destination: Path, **filters: object) -> bool:
        """Export decisions and usage after accepted telemetry records settle."""
        if is_sqlite_storage_path(destination, self._paths.telemetry):
            raise CommandArgumentError(
                "Audit export destination must not be the telemetry database.",
            )
        telemetry = get_telemetry()
        flushed = telemetry is None or telemetry.flush(constants.DEFAULT_TELEMETRY_SHUTDOWN_TIMEOUT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        SQLitePermissionAudit(self._paths.permissions_audit).export_jsonl(
            destination,
            workspace_id=filters.pop("workspace_id") or self._workspace.id,
            **filters,
        )
        return flushed

    # pylint: disable-next=too-many-branches
    def _export_logs(
        self,
        destination: Path,
        *,
        workspace_id: str | None,
        start_ns: int | None,
        end_ns: int | None,
        severity: str | None,
        event_name: str | None,
        force: bool,
    ) -> None:
        """Stream matching rotated and active global log records in chronological order."""
        source_path = self._paths.operational_log
        archives = sorted(
            source_path.parent.glob(f"{source_path.name}.*"),
            key=lambda path: int(path.suffix[1:]) if path.suffix[1:].isdigit() else -1,
            reverse=True,
        )
        sources = [*archives, source_path]
        resolved = destination.resolve()
        for source in sources:
            with suppress(FileNotFoundError):
                if resolved == source.resolve() or destination.samefile(source):
                    raise ValueError(
                        "Log export destination must not be an active or rotated log file.",
                    )
        if destination.is_dir(follow_symlinks=False):
            raise ValueError("Log export destination must be a file.")
        if not force and destination.exists(follow_symlinks=False):
            raise FileExistsError(f"Log export already exists: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as directory:
            staged = Path(directory) / "logs.jsonl"
            staged.touch(mode=constants.PRIVATE_FILE_MODE, exist_ok=False)
            with staged.open("w", encoding="utf-8") as output:
                for source_path in sources:
                    if not source_path.is_file():
                        continue
                    with source_path.open(encoding="utf-8") as source:
                        for line in source:
                            try:
                                record = json.loads(line)
                            except json.JSONDecodeError:
                                record = {
                                    "timestamp": None,
                                    "timestamp_ns": None,
                                    "workspace_id": None,
                                    "level": "UNKNOWN",
                                    "event.name": None,
                                    "message": line.rstrip("\r\n"),
                                }
                            timestamp = record.get("timestamp_ns")
                            if not isinstance(timestamp, int) and isinstance(
                                record.get("timestamp"),
                                str,
                            ):
                                try:
                                    timestamp = int(
                                        datetime.fromisoformat(record["timestamp"]).timestamp()
                                        * 1_000_000_000,
                                    )
                                except ValueError:
                                    timestamp = None
                            record["timestamp_ns"] = timestamp
                            if start_ns is not None and (
                                not isinstance(timestamp, int) or timestamp < start_ns
                            ):
                                continue
                            if end_ns is not None and (
                                not isinstance(timestamp, int) or timestamp > end_ns
                            ):
                                continue
                            if (
                                workspace_id is not None
                                and record.get("workspace_id") != workspace_id
                            ):
                                continue
                            if (
                                severity is not None
                                and record.get("level", "").lower() != severity.lower()
                            ):
                                continue
                            if event_name is not None and record.get("event.name") != event_name:
                                continue
                            output.write(
                                json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                                + "\n",
                            )
                output.flush()
                os.fsync(output.fileno())
            if force:
                staged.replace(destination)
            else:
                os.link(staged, destination)
