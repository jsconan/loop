"""Expose session lifecycle operations as user commands."""

import hashlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from .. import constants
from ..commands import CommandArgumentError, CommandCapability, CommandContext, CommandRegistration
from ..completion import (
    CommandCompletion,
    CompletionProviderRegistration,
    CompletionValue,
    SchemaCompletionProviderRegistration,
)
from ..interaction import (
    format_model_call_metrics,
    format_run_metrics,
    format_usage_summary,
    write_user_file_async,
)
from ..models import ModelPreference, UsageSummary
from ..utils import format_tokens, is_sqlite_storage_path, render_terminal_text
from ..workspace import Workspace
from .exporter import SessionExportFormat, export_session
from .models import (
    InvalidSessionSnapshotError,
    ModelRequestCompletedEvent,
    RunCompletedEvent,
    SessionNameGenerator,
    SessionNotFoundError,
    SessionWorkspaceMismatchError,
)
from .session import Session
from .session_manager import SessionManager
from .usage import summarize_usage


class SessionExportArguments(BaseModel):
    """Describe the arguments offered for exporting the current session.

    Args:
        destination (str | None): Destination path, or ``None`` to generate a name in the current
            directory.
        format (SessionExportFormat): Markdown transcript or complete ZIP archive.
    """

    destination: Annotated[
        str | None,
        Field(description="Destination path, or omit to generate a name in the current directory."),
    ] = None
    format: Annotated[
        SessionExportFormat,
        Field(description="Export format: Markdown transcript or complete ZIP archive."),
    ] = "markdown"


class PersistedSessionExportArguments(BaseModel):
    """Describe the arguments offered for exporting a persisted session.

    Args:
        session_id (str): Exact persisted session ID to export.
        destination (str | None): Destination path, or ``None`` to generate a name in the current
            directory.
        format (SessionExportFormat): Markdown transcript or complete ZIP archive.
    """

    session_id: Annotated[
        str,
        Field(description="Exact persisted session ID to export."),
        CommandCompletion(provider="sessions"),
    ]
    destination: Annotated[
        str | None,
        Field(description="Destination path, or omit to generate a name in the current directory."),
    ] = None
    format: Annotated[
        SessionExportFormat,
        Field(description="Export format: Markdown transcript or complete ZIP archive."),
    ] = "markdown"


class SessionCommands:
    """Expose one session manager through interactive commands.

    Args:
        session_manager (SessionManager): Session lifecycle owner controlled by the commands.
        session_name_generator (SessionNameGenerator): Service used to automatically name the
            active session.
        export_workspace (Callable[[], Workspace] | None): Resolve the owning workspace's
            current display metadata for exports.
        model_preference (Callable[[], ModelPreference | None] | None): Read the active
            model and reasoning for the next request.
    """

    _session_manager: SessionManager
    _session_name_generator: SessionNameGenerator
    _export_workspace: Callable[[], Workspace] | None
    _model_preference: Callable[[], ModelPreference | None] | None

    def __init__(
        self,
        session_manager: SessionManager,
        session_name_generator: SessionNameGenerator,
        *,
        export_workspace: Callable[[], Workspace] | None = None,
        model_preference: Callable[[], ModelPreference | None] | None = None,
    ) -> None:
        self._session_manager = session_manager
        self._session_name_generator = session_name_generator
        self._export_workspace = export_workspace
        self._model_preference = model_preference

    def get_commands(self) -> tuple[CommandRegistration, ...]:
        """Return session command registrations.

        Returns:
            tuple[CommandRegistration, ...]: Session lifecycle commands.
        """
        resume_completion = CommandCompletion(provider="resumable_sessions", limit_results=False)
        return (
            CommandRegistration(self.new, name="new"),
            CommandRegistration(self.rename, name="rename"),
            CommandRegistration(self.export_async, name="export"),
            CommandRegistration(
                self.usage,
                name="usage",
                capabilities=frozenset({CommandCapability.CONTEXT_READ}),
                completion=CommandCompletion(
                    values=(
                        CompletionValue(
                            "session",
                            "Show usage for the current or a saved session.",
                        ),
                        CompletionValue("overall", "Show usage across the workspace."),
                        CompletionValue("last", "Show the last run and model request."),
                        CompletionValue("all", "Show all usage scopes."),
                    ),
                    children={
                        "session": CommandCompletion(provider="sessions", limit_results=False),
                    },
                ),
            ),
            CommandRegistration(
                self.session_async,
                name="session",
                completion=CommandCompletion(
                    values=(
                        CompletionValue("rename", "Rename the current session."),
                        CompletionValue("export", "Export the current session."),
                    ),
                    children={
                        "rename": CommandCompletion(),
                        "export": CommandCompletion(schema_provider="session_export_arguments"),
                    },
                ),
            ),
            CommandRegistration(
                self.sessions_async,
                name="sessions",
                completion=CommandCompletion(
                    values=(
                        CompletionValue("new", "Start a fresh session."),
                        CompletionValue("resume", "Restore a persisted session."),
                        CompletionValue("rename", "Rename a persisted session."),
                        CompletionValue("show", "Show the current session state."),
                        CompletionValue("export", "Export a persisted session."),
                    ),
                    children={
                        "new": CommandCompletion(),
                        "resume": resume_completion,
                        "rename": CommandCompletion(
                            provider="sessions",
                            next=CommandCompletion(),
                        ),
                        "show": CommandCompletion(),
                        "export": CommandCompletion(
                            schema_provider="persisted_session_export_arguments",
                        ),
                    },
                ),
            ),
            CommandRegistration(
                self.resume,
                name="resume",
                completion=resume_completion,
            ),
        )

    def get_completion_providers(
        self,
    ) -> tuple[CompletionProviderRegistration | SchemaCompletionProviderRegistration, ...]:
        """Return dynamic session value and argument-schema completion sources.

        Returns:
            tuple[CompletionProviderRegistration | SchemaCompletionProviderRegistration, ...]:
                Named session completion sources.
        """
        return (
            CompletionProviderRegistration("sessions", self._session_values),
            CompletionProviderRegistration(
                "resumable_sessions",
                lambda: self._session_values(exclude_id=self._session_manager.session.id),
            ),
            SchemaCompletionProviderRegistration(
                "session_export_arguments",
                self._session_export_arguments,
            ),
            SchemaCompletionProviderRegistration(
                "persisted_session_export_arguments",
                self._persisted_session_export_arguments,
            ),
        )

    @staticmethod
    def _session_export_arguments(tokens: tuple[str, ...]) -> type[BaseModel] | None:
        """Return the current-session export schema after its action is selected."""
        return SessionExportArguments if tokens == ("export",) else None

    @staticmethod
    def _persisted_session_export_arguments(tokens: tuple[str, ...]) -> type[BaseModel] | None:
        """Return the persisted-session export schema after its action is selected."""
        return PersistedSessionExportArguments if tokens == ("export",) else None

    def _session_values(self, *, exclude_id: str | None = None) -> tuple[CompletionValue, ...]:
        """Return persisted sessions in store order, optionally omitting one identifier."""
        return tuple(
            CompletionValue(
                session.id,
                str(session.updated_at),
                display=session.name,
                sort_order=index,
            )
            for index, session in enumerate(self._session_manager.store.list())
            if session.id != exclude_id
        )

    def new(self, context: CommandContext) -> None:
        """Start a fresh unpersisted session.

        Args:
            context (CommandContext): Command context for updating the message editor and UI.

        Raises:
            SessionExecutionConflictError: If the active session is executing.
            ValueError: If its working storage is invalid or unsafe.
            OSError: If working storage cannot be created or inspected.
        """
        self._session_manager.new_session()
        context.interaction.replace_input_history(())
        context.interaction.info("Started a new session.")

    def rename(
        self,
        context: CommandContext,
        name: Annotated[
            str | None,
            Field(description="New human-readable session name, or omit to generate one."),
        ] = None,
    ) -> None:
        """Rename the active session or generate a name automatically."""
        if name is None:
            self._session_manager.generate_session_name(self._session_name_generator)
            return
        try:
            self._session_manager.rename_session(name)
        except ValueError as error:
            raise CommandArgumentError(str(error)) from error
        context.interaction.info(f"Renamed session to '{self._session_manager.session.name}'.")

    def resume(
        self,
        context: CommandContext,
        session_id: Annotated[str, Field(description="Exact persisted session ID.")],
    ) -> None:
        """Resume a persisted session and restore its transcript and input history.

        Args:
            context (CommandContext): Command context for updating the message editor and UI.
            session_id (str): Persisted session identifier.

        Raises:
            CommandArgumentError: If the session cannot be loaded because its ID or data is invalid.
            SessionExecutionConflictError: If session execution prevents selection.
            OSError: If working storage cannot be created or inspected.
        """
        try:
            self._session_manager.load_session(session_id)
        except ValueError as error:
            raise CommandArgumentError(str(error)) from error
        session = self._session_manager.session
        context.interaction.replace_input_history(session.user_message_texts)
        context.interaction.info(f"Restoring session history for '{session.name}'...")
        self._session_manager.replay(interaction=context.interaction)
        context.interaction.info(f"Resumed session '{session.name}'.")

    async def export_async(
        self,
        context: CommandContext,
        session_id: Annotated[
            str | None,
            Field(description="Exact persisted session ID, or omit for the active session."),
            CommandCompletion(provider="sessions"),
        ] = None,
        destination: Annotated[
            str | None,
            Field(
                description="Destination path, or omit to generate a name in the current directory.",
            ),
        ] = None,
        format: Annotated[
            SessionExportFormat,
            Field(description="Export format: Markdown transcript or complete ZIP archive."),
        ] = "markdown",
    ) -> None:
        """Export the active or a selected persisted session to a file.

        Args:
            context (CommandContext): Interaction used for destination choices and status.
            session_id (str | None): Exact persisted session ID, or ``None`` to export the active
                session.
            destination (str | None): File path, or ``None`` to generate one in the current
                directory from the session identifier and export format.
            format (SessionExportFormat): Export format. Defaults to ``"markdown"``.

        Raises:
            CommandArgumentError: If the session ID is unknown, the destination or export format
                is invalid, or writing the export fails.
        """
        try:
            session = (
                await context.run_blocking_async(self._session_manager.snapshot_active_session)
                if session_id is None
                else await context.run_blocking_async(
                    self._session_manager.load_persisted_session,
                    session_id,
                )
            )
        except ValueError as error:
            raise CommandArgumentError(str(error)) from error
        try:
            target = (
                _default_export_path(session, format) if destination is None else Path(destination)
            )

            async def write_async(path: Path, overwrite: bool) -> None:
                """Publish one candidate on the command worker."""
                await context.run_blocking_async(
                    self._write_session_export,
                    session,
                    path,
                    format,
                    overwrite,
                )

            published = await write_user_file_async(
                context.interaction,
                target,
                write_async,
                run_blocking=context.run_blocking_async,
            )
        except CommandArgumentError:
            raise
        except (OSError, ValueError) as error:
            raise CommandArgumentError(str(error)) from error
        if published is None:
            context.interaction.info("Session export stopped.")
            return
        target, _ = published
        context.interaction.info(f"Exported session '{session.name or session.id}' to {target}.")

    def _write_session_export(
        self,
        session: Session,
        target: Path,
        format: SessionExportFormat,
        overwrite: bool,
    ) -> None:
        """Validate an occupied destination before looking up workspace export metadata."""
        store = self._session_manager.store
        if not overwrite and target.exists(follow_symlinks=False):
            if target.is_dir(follow_symlinks=False):
                raise ValueError("Export destination must be a file.")
            store_path = getattr(store, "path", None)
            if store_path is not None and is_sqlite_storage_path(
                target,
                Path(store_path).expanduser(),
            ):
                raise ValueError(
                    "Export destination must not be the session database or its sidecars.",
                )
            raise FileExistsError(f"Export destination already exists: {target}")
        try:
            workspace = self._export_workspace() if self._export_workspace is not None else None
        except FileExistsError as error:
            raise CommandArgumentError(str(error)) from error
        export_session(
            session,
            store,
            target,
            workspace=workspace,
            format=format,
            overwrite=overwrite,
        )

    async def session_async(
        self,
        context: CommandContext,
        action: Annotated[
            Literal["rename", "export"] | None,
            Field(description="Current-session operation, or omit to show its state."),
        ] = None,
        destination: Annotated[
            str | None,
            Field(description="Export destination path, or omit to generate a name."),
        ] = None,
        name: Annotated[
            str | None,
            Field(description="New human-readable name for rename."),
        ] = None,
        format: Annotated[
            SessionExportFormat,
            Field(description="Export format: Markdown transcript or complete ZIP archive."),
        ] = "markdown",
    ) -> None:
        """Show, rename, or export the current session.

        Args:
            context (CommandContext): Interaction used to display session state or export status.
            action (Literal["rename", "export"] | None): Operation, or ``None`` to show status.
            destination (str | None): Export path, or positional rename value for compatibility.
            name (str | None): New human-readable name for rename.
            format (SessionExportFormat): Export format. Defaults to ``"markdown"``.

        Raises:
            CommandArgumentError: If arguments do not match the selected operation.
        """
        if action == "rename":
            if format != "markdown":
                raise CommandArgumentError("The rename operation does not accept an export format.")
            if destination is not None and name is not None:
                raise CommandArgumentError("The rename operation accepts only one session name.")
            await context.run_blocking_async(
                self.rename,
                context,
                name if name is not None else destination,
            )
            return
        if action == "export":
            if name is not None:
                raise CommandArgumentError(
                    "The export operation accepts a destination, not a name.",
                )
            await self.export_async(context, destination=destination, format=format)
            return
        if destination is not None or name is not None or format != "markdown":
            raise CommandArgumentError("The session status view does not accept arguments.")
        await context.run_blocking_async(self._show_session, context)

    async def sessions_async(
        self,
        context: CommandContext,
        action: Annotated[
            Literal["new", "resume", "rename", "show", "export"] | None,
            Field(description="Session operation, or omit to list persisted sessions."),
        ] = None,
        session_id: Annotated[
            str | None,
            Field(description="Exact persisted session ID for resume, rename, or export."),
        ] = None,
        destination: Annotated[
            str | None,
            Field(description="Export destination path, or omit to generate a name."),
        ] = None,
        name: Annotated[
            str | None,
            Field(description="New human-readable name for a persisted session."),
        ] = None,
        format: Annotated[
            SessionExportFormat,
            Field(description="Export format: Markdown transcript or complete ZIP archive."),
        ] = "markdown",
    ) -> None:
        """List, create, resume, rename, or export persisted sessions.

        Args:
            context (CommandContext): Interaction used to display, restore, or export sessions.
            action (Literal["new", "resume", "rename", "show", "export"] | None):
                Persisted-session operation, or ``None`` to list sessions.
            session_id (str | None): Exact persisted session ID required by resume, rename, export.
            destination (str | None): Export path, or positional rename value for compatibility.
            name (str | None): New human-readable name for a persisted session.
            format (SessionExportFormat): Export format. Defaults to ``"markdown"``.

        Raises:
            CommandArgumentError: If required session data is missing or arguments do not match
                the selected operation.
        """
        if action is None:
            if (
                session_id is not None
                or destination is not None
                or name is not None
                or format != "markdown"
            ):
                raise CommandArgumentError("The sessions list does not accept arguments.")
            await context.run_blocking_async(self._list_sessions, context)
            return
        if action == "show":
            if (
                session_id is not None
                or destination is not None
                or name is not None
                or format != "markdown"
            ):
                raise CommandArgumentError("The show operation does not accept arguments.")
            await context.run_blocking_async(self._show_session, context)
            return
        if action == "new":
            if (
                session_id is not None
                or destination is not None
                or name is not None
                or format != "markdown"
            ):
                raise CommandArgumentError("The new operation does not accept arguments.")
            await context.run_blocking_async(self.new, context)
            return
        if action == "export":
            if session_id is None:
                raise CommandArgumentError("The export operation requires a session ID.")
            if name is not None:
                raise CommandArgumentError(
                    "The export operation accepts a destination, not a name.",
                )
            await self.export_async(
                context,
                session_id=session_id,
                destination=destination,
                format=format,
            )
            return
        if session_id is None:
            raise CommandArgumentError(f"The {action} operation requires a session ID.")
        if action == "resume":
            if destination is not None or name is not None or format != "markdown":
                raise CommandArgumentError("The resume operation does not accept a destination.")
            await context.run_blocking_async(self.resume, context, session_id)
            return
        if format != "markdown":
            raise CommandArgumentError("The rename operation does not accept an export format.")
        if destination is not None and name is not None:
            raise CommandArgumentError("The rename operation accepts only one session name.")
        rename = name if name is not None else destination
        if rename is None:
            raise CommandArgumentError("The rename operation requires a new name.")
        try:
            await context.run_blocking_async(
                self._session_manager.rename_persisted_session,
                session_id,
                rename,
            )
        except ValueError as error:
            raise CommandArgumentError(str(error)) from error
        context.interaction.info(f"Renamed session '{session_id}'.")

    def usage(
        self,
        context: CommandContext,
        scope: Annotated[
            Literal["session", "overall", "last", "all"],
            Field(description="Current session, workspace totals, last turn, or all views."),
        ] = "session",
        session_id: Annotated[
            str | None,
            Field(description="Exact saved session ID, supported with the session scope."),
        ] = None,
    ) -> None:
        """Show recorded token usage, timings, and throughput for the selected scope.

        Args:
            context (CommandContext): Interaction used to display the report.
            scope (Literal["session", "overall", "last", "all"]): Active session, all sessions in
                this workspace, the latest completed run and model request, or a combined report
                of the current session, workspace, and latest completed run.
            session_id (str | None): Select a saved session without resuming it.

        Raises:
            CommandArgumentError: If the session ID is inapplicable or the selected session
                cannot be loaded.
        """
        if session_id is not None and scope != "session":
            raise CommandArgumentError("A session ID requires the session scope.")
        active = self._session_manager.snapshot_active_session()
        sections = []
        session_header = None
        if scope in {"session", "all"}:
            selected = active
            if session_id is not None and session_id != active.id:
                try:
                    selected = self._session_manager.load_persisted_session(
                        session_id,
                        migrate=False,
                    )
                except ValueError as error:
                    raise CommandArgumentError(str(error)) from error
            session_lines = format_usage_summary(
                summarize_usage((selected,)),
                model_label=selected.model or "?",
                context_tokens=selected.context_tokens,
                context_window=selected.context_window,
            )
            heading = "Session usage" if session_id is None else f"Session usage · {selected.name}"
            sections.append([heading, *session_lines])
            session_header = session_lines[0]
        if scope in {"overall", "all"}:
            overall, skipped = self._workspace_usage(active)
            workspace_lines = (
                ["Same totals as the current session."]
                if scope == "all" and active.has_history and overall.sessions == 1
                else format_usage_summary(overall)
            )
            if skipped:
                workspace_lines.append(
                    f"Skipped {skipped:,} unreadable saved session{'s' if skipped != 1 else ''}.",
                )
            sections.append(["Workspace usage", *workspace_lines])
        if scope in {"last", "all"}:
            sections.extend(self._last_usage(active, session_header=session_header))
        context.interaction.info(
            render_terminal_text("\n\n".join("\n".join(section) for section in sections)),
        )

    def _workspace_usage(self, active: Session) -> tuple[UsageSummary, int]:
        """Read compatible workspace sessions and count those that were skipped."""
        skipped = 0

        def compatible() -> Iterator[Session]:
            """Load snapshots through the workspace boundary and retain the skip count."""
            nonlocal skipped
            if active.has_history:
                yield active
            for info in self._session_manager.store.list():
                if info.id == active.id:
                    continue
                try:
                    yield self._session_manager.load_persisted_session(info.id, migrate=False)
                except (
                    InvalidSessionSnapshotError,
                    SessionNotFoundError,
                    SessionWorkspaceMismatchError,
                ):
                    skipped += 1

        return summarize_usage(compatible()), skipped

    @staticmethod
    def _last_usage(session: Session, *, session_header: str | None) -> list[list[str]]:
        """Show the last run, with request detail reserved for the dedicated view."""
        run = next(
            (
                event.metrics
                for event in reversed(session.events)
                if isinstance(event, RunCompletedEvent)
            ),
            None,
        )
        run_lines = (
            format_run_metrics(run, model_label=run.model or "?")
            if run is not None
            else ["No completed run recorded."]
        )
        if session_header is not None:
            if run_lines[0] == session_header:
                run_lines = run_lines[1:]
            return [["Last completed run", *run_lines]]

        request = next(
            (
                event.metrics
                if isinstance(event, ModelRequestCompletedEvent)
                else event.metrics.model_calls[-1]
                for event in reversed(session.events)
                if isinstance(event, ModelRequestCompletedEvent)
                or (isinstance(event, RunCompletedEvent) and event.metrics.model_calls)
            ),
            None,
        )
        request_lines = (
            format_model_call_metrics(request, model_label=request.model or "?")
            if request is not None
            else ["No model request recorded."]
        )
        return [["Last completed run", *run_lines], ["Last model request", *request_lines]]

    def _list_sessions(self, context: CommandContext) -> None:
        """Display persisted session IDs and summaries from oldest to newest."""
        context.interaction.table(
            reversed(self._session_manager.store.list()),
            title="Persisted sessions:",
            columns=("id", "name", "updated_at", "message_count"),
            no_wrap_columns=("id",),
            wrap=False,
            max_width=None,
        )

    def _show_session(self, context: CommandContext) -> None:
        """Display the active session's concise operational state."""
        session = self._session_manager.session
        recovery_state = self._session_manager.recovery_state
        context_usage = self._format_context(session.tokens, session.context_window)
        recovery = (
            "Ready" if recovery_state is None else f"Recovery required: {recovery_state.action}"
        )
        preference = self._model_preference() if self._model_preference is not None else None
        effort = ()
        if self._model_preference is not None:
            effort = (
                {
                    "field": "Reasoning",
                    "value": (preference.reasoning_effort if preference is not None else None)
                    or "default",
                },
            )
        context.interaction.table(
            (
                {"field": "ID", "value": session.id},
                {"field": "Name", "value": session.name or "Untitled"},
                {
                    "field": "Model",
                    "value": preference.model
                    if preference is not None
                    else session.model or "Backend default",
                },
                *effort,
                {"field": "Context", "value": context_usage},
                {"field": "Conversation items", "value": len(session.messages)},
                {"field": "Compactions", "value": len(session.compactions)},
                {"field": "Recovery", "value": recovery},
                {
                    "field": "Active skills",
                    "value": ", ".join(name for name, _ in session.active_skills) or "None",
                },
                {"field": "Workspace", "value": session.workspace_id or "Unassigned"},
                {
                    "field": "Instruction directory",
                    "value": session.instruction_working_directory or "Not recorded",
                },
                {
                    "field": "Persistence",
                    "value": "Unpersisted" if session.revision == 0 else "Persisted",
                },
            ),
            title="Current session:",
            columns=("field", "value"),
        )

    @staticmethod
    def _format_context(tokens: int, context_window: int | None) -> str:
        """Format current context occupancy with capacity when it is known."""
        if context_window is None:
            return f"{format_tokens(tokens)} tokens (capacity unknown)"
        return (
            f"{format_tokens(tokens)} / {format_tokens(context_window)} tokens "
            f"({tokens / context_window:.1%})"
        )


def _default_export_path(session: Session, format: SessionExportFormat) -> Path:
    """Generate a safe, stable export filename in the current directory."""
    session_id = session.id
    if (
        len(session_id) > 100
        or not session_id.isascii()
        or any(not (character.isalnum() or character in "-_") for character in session_id)
    ):
        session_id = hashlib.sha256(session_id.encode("utf-8", errors="surrogatepass")).hexdigest()
    extension = "zip" if format == "archive" else "md"
    return Path.cwd() / f"{constants.APP_NAME}-session-{session_id}.{extension}"
