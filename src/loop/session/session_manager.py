"""Session manager for handling user sessions."""

import asyncio
import json
import logging
import os
import shutil
import sqlite3
from asyncio import current_task
from collections.abc import AsyncIterable, Awaitable, Callable, Generator, Iterable
from contextlib import AbstractContextManager, ExitStack, contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import fields, replace
from datetime import datetime
from functools import partial
from pathlib import Path
from threading import Event, Lock, RLock, get_ident
from typing import Any

from ..errors import Problem, ProblemException, log_problem
from ..interaction import ConsoleInteraction, Interaction, InteractionOutput, ResponsePresenter
from ..models import (
    AgentRunStopReason,
    ContentArtifact,
    ContextReference,
    ConversationItem,
    Message,
    ModelAssignment,
    ModelContextItem,
    ModelPreference,
    Reasoning,
    Response,
    ResponseEvent,
    RunMetrics,
    RunTiming,
    ToolCall,
    ToolResult,
)
from ..permissions import AuthorizationResult
from ..response import ResponseCollector
from ..telemetry import (
    TelemetryContext,
    telemetry_activity,
    telemetry_audit,
    telemetry_error,
    telemetry_span,
)
from ..utils import (
    PathHolder,
    PathReference,
    bound_tool_result,
    cached_metadata,
    cached_path,
    content_digest,
    content_identity,
    encode_content_cursor,
    ensure_private_directory,
    filesystem_uuid,
    format_tokens,
    get_binary,
    new_uuid,
    open_private_directory,
    register_cached_metadata,
    run_in_worker_async,
    sha256_digest,
    store_content,
    utc_now,
    validate_content_handle,
)
from ..utils.path import private_directory_lock
from .models import (
    SESSION_NAME_SOURCE_GENERATED,
    SESSION_NAME_SOURCE_INITIAL,
    Compaction,
    CompactionEvent,
    InputConsumedEvent,
    InputDeliveredEvent,
    InputPriorityChangedEvent,
    InputQueuedEvent,
    InputRecalledEvent,
    InputRejectedEvent,
    InteractionRequestedEvent,
    InteractionSettledEvent,
    ModelRequestCompletedEvent,
    ModelWindowConflictError,
    PermissionEvent,
    ResponsePersisted,
    RunCompletedEvent,
    RunFailedEvent,
    RunRetryStartedEvent,
    RunSegmentCompletedEvent,
    RunStartedEvent,
    SessionEventModel,
    SessionExecutionConflictError,
    SessionNameContext,
    SessionNameGenerator,
    SessionRecoveryState,
    SessionWorkspaceMismatchError,
    ToolExecutionCompletedEvent,
    ToolExecutionStartedEvent,
    TurnRecalledEvent,
)
from .naming import BackendSessionNameGenerator, initial_session_name
from .session import Session
from .store import MemorySessionStore, SessionStore, WorkingDirectoryBinding
from .usage import PrefillCalibration, audit_usage
from .window import ModelDispatch, ModelWindow

type ExecutionKey = tuple[tuple[str, str | int], str]
type ExecutionOwner = tuple[int, int, int | None]

_LOGGER = logging.getLogger(__name__)
_EXECUTION_OWNERS: dict[ExecutionKey, tuple[ExecutionOwner, int]] = {}
_EXECUTION_OWNERS_LOCK = Lock()
_SESSION_SELECTION: ContextVar[object | None] = ContextVar("loop_session_selection", default=None)


def _execution_owner(manager: SessionManager) -> ExecutionOwner:
    """Identify one synchronous thread or asynchronous task execution owner."""
    try:
        task = current_task()
    except RuntimeError:
        task = None
    return (id(manager), get_ident(), id(task) if task is not None else None)


class SessionManager:
    """Manage user sessions, including persistence and interaction.

    Args:
        interaction (Interaction | None): Service used for user input and output. Defaults to a
            console interaction.
        session (Session | str | None): Active session or persisted session identifier to load.
            Defaults to a fresh session.
        session_store (SessionStore | None): Store used to persist and retrieve sessions. Defaults
            to an instance-local memory store.
        workspace_id (str | None): Durable workspace identity owning every managed session.
        async_blocking_runner (Callable[..., Awaitable[Any]] | None): Application-owned bounded
            worker used for synchronous persistence from async workflows. Defaults to a shared
            bounded process worker.

    Raises:
        SessionNotFoundError: If the requested persisted session does not exist.
        UnsupportedConversationItemError: If a serialized conversation item type is unsupported.
        ValueError: If the session or persisted format is invalid.
        OSError: Working storage cannot be prepared for interaction recovery.
        SessionExecutionConflictError: Another harness owns a session requiring recovery.
    """

    _state_lock: RLock
    _execution_depth: int
    _execution_resources: ExitStack
    _selection_block_depth: int
    _command_job_depth: int
    _interaction: Interaction
    _temporary_directory: PathHolder | None
    _session: Session
    _session_store: SessionStore
    _workspace_id: str | None
    _async_blocking_runner: Callable[..., Awaitable[Any]] | None
    _response_persisted_observers: list[tuple[object, Callable[[ResponsePersisted], None]]]
    _response_persisted_observers_lock: Lock
    _allowed_model_route: tuple[str, str] | None
    _persistence_lock: Lock
    _commit_lock: Lock
    _async_commit_lock: asyncio.Lock
    _context_window_target: tuple[str, str] | None
    _prefill_calibration: PrefillCalibration

    def __init__(
        self,
        interaction: Interaction | None = None,
        session: Session | str | None = None,
        session_store: SessionStore | None = None,
        workspace_id: str | None = None,
        async_blocking_runner: Callable[..., Awaitable[Any]] | None = None,
    ) -> None:
        self._state_lock = RLock()
        self._execution_depth = 0
        self._execution_resources = ExitStack()
        self._selection_block_depth = 0
        self._command_job_depth = 0
        self._interaction = interaction or ConsoleInteraction()
        self._session_store = session_store or MemorySessionStore()
        self._async_blocking_runner = async_blocking_runner
        self._response_persisted_observers = []
        self._response_persisted_observers_lock = Lock()
        self._allowed_model_route = None
        self._persistence_lock = Lock()
        self._commit_lock = Lock()
        self._async_commit_lock = asyncio.Lock()
        self._prefill_calibration = PrefillCalibration()
        if workspace_id == "":
            raise ValueError("Workspace identifier must not be empty.")
        self._workspace_id = workspace_id
        self._temporary_directory = None

        if session and isinstance(session, (str, Session)):
            self.load_session(session)
        else:
            self._select_session(Session(workspace_id=self._workspace_id))

    @property
    def session(self) -> Session:
        """Return the active session.

        Returns:
            Session: The mutable session used by the loop.
        """
        with self._state_lock:
            return self._session

    def snapshot_active_session(self) -> Session:
        """Capture the active session between commits for a consistent read.

        Returns:
            Session: Detached conversation and metadata from the same revision.
        """
        with self._state_lock:
            return deepcopy(self._session)

    @property
    def temporary_directory(self) -> PathReference:
        """Return the stable path reference following the active session.

        Returns:
            PathReference: Private working directory shared by file tools and commands. Durable
                stores retain it across restarts; in-memory stores retain it for their lifetime.

        Raises:
            ValueError: The session identity is empty or storage is aliased, not private, or
                owned by another user.
            OSError: The working directory cannot be created or inspected.
            SessionExecutionConflictError: Another harness owns this session's working storage.
        """
        with self._state_lock:
            if self._temporary_directory is None:
                with self._session_directory(self._session.id) as directory:
                    self._temporary_directory = PathHolder(directory)
            return self._temporary_directory

    @contextmanager
    def _session_directory(self, session_id: str) -> Generator[Path]:
        """Hold ownership of a validated generation without replacing lost data."""
        if not session_id:
            raise ValueError("Session identifier must not be empty.")
        root = self._session_store.temporary_root
        existing = self._session_store.working_binding(session_id)
        try:
            ensure_private_directory(root, create=existing is None or existing.retired)
        except OSError as error:
            raise ValueError(
                "Session working storage recovery failed: namespace unavailable.",
            ) from error
        locks = root / ".locks"
        ensure_private_directory(locks)
        identity = sha256_digest(session_id.encode("utf-8", errors="surrogatepass"))
        with ExitStack() as resources:
            try:
                resources.enter_context(private_directory_lock(locks, identity))
            except BlockingIOError as error:
                raise SessionExecutionConflictError(session_id) from error
            yield self._bound_directory(session_id, root, identity)

    def working_directory_allows_private_names(self) -> bool:
        """Report whether the current bound generation contains only agent-owned data.

        Returns:
            bool: Whether fresh-data authority was durably assigned to this generation.

        Raises:
            ValueError: The store's private namespace is unsafe.
            OSError: The current working storage cannot be inspected.
        """
        with self._state_lock:
            directory = Path(self.temporary_directory)
            binding = self._session_store.working_binding(self._session.id)
            with open_private_directory(directory) as descriptor:
                details = os.fstat(descriptor)
                return (
                    binding is not None
                    and not binding.retired
                    and binding.ordinary_names
                    and binding.matches(details.st_dev, details.st_ino, filesystem_uuid(descriptor))
                )

    def _bound_directory(self, session_id: str, root: Path, identity: str) -> Path:
        """Validate durable identity or commit an independently created/adopted generation."""
        binding = self._session_store.working_binding(session_id)
        existing = binding if binding is not None and not binding.retired else None
        scratch_roots = self._session_store.scratch_roots
        legacy = root / identity
        adopted = binding is None and (legacy.exists() or legacy.is_symlink())
        if existing is None:
            if adopted:
                directory = legacy
            elif scratch_roots:
                for candidate in scratch_roots:
                    try:
                        ensure_private_directory(candidate)
                    except OSError, ValueError:
                        continue
                    root = candidate
                    break
                else:
                    raise ValueError(
                        "Session working storage recovery failed: no private namespace available.",
                    )
                directory = root / new_uuid().hex / "files"
            else:
                directory = root / (identity + "." + str(new_uuid())) / "files"
        else:
            generation = Path(existing.generation)
            if generation.is_absolute():
                root = generation.parent.parent
                valid = existing.external_root(scratch_roots) is not None
            else:
                parts = generation.parts
                valid = parts == (identity,) or (
                    len(parts) == 2 and parts[0].startswith(identity + ".") and parts[1] == "files"
                )
            if not valid:
                raise ValueError("Session working storage recovery failed: invalid binding.")
            directory = root / generation
        if existing is not None and root in scratch_roots:
            try:
                ensure_private_directory(root, create=False)
            except OSError as error:
                raise ValueError(
                    "Session working storage recovery failed: namespace unavailable.",
                ) from error
        descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            return self._working_directory(
                session_id,
                directory,
                (root, descriptor),
                existing,
                adopted,
            )
        finally:
            os.close(descriptor)

    def _working_directory(
        self,
        session_id: str,
        directory: Path,
        anchor: tuple[Path, int],
        binding: WorkingDirectoryBinding | None,
        adopted: bool,
    ) -> Path:
        """Validate or create storage through an approved namespace descriptor."""
        root, _ = anchor
        create = binding is None and not adopted
        try:
            if directory.parent != root and not adopted:
                ensure_private_directory(directory.parent, create=create, anchor=anchor)
            with open_private_directory(directory, create=create, anchor=anchor) as descriptor:
                details = os.fstat(descriptor)
                volume_uuid = filesystem_uuid(descriptor)
        except OSError as error:
            if binding is None:
                raise
            raise ValueError(
                "Session working storage recovery failed: root unavailable.",
            ) from error
        if binding is not None:
            if not binding.matches(details.st_dev, details.st_ino, volume_uuid):
                if (
                    binding.has_legacy_device_mismatch(details.st_dev, details.st_ino, volume_uuid)
                    and binding.external_root(self._session_store.scratch_roots) is not None
                ):
                    raise ValueError(
                        "Session working storage recovery failed: identity changed. "
                        "Exit Loop and preview an owner-reviewed copy with "
                        "loop recover --dry-run.",
                    )
                raise ValueError("Session working storage recovery failed: identity changed.")
            if binding.volume_uuid is None and volume_uuid is not None:
                self._session_store.bind_working_directory(
                    session_id,
                    replace(binding, volume_uuid=volume_uuid),
                )
                telemetry_audit(
                    "session.working_directory.volume_bound",
                    session_id=session_id,
                )
            return directory
        self._session_store.bind_working_directory(
            session_id,
            WorkingDirectoryBinding(
                str(
                    directory
                    if root in self._session_store.scratch_roots
                    else directory.relative_to(root),
                ),
                details.st_dev,
                details.st_ino,
                ordinary_names=not adopted,
                volume_uuid=volume_uuid,
            ),
        )
        telemetry_audit(
            "session.working_directory.bound",
            session_id=session_id,
            ordinary_names=not adopted,
        )
        return directory

    def discard_working_directory(self) -> None:
        """Retire current working storage before cleaning it, preserving conversation history.

        Commit a fresh generation before cleanup. Old descriptors and macOS descendants
        are not revoked; retirement never reuses their former location. Remove the generation
        parent only when empty, preserving unrelated contents and adopted legacy namespaces.

        Raises:
            SessionExecutionConflictError: An operation or another harness owns this session.
            ValueError: The current storage identity is unsafe or missing.
            OSError: Retirement or cleanup fails; a committed retirement remains in effect.
        """
        with self._state_lock:
            self._check_session_selection()
            root = self._session_store.temporary_root
            identity = sha256_digest(self._session.id.encode("utf-8", errors="surrogatepass"))
            with self._session_directory(self._session.id) as directory:
                binding = self._session_store.working_binding(self._session.id)
                self._session_store.bind_working_directory(
                    self._session.id,
                    replace(binding, retired=True),
                )
                telemetry_audit("session.working_directory.retired", session_id=self._session.id)
                replacement = self._bound_directory(self._session.id, root, identity)
                if self._temporary_directory is not None:
                    self._temporary_directory.set(replacement)
                shutil.rmtree(directory)
                if directory.parent != root:
                    directory.parent.rmdir()

    def _select_session(self, session: Session, directory: Path | None = None) -> None:
        """Publish a session using its held generation or a newly acquired storage lease."""
        with self._state_lock, ExitStack() as resources:
            self._check_session_selection()
            if self._temporary_directory is not None:
                if directory is None:
                    directory = resources.enter_context(self._session_directory(session.id))
                self._temporary_directory.set(directory)
            self._session = session
            window = session.window
            self._context_window_target = (
                (window.route, window.model) if window is not None else None
            )

    def _check_session_selection(self) -> None:
        """Refuse a selection that would retarget a running conversation's services."""
        if self._selection_block_depth or (
            self._execution_depth and _SESSION_SELECTION.get() is not self
        ):
            raise SessionExecutionConflictError(self._session.id)

    @property
    def interaction(self) -> Interaction:
        """Return the service used for user input and output.

        Returns:
            Interaction: The configured interaction service.
        """
        return self._interaction

    @property
    def store(self) -> SessionStore:
        """Return the session store used for persistence.

        Returns:
            SessionStore: The configured session store.
        """
        return self._session_store

    def set_async_blocking_runner(
        self,
        runner: Callable[..., Awaitable[Any]],
    ) -> None:
        """Use an application-owned worker for synchronous async-path persistence.

        Args:
            runner (Callable[..., Awaitable[Any]]): Bounded worker that invokes a synchronous
                function and returns its result.

        Returns:
            None: The async persistence worker is configured.
        """
        self._async_blocking_runner = runner

    @property
    def messages(self) -> list[ConversationItem]:
        """Return the current conversation history.

        Returns:
            list[ConversationItem]: Items accumulated during the conversation.
        """
        return self._session.messages

    @contextmanager
    def observe_responses(
        self,
        observer: Callable[[ResponsePersisted], None],
    ) -> Generator[None]:
        """Observe responses while this context is active.

        Every observer receives a typed notification after a response commit succeeds. Multiple
        observers can be active at once, and each registration is removed when its context exits.

        Args:
            observer (Callable[[ResponsePersisted], None]): Non-blocking handler invoked after a
                response is persisted.

        Yields:
            None: The response observation remains active for the duration of the context.
        """
        subscription = object()
        with self._response_persisted_observers_lock:
            self._response_persisted_observers.append((subscription, observer))
        try:
            yield
        finally:
            with self._response_persisted_observers_lock:
                self._response_persisted_observers[:] = [
                    entry
                    for entry in self._response_persisted_observers
                    if entry[0] is not subscription
                ]

    def next_message_span(self) -> AbstractContextManager[TelemetryContext | None]:
        """Return the correlation span for the next submitted user message.

        Returns:
            AbstractContextManager[TelemetryContext | None]: Active span or a no-op context
                manager.
        """
        message_sequence = sum(
            isinstance(item, Message) and item.role == "user" for item in self._session.messages
        )
        return telemetry_span(
            session_id=self._session.id,
            message_sequence=message_sequence,
        )

    @contextmanager
    def execution(
        self,
        *,
        allow_session_selection: bool = False,
    ) -> Generator[Path | None]:
        """Capture session storage and hold native ownership until all nested operations settle.

        Native locks serialize cooperating harnesses; they do not revoke detached descendants'
        descriptors. Model and tool execution prevents session selection. Conversation input may
        permit selection while idle; nested operation leases capture the newly selected resource.

        Args:
            allow_session_selection (bool): Permit idle conversation commands to select a session.
                Defaults to ``False``. Nested model and tool leases still prohibit selection.

        Yields:
            Path | None: Captured working root, or ``None`` for idle selection admission.

        Raises:
            SessionExecutionConflictError: If another thread, task, or process owns the session.
            ValueError: Working storage is missing or unsafe.
            OSError: Working storage cannot be inspected or locked.
        """
        with self._execution(allow_session_selection=allow_session_selection) as directory:
            yield directory

    @contextmanager
    def interaction_execution(self, session_id: str | None = None) -> Generator[None]:
        """Retain the selected session's ownership through a blocking interaction's settlement.

        Share this manager's existing execution lease across its owner and UI tasks, or acquire
        ownership when an idle command has none. Prevent selection until all shared leases settle.

        Args:
            session_id (str | None): Request's captured session identity. Defaults to the current
                session when absent; a different identity is rejected.

        Yields:
            None: Control while the interaction retains native session ownership.

        Raises:
            ValueError: The request belongs to another session or working storage is unsafe.
            OSError: Working storage cannot be inspected or locked.
            SessionExecutionConflictError: Another manager or process owns the session.
        """
        with self._execution(session_id=session_id, share_owner=True):
            yield

    @contextmanager
    def command_job_storage(self, session_id: str) -> Generator[None]:
        """Pin the job's session and scratch while allowing its harness to start another turn.

        Args:
            session_id (str): Session captured when reserving the command job.

        Yields:
            None: Control while the native storage lock and session selection guard are held.

        Raises:
            ValueError: The selected session or its working storage is invalid.
            OSError: The working directory cannot be inspected or locked.
            SessionExecutionConflictError: A different manager or process holds the session.
        """
        with self._execution(session_id=session_id, share_owner=True, command_job=True):
            yield

    @contextmanager
    def _execution(
        self,
        *,
        allow_session_selection: bool = False,
        session_id: str | None = None,
        share_owner: bool = False,
        command_job: bool = False,
    ) -> Generator[Path | None]:
        """Admit an execution or retain its resource for the same manager's interaction task."""
        resources = ExitStack()
        with self._state_lock:
            if session_id is not None and session_id != self._session.id:
                raise ValueError("Interaction belongs to another session.")
            key = (
                (("manager", id(self)), "selection")
                if allow_session_selection
                else (("store", str(self._session_store.temporary_root)), self._session.id)
            )
            owner = _execution_owner(self)
            with _EXECUTION_OWNERS_LOCK:
                existing = _EXECUTION_OWNERS.get(key)
                if existing is not None:
                    registered, depth = existing
                    if registered[0] != id(self):
                        raise SessionExecutionConflictError(self._session.id)
                    # Detached jobs keep this manager's native lock and generation, but no
                    # foreground owner. A new turn may claim foreground until it settles.
                    if allow_session_selection or depth != self._command_job_depth:
                        if share_owner:
                            owner = registered
                        elif registered != owner:
                            raise SessionExecutionConflictError(self._session.id)
                depth = existing[1] + 1 if existing is not None else 1
                # Reserve this session before storage work without blocking other owners.
                _EXECUTION_OWNERS[key] = (owner, depth)
            if not allow_session_selection and self._selection_block_depth == 0:
                try:
                    _ = self.temporary_directory
                    root = self._session_store.temporary_root
                    identity = sha256_digest(
                        self._session.id.encode("utf-8", errors="surrogatepass"),
                    )
                    resources.enter_context(private_directory_lock(root / ".locks", identity))
                    selected = self._bound_directory(self._session.id, root, identity)
                    self._temporary_directory.set(selected)
                    self._execution_resources = resources
                except BaseException as error:
                    try:
                        resources.close()
                    finally:
                        with _EXECUTION_OWNERS_LOCK:
                            del _EXECUTION_OWNERS[key]
                    if isinstance(error, BlockingIOError):
                        raise SessionExecutionConflictError(self._session.id) from error
                    raise
            self._execution_depth += 1
            if command_job:
                self._command_job_depth += 1
            if not allow_session_selection:
                self._selection_block_depth += 1
            captured = None if allow_session_selection else Path(self.temporary_directory)
        token = _SESSION_SELECTION.set(self if allow_session_selection else None)
        try:
            yield captured
        finally:
            _SESSION_SELECTION.reset(token)
            with self._state_lock:
                self._execution_depth -= 1
                if command_job:
                    self._command_job_depth -= 1
                if not allow_session_selection:
                    self._selection_block_depth -= 1
                with _EXECUTION_OWNERS_LOCK:
                    current_owner, depth = _EXECUTION_OWNERS[key]
                    if depth == 1:
                        del _EXECUTION_OWNERS[key]
                    else:
                        _EXECUTION_OWNERS[key] = (current_owner, depth - 1)
                if depth == 1 and not allow_session_selection:
                    self._execution_resources.close()

    def response(
        self,
        events: Iterable[ResponseEvent],
        *,
        debug: bool = False,
        interaction: InteractionOutput | None = None,
    ) -> Response:
        """Display and collect normalized response events.

        Collection leaves session history and persistence unchanged. The event producer owns
        stream cleanup on failure.

        Args:
            events (Iterable[ResponseEvent]): Response events to display and collect.
            debug (bool): Whether to display every raw response event. Defaults to ``False``.
            interaction (InteractionOutput | None): Presentation override. Defaults to the
                configured interaction.

        Returns:
            Response: The collected answer, reasoning, tool calls, items, usage, and model.

        Raises:
            BackendResponseError: If completion is missing or any event follows completion.
        """
        output = interaction or self._interaction
        collector = ResponseCollector()
        presenter = ResponsePresenter(output)
        with output.response_context():
            for event in events:
                if debug:
                    output.debug(event)
                collector.add(event)
                presenter.present(event)
        return collector.finish()

    async def response_async(
        self,
        events: AsyncIterable[ResponseEvent],
        *,
        debug: bool = False,
        interaction: InteractionOutput | None = None,
    ) -> Response:
        """Present and collect an asynchronous normalized response stream.

        Collection does not mutate or persist the session. The event producer retains ownership
        of its stream and must close it on failure or cancellation.

        Args:
            events (AsyncIterable[ResponseEvent]): Response events in backend order.
            debug (bool): Whether to display every raw response event. Defaults to ``False``.
            interaction (InteractionOutput | None): Output override. Defaults to the configured
                interaction.

        Returns:
            Response: Authoritative final content, tool calls, items, usage, and model.

        Raises:
            BackendResponseError: If completion is missing or any event follows completion.
            asyncio.CancelledError: If the collecting task is cancelled.
        """
        output = interaction or self._interaction
        collector = ResponseCollector()
        presenter = ResponsePresenter(output)
        with output.response_context():
            async for event in events:
                if debug:
                    output.debug(event)
                collector.add(event)
                presenter.present(event)
        return collector.finish()

    def replay(self, *, interaction: Interaction | None = None) -> None:
        """Display the active session timeline in its original durable order.

        Args:
            interaction (Interaction | None): Presentation override. Defaults to the configured
                interaction.
        """
        output = interaction or self._interaction
        for event in self._session.events:
            if isinstance(event, CompactionEvent):
                compaction = self._session.compactions[event.compaction_index]
                before = compaction.input_tokens_before
                after = compaction.input_tokens_after
                if before is not None and after is not None and before != after:
                    output.info(
                        f"Compacted session context from {format_tokens(before)} "
                        f"to {format_tokens(after)} tokens.",
                    )
                else:
                    output.info("Compacted session context.")
                continue
            if isinstance(event, PermissionEvent):
                if event.result.prompted:
                    decision = event.result.decision.value
                    if event.result.approval_choice is not None:
                        decision += f" ({event.result.approval_choice.value})"
                    output.permission(
                        event.result.prompt or "Permission requested.",
                        decision,
                    )
                continue
            if isinstance(event, RunCompletedEvent):
                output.run_metrics(event.metrics)
                continue
            if isinstance(event, TurnRecalledEvent):
                output.info("A user message was recalled.")
                continue
            if isinstance(
                event,
                (
                    ToolExecutionStartedEvent,
                    ToolExecutionCompletedEvent,
                    InputQueuedEvent,
                    InputPriorityChangedEvent,
                    InputDeliveredEvent,
                    InputConsumedEvent,
                    InputRejectedEvent,
                    InputRecalledEvent,
                    InteractionRequestedEvent,
                    InteractionSettledEvent,
                    ModelRequestCompletedEvent,
                    RunFailedEvent,
                    RunRetryStartedEvent,
                    RunSegmentCompletedEvent,
                    RunStartedEvent,
                ),
            ):
                continue
            item = self._session.messages[event.item_index]
            if isinstance(item, Message):
                display = output.user if item.role == "user" else output.answer
                display(item.content)
            elif isinstance(item, Reasoning):
                output.reasoning(item.summary or item.content)
            elif isinstance(item, ToolCall):
                output.tool_call(item.name, item.arguments)

    @property
    def assignment(self) -> ModelAssignment | None:
        """Return the durable model assignment for the active session.

        Returns:
            ModelAssignment | None: Session assignment, or ``None`` when unknown.
        """
        return self._session.assignment

    @assignment.setter
    def assignment(self, value: ModelAssignment | None) -> None:
        """Set the durable model assignment for the active session.

        Args:
            value (ModelAssignment | None): Assignment to persist, or ``None`` to clear it.
        """
        self._session.assignment = value

    def refresh_model_context(self, route: str, target: ModelAssignment | None) -> None:
        """Refresh context capacity and retain the saved provider assignment.

        Args:
            route (str): Deployment serving the selected model.
            target (ModelAssignment | None): Selected model and known capacity, when available.
        """
        resolved = (route, target.model) if target is not None else None
        with self._state_lock:
            window = self._session.window
            if window is None:
                self.assignment = target
            elif target is not None and resolved in (
                self._context_window_target,
                (window.route, window.model),
            ):
                self._session.context_window = target.context_window
            else:
                return
            self._context_window_target = resolved

    def model_context_window(
        self,
        window: ModelWindow | None,
        *,
        selected_capacity: int | None,
    ) -> int | None:
        """Size a model request using the capacity associated with its route and model.

        Args:
            window (ModelWindow | None): Model window to size, or None for the active window.
            selected_capacity (int | None): Capacity resolved for the newly selected target.

        Returns:
            int | None: Applicable session or selected capacity, if known.
        """
        with self._state_lock:
            window = self._session.window if window is None else window
            # Sessions without a recorded target use their unscoped capacity.
            if window is not None and self._context_window_target not in (
                None,
                (window.route, window.model),
            ):
                return selected_capacity
            return self._session.context_window

    @property
    def model_context(self) -> list[ModelContextItem]:
        """Return hydrated context bounded by the latest compaction checkpoint.

        Returns:
            list[ModelContextItem]: Replacement context and subsequent history with verified
                reference payloads materialized once per immutable version.

        Raises:
            ValueError: If referenced content is missing, corrupt, or inconsistent with its
                occurrence metadata.
        """
        return self.hydrate_context(self._session.model_context())

    async def model_context_async(self) -> list[ModelContextItem]:
        """Return hydrated context after loading immutable references in a bounded worker.

        Returns:
            list[ModelContextItem]: Detached, hydrated context bounded by the latest compaction
                checkpoint.

        Raises:
            ValueError: If referenced content is missing, corrupt, or inconsistent with its
                occurrence metadata.
            asyncio.CancelledError: If reference loading is cancelled after it settles.
        """
        return await self.hydrate_context_async(self._session.model_context())

    def hydrate_context(self, context: list[ModelContextItem]) -> list[ModelContextItem]:
        """Verify and hydrate attachments in a planned provider context.

        Args:
            context (list[ModelContextItem]): Staged canonical and model-only items.

        Returns:
            list[ModelContextItem]: Input items in the same order with immutable payloads materialized.

        Raises:
            ValueError: A referenced payload is missing or disagrees with its identity.
        """
        return self._hydrate_model_context(context, self._session_store)

    async def hydrate_context_async(
        self,
        context: list[ModelContextItem],
    ) -> list[ModelContextItem]:
        """Verify and hydrate planned context in a bounded worker.

        Args:
            context (list[ModelContextItem]): Staged canonical and model-only items.

        Returns:
            list[ModelContextItem]: Detached input items in the same order with verified payloads.

        Raises:
            ValueError: A referenced payload is missing or disagrees with its identity.
            asyncio.CancelledError: Attachment verification was cancelled.
        """
        return await self._run_blocking_async(
            self._hydrate_model_context,
            deepcopy(context),
            self._session_store,
        )

    @staticmethod
    def _hydrate_model_context(
        context: list[ModelContextItem],
        session_store: SessionStore,
    ) -> list[ModelContextItem]:
        """Materialize and validate immutable reference payloads for a detached context."""
        if not any(isinstance(item, Message) and item.context for item in context):
            return context
        supplied_bytes = {}
        supplied_tails = {}
        hydrated = []
        for item in context:
            if not isinstance(item, Message) or not item.context:
                hydrated.append(item)
                continue
            references = []
            for reference in item.context:
                if reference.handle is None:
                    raise ValueError(
                        f"Referenced snapshot '{reference.path}' has no artifact handle.",
                    )
                if reference.version is None:
                    raise ValueError(
                        f"Referenced snapshot '{reference.path}' has no artifact identity.",
                    )
                try:
                    validate_content_handle(reference.handle)
                except ValueError as error:
                    raise ValueError(
                        f"Referenced snapshot '{reference.path}' has an invalid artifact handle.",
                    ) from error
                stored = session_store.load_reference(reference.version)
                if stored is None:
                    raise ValueError(f"Referenced snapshot '{reference.path}' is unavailable.")
                digest = content_digest(stored)
                content = stored
                if digest != reference.version or reference.size_bytes != len(content):
                    raise ValueError(
                        f"Referenced snapshot '{reference.path}' failed integrity validation.",
                    )
                previously_supplied = supplied_bytes.get(digest, 0)
                payload_start = min(previously_supplied, reference.included_bytes)
                reused = reference.included_bytes > 0 and (
                    previously_supplied >= reference.included_bytes
                )
                supplied_bytes[digest] = max(previously_supplied, reference.included_bytes)
                included = content[payload_start : reference.included_bytes]
                tail_start = reference.tail_start_byte
                tail = None
                if tail_start is not None:
                    previous_tail_start = supplied_tails.get(digest, len(content))
                    reused_tail = (
                        previously_supplied >= len(content) or previous_tail_start <= tail_start
                    )
                    tail = b"" if reused_tail else content[tail_start:]
                    supplied_tails[digest] = min(tail_start, previous_tail_start)
                try:
                    hydrated_content = included.decode("utf-8")
                except UnicodeDecodeError as error:
                    if reference.media_type and not reference.media_type.startswith("text/"):
                        hydrated_content = included
                    else:
                        raise ValueError(
                            f"Referenced snapshot '{reference.path}' has an invalid UTF-8 "
                            "boundary.",
                        ) from error
                if tail is not None:
                    try:
                        tail = tail.decode("utf-8")
                    except UnicodeDecodeError as error:
                        raise ValueError(
                            f"Referenced snapshot '{reference.path}' has an invalid UTF-8 "
                            "boundary.",
                        ) from error
                references.append(
                    reference.model_copy(
                        update={
                            "content": hydrated_content,
                            "payload_start_bytes": payload_start,
                            "reused": reused,
                            "tail_content": tail,
                        },
                    ),
                )
            hydrated.append(item.model_copy(update={"context": tuple(references)}))
        return hydrated

    @property
    def recovery_state(self) -> SessionRecoveryState | None:
        """Return the active session's required recovery boundary.

        Returns:
            SessionRecoveryState | None: Pending recovery state, or ``None`` when the latest run
                ended cleanly.
        """
        return self._session.recovery_state()

    @property
    def recovery_pending(self) -> bool:
        """Return whether the active session has an unresolved durable run boundary.

        Returns:
            bool: Whether recovery must settle before starting a new agent run.
        """
        return self.recovery_state is not None

    @property
    def retry_pending(self) -> bool:
        """Return whether the active durable run has a failed event awaiting retry.

        Returns:
            bool: Whether the latest run-state event permits ``/retry``.
        """
        return self._session.retry_pending

    @property
    def continuable(self) -> bool:
        """Return whether a durable run boundary can be resumed with ``/continue``.

        Returns:
            bool: Whether recovery is pending.
        """
        return self.recovery_pending

    @property
    def queued_input_can_resume(self) -> bool:
        """Return whether queued input may resume an interrupted or steered run.

        Returns:
            bool: Whether the latest run ended through interruption or steering.
        """
        if self._session.active_run is not None:
            return False
        return next(
            (
                event.stop_reason in {AgentRunStopReason.CANCELLED, AgentRunStopReason.STEERED}
                for event in reversed(self._session.events)
                if isinstance(event, RunCompletedEvent)
            ),
            False,
        )

    def record_run_failure(self) -> None:
        """Persist a recoverable failure marker for the current run.

        Raises:
            RuntimeError: If there is no active run or it already has a pending failure.
        """
        self._commit(lambda session: session.record_run_failure())

    async def record_run_failure_async(self) -> None:
        """Persist a recoverable run failure through the async session writer.

        Raises:
            RuntimeError: If there is no active run or it already has a pending failure.
            asyncio.CancelledError: If persistence settles after cancellation.
        """
        await self._commit_async(lambda session: session.record_run_failure())

    def begin_run_retry(self) -> None:
        """Persist explicit authorization to retry the current failed run.

        Raises:
            RuntimeError: If the active run has no recorded failure to retry.
        """
        self._commit(lambda session: session.begin_run_retry())

    async def begin_run_retry_async(self) -> None:
        """Persist explicit retry authorization through the async session writer.

        Raises:
            RuntimeError: If the active run has no recorded failure to retry.
            asyncio.CancelledError: If persistence settles after cancellation.
        """
        await self._commit_async(lambda session: session.begin_run_retry())

    def begin_run(self) -> RunStartedEvent:
        """Persist a unique run identity before invoking model or tool work.

        Returns:
            RunStartedEvent: Durable identity and start time for the active run.

        Raises:
            RuntimeError: If another durable run is still active.
        """
        if self._session.active_run_id is not None:
            raise RuntimeError("A durable session run is already active.")
        event = RunStartedEvent(
            id=str(new_uuid()),
            created_at=utc_now(),
            run_id=str(new_uuid()),
            started_at=utc_now(),
        )
        self._persist_event(event)
        return event

    async def begin_run_async(self) -> RunStartedEvent:
        """Persist a unique run identity before async model or tool work.

        Returns:
            RunStartedEvent: Durable identity and start time for the active run.

        Raises:
            RuntimeError: If another durable run is still active.
            asyncio.CancelledError: If persistence settles after cancellation.
        """
        if self._session.active_run_id is not None:
            raise RuntimeError("A durable session run is already active.")
        event = RunStartedEvent(
            id=str(new_uuid()),
            created_at=utc_now(),
            run_id=str(new_uuid()),
            started_at=utc_now(),
        )
        await self._persist_event_async(event)
        return event

    def queue_input(
        self,
        content: str,
        *,
        priority: int,
        bypass_commands: bool = False,
    ) -> InputQueuedEvent:
        """Durably accept one input before the controller acknowledges it.

        Args:
            content (str): User-provided message text.
            priority (int): Mailbox priority used to restore accepted inputs.
            bypass_commands (bool): Whether to route the text directly as message content.
                Defaults to ``False``.

        Returns:
            InputQueuedEvent: Persisted identity and ordering metadata for the input.

        Raises:
            TypeError: If content is not text.
        """
        if not isinstance(content, str):
            raise TypeError("Input content must be text.")
        event = self._new_input_event(self._session, content, priority, bypass_commands)
        self._persist_event(event)
        return event

    async def queue_input_async(
        self,
        content: str,
        *,
        priority: int,
        bypass_commands: bool = False,
    ) -> InputQueuedEvent:
        """Durably accept one input through the async session writer.

        Args:
            content (str): User-provided message text.
            priority (int): Mailbox priority used to restore accepted inputs.
            bypass_commands (bool): Whether to route the text directly as message content.
                Defaults to ``False``.

        Returns:
            InputQueuedEvent: Persisted identity and ordering metadata for the input.

        Raises:
            TypeError: If content is not text.
            asyncio.CancelledError: If persistence settles after cancellation.
        """
        if not isinstance(content, str):
            raise TypeError("Input content must be text.")
        event = self._new_input_event(self._session, content, priority, bypass_commands)
        await self._persist_event_async(event)
        return event

    @staticmethod
    def _new_input_event(
        session: Session,
        content: str,
        priority: int,
        bypass_commands: bool,
    ) -> InputQueuedEvent:
        """Create the next input event using session-owned sequence and run state."""
        sequence = (
            max(
                (event.sequence for event in session.events if isinstance(event, InputQueuedEvent)),
                default=-1,
            )
            + 1
        )
        return InputQueuedEvent(
            id=str(new_uuid()),
            created_at=utc_now(),
            input_id=str(new_uuid()),
            session_id=session.id,
            content=content,
            priority=priority,
            sequence=sequence,
            bypass_commands=bypass_commands,
            run_id=session.active_run_id,
        )

    def mark_input_delivered(self, input_id: str) -> None:
        """Persist that an accepted input reached its conversation owner.

        Args:
            input_id (str): Identity of a pending accepted input.

        Raises:
            ValueError: If the input is unknown or already settled.
        """
        self._commit(lambda session: session.mark_input_delivered(input_id))

    async def mark_input_delivered_async(self, input_id: str) -> None:
        """Persist input delivery through the async session writer.

        Args:
            input_id (str): Identity of a pending accepted input.

        Raises:
            ValueError: If the input is unknown or already settled.
            asyncio.CancelledError: If persistence settles after cancellation.
        """
        await self._commit_async(lambda session: session.mark_input_delivered(input_id))

    def change_input_priority(self, input_id: str, priority: int) -> None:
        """Persist a priority change for an input that has not reached its owner.

        Args:
            input_id (str): Identity of the accepted input.
            priority (int): Replacement mailbox priority.

        Returns:
            None: After the priority change is durably committed.

        Raises:
            ValueError: If the input is no longer waiting in the mailbox.
        """
        self._commit(lambda session: session.change_input_priority(input_id, priority))

    async def change_input_priority_async(self, input_id: str, priority: int) -> None:
        """Persist a priority change through the asynchronous session writer.

        Args:
            input_id (str): Identity of the accepted input.
            priority (int): Replacement mailbox priority.

        Returns:
            None: After the priority change is durably committed.

        Raises:
            ValueError: If the input is no longer waiting in the mailbox.
            asyncio.CancelledError: If persistence settles after cancellation.
        """
        await self._commit_async(lambda session: session.change_input_priority(input_id, priority))

    def recall_input(self, input_id: str) -> None:
        """Persist the recall of an input that is still waiting in the mailbox.

        Args:
            input_id (str): Identity of the accepted input to return to the editor.

        Raises:
            ValueError: If the input is no longer waiting in the mailbox.
        """
        self._commit(lambda session: session.recall_input(input_id))

    async def recall_input_async(self, input_id: str) -> None:
        """Persist a mailbox input recall through the asynchronous session writer.

        Args:
            input_id (str): Identity of the accepted input to return to the editor.

        Raises:
            ValueError: If the input is no longer waiting in the mailbox.
            asyncio.CancelledError: If persistence settles after cancellation.
        """
        await self._commit_async(lambda session: session.recall_input(input_id))

    async def edit_waiting_input_async(self, session_id: str, input_id: str, content: str) -> None:
        """Save an edit to an undelivered input while retaining its position and identity.

        Args:
            session_id (str): Session that owned the input when the editor opened.
            input_id (str): Identity of the selected pending input.
            content (str): Replacement message text.

        Raises:
            ValueError: If the session selection changed or the input is no longer waiting.
            OSError: If persistence fails.
            sqlite3.Error: If the session database cannot commit the edit.
            asyncio.CancelledError: If persistence settles after cancellation.
        """

        def edit(session: Session) -> None:
            """Update the captured admission inside the session writer."""
            if session.id != session_id:
                raise ValueError("The active session changed before its input could be edited.")
            session.edit_waiting_input(input_id, content)

        with telemetry_span(session_id=session_id):
            await self._commit_async(edit)
            telemetry_audit("session.input.edited")

    async def rewind_user_message_async(
        self,
        session_id: str,
        *,
        input_id: str | None = None,
        message_event_id: str | None = None,
        replacement: tuple[str, int] | None = None,
    ) -> tuple[str, InputQueuedEvent | None] | None:
        """Rewind from an exact user message and optionally admit its edit in the same snapshot.

        Args:
            session_id (str): Session captured when recall was requested.
            input_id (str | None): Identity of the selected accepted input, when available.
            message_event_id (str | None): Require the selected canonical user event.
            replacement (tuple[str, int] | None): Edited text and its queue priority. Defaults to
                recalling without a replacement.

        Returns:
            tuple[str, InputQueuedEvent | None] | None: Recalled text and any accepted
                replacement, or None if there is no matching input.

        Raises:
            SessionExecutionConflictError: Another owner holds the session.
            SessionRevisionConflictError: A newer snapshot is already persisted.
            ValueError: The session selection changed or its working storage is invalid.
            OSError: Session storage cannot be locked or saved.
            sqlite3.Error: The session database cannot commit the rewind.
            asyncio.CancelledError: If persistence settles after cancellation.
        """
        result = None

        def rewind(session: Session) -> bool:
            """Stage the exact recall in the detached snapshot."""
            nonlocal result
            message = session.rewind_user_message(input_id, message_event_id=message_event_id)
            if message is None:
                return False
            event = None
            if replacement is not None:
                content, priority = replacement
                event = self._new_input_event(session, content, priority, True)
                session.events.append(event)
            result = (message, event)
            return True

        with self.execution(), telemetry_span(session_id=session_id):
            if self._session.id != session_id:
                raise ValueError("The active session changed before its message could be recalled.")
            await self._commit_async(rewind)
            if result is not None:
                telemetry_audit(
                    "session.turn.recalled" if replacement is None else "session.turn.edited",
                )
        return result

    def reject_input(self, input_id: str) -> None:
        """Persist that a previously accepted input could not be admitted or prepared.

        Args:
            input_id (str): Identity of a pending accepted input.

        Raises:
            ValueError: If the input is unknown or already settled.
        """
        self._commit(lambda session: session.reject_input(input_id))

    async def reject_input_async(self, input_id: str) -> None:
        """Persist input rejection through the async session writer.

        Args:
            input_id (str): Identity of a pending accepted input.

        Raises:
            ValueError: If the input is unknown or already settled.
            asyncio.CancelledError: If persistence settles after cancellation.
        """
        await self._commit_async(lambda session: session.reject_input(input_id))

    async def record_interaction_requested_async(
        self,
        request_id: str,
        *,
        kind: str,
        session_id: str | None,
        run_id: str | None,
        operation_id: str | None,
        question: str | None = None,
    ) -> None:
        """Record safe identity metadata before presenting a blocking interaction.

        Interaction bookkeeping preserves the session's activity date.

        Args:
            request_id (str): Unique UI request identity.
            kind (str): Prompt, confirmation, or terminal request type.
            session_id (str | None): Request owner, or the active session when absent.
            run_id (str | None): Correlated run identity.
            operation_id (str | None): Correlated tool operation identity.
            question (str | None): Nonsecret finite-choice question, when available.

        Raises:
            ValueError: If the request belongs to another session or has an invalid kind.
            asyncio.CancelledError: If persistence settles after cancellation.
        """
        event = InteractionRequestedEvent(
            id=str(new_uuid()),
            created_at=utc_now(),
            request_id=request_id,
            session_id=session_id or self._session.id,
            run_id=run_id,
            operation_id=operation_id,
            kind=kind,
            question=question,
        )
        await self._commit_async(
            lambda session: session.request_interaction(event),
            preserve_updated_at=True,
        )

    async def record_interaction_settled_async(
        self,
        request_id: str,
        outcome: str,
        selection: str | None = None,
    ) -> None:
        """Close a durable UI request with a safe selected label, never reusable authority.

        Interaction bookkeeping preserves the session's activity date.

        Args:
            request_id (str): Unique UI request identity.
            outcome (str): Answered, revoked, or failed lifecycle outcome.
            selection (str | None): Nonsecret finite-choice label, when available.

        Raises:
            ValueError: If the request is not pending or the outcome is invalid.
            asyncio.CancelledError: If persistence settles after cancellation.
        """
        await self._commit_async(
            lambda session: session.settle_interaction(request_id, outcome, selection),
            preserve_updated_at=True,
        )

    @property
    def model(self) -> str | None:
        """Return the model recorded for the active session.

        Returns:
            str | None: Recorded model, or ``None`` when unknown.
        """
        return self._session.model

    @model.setter
    def model(self, value: str | None) -> None:
        """Set the model recorded for the active session.

        Args:
            value (str | None): Model to retain, or ``None`` to clear it.
        """
        self._session.model = value

    @property
    def tokens(self) -> int:
        """Return the number of tokens used in the current session.

        Returns:
            int: The number of tokens used in the current session.
        """
        return self._session.tokens

    @property
    def context_window(self) -> int | None:
        """Return the persisted context-window size for the selected model.

        Returns:
            int | None: Context-window size, or ``None`` when unknown.
        """
        return self._session.context_window

    @context_window.setter
    def context_window(self, value: int | None) -> None:
        """Set the context capacity for the active model window.

        Args:
            value (int | None): Positive context-window size, or ``None`` when unknown.

        Raises:
            ValueError: If a non-positive size is provided.
        """
        if value is not None and value <= 0:
            raise ValueError("Context window must be positive.")
        with self._state_lock:
            self._session.context_window = value
            if (window := self._session.window) is not None:
                self._context_window_target = (window.route, window.model)

    def allow_model_route(self, route: str) -> None:
        """Authorize an explicitly selected route for the active session.

        Args:
            route (str): Deployment selected by the user.
        """
        with self._state_lock:
            self._allowed_model_route = (self._session.id, route)

    def require_model_route(self, route: str) -> None:
        """Check the active session's authorization before exposing its history.

        Args:
            route (str): Deployment about to receive session history.

        Raises:
            ProblemException: The saved deployment is unavailable and the user has
                not authorized this route for the active session.
        """
        with self._state_lock:
            session = self._session
            if (
                session.window is not None
                and session.window.route != route
                and self._allowed_model_route != (session.id, route)
            ):
                raise ProblemException(
                    Problem(
                        code="agent.route_unavailable",
                        title="Could not continue the session",
                        detail=(
                            "The saved model route is unavailable. Select a model or configure "
                            "an explicit provider switch before continuing this session."
                        ),
                        operation="prepare_model_context",
                    ),
                )

    def commit_model_window(
        self,
        session_id: str,
        previous_window: str | None,
        previous_checkpoint: str | None,
        window: ModelWindow,
        *,
        dispatch: ModelDispatch | None = None,
        checkpoint: Compaction | None = None,
    ) -> None:
        """Persist a model dispatch or rebuild against the captured session and prefix.

        Args:
            session_id (str): Expected active session.
            previous_window (str | None): Expected current window identifier.
            previous_checkpoint (str | None): Expected current checkpoint identifier.
            window (ModelWindow): Window receiving the dispatch or rebuild.
            dispatch (ModelDispatch | None): Logical dispatch to bind before transport.
            checkpoint (Compaction | None): Captured replacement context to publish atomically.

        Raises:
            ModelWindowConflictError: The captured session, window, or checkpoint changed.
            ValueError: The captured model state is inconsistent.
        """
        self._commit(
            lambda session: self._apply_model_window(
                session,
                session_id,
                previous_window,
                previous_checkpoint,
                window,
                dispatch,
                checkpoint,
            ),
        )

    async def commit_model_window_async(
        self,
        session_id: str,
        previous_window: str | None,
        previous_checkpoint: str | None,
        window: ModelWindow,
        *,
        dispatch: ModelDispatch | None = None,
        checkpoint: Compaction | None = None,
        validate: Callable[[], None] | None = None,
    ) -> None:
        """Persist a planned model window through the asynchronous writer.

        Args:
            session_id (str): Expected active session.
            previous_window (str | None): Expected current window identifier.
            previous_checkpoint (str | None): Expected current checkpoint identifier.
            window (ModelWindow): Window receiving the dispatch or rebuild.
            dispatch (ModelDispatch | None): Logical dispatch to bind before transport.
            checkpoint (Compaction | None): Captured replacement context to publish atomically.
            validate (Callable[[], None] | None): Thread-safe guard invoked by the store just
                before committing, while the session writer holds its lock.

        Raises:
            ModelWindowConflictError: The captured session, window, or checkpoint changed.
            ValueError: The captured model state is inconsistent.
            asyncio.CancelledError: The write was cancelled. A checkpoint replacement leaves
                the prior snapshot active.
        """

        def apply(session: Session) -> None:
            self._apply_model_window(
                session,
                session_id,
                previous_window,
                previous_checkpoint,
                window,
                dispatch,
                checkpoint,
            )

        await self._commit_async(
            apply,
            validate=validate,
            cancel_checkpoint=checkpoint is not None,
        )

    @staticmethod
    def _apply_model_window(
        session: Session,
        session_id: str,
        previous_window: str | None,
        previous_checkpoint: str | None,
        window: ModelWindow,
        dispatch: ModelDispatch | None,
        checkpoint: Compaction | None,
    ) -> None:
        """Validate the captured dispatch or rebuild before changing canonical state."""
        previous = session.window
        active_window = previous.id if previous is not None else None
        checkpoint_in_use = session.checkpoint()
        active_checkpoint = checkpoint_in_use.id if checkpoint_in_use is not None else None
        if (session.id, active_window, active_checkpoint) != (
            session_id,
            previous_window,
            previous_checkpoint,
        ):
            raise ModelWindowConflictError(
                "The session context changed before its model window was saved.",
            )
        if checkpoint is not None:
            if (window.checkpoint_id, window.model) != (checkpoint.id, checkpoint.model):
                raise ValueError("The checkpoint does not match its new model window.")
            session.add_compaction(checkpoint)
            if checkpoint.input_tokens_after is not None:
                session.tokens = checkpoint.input_tokens_after
                session.usage_boundary = checkpoint.boundary
            session.pending_dispatch = None
        if dispatch is not None and (
            dispatch.position != len(session.messages) or dispatch.window_id != window.id
        ):
            raise ValueError("The session history changed before model dispatch.")
        if previous is not None and window.id == previous.id:
            if previous.follows_default != window.follows_default:
                session.windows[-1] = previous.model_copy(
                    update={"follows_default": window.follows_default},
                )
        else:
            if checkpoint is None and (
                active_checkpoint != window.checkpoint_id or previous is not None
            ):
                session.tokens = 0
                session.usage_boundary = None
            session.windows.append(window)
        if dispatch is not None:
            session.dispatches.append(dispatch)
            session.pending_dispatch = dispatch.id
        if dispatch is not None and dispatch.revision is not None:
            snapshot = dispatch.revision.snapshot
        elif window.id != active_window:
            snapshot = window.baseline
        else:
            return
        if snapshot.working_directory is not None:
            session.instruction_working_directory = str(snapshot.working_directory)
        session.active_skills = list(snapshot.active_skills)

    def load_session(self, session: Session | str) -> None:
        """Load a session from the store.

        Revoking abandoned interactions during selection preserves the session's activity date.

        Args:
            session (Session | str): The session to load, or its identifier.

        Raises:
            SessionNotFoundError: If the requested session does not exist.
            UnsupportedConversationItemError: If a serialized conversation item type is not
                supported.
            ValueError: If its persisted format or bound working storage is invalid or unsafe.
            OSError: Bound working storage cannot be created or inspected.
            SessionWorkspaceMismatchError: If the session belongs to another workspace.
            SessionExecutionConflictError: This manager is executing or another harness owns
                the target session's working storage during selection or interaction recovery.
        """
        with self._state_lock, ExitStack() as resources:
            self._check_session_selection()
            if load_from_store := isinstance(session, str):
                session = self._session_store.load(session)
            if not isinstance(session, Session):
                raise ValueError("Invalid session type.")  # noqa: TRY004 - public API contract.
            self._validate_session_workspace(session)
            directory = None
            if session.pending_interactions:
                directory = resources.enter_context(self._session_directory(session.id))
                if load_from_store:
                    session = self._session_store.load(session.id)
                    self._validate_session_workspace(session)
            if session.workspace_id is None:
                session.workspace_id = self._workspace_id
            reference_restorations = []
            for message in session.messages:
                if isinstance(message, Message):
                    for reference in message.context:
                        if reference.handle is None or reference.version is None:
                            raise ValueError(
                                f"Referenced snapshot '{reference.path}' has an incomplete "
                                "artifact identity.",
                            )
                        stored = self._session_store.load_reference(reference.version)
                        if (
                            stored is None
                            and not load_from_store
                            and (reference.content or reference.size_bytes == 0)
                        ):
                            content = get_binary(reference.content)
                            if (
                                content_digest(content) != reference.version
                                or len(content) != reference.size_bytes
                            ):
                                raise ValueError(
                                    f"Referenced snapshot '{reference.path}' failed integrity "
                                    "validation.",
                                )
                            self._session_store.store_reference(
                                content,
                                handle=reference.handle,
                                digest=reference.version,
                            )
                            stored = content
                        if stored is None:
                            raise ValueError(
                                f"Referenced snapshot '{reference.path}' is unavailable.",
                            )
                        digest = content_digest(stored)
                        if digest != reference.version or len(stored) != reference.size_bytes:
                            raise ValueError(
                                f"Referenced snapshot '{reference.path}' "
                                "failed integrity validation.",
                            )
                        cached = cached_path(reference.handle)
                        cache_valid = cached is not None and cached[0].is_file()
                        if cache_valid:
                            try:
                                cache_valid = cached[0].read_bytes() == stored
                            except OSError:
                                cache_valid = False
                        reference_restorations.append((reference, None if cache_valid else stored))
            for reference, stored in reference_restorations:
                self._cache_reference(reference, stored)
            for message in session.messages:
                if isinstance(message, ToolResult):
                    for artifact in message.artifacts:
                        register_cached_metadata(
                            artifact.handle,
                            artifact.source,
                            artifact.reloadable,
                            file_sources=artifact.file_sources,
                            listing_sources=artifact.listing_sources,
                        )
            if session.pending_interactions:
                candidate = deepcopy(session)
                for request in candidate.pending_interactions:
                    candidate.settle_interaction(request.request_id, "revoked")
                if load_from_store or session.revision > 0:
                    self._save_snapshot(
                        self._session_store,
                        self._persistence_lock,
                        candidate,
                        preserve_updated_at=True,
                    )
                for session_field in fields(Session):
                    setattr(
                        session,
                        session_field.name,
                        deepcopy(getattr(candidate, session_field.name)),
                    )
            self._select_session(session, directory)

    def load_persisted_session(self, session_id: str, *, migrate: bool = True) -> Session:
        """Read a persisted session without changing the active session.

        Args:
            session_id (str): Identifier of the persisted session to load.
            migrate (bool): Persist required storage updates for legacy snapshots. Defaults to
                true. Use false when the caller only inspects the snapshot.

        Returns:
            Session: Reconstructed persisted session after workspace validation.

        Raises:
            SessionNotFoundError: If the requested session does not exist.
            UnsupportedConversationItemError: If a serialized conversation item type is not
                supported.
            SessionWorkspaceMismatchError: If the session belongs to another workspace.
            ValueError: If the persisted format is invalid or unsupported.
        """
        session = self._session_store.load(session_id, migrate=migrate)
        self._validate_session_workspace(session)
        return session

    def _validate_session_workspace(self, session: Session) -> None:
        """Reject a session owned by a different workspace."""
        if self._workspace_id is not None and session.workspace_id not in {
            None,
            self._workspace_id,
        }:
            raise SessionWorkspaceMismatchError(
                f"Session '{session.id}' belongs to workspace '{session.workspace_id}', "
                f"not '{self._workspace_id}'.",
            )

    def new_session(self) -> None:
        """Replace the idle session and select its isolated working directory when bound.

        The new session starts without a model assignment.

        Raises:
            SessionExecutionConflictError: If this manager is currently executing a session.
            ValueError: Bound working storage is aliased, not private, or owned by another user.
            OSError: The working directory cannot be created or inspected.
        """
        with self._state_lock:
            self._select_session(Session(workspace_id=self._workspace_id))

    def rename_session(self, name: str) -> None:
        """Assign a user-controlled name to the active session.

        A fresh session retains the name in memory until it has history to save.

        Args:
            name (str): New non-empty session name.

        Raises:
            ValueError: If the name is empty after normalization.
        """
        self._commit(lambda session: session.rename(name))

    def rename_persisted_session(self, session_id: str, name: str) -> None:
        """Assign and persist a user-controlled name to one stored session.

        Args:
            session_id (str): Identifier of the persisted session to rename.
            name (str): New non-empty session name.

        Raises:
            SessionNotFoundError: If the requested session does not exist.
            SessionRevisionConflictError: If the stored session changes before it is saved.
            SessionWorkspaceMismatchError: If the session belongs to another workspace.
            ValueError: If the name is empty after normalization.
        """
        if session_id == self._session.id:
            self.rename_session(name)
            return
        session = self._session_store.load(session_id)
        session.rename(name)
        self._session_store.save(session)

    def generate_session_name(
        self,
        generator: SessionNameGenerator,
        *,
        context: SessionNameContext | None = None,
    ) -> None:
        """Generate, persist, and report a session name from a captured exchange.

        Args:
            generator (SessionNameGenerator): Auxiliary title generation service.
            context (SessionNameContext | None): Captured automatic-name exchange to name, or
                ``None`` to capture the active session and preserve explicit naming behavior.
        """
        self._interaction.info("Generating a session name...")
        try:
            require_initial_name = context is not None
            context = context or self._capture_session_name_context(require_initial_name=False)
            if context is None:
                self._interaction.info("No completed exchange found to generate a session name.")
                return
            if not self._can_generate_session_name(
                generator,
                context,
                require_initial_name=require_initial_name,
            ):
                return
            name = generator.generate(
                context.user_message,
                context.assistant_message,
                context.model,
                automatic=require_initial_name,
            )
            if name:
                self._commit(
                    lambda session: self._rename_generated_session(
                        session,
                        context,
                        name,
                        require_initial_name=require_initial_name,
                    ),
                )
            if self._session.id == context.session_id:
                self._interaction.info(f"Session name: {self._session.name}")
        except Exception as error:  # noqa: BLE001  # pylint: disable=broad-exception-caught
            problem = Problem.from_exception(
                error,
                code="session.name_generation_failed",
                title="Could not generate session name",
                detail="Could not generate the session name.",
                severity="warning",
                retryable=True,
                operation="generate_session_name",
            )
            log_problem(_LOGGER, problem, error)
            self._interaction.report(problem)

    async def generate_session_name_async(
        self,
        generator: SessionNameGenerator,
        *,
        context: SessionNameContext | None = None,
    ) -> None:
        """Generate and persist a session name without blocking asynchronous model I/O.

        Generators with ``generate_async`` use their native asynchronous implementation. Existing
        synchronous generators remain supported for compatibility. A supplied context preserves
        the session identity and messages captured before this task was scheduled.

        Args:
            generator (SessionNameGenerator): Auxiliary title generation service.
            context (SessionNameContext | None): Captured automatic-name exchange to name, or
                ``None`` to capture the active session and preserve explicit naming behavior.

        Returns:
            None: The generated name is persisted when a usable exchange still matches its
                captured session and name state.

        Raises:
            asyncio.CancelledError: Naming is cancelled after any owned worker settles.
        """
        self._interaction.info("Generating a session name...")
        try:
            require_initial_name = context is not None
            context = context or self._capture_session_name_context(require_initial_name=False)
            if context is None:
                self._interaction.info("No completed exchange found to generate a session name.")
                return
            if not self._can_generate_session_name(
                generator,
                context,
                require_initial_name=require_initial_name,
            ):
                return
            async_generator = getattr(generator, "generate_async", None)
            if callable(async_generator):
                name = await async_generator(
                    context.user_message,
                    context.assistant_message,
                    context.model,
                    automatic=require_initial_name,
                )
            else:
                name = await self._run_blocking_async(
                    partial(generator.generate, automatic=require_initial_name),
                    context.user_message,
                    context.assistant_message,
                    context.model,
                )
            if name:
                await self._commit_async(
                    lambda session: self._rename_generated_session(
                        session,
                        context,
                        name,
                        require_initial_name=require_initial_name,
                    ),
                )
            if self._session.id == context.session_id:
                self._interaction.info(f"Session name: {self._session.name}")
        except Exception as error:  # noqa: BLE001  # pylint: disable=broad-exception-caught
            problem = Problem.from_exception(
                error,
                code="session.name_generation_failed",
                title="Could not generate session name",
                detail="Could not generate the session name.",
                severity="warning",
                retryable=True,
                operation="generate_session_name",
            )
            log_problem(_LOGGER, problem, error)
            self._interaction.report(problem)

    def session_name_context(self) -> SessionNameContext | None:
        """Capture the first usable exchange for an automatically named session.

        Returns:
            SessionNameContext | None: Immutable title input when the active session still has a
                provisional name and contains a user message plus non-empty assistant text.
        """
        return self._capture_session_name_context(require_initial_name=True)

    def _capture_session_name_context(
        self,
        *,
        require_initial_name: bool,
    ) -> SessionNameContext | None:
        """Capture the first user message and non-empty assistant response."""
        session = self._session
        if require_initial_name and not session.has_initial_name():
            return None
        user_message = next(
            (
                message.content
                for message in session.messages
                if isinstance(message, Message) and message.role == "user"
            ),
            "",
        )
        assistant_message = next(
            (
                message.content
                for message in session.messages
                if isinstance(message, Message)
                and message.role == "assistant"
                and message.content.strip()
            ),
            "",
        )
        if not user_message or not assistant_message:
            return None
        return SessionNameContext(
            session_id=session.id,
            user_message=user_message,
            assistant_message=assistant_message,
            model=session.model,
        )

    def _can_generate_session_name(
        self,
        generator: SessionNameGenerator,
        context: SessionNameContext,
        *,
        require_initial_name: bool,
    ) -> bool:
        """Check that this exchange still belongs to the session and can reach its backend."""
        try:
            with self._state_lock:
                if self._session.id != context.session_id or (
                    require_initial_name and not self._session.has_initial_name()
                ):
                    return False
                if isinstance(generator, BackendSessionNameGenerator):
                    self.require_model_route(generator.backend.route)
        except ProblemException as error:
            self._interaction.report(error.problem)
            return False
        return True

    @staticmethod
    def _rename_generated_session(
        session: Session,
        context: SessionNameContext,
        name: str,
        *,
        require_initial_name: bool,
    ) -> bool:
        """Apply a generated name while its captured session and name state still match."""
        if session.id != context.session_id or (
            require_initial_name and not session.has_initial_name()
        ):
            return False
        session.rename(name, source=SESSION_NAME_SOURCE_GENERATED)
        return True

    def add_message(self, message: ConversationItem | Response) -> None:
        """Add conversation items and persist the resulting complete session.

        Args:
            message (ConversationItem | Response): Conversation item to add.

        Returns:
            None: The conversation item is durably committed.

        Raises:
            ValueError: If the value is not a supported conversation item.
        """
        session_id = self._session.id
        self._commit(lambda session: session.add_message(message))
        if isinstance(message, Response):
            self._publish_response_persisted(message, session_id=session_id)

    async def add_message_async(self, message: ConversationItem | Response) -> None:
        """Add conversation items through the asynchronous persistence boundary.

        Args:
            message (ConversationItem | Response): Conversation item to add.

        Returns:
            None: The conversation item is durably committed before returning.

        Raises:
            ValueError: If the value is not a supported conversation item.
            asyncio.CancelledError: If the owning task is cancelled after persistence settles.
        """
        await self._commit_async(
            lambda session: session.add_message(message),
            persisted_response=message if isinstance(message, Response) else None,
        )

    def _publish_response_persisted(self, response: Response, *, session_id: str) -> None:
        """Notify active observers after the response is durably committed."""
        with self._state_lock:
            window = self._session.window
            if response.assignment is not None and self._session.id == session_id and window:
                # The run retains the admitted window through persistence. Provider-reported
                # model names can differ from the requested alias on that window.
                self._context_window_target = (window.route, window.model)
        with self._response_persisted_observers_lock:
            observers = tuple(
                observer for _subscription, observer in self._response_persisted_observers
            )
        if not observers:
            return
        event = ResponsePersisted(session_id=session_id, response=response)
        for observer in observers:
            try:
                observer(event)
            except Exception as error:  # noqa: BLE001  # pylint: disable=broad-exception-caught
                problem = Problem.from_exception(
                    error,
                    code="session.response_observer_failed",
                    title="Response observer failed",
                    detail="A response observer failed after the response was persisted.",
                    severity="warning",
                    operation="notify_response_observer",
                    metadata={"session_id": event.session_id},
                )
                log_problem(_LOGGER, problem, error)
                try:
                    self._interaction.report(problem)
                except Exception as report_error:  # noqa: BLE001
                    reporting_problem = Problem.from_exception(
                        report_error,
                        code="session.response_observer_report_failed",
                        title="Could not report response observer failure",
                        detail="A response observer failed and its warning could not be reported.",
                        severity="warning",
                        operation="report_response_observer_failure",
                        metadata={"session_id": event.session_id},
                    )
                    log_problem(_LOGGER, reporting_problem, report_error)

    def add_messages(self, messages: Iterable[ConversationItem]) -> None:
        """Add messages to the conversation history.

        Args:
            messages (Iterable[ConversationItem]): Conversation items to add.

        Raises:
            ValueError: If any value is not a supported conversation item.
        """
        values = tuple(messages)
        self._commit(lambda session: session.add_messages(values))

    def add_user_message(
        self,
        content: str,
        context: Iterable[ContextReference] = (),
        *,
        input_id: str | None = None,
    ) -> None:
        """Construct and persist one complete user message.

        Args:
            content (str): Submitted user-message text.
            context (Iterable[ContextReference]): Resolved context snapshots attached to the
                message. Defaults to no explicit context.
            input_id (str | None): Durable accepted-input identity to consume with this message.
                Defaults to ``None`` for direct or legacy input.

        Returns:
            None: The user message is durably committed before model work begins.

        Raises:
            ValueError: If occurrence metadata is incomplete or inconsistent with its content.
        """
        message = self._prepare_user_message(content, context)

        def apply(session: Session) -> None:
            if session.name is None:
                session.rename(
                    initial_session_name(content),
                    source=SESSION_NAME_SOURCE_INITIAL,
                )
            item_index = len(session.messages)
            session.add_message(message)
            if input_id is not None:
                session.consume_input(input_id, item_index)

        self._commit(apply)

    async def add_user_message_async(
        self,
        content: str,
        context: Iterable[ContextReference] = (),
        *,
        input_id: str | None = None,
    ) -> None:
        """Persist a user message before async model work begins.

        Args:
            content (str): Submitted user-message text.
            context (Iterable[ContextReference]): Resolved context snapshots attached to the
                message. Defaults to no explicit context.
            input_id (str | None): Durable accepted-input identity to consume with this message.
                Defaults to ``None`` for direct or legacy input.

        Raises:
            ValueError: If occurrence metadata is incomplete or inconsistent with its content.
            asyncio.CancelledError: If the owning task is cancelled after persistence settles.
        """
        message = self._prepare_user_message(content, context)

        def apply(session: Session) -> None:
            if session.name is None:
                session.rename(
                    initial_session_name(content),
                    source=SESSION_NAME_SOURCE_INITIAL,
                )
            item_index = len(session.messages)
            session.add_message(message)
            if input_id is not None:
                session.consume_input(input_id, item_index)

        await self._commit_async(apply)

    def _prepare_user_message(
        self,
        content: str,
        context: Iterable[ContextReference],
    ) -> Message:
        """Validate context references and construct one detached user message."""
        captured = []
        for reference in context:
            if (reference.handle is None) != (reference.version is None):
                raise ValueError(
                    "Reference handle and artifact identity must be provided together.",
                )
            if reference.handle is None:
                complete = get_binary(reference.content)
                handle, version = content_identity(complete)
                reference = reference.model_copy(update={"handle": handle, "version": version})
            captured.append(reference)
        captured = tuple(
            reference.model_copy(
                update={
                    "file_sources": reference.file_sources or (),
                    "next_cursor": (
                        encode_content_cursor(reference.handle, reference.included_bytes)
                        if reference.truncated
                        else None
                    ),
                },
            )
            for reference in captured
        )
        handle_versions = {
            reference.handle: reference.version
            for message in self._session.messages
            if isinstance(message, Message)
            for reference in message.context
        }
        for reference in captured:
            try:
                validate_content_handle(reference.handle)
            except ValueError as error:
                raise ValueError(
                    f"Referenced snapshot '{reference.path}' has an invalid artifact handle.",
                ) from error
            existing = handle_versions.setdefault(reference.handle, reference.version)
            if existing != reference.version:
                raise ValueError(
                    f"Referenced snapshot '{reference.path}' reuses an artifact handle for "
                    "different content.",
                )
            complete = get_binary(reference.content)
            if len(complete) != reference.size_bytes:
                raise ValueError(
                    f"Referenced snapshot '{reference.path}' size does not match its content.",
                )
            if not 0 <= reference.included_bytes <= reference.size_bytes:
                raise ValueError(
                    f"Referenced snapshot '{reference.path}' has invalid included bytes.",
                )
            if reference.tail_start_byte is not None and (
                not reference.included_bytes < reference.tail_start_byte < reference.size_bytes
                or not isinstance(reference.content, str)
            ):
                raise ValueError(
                    f"Referenced snapshot '{reference.path}' has an invalid tail range.",
                )
            if reference.truncated != (reference.included_bytes < reference.size_bytes):
                raise ValueError(
                    f"Referenced snapshot '{reference.path}' has inconsistent truncation metadata.",
                )
            if content_digest(complete) != reference.version:
                raise ValueError(
                    f"Referenced snapshot '{reference.path}' failed integrity validation.",
                )
        for reference in captured:
            self._cache_reference(reference, reference.content)
        message = Message(role="user", content=content, context=captured)

        return message

    @staticmethod
    def _cache_reference(reference: ContextReference, content: str | bytes | None) -> None:
        """Publish a reference's provenance and restore its bytes if needed."""
        source = f"mentioned {reference.kind} {reference.label}"
        file_sources = reference.file_sources
        listing_sources = ()
        if reference.kind == "directory" and file_sources is not None:
            listing_sources, file_sources = file_sources, ()
        if content is None:
            register_cached_metadata(
                reference.handle,
                source,
                False,
                file_sources=file_sources,
                listing_sources=listing_sources,
            )
        else:
            store_content(
                content,
                source,
                handle=reference.handle,
                file_sources=file_sources,
                listing_sources=listing_sources,
            )

    def add_tool_call(
        self,
        call_id: str,
        output: str,
        working_directory: str,
        active_skills: Iterable[tuple[str, str]],
        *,
        succeeded: bool = False,
        duration_seconds: float = 0,
    ) -> None:
        """Add a tool result and its instruction state to the session.

        Args:
            call_id (str): Identifier used to associate the call with its result.
            output (str): The content of the tool result.
            working_directory (str): Effective instruction directory after the tool call.
            active_skills (Iterable[tuple[str, str]]): Active skill names and canonical locations
                after the tool call.
            succeeded (bool): Whether the serialized tool result reports success.
            duration_seconds (float): Tool-function execution duration in seconds.
        """
        identities = tuple(active_skills)
        result = self._prepare_tool_result(call_id, output)

        def apply(session: Session) -> None:
            session.update_instruction_state(working_directory, identities)
            session.add_message(result)
            if any(
                isinstance(item, ToolCall) and item.call_id == call_id for item in session.messages
            ):
                session.events.append(
                    ToolExecutionCompletedEvent(
                        id=str(new_uuid()),
                        created_at=utc_now(),
                        call_id=call_id,
                        succeeded=succeeded,
                        duration_seconds=duration_seconds,
                    ),
                )

        self._commit(apply)

    async def add_tool_call_async(
        self,
        call_id: str,
        output: str,
        working_directory: str,
        active_skills: Iterable[tuple[str, str]],
        *,
        succeeded: bool = False,
        duration_seconds: float = 0,
    ) -> None:
        """Persist a tool result and its instruction state asynchronously.

        Args:
            call_id (str): Identifier used to associate the call with its result.
            output (str): The content of the tool result.
            working_directory (str): Effective instruction directory after the tool call.
            active_skills (Iterable[tuple[str, str]]): Active skill names and canonical locations
                after the tool call.
            succeeded (bool): Whether the serialized tool result reports success.
            duration_seconds (float): Tool-function execution duration in seconds.

        Returns:
            None: The tool result and instruction state are durably committed.

        Raises:
            asyncio.CancelledError: If the owning task is cancelled after persistence settles.
        """
        identities = tuple(active_skills)
        result = self._prepare_tool_result(call_id, output)

        def apply(session: Session) -> None:
            session.update_instruction_state(working_directory, identities)
            session.add_message(result)
            if any(
                isinstance(item, ToolCall) and item.call_id == call_id for item in session.messages
            ):
                session.events.append(
                    ToolExecutionCompletedEvent(
                        id=str(new_uuid()),
                        created_at=utc_now(),
                        call_id=call_id,
                        succeeded=succeeded,
                        duration_seconds=duration_seconds,
                    ),
                )

        await self._commit_async(apply)

    def _prepare_tool_result(self, call_id: str, output: str) -> ToolResult:
        """Bound the recorded result within its live scratch lease before publication."""
        directory = Path(self._temporary_directory) if self._temporary_directory else None
        output, handle = bound_tool_result(output, f"tool result {call_id}", directory=directory)
        if handle is not None:
            self._interaction.info(
                f"Tool result '{call_id}' exceeded the context limit and was cached as '{handle}'.",
            )
        return ToolResult(
            call_id=call_id,
            output=output,
            artifacts=self._content_artifacts(output),
        )

    def add_tool_call_event(self, call_id: str) -> None:
        """Persist one model tool call at its live presentation position.

        Args:
            call_id (str): Identifier of the canonical tool call to place.

        Returns:
            None: The presentation boundary is durably committed.

        Raises:
            ValueError: If the call is unknown or already recorded.
        """
        self._commit(lambda session: session.add_tool_call_event(call_id))

    async def add_tool_call_event_async(self, call_id: str) -> None:
        """Persist one model tool call at its live presentation position asynchronously.

        Args:
            call_id (str): Identifier of the canonical tool call to place.

        Raises:
            ValueError: If the call is unknown or already recorded.
            asyncio.CancelledError: If the owning task is cancelled after persistence settles.
        """
        await self._commit_async(lambda session: session.add_tool_call_event(call_id))

    def record_tool_execution_started(self, call_id: str) -> None:
        """Persist that one tool invocation is about to cross the execution boundary.

        Args:
            call_id (str): Identifier of the model tool request being executed.

        Returns:
            None: The pre-execution intent is durably committed.

        Raises:
            ValueError: If the call is not present in canonical session history.
        """
        if not any(
            isinstance(item, ToolCall) and item.call_id == call_id
            for item in self._session.messages
        ):
            raise ValueError(f"Unknown tool call '{call_id}'.")
        self._persist_event(
            ToolExecutionStartedEvent(id=str(new_uuid()), created_at=utc_now(), call_id=call_id),
        )

    async def record_tool_execution_started_async(self, call_id: str) -> None:
        """Persist tool execution intent before an async tool crosses its effect boundary.

        Args:
            call_id (str): Identifier of the model tool request being executed.

        Raises:
            ValueError: If the call is not present in canonical session history.
            asyncio.CancelledError: If the owning task is cancelled after persistence settles.
        """
        if not any(
            isinstance(item, ToolCall) and item.call_id == call_id
            for item in self._session.messages
        ):
            raise ValueError(f"Unknown tool call '{call_id}'.")
        await self._persist_event_async(
            ToolExecutionStartedEvent(id=str(new_uuid()), created_at=utc_now(), call_id=call_id),
        )

    @staticmethod
    def _content_artifacts(output: str) -> tuple[ContentArtifact, ...]:
        """Return registered artifact metadata referenced by one serialized result."""
        try:
            payload = json.loads(output)
        except json.JSONDecodeError:
            return ()
        if not isinstance(payload, dict) or not isinstance(payload.get("handle"), str):
            return ()
        handle = payload["handle"]
        metadata = cached_metadata(handle)
        if metadata is None:
            return ()
        return (
            ContentArtifact(
                handle=handle,
                source=metadata["source"],
                reloadable=metadata["reloadable"],
                file_sources=metadata.get("file_sources", ()),
                listing_sources=metadata.get("listing_sources", ()),
            ),
        )

    def save_model_preference(self, session_id: str, preference: ModelPreference) -> None:
        """Save the user's next-request choices without changing model history.

        Args:
            session_id (str): Session active when the change was requested.
            preference (ModelPreference): Model and effort to restore together.

        Raises:
            ProblemException: If the preference cannot be saved to the expected session.
        """

        def update(session: Session) -> bool:
            """Apply this preference only to the session that requested it."""
            if session.id != session_id:
                raise ValueError("The active session changed.")
            if session.model_preference == preference:
                return False
            session.model_preference = preference
            return session.has_history or session.revision > 0

        try:
            self._commit(update)
        except (OSError, ValueError, sqlite3.Error) as error:
            raise ProblemException(
                Problem.from_exception(
                    error,
                    code="session.model_preference_save_failed",
                    title="Could not save session model settings",
                    detail="Retry the model or reasoning command.",
                    operation="save_model_preference",
                ),
            ) from error

    def update_instruction_state(
        self,
        working_directory: str,
        active_skills: Iterable[tuple[str, str]],
    ) -> None:
        """Record explicit skill changes for the next model request.

        A fresh session retains the selection in memory until it has history to save.

        Args:
            working_directory (str): Effective instruction directory.
            active_skills (Iterable[tuple[str, str]]): Active skill names and canonical locations.

        Raises:
            ProblemException: The session's skill state could not be saved.
        """
        identities = tuple(active_skills)
        try:
            self._commit(
                lambda session: session.update_instruction_state(working_directory, identities),
            )
        except (OSError, ValueError, sqlite3.Error) as error:
            raise ProblemException(
                Problem.from_exception(
                    error,
                    code="session.skill_state_save_failed",
                    title="Could not save skill changes",
                    detail="The previous skill state is still active. Retry the skill command.",
                    operation="save_skill_state",
                ),
            ) from error

    def add_response(self, response: Response) -> None:
        """Add a response to the session.

        Args:
            response (Response): The response to add.

        Returns:
            None: The response is durably committed before observers are notified.
        """
        self.add_message(response)

    async def add_response_async(self, response: Response) -> None:
        """Persist one complete backend response through the async session writer.

        Args:
            response (Response): The response to add.

        Returns:
            None: The response is durably committed before observers are notified.

        Raises:
            ValueError: If the response contains an unsupported conversation item.
            asyncio.CancelledError: If the owning task is cancelled after persistence settles.
        """
        await self.add_message_async(response)

    def record_authorization(self, result: AuthorizationResult) -> None:
        """Persist one atomic authorization decision in the session timeline.

        Args:
            result (AuthorizationResult): Policy, approval, and effective outcome.
        """
        event = PermissionEvent(
            id=str(new_uuid()),
            created_at=utc_now(),
            result=result,
        )
        self._persist_event(event)

    async def record_authorization_async(self, result: AuthorizationResult) -> None:
        """Persist one authorization decision without blocking the async owner.

        Cancellation before persistence admission can prevent the event from being recorded.
        Caller cancellation alone waits for an admitted write, but independent worker-task
        cancellation during event-loop shutdown can leave the underlying write unsettled.

        Args:
            result (AuthorizationResult): Policy, approval, and effective outcome.

        Returns:
            None: The authorization decision is durably committed to the timeline.

        Raises:
            asyncio.CancelledError: If cancellation interrupts recording.
        """
        event = PermissionEvent(
            id=str(new_uuid()),
            created_at=utc_now(),
            result=result,
        )
        await self._persist_event_async(event)

    def record_run(
        self,
        stop_reason: AgentRunStopReason,
        started_at: datetime,
        metrics: RunMetrics,
    ) -> RunCompletedEvent:
        """Construct and persist one completed-run event.

        Args:
            stop_reason (AgentRunStopReason): Reason the agent run returned control.
            started_at (datetime): Fallback UTC start time for a run without a start event.
            metrics (RunMetrics): Completed run statistics.

        Returns:
            RunCompletedEvent: Persisted event suitable for immediate presentation.
        """
        run = self._session.active_run
        event = RunCompletedEvent(
            id=str(new_uuid()),
            created_at=utc_now(),
            stop_reason=stop_reason,
            started_at=run.started_at if run is not None else started_at,
            metrics=metrics,
            run_id=run.run_id if run is not None else None,
        )
        self._persist_event(event)
        return event

    async def record_run_async(
        self,
        stop_reason: AgentRunStopReason,
        started_at: datetime,
        metrics: RunMetrics,
    ) -> RunCompletedEvent:
        """Persist one completed-run event through the async session writer.

        Args:
            stop_reason (AgentRunStopReason): Reason the agent run returned control.
            started_at (datetime): Fallback UTC start time for a run without a start event.
            metrics (RunMetrics): Completed run statistics.

        Returns:
            RunCompletedEvent: Persisted event suitable for immediate presentation.

        Raises:
            asyncio.CancelledError: If the owning task is cancelled after persistence settles.
        """
        run = self._session.active_run
        event = RunCompletedEvent(
            id=str(new_uuid()),
            created_at=utc_now(),
            stop_reason=stop_reason,
            started_at=run.started_at if run is not None else started_at,
            metrics=metrics,
            run_id=run.run_id if run is not None else None,
        )
        await self._persist_event_async(event)
        return event

    def record_run_segment(self, timing: RunTiming) -> None:
        """Persist measured time before leaving a resumable execution.

        Args:
            timing (RunTiming): Timings for this execution segment.
        """
        self._commit(lambda session: self._add_run_segment(session, timing))

    async def record_run_segment_async(self, timing: RunTiming) -> None:
        """Persist measured time through the asynchronous session writer.

        Args:
            timing (RunTiming): Timings for this execution segment.

        Raises:
            asyncio.CancelledError: If cancellation arrives while persistence settles.
        """
        await self._commit_async(lambda session: self._add_run_segment(session, timing))

    @staticmethod
    def _add_run_segment(session: Session, timing: RunTiming) -> bool:
        """Append measurements only while the durable run remains open."""
        if (run_id := session.active_run_id) is None:
            return False
        session.events.append(
            RunSegmentCompletedEvent(
                id=str(new_uuid()),
                created_at=utc_now(),
                run_id=run_id,
                timing=timing,
            ),
        )
        return True

    def _persist_event(self, event: SessionEventModel) -> None:
        """Append and persist one standalone timeline event."""
        self._commit(lambda session: session.events.append(event))

    async def _persist_event_async(self, event: SessionEventModel) -> None:
        """Append and persist one standalone timeline event asynchronously."""
        await self._commit_async(lambda session: session.events.append(event))

    def _commit(self, mutation: Callable[[Session], bool | None]) -> None:
        """Apply and persist one mutation atomically unless it returns false to skip the write."""
        with self._commit_lock, self._state_lock:
            current = self._session
            previous = deepcopy(current)
            try:
                if mutation(current) is False:
                    return
                observations = self._prefill_calibration.prepare(current, len(previous.events))
                telemetry_activity("session.persistence.started", component="session_manager")
                self._save_snapshot(self._session_store, self._persistence_lock, current)
                telemetry_activity(
                    "session.persistence.completed",
                    component="session_manager",
                )
            except Exception:
                telemetry_error(
                    "session.persistence.failed",
                    error_type="session.persistence_failed",
                    component="session_manager",
                )
                for session_field in fields(Session):
                    setattr(
                        current,
                        session_field.name,
                        deepcopy(getattr(previous, session_field.name)),
                    )
                raise
            if self._session is not current:
                raise RuntimeError("The active session changed while its snapshot was being saved.")
            self._prefill_calibration.retain(observations)
            audit_usage(current, len(previous.events))

    async def _commit_async(
        self,
        mutation: Callable[[Session], bool | None],
        *,
        persisted_response: Response | None = None,
        validate: Callable[[], None] | None = None,
        cancel_checkpoint: bool = False,
        preserve_updated_at: bool = False,
    ) -> None:
        """Persist a detached mutation unless it returns false, then notify response observers."""
        cancellation = None
        committed_session_id = None
        cancelled = Event() if cancel_checkpoint else None
        run_blocking = self._async_blocking_runner or run_in_worker_async

        def validate_checkpoint() -> None:
            """Reject a cancelled replacement before the store commits it."""
            if validate is not None:
                validate()
            if cancelled.is_set():
                raise ModelWindowConflictError("The checkpoint write was cancelled.")

        async def persist_async(snapshot: Session, guard: Callable[[], None] | None = None) -> None:
            """Let the store settle before releasing the writer lock."""
            nonlocal cancellation
            pending = asyncio.ensure_future(
                run_blocking(
                    self._save_snapshot,
                    self._session_store,
                    self._persistence_lock,
                    snapshot,
                    guard,
                    preserve_updated_at,
                ),
            )
            while not pending.done():
                try:
                    await asyncio.wait({pending})
                except asyncio.CancelledError as error:
                    cancellation = cancellation or error
                    if cancelled is not None:
                        cancelled.set()
            pending.result()

        async with self._async_commit_lock:
            await self._acquire_commit_lock_async()
            try:
                current = self._session
                first_new_event = len(current.events)
                candidate = deepcopy(current)
                if mutation(candidate) is False:
                    return
                observations = self._prefill_calibration.prepare(candidate, first_new_event)
                telemetry_activity("session.persistence.started", component="session_manager")
                try:
                    await persist_async(
                        candidate,
                        validate_checkpoint if cancel_checkpoint else validate,
                    )
                except BaseException as error:
                    if not isinstance(error, ModelWindowConflictError):
                        telemetry_error(
                            "session.persistence.failed",
                            error_type="session.persistence_failed",
                            component="session_manager",
                        )
                    if cancellation is not None:
                        cancellation.add_note(
                            f"Session persistence also stopped with {type(error).__name__}.",
                        )
                        raise cancellation  # pylint: disable=raise-missing-from
                    raise

                if cancellation is not None and cancel_checkpoint:
                    # SQLite may have passed the guard before the async owner saw cancellation.
                    previous = deepcopy(current)
                    previous.revision = candidate.revision
                    try:
                        await persist_async(previous)
                    except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
                        cancellation.add_note(
                            f"Restoring the previous checkpoint failed with {type(error).__name__}.",
                        )
                        telemetry_error(
                            "session.persistence.failed",
                            error_type="session.persistence_failed",
                            component="session_manager",
                        )
                    else:
                        with self._state_lock:
                            current.revision = previous.revision
                            current.created_at = previous.created_at
                            current.updated_at = previous.updated_at
                        raise cancellation

                with self._state_lock:
                    if self._session is not current:
                        if cancellation is not None:
                            raise cancellation
                        raise RuntimeError(
                            "The active session changed while its snapshot was being saved.",
                        )
                    for session_field in fields(Session):
                        setattr(
                            current,
                            session_field.name,
                            deepcopy(getattr(candidate, session_field.name)),
                        )
                telemetry_activity("session.persistence.completed", component="session_manager")
                self._prefill_calibration.retain(observations)
                audit_usage(candidate, first_new_event)
                committed_session_id = current.id
            finally:
                self._commit_lock.release()
        if persisted_response is not None and committed_session_id is not None:
            self._publish_response_persisted(persisted_response, session_id=committed_session_id)
        if cancellation is not None:
            raise cancellation  # pylint: disable=raise-missing-from

    async def _acquire_commit_lock_async(self) -> None:
        """Acquire the cross-thread commit lock without blocking the event loop."""
        pending = asyncio.ensure_future(
            self._async_blocking_runner(self._commit_lock.acquire)
            if self._async_blocking_runner is not None
            else run_in_worker_async(self._commit_lock.acquire),
        )
        cancellation = None
        try:
            await asyncio.wait({pending})
        except asyncio.CancelledError as error:
            cancellation = error
        while not pending.done():
            try:
                await asyncio.wait({pending})
            except asyncio.CancelledError as error:
                cancellation = cancellation or error

        try:
            pending.result()
        except BaseException as error:
            if cancellation is not None:
                cancellation.add_note(
                    f"Session commit lock acquisition also failed with {type(error).__name__}.",
                )
                raise cancellation  # pylint: disable=raise-missing-from
            raise
        if cancellation is not None:
            self._commit_lock.release()
            raise cancellation

    @staticmethod
    def _save_snapshot(
        session_store: SessionStore,
        persistence_lock: Lock,
        session: Session,
        validate: Callable[[], None] | None = None,
        preserve_updated_at: bool = False,
    ) -> str:
        """Serialize store writes and persist one detached or active snapshot."""
        with persistence_lock:
            return session_store.save(
                session,
                validate=validate,
                preserve_updated_at=preserve_updated_at,
            )

    async def _run_blocking_async(self, function: Callable[..., Any], *args: Any) -> Any:
        """Settle one synchronous operation before returning or propagating cancellation."""
        pending = asyncio.ensure_future(
            self._async_blocking_runner(function, *args)
            if self._async_blocking_runner is not None
            else run_in_worker_async(function, *args),
        )
        cancellation = None
        try:
            await asyncio.wait({pending})
        except asyncio.CancelledError as error:
            cancellation = error
        while not pending.done():
            try:
                await asyncio.wait({pending})
            except asyncio.CancelledError as error:
                cancellation = cancellation or error
        try:
            result = pending.result()
        except BaseException as error:
            if cancellation is not None:
                cancellation.add_note(
                    f"The blocking operation also stopped with {type(error).__name__}.",
                )
                raise cancellation  # pylint: disable=raise-missing-from
            raise
        if cancellation is not None:
            raise cancellation
        return result
