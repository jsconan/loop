"""Define the session persistence contract."""

import json
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from mimetypes import guess_type
from typing import Self

from pydantic import TypeAdapter

from ..backend import estimate_response_tokens
from ..models import (
    AgentRunStopReason,
    ConversationItem,
    DeveloperInput,
    Message,
    ModelAssignment,
    ModelCallMetrics,
    ModelContextItem,
    ModelPreference,
    Reasoning,
    Response,
    RunTiming,
    ToolCall,
    ToolExecutionMetrics,
    ToolResult,
)
from ..utils import (
    content_digest,
    content_identity,
    encode_content_cursor,
    get_binary,
    new_uuid,
    utc_now,
    validate_content_handle,
)
from .models import (
    SESSION_NAME_SOURCE_INITIAL,
    SESSION_NAME_SOURCE_USER,
    Compaction,
    CompactionEvent,
    ConversationItemEvent,
    InputConsumedEvent,
    InputDeliveredEvent,
    InputPriorityChangedEvent,
    InputQueuedEvent,
    InputRecalledEvent,
    InputRejectedEvent,
    InteractionRequestedEvent,
    InteractionSettledEvent,
    InvalidSessionSnapshotError,
    ModelRequestCompletedEvent,
    PendingToolCall,
    ReferenceArtifact,
    RunCompletedEvent,
    RunFailedEvent,
    RunRetryStartedEvent,
    RunSegmentCompletedEvent,
    RunStartedEvent,
    SerializedMessage,
    SerializedSession,
    SessionEvent,
    SessionNameSource,
    SessionPersistenceSnapshot,
    SessionRecoveryState,
    ToolExecutionCompletedEvent,
    ToolExecutionStartedEvent,
    TurnRecalledEvent,
    UnsupportedConversationItemError,
    UnsupportedSessionVersionError,
)
from .naming import initial_session_name, normalize_session_name, validate_session_source
from .window import ModelDispatch, ModelWindow

_SCHEMA_VERSION = 21
_READABLE_VERSIONS = {19, 20, _SCHEMA_VERSION}
_MIGRATED_VERSIONS = {*range(1, 15), 16, 17, 18}
_EVENT_ADAPTER = TypeAdapter(SessionEvent)
_ITEM_TYPES = {
    "message": Message,
    "reasoning": Reasoning,
    "tool_call": ToolCall,
    "tool_result": ToolResult,
}
_TYPE_NAMES = {model: name for name, model in _ITEM_TYPES.items()}


def _read_snapshot(value: str) -> tuple[dict, int]:
    """Parse a snapshot and distinguish a foreign schema from malformed data."""
    try:
        payload = json.loads(value)
    except (TypeError, ValueError) as error:
        raise InvalidSessionSnapshotError("Invalid serialized session.") from error
    if not isinstance(payload, dict):
        raise InvalidSessionSnapshotError("Invalid serialized session.")
    version = payload.get("version")
    if type(version) is not int:
        invalid_type = type(version).__name__ if version is not None else None
        raise InvalidSessionSnapshotError(f"Unsupported session version {invalid_type}.")
    if version not in _READABLE_VERSIONS and version not in _MIGRATED_VERSIONS:
        raise UnsupportedSessionVersionError(f"Unsupported session version {version}.")
    return payload, version


@dataclass
class Session:
    """Describe a living session.

    Args:
        id (str): Stable session identifier, generated when omitted.
        name (str | None): Human-readable display name, or ``None`` before the first message.
        name_source (SessionNameSource | None): Origin controlling automatic replacement.
        messages (list[ConversationItem]): Conversation items.
            Defaults to an empty list.
        compactions (list[Compaction]): Durable replacement-context checkpoints.
            Defaults to an empty list.
        tokens (int): Latest usable context usage from a response or rebuild. Defaults to ``0``.
        usage_boundary (int | None): Exclusive history index covered by that usage, when known.
        model (str | None): Model identifier in the latest successfully used assignment,
            or ``None`` when unknown. Defaults to ``None``.
        context_window (int | None): Context-window size in the latest successfully used
            assignment, or ``None`` when unknown. Defaults to ``None``.
        model_preference (ModelPreference | None): Saved selection for future requests.
        workspace_id (str | None): Durable identity of the owning workspace. Defaults to ``None``
            for sessions constructed outside a workspace-aware manager.
        instruction_working_directory (str | None): Last effective instruction directory.
            Defaults to ``None``.
        active_skills (list[tuple[str, str]]): Active skill names and canonical locations.
            Defaults to an empty list.
        events (list[SessionEvent]): Ordered durable replay and observability events.
            Defaults to an empty list.
        windows (list[ModelWindow]): Immutable baseline and settings for each model window.
        dispatches (list[ModelDispatch]): Committed model-only updates in dispatch order.
        pending_dispatch (str | None): Unsettled logical request, if any.
        revision (int): Store-managed persisted snapshot revision. New sessions start at zero.
        created_at (datetime | None): UTC time when the session began, when known.
        updated_at (datetime | None): Store-managed time of the latest saved session activity.
    """

    id: str = field(default_factory=lambda: str(new_uuid()))
    name: str | None = None
    name_source: SessionNameSource | None = None
    messages: list[ConversationItem] = field(default_factory=list)
    compactions: list[Compaction] = field(default_factory=list)
    tokens: int = 0
    usage_boundary: int | None = None
    model: str | None = None
    context_window: int | None = None
    model_preference: ModelPreference | None = None
    workspace_id: str | None = None
    instruction_working_directory: str | None = None
    active_skills: list[tuple[str, str]] = field(default_factory=list)
    events: list[SessionEvent] = field(default_factory=list)
    windows: list[ModelWindow] = field(default_factory=list)
    dispatches: list[ModelDispatch] = field(default_factory=list)
    pending_dispatch: str | None = None
    revision: int = field(default=0, compare=False, repr=False)
    created_at: datetime | None = field(default_factory=utc_now, compare=False, repr=False)
    updated_at: datetime | None = field(default=None, compare=False, repr=False)

    @property
    def has_history(self) -> bool:
        """Return whether the session contains conversation or recorded work.

        Returns:
            bool: Whether conversation items, timeline events, or model checkpoints exist.
        """
        return bool(self.messages or self.events or self.compactions or self.windows)

    @property
    def context_tokens(self) -> int | None:
        """Return the retained context occupancy.

        Returns:
            int | None: Last usable recorded token count, or None before an observation.
        """
        return self.tokens if self.tokens or self.usage_boundary is not None else None

    def saved_reasoning(self, model: str) -> ModelPreference | None:
        """Recover requested reasoning associated with a model in an older session.

        Args:
            model (str): Saved model whose reasoning settings to recover.

        Returns:
            ModelPreference | None: Last recorded requested effort, if available.
        """
        for event in reversed(self.events):
            if isinstance(event, ModelRequestCompletedEvent) and event.metrics.model == model:
                settings = event.metrics.requested_settings
                if settings is not None:
                    return ModelPreference(model=model, reasoning_effort=settings.reasoning_effort)
        window = self.window
        if (
            window is not None
            and window.model == model
            and window.initial_reasoning_effort is not None
        ):
            return ModelPreference(model=model, reasoning_effort=window.initial_reasoning_effort)
        return None

    @property
    def user_message_texts(self) -> tuple[str, ...]:
        """Return the text of nonblank submitted user messages.

        Returns:
            tuple[str, ...]: User message text in conversation order.
        """
        return tuple(
            item.content
            for item in self.messages
            if isinstance(item, Message) and item.role == "user" and item.content.strip()
        )

    @property
    def assignment(self) -> ModelAssignment | None:
        """Return the durable model assignment for this session.

        Returns:
            ModelAssignment | None: Last resolved model and capacity, or ``None`` when unknown.
        """
        if self.model is None:
            return None
        return ModelAssignment(model=self.model, context_window=self.context_window)

    @assignment.setter
    def assignment(self, value: ModelAssignment | None) -> None:
        """Set the durable model assignment for this session.

        Args:
            value (ModelAssignment | None): Assignment to retain, or ``None`` to clear it.
        """
        self.model = value.model if value is not None else None
        self.context_window = value.context_window if value is not None else None

    def __post_init__(self) -> None:
        if self.events:
            return
        created_at = utc_now()
        checkpoints: dict[int, list[int]] = {}
        for index, compaction in enumerate(self.compactions):
            checkpoints.setdefault(compaction.boundary, []).append(index)
        for index in range(len(self.messages) + 1):
            for checkpoint_index in checkpoints.get(index, ()):
                self.events.append(
                    CompactionEvent(
                        id=str(new_uuid()),
                        created_at=created_at,
                        compaction_index=checkpoint_index,
                    ),
                )
            if index < len(self.messages):
                self.events.append(
                    ConversationItemEvent(
                        id=str(new_uuid()),
                        created_at=created_at,
                        item_index=index,
                    ),
                )

    def update_instruction_state(
        self,
        working_directory: str,
        active_skills: Iterable[tuple[str, str]],
    ) -> None:
        """Update the effective instruction state.

        Args:
            working_directory (str): Effective instruction directory.
            active_skills (Iterable[tuple[str, str]]): Active skill names and canonical locations.
        """
        self.instruction_working_directory = working_directory
        self.active_skills = list(active_skills)

    def has_name(self) -> bool:
        """Return whether the session has a human-readable name.

        Returns:
            bool: ``True`` if the session has a name, ``False`` otherwise.
        """
        return self.name is not None and self.name_source is not None

    def has_initial_name(self) -> bool:
        """Return whether the session has a provisional name from the first user message.

        Returns:
            bool: ``True`` if the session name is provisional, ``False`` otherwise.
        """
        return self.name_source == SESSION_NAME_SOURCE_INITIAL

    def rename(self, name: str, source: SessionNameSource = SESSION_NAME_SOURCE_USER) -> None:
        """Replace the human-readable session name.

        Args:
            name (str): New non-empty name.
            source (SessionNameSource): Origin of the new name. Defaults to ``"user"``.

        Raises:
            ValueError: If the name is empty after normalization or the source is invalid.
        """
        normalized = normalize_session_name(name)
        if not normalized:
            raise ValueError("Session name cannot be empty.")
        validate_session_source(source)
        self.name = normalized
        self.name_source = source

    def add_message(self, message: ConversationItem | Response) -> None:
        """Record a conversation item or completed response with its model metadata.

        Args:
            message (ConversationItem | Response): Conversation item to add.

        Raises:
            ValueError: If the value is not a supported conversation item.
        """
        if isinstance(message, Response):
            validated = [self._get_message(item) for item in message.items]
            self.pending_dispatch = None
            for item in validated:
                self.messages.append(item)
                if not isinstance(item, ToolCall):
                    self._add_conversation_event(len(self.messages) - 1)
            if (occupied := message.usage.context_tokens) is not None:
                self.tokens = occupied
                self.usage_boundary = len(self.messages) if message.replayable_input else None
            if message.assignment is not None:
                self.assignment = message.assignment
            if message.metrics is not None:
                metrics = ModelCallMetrics(
                    model=message.model
                    or (message.assignment.model if message.assignment is not None else None),
                    usage=message.usage,
                    requested_settings=message.requested_settings,
                    submitted_reasoning=message.submitted_reasoning,
                    **message.metrics.model_dump(),
                )
                if metrics.reported_output_tokens is None:
                    metrics.estimated_output_tokens = estimate_response_tokens(message)
                self.events.append(
                    ModelRequestCompletedEvent(
                        id=str(new_uuid()),
                        created_at=utc_now(),
                        run_id=self.active_run_id,
                        metrics=metrics,
                    ),
                )
        else:
            self.add_messages((message,))

    def add_messages(self, messages: Iterable[ConversationItem]) -> None:
        """Add messages to the conversation history.

        Args:
            messages (Iterable[ConversationItem]): Conversation items to add.

        Raises:
            ValueError: If any value is not a supported conversation item.
        """
        validated = [self._get_message(message) for message in messages]
        for message in validated:
            self.messages.append(message)
            self._add_conversation_event(len(self.messages) - 1)

    def tool_call_index(self, call_id: str) -> int | None:
        """Find the latest durable occurrence of a provider tool-call identifier.

        Args:
            call_id (str): Provider identifier to locate in the complete session history.

        Returns:
            int | None: Stable message index of the latest occurrence, or None if absent.
        """
        return next(
            (
                index
                for index in range(len(self.messages) - 1, -1, -1)
                if isinstance(self.messages[index], ToolCall)
                and self.messages[index].call_id == call_id
            ),
            None,
        )

    def tool_result_indices(self, start: int = 0) -> dict[int, int]:
        """Pair tool call occurrences with their saved results, allowing reused provider IDs.

        Args:
            start (int): First canonical index to consider. Defaults to the full history.

        Returns:
            dict[int, int]: Canonical call indices mapped to their canonical result indices.
        """
        matches = {}
        results = defaultdict(list)
        for index in range(len(self.messages) - 1, start - 1, -1):
            item = self.messages[index]
            if isinstance(item, ToolResult):
                results[item.call_id].append(index)
            elif isinstance(item, ToolCall) and results[item.call_id]:
                matches[index] = results[item.call_id].pop()
        return matches

    def add_tool_call_event(self, call_id: str) -> None:
        """Place one persisted model tool call in the replay timeline.

        Args:
            call_id (str): Identifier of the canonical tool call to place.

        Raises:
            ValueError: If the call is unknown or already present in the timeline.
        """
        item_index = self.tool_call_index(call_id)
        recorded = {
            event.item_index for event in self.events if isinstance(event, ConversationItemEvent)
        }
        if item_index is None:
            raise ValueError(f"Unknown tool call '{call_id}'.")
        if item_index in recorded:
            raise ValueError(f"Tool call '{call_id}' is already in the session timeline.")
        self._add_conversation_event(item_index)

    def _add_conversation_event(self, item_index: int) -> None:
        """Append one canonical conversation item to the replay timeline."""
        self.events.append(
            ConversationItemEvent(
                id=str(new_uuid()),
                created_at=utc_now(),
                item_index=item_index,
            ),
        )

    def add_compaction(self, compaction: Compaction) -> None:
        """Append a validated compaction checkpoint.

        Args:
            compaction (Compaction): Checkpoint covering a prefix of the complete history.

        Raises:
            ValueError: If an empty checkpoint lacks coverage, or the boundary exceeds history
                or moves backward.
        """
        if not compaction.context and compaction.coverage is None:
            raise ValueError("Compaction context cannot be empty.")
        if compaction.boundary > len(self.messages):
            raise ValueError("Compaction boundary exceeds the complete history.")
        if compaction.coverage is not None:
            compaction.coverage.validate_frontier(compaction.boundary)
        if self.compactions and (
            compaction.boundary < self.compactions[-1].boundary
            or (
                compaction.coverage is None and compaction.boundary == self.compactions[-1].boundary
            )
        ):
            raise ValueError("Compaction boundary must advance beyond the previous checkpoint.")
        self.compactions.append(compaction)
        self.events.append(
            CompactionEvent(
                id=str(new_uuid()),
                created_at=utc_now(),
                compaction_index=len(self.compactions) - 1,
            ),
        )

    @property
    def window(self) -> ModelWindow | None:
        """Return the committed model window.

        Returns:
            ModelWindow | None: Current baseline and prefix settings, when established.
        """
        return self.windows[-1] if self.windows else None

    def model_dispatches(self, window: ModelWindow) -> tuple[ModelDispatch, ...]:
        """Return committed dispatches that belong to a window.

        Args:
            window (ModelWindow): Window whose dispatches should replay.

        Returns:
            tuple[ModelDispatch, ...]: Ordered matching records.
        """
        return tuple(record for record in self.dispatches if record.window_id == window.id)

    def model_context(
        self,
        *,
        window: ModelWindow | None = None,
        dispatch: ModelDispatch | None = None,
        before: int | None = None,
    ) -> list[ModelContextItem]:
        """Project bounded context with model-only updates at their original positions.

        Args:
            window (ModelWindow | None): Candidate window, or the current committed window.
            dispatch (ModelDispatch | None): Staged, uncommitted logical dispatch to project.
            before (int | None): Exclusive canonical history position. Include admitted model
                updates at this boundary, as they belong to the request ending there. Defaults
                to the full replay.

        Returns:
            list[ModelContextItem]: Baseline, eligible checkpoint and history, and model updates.

        Raises:
            ValueError: If the cutoff would bisect checkpointed history or lie outside the session.
        """
        context, _ = self._model_context(window, dispatch, before=before)
        return context

    def generation_context(
        self,
        window: ModelWindow,
        dispatch: ModelDispatch | None,
        *,
        request_guidance: Mapping[str, tuple[DeveloperInput, ...]] | None = None,
    ) -> tuple[list[ModelContextItem], dict[int, int]]:
        """Project generation input and locate the first item after each measured history prefix.

        Args:
            window (ModelWindow): Candidate window used to render the generation.
            dispatch (ModelDispatch | None): Uncommitted dispatch, or None to replay existing
                records.
            request_guidance (Mapping[str, tuple[DeveloperInput, ...]] | None): Live guidance
                from completed dispatches to replay while generating.

        Returns:
            tuple[list[ModelContextItem], dict[int, int]]: Projected input and offsets for the
                canonical usage and checkpoint boundaries that occur in the replay.
        """
        return self._model_context(
            window,
            dispatch,
            track_usage=True,
            request_guidance=request_guidance,
        )

    def _model_context(
        self,
        window: ModelWindow | None,
        dispatch: ModelDispatch | None,
        *,
        before: int | None = None,
        track_usage: bool = False,
        request_guidance: Mapping[str, tuple[DeveloperInput, ...]] | None = None,
    ) -> tuple[list[ModelContextItem], dict[int, int]]:
        """Project replay items and optionally locate the measured prefix boundaries."""
        window = window or self.window
        checkpoint = self.checkpoint(window)
        coverage = checkpoint.coverage if checkpoint is not None else None
        frontier = checkpoint.boundary if checkpoint is not None else 0
        if before is not None and not (
            (coverage.cut if coverage is not None else frontier) <= before <= len(self.messages)
        ):
            raise ValueError("The model context cutoff must follow checkpointed history.")
        records = list(self.model_dispatches(window)) if window is not None else []
        if dispatch is not None:
            records.append(dispatch)
        context: list[ModelContextItem] = []
        inline = window is not None and window.layout != "leading"
        if inline:
            context.append(window.baseline_item(rebuilt=coverage is not None))
        end = len(self.messages) if before is None else before
        suffix = range(frontier, end)
        provider_state_start = window.provider_state_start if window is not None else 0
        tail = ()
        if checkpoint is not None:
            if coverage is not None:
                context.extend(self.messages[index] for index in coverage.opening)
            context.extend(checkpoint.context)
            context.extend(
                record.reasoning
                for record in records
                if record.reasoning is not None and record.reasoning_after_checkpoint
            )
            if coverage is not None:
                tail = (
                    coverage.tail
                    if before is None
                    else tuple(index for index in coverage.tail if index < end)
                )
                if not coverage.preserve_reasoning:
                    provider_state_start = max(provider_state_start, frontier)

        indices = (*tail, *suffix)
        projected = (
            self._project_history(indices, rebuilt_end=provider_state_start)
            if tail or provider_state_start
            else {index: self.messages[index] for index in indices}
        )
        context.extend(projected[index] for index in tail if index in projected)

        record_positions: dict[int, list[ModelContextItem]] = {}
        for record in records:
            items = record_positions.setdefault(record.position, [])
            items.extend(record.model_items(inline=inline))
            if request_guidance and record.position < end:
                items.extend(request_guidance.get(record.id, ()))
        usage_boundaries = (self.usage_boundary, frontier) if track_usage else ()
        usage_offsets = {}
        for index in suffix:
            if index in usage_boundaries:
                usage_offsets[index] = len(context)
            context.extend(record_positions.get(index, ()))
            if index in projected:
                context.append(projected[index])
        if end in usage_boundaries:
            usage_offsets[end] = len(context)
        context.extend(record_positions.get(end, ()))
        return context, usage_offsets

    def checkpoint(self, window: ModelWindow | None = None) -> Compaction | None:
        """Find the replacement context used by the specified or active window.

        Args:
            window (ModelWindow | None): Candidate window, or the current committed window.

        Returns:
            Compaction | None: Effective checkpoint, including the latest one in a legacy session.
        """
        window = window or self.window
        if window is None:
            return self.compactions[-1] if self.compactions else None
        return next(
            (item for item in reversed(self.compactions) if item.id == window.checkpoint_id),
            None,
        )

    def checkpoint_window_id(self, checkpoint: Compaction) -> str | None:
        """Find the original model window for a checkpoint's input measurement.

        Args:
            checkpoint (Compaction): Saved replacement context.

        Returns:
            str | None: First window using the checkpoint, or None without a recorded window.
        """
        return next(
            (window.id for window in self.windows if window.checkpoint_id == checkpoint.id),
            None,
        )

    def rebuilt_items(
        self,
        indices: Iterable[int],
        *,
        provider_state_start: int | None = None,
    ) -> list[ConversationItem]:
        """Project retained canonical content for a rebuilt provider prefix.

        Args:
            indices (Iterable[int]): Ordered canonical item positions.
            provider_state_start (int | None): Exclude provider state before this history index.
                None excludes it from all selected items.

        Returns:
            list[ConversationItem]: Selected content with portable history normalized for replay.
        """
        frontier = len(self.messages) if provider_state_start is None else provider_state_start
        return list(self._project_history(indices, rebuilt_end=frontier).values())

    def _project_history(
        self,
        indices: Iterable[int],
        *,
        rebuilt_end: int,
    ) -> dict[int, ConversationItem]:
        """Preserve tool pairs while normalizing retained history for a new provider prefix."""
        items = {}
        pending: dict[str, deque[str]] = defaultdict(deque)
        for index in indices:
            item = self.messages[index]
            portable = index < rebuilt_end
            if isinstance(item, Reasoning) and portable:
                continue
            if isinstance(item, ToolCall):
                call_id = item.call_id
                if portable:
                    preamble = items.get(index - 1)
                    if (
                        isinstance(preamble, Message)
                        and preamble.role == "assistant"
                        and not preamble.context
                        and preamble.content.strip() in ("", "...", "…")
                        and preamble.metadata is not None
                        and preamble.metadata.response_id
                        and item.metadata is not None
                        and item.metadata.response_id == preamble.metadata.response_id
                    ):
                        # The placeholder stays in the transcript, outside model replay.
                        del items[index - 1]
                    item = item.model_copy(update={"id": None, "call_id": f"call_loop_{index}"})
                pending[call_id].append(item.call_id)
            elif isinstance(item, ToolResult):
                matches = pending.get(item.call_id)
                if not matches:
                    continue
                call_id = matches.popleft()
                if call_id != item.call_id:
                    item = item.model_copy(update={"call_id": call_id})
            items[index] = item
        return items

    def recovery_state(self) -> SessionRecoveryState | None:
        """Return the safest continuation for an interrupted agent run.

        Returns:
            SessionRecoveryState | None: Required continuation derived from durable history, or
                ``None`` when the latest run ended cleanly.
        """
        completed_items = 0
        last_completion = None
        for event in self.events:
            if isinstance(event, RunCompletedEvent):
                if event.stop_reason == AgentRunStopReason.COMPLETED:
                    completed_items = event.metrics.item_count
                last_completion = event
        if completed_items >= len(self.messages):
            if self.active_run is not None or (
                last_completion is not None
                and last_completion.stop_reason != AgentRunStopReason.COMPLETED
            ):
                return SessionRecoveryState(action="query_model")
            return None

        suffix = self.messages[completed_items:]
        last_user = max(
            (
                index
                for index, item in enumerate(suffix)
                if isinstance(item, Message) and item.role == "user"
            ),
            default=-1,
        )
        last_generation = max(
            (
                index
                for index, item in enumerate(suffix)
                if isinstance(item, (ToolCall, Reasoning))
                or (isinstance(item, Message) and item.role == "assistant")
            ),
            default=-1,
        )
        superseded = last_user > last_generation >= 0
        calls = [item for item in suffix if isinstance(item, ToolCall)]
        results = self.tool_result_indices(completed_items)
        if not calls:
            if not superseded and any(
                isinstance(item, Message) and item.role == "assistant" for item in suffix
            ):
                return SessionRecoveryState(action="finalize_run")
            return SessionRecoveryState(action="query_model", superseded=superseded)

        presented_indices = {
            event.item_index for event in self.events if isinstance(event, ConversationItemEvent)
        }
        started = self._unresolved_execution_ids()
        pending = []
        for offset, item in enumerate(suffix):
            if not isinstance(item, ToolCall):
                continue
            call = item
            index = completed_items + offset
            if index in results:
                status = "result_available"
            elif call.call_id in started or index in presented_indices:
                status = "outcome_unknown"
            else:
                status = "not_started"
            pending.append(PendingToolCall(call=call, status=status))

        statuses = {item.status for item in pending}
        if "outcome_unknown" in statuses:
            action = "resolve_uncertain_tools"
        elif "not_started" in statuses:
            action = "execute_tools"
        elif isinstance(suffix[-1], (Message, Reasoning)) and not superseded:
            action = "finalize_run"
        else:
            action = "query_model"
        return SessionRecoveryState(
            action=action,
            pending_calls=tuple(pending),
            superseded=superseded,
        )

    @property
    def retry_pending(self) -> bool:
        """Return whether the active run's latest recovery event is a recorded failure.

        Returns:
            bool: Whether ``/retry`` is allowed for the active durable run.
        """
        run_id = self.active_run_id
        if run_id is None:
            return False
        failed = False
        for event in self.events:
            if isinstance(event, (RunFailedEvent, RunRetryStartedEvent)) and event.run_id == run_id:
                failed = isinstance(event, RunFailedEvent)
        return failed

    def record_run_failure(self) -> None:
        """Record a recoverable failure for the current durable run.

        Raises:
            RuntimeError: If there is no active run or it already has a pending failure.
        """
        run_id = self.active_run_id
        if run_id is None or self.retry_pending:
            raise RuntimeError("There is no active run awaiting a failure record.")
        self.events.append(
            RunFailedEvent(
                id=str(new_uuid()),
                created_at=utc_now(),
                run_id=run_id,
            ),
        )

    def begin_run_retry(self) -> None:
        """Record explicit retry authorization for the failed active run.

        Raises:
            RuntimeError: If the active run has no recorded failure to retry.
        """
        run_id = self.active_run_id
        if run_id is None or not self.retry_pending:
            raise RuntimeError("There is no failed run to retry.")
        self.events.append(
            RunRetryStartedEvent(
                id=str(new_uuid()),
                created_at=utc_now(),
                run_id=run_id,
            ),
        )

    @property
    def active_run(self) -> RunStartedEvent | None:
        """Return the durable run that has not settled yet.

        Returns:
            RunStartedEvent | None: Active run metadata, or ``None`` when no run is pending.
        """
        active_run = None
        for event in self.events:
            if isinstance(event, RunStartedEvent):
                active_run = event
            elif isinstance(event, RunCompletedEvent) and (
                event.run_id is None
                or (active_run is not None and event.run_id == active_run.run_id)
            ):
                active_run = None
        return active_run

    @property
    def active_run_id(self) -> str | None:
        """Return the identity of the durable run that has not settled yet.

        Returns:
            str | None: Active run identity, or ``None`` when the latest run is complete.
        """
        active_run = self.active_run
        return active_run.run_id if active_run is not None else None

    def active_run_model_metrics(self) -> tuple[ModelCallMetrics, ...]:
        """Return stored request measurements for the current run in timeline order.

        Returns:
            tuple[ModelCallMetrics, ...]: Completed generation requests in the active run.
        """
        return tuple(
            event.metrics
            for event in self._active_run_events()
            if isinstance(event, ModelRequestCompletedEvent)
        )

    def active_run_timings(self) -> tuple[RunTiming, ...]:
        """Return prior execution timings for the active durable run.

        Returns:
            tuple[RunTiming, ...]: Recorded segments preceding the current execution.
        """
        return tuple(
            event.timing
            for event in self._active_run_events()
            if isinstance(event, RunSegmentCompletedEvent)
        )

    def active_run_tool_metrics(self) -> list[ToolExecutionMetrics]:
        """Return settled tool measurements already recorded for the current run.

        Returns:
            list[ToolExecutionMetrics]: Local tool results with a preceding call in the active run.
        """
        names = {}
        tools = []
        for event in self._active_run_events():
            if isinstance(event, ConversationItemEvent):
                item = self.messages[event.item_index]
                if isinstance(item, ToolCall):
                    names[item.call_id] = item.name
            elif isinstance(event, ToolExecutionCompletedEvent) and event.call_id in names:
                tools.append(
                    ToolExecutionMetrics(
                        name=names[event.call_id],
                        duration_seconds=event.duration_seconds,
                        succeeded=event.succeeded,
                    ),
                )
        return tools

    def active_run_compaction_count(self) -> int:
        """Count committed compactions since the current run's durable start.

        Returns:
            int: Compactions committed during the active run.
        """
        return sum(isinstance(event, CompactionEvent) for event in self._active_run_events())

    def _active_run_events(self) -> Iterable[SessionEvent]:
        """Return the suffix after the active run's start, in durable order."""
        for index in range(len(self.events) - 1, -1, -1):
            event = self.events[index]
            if isinstance(event, RunStartedEvent):
                return self.events[index + 1 :]
            if isinstance(event, RunCompletedEvent):
                break
        return ()

    @property
    def pending_inputs(self) -> tuple[InputQueuedEvent, ...]:
        """Return accepted inputs that have not reached a durable terminal state.

        Returns:
            tuple[InputQueuedEvent, ...]: Pending input records ordered by mailbox priority and
                admission sequence.
        """
        queued = {}
        settled = set()
        for event in self.events:
            if isinstance(event, InputQueuedEvent):
                queued[event.input_id] = event
            elif isinstance(event, InputPriorityChangedEvent):
                queued[event.input_id] = queued[event.input_id].model_copy(
                    update={"priority": event.priority, "sequence": event.sequence},
                )
            elif isinstance(event, (InputConsumedEvent, InputRejectedEvent, InputRecalledEvent)):
                settled.add(event.input_id)
            elif isinstance(event, TurnRecalledEvent):
                settled.update(event.input_ids)
        return tuple(
            sorted(
                (event for input_id, event in queued.items() if input_id not in settled),
                key=lambda event: (event.priority, event.sequence),
            ),
        )

    def change_input_priority(self, input_id: str, priority: int) -> None:
        """Persist a changed priority for an input that is still waiting in the mailbox.

        Args:
            input_id (str): Identity of a pending accepted input.
            priority (int): Replacement mailbox priority.

        Returns:
            None: After the priority-change event is appended, or if the priority is unchanged.

        Raises:
            ValueError: If the input is unknown, delivered, consumed, or rejected.
        """
        pending = self._waiting_input(input_id)
        if pending.priority == priority:
            return
        self.events.append(
            InputPriorityChangedEvent(
                id=str(new_uuid()),
                created_at=utc_now(),
                input_id=input_id,
                priority=priority,
                sequence=pending.sequence,
            ),
        )

    def recall_input(self, input_id: str) -> None:
        """Close an input that is still waiting in the mailbox.

        Args:
            input_id (str): Identity of the accepted input to return to the editor.

        Raises:
            ValueError: If the input is unknown, delivered, or already settled.
        """
        self._waiting_input(input_id)
        self.events.append(
            InputRecalledEvent(id=str(new_uuid()), created_at=utc_now(), input_id=input_id),
        )

    def edit_waiting_input(self, input_id: str, content: str) -> None:
        """Replace the text of an undelivered input at its original queue position.

        Args:
            input_id (str): Identity of the input selected for editing.
            content (str): Submitted replacement, handled as message text.

        Raises:
            ValueError: If the input is unknown, delivered, or already settled.
        """
        self._waiting_input(input_id)
        index = next(
            index
            for index, event in enumerate(self.events)
            if isinstance(event, InputQueuedEvent) and event.input_id == input_id
        )
        self.events[index] = self.events[index].model_copy(
            update={"content": content, "bypass_commands": True},
        )

    def _waiting_input(self, input_id: str) -> InputQueuedEvent:
        """Validate that an accepted input is still undelivered."""
        pending = next((item for item in self.pending_inputs if item.input_id == input_id), None)
        delivered = any(
            isinstance(event, InputDeliveredEvent) and event.input_id == input_id
            for event in self.events
        )
        if pending is None or delivered:
            raise ValueError(f"Input '{input_id}' is not waiting in the mailbox.")
        return pending

    @property
    def latest_user_message(self) -> tuple[str, str] | None:
        """Identify the most recent canonical user message without changing the session.

        Returns:
            tuple[str, str] | None: Conversation event identity and prompt text, if one exists.
        """
        item = self._user_item()
        return (item[1].id, item[2].content) if item is not None else None

    def can_rewind_user_message(self, input_id: str | None, message_event_id: str | None) -> bool:
        """Check that the captured identity still refers to a user message or pending input.

        Args:
            input_id (str | None): Durable admission identity, when available.
            message_event_id (str | None): Canonical user event identity, when available.

        Returns:
            bool: Whether the captured target still exists in this conversation.
        """
        return self._rewind_target(input_id, message_event_id) is not None

    def rewind_user_message(
        self,
        input_id: str | None = None,
        *,
        message_event_id: str | None = None,
    ) -> str | None:
        """Remove a selected user message and the conversation history that follows it.

        Args:
            input_id (str | None): Identity of the selected accepted input, when available.
            message_event_id (str | None): Require the selected canonical user event.

        Returns:
            str | None: Recalled input text, or None if neither identity matches.
        """
        target = self._rewind_target(input_id, message_event_id)
        if target is None:
            return None
        if isinstance(target, InputQueuedEvent):
            input_ids = (target.input_id,)
            content = target.content
        else:
            timeline_index, event, message = target
            input_ids = self._rewind_from_user_message(event.item_index, timeline_index)
            content = message.content
        self.events.append(
            TurnRecalledEvent(id=str(new_uuid()), created_at=utc_now(), input_ids=input_ids),
        )
        return content

    def _user_item(
        self,
        *,
        item_index: int | None = None,
        event_id: str | None = None,
    ) -> tuple[int, ConversationItemEvent, Message] | None:
        """Find a user message and its position in the timeline."""
        for timeline_index in range(len(self.events) - 1, -1, -1):
            event = self.events[timeline_index]
            if (
                not isinstance(event, ConversationItemEvent)
                or (item_index is not None and event.item_index != item_index)
                or (event_id is not None and event.id != event_id)
            ):
                continue
            message = self.messages[event.item_index]
            if isinstance(message, Message) and message.role == "user":
                return timeline_index, event, message
        return None

    def _rewind_target(
        self,
        input_id: str | None,
        message_event_id: str | None,
    ) -> InputQueuedEvent | tuple[int, ConversationItemEvent, Message] | None:
        """Resolve an exact target against the current conversation and admissions."""
        if input_id is None:
            return (
                self._user_item(event_id=message_event_id) if message_event_id is not None else None
            )
        consumed = next(
            (
                event
                for event in self.events
                if isinstance(event, InputConsumedEvent) and event.input_id == input_id
            ),
            None,
        )
        if consumed is not None:
            return self._user_item(item_index=consumed.item_index, event_id=message_event_id)
        if message_event_id is not None:
            return None
        return next((item for item in self.pending_inputs if item.input_id == input_id), None)

    def _rewind_from_user_message(self, boundary: int, timeline_boundary: int) -> tuple[str, ...]:
        """Retain earlier history and return the durable inputs removed from it."""
        messages = self.messages[:boundary]
        events = []
        recalled_inputs = []
        retained_requests = {
            event.request_id
            for event in self.events[:timeline_boundary]
            if isinstance(event, InteractionRequestedEvent)
        }
        retained_results = {}
        for call, result in sorted(self.tool_result_indices().items(), key=lambda pair: pair[1]):
            if call < boundary <= result:
                retained_results[result] = len(messages)
                messages.append(self.messages[result])
        retained_calls = {item.call_id for item in messages if isinstance(item, ToolCall)}
        discarded_calls = set()
        for event_index, event in enumerate(self.events):
            if isinstance(event, ConversationItemEvent):
                index = event.item_index
                if index < boundary:
                    events.append(event)
                elif index in retained_results:
                    events.append(event.model_copy(update={"item_index": retained_results[index]}))
                elif isinstance(self.messages[index], ToolCall):
                    discarded_calls.add(self.messages[index].call_id)
            elif isinstance(event, InputConsumedEvent):
                if event.item_index < boundary:
                    events.append(event)
                else:
                    recalled_inputs.append(event.input_id)
            elif isinstance(event, (ToolExecutionStartedEvent, ToolExecutionCompletedEvent)):
                if event.call_id in retained_calls and event.call_id not in discarded_calls:
                    events.append(event)
            elif isinstance(event, InteractionSettledEvent):
                if event.request_id in retained_requests:
                    events.append(event)
            elif event_index < timeline_boundary or isinstance(
                event,
                (
                    InputQueuedEvent,
                    InputPriorityChangedEvent,
                    InputDeliveredEvent,
                    InputRejectedEvent,
                    InputRecalledEvent,
                    TurnRecalledEvent,
                ),
            ):
                events.append(event)

        self.messages = messages
        self.events = events
        checkpoint_count = sum(isinstance(event, CompactionEvent) for event in events)
        del self.compactions[checkpoint_count:]
        self._rewind_model_context(boundary)
        return tuple(recalled_inputs)

    def _rewind_model_context(self, boundary: int) -> None:
        """Retain only reusable checkpoints and dispatch state before the recalled message."""
        checkpoint_ids = {checkpoint.id for checkpoint in self.compactions}
        current = self.window
        windows = [
            window
            for window in self.windows
            if window.provider_state_start <= boundary
            and (window.checkpoint_id is None or window.checkpoint_id in checkpoint_ids)
        ]
        if current is not None and (not windows or windows[-1] is not current):
            previous = windows[-1] if windows else None
            if previous is not None and (previous.route, previous.model, previous.layout) == (
                current.route,
                current.model,
                current.layout,
            ):
                windows[-1] = previous.model_copy(
                    update={"follows_default": current.follows_default},
                )
            else:
                # Keep the route guard even when portable history must replace provider state.
                windows.append(
                    current.model_copy(
                        update={"checkpoint_id": None, "provider_state_start": boundary},
                    ),
                )
        self.windows = windows
        window_ids = {window.id for window in windows}
        self.dispatches = [
            record
            for record in self.dispatches
            if record.position <= boundary and record.window_id in window_ids
        ]
        self.pending_dispatch = None
        if self.usage_boundary is None or self.usage_boundary > boundary:
            self.tokens = 0
            self.usage_boundary = None

    @property
    def pending_interactions(self) -> tuple[InteractionRequestedEvent, ...]:
        """Return interaction requests that have not been answered or revoked.

        Returns:
            tuple[InteractionRequestedEvent, ...]: Unsettled requests in durable event order.
        """
        requests = {}
        settled = set()
        for event in self.events:
            if isinstance(event, InteractionRequestedEvent):
                requests[event.request_id] = event
            elif isinstance(event, InteractionSettledEvent):
                settled.add(event.request_id)
        return tuple(request for key, request in requests.items() if key not in settled)

    def mark_input_delivered(self, input_id: str) -> None:
        """Record delivery without consuming the durable input.

        Args:
            input_id (str): Identity of a previously accepted input.

        Raises:
            ValueError: If the input is unknown or already consumed or rejected.
        """
        if not any(item.input_id == input_id for item in self.pending_inputs):
            raise ValueError(f"Input '{input_id}' is not pending.")
        self.events.append(
            InputDeliveredEvent(id=str(new_uuid()), created_at=utc_now(), input_id=input_id),
        )

    def consume_input(self, input_id: str, item_index: int) -> None:
        """Atomically bind a pending input to its canonical user message.

        Args:
            input_id (str): Identity of a previously accepted input.
            item_index (int): Canonical message index created by consuming the input.

        Raises:
            ValueError: If the input is unknown, settled, or does not match the message.
        """
        pending = next((item for item in self.pending_inputs if item.input_id == input_id), None)
        if pending is None:
            raise ValueError(f"Input '{input_id}' is not pending.")
        if item_index >= len(self.messages):
            raise ValueError(f"Input '{input_id}' has no canonical message.")
        message = self.messages[item_index]
        if not isinstance(message, Message) or message.role != "user":
            raise ValueError(f"Input '{input_id}' is not bound to a user message.")
        if message.content != pending.content:
            raise ValueError(f"Input '{input_id}' does not match its canonical message.")
        self.events.append(
            InputConsumedEvent(
                id=str(new_uuid()),
                created_at=utc_now(),
                input_id=input_id,
                item_index=item_index,
            ),
        )

    def reject_input(self, input_id: str) -> None:
        """Close a pending input that cannot be admitted or resolved.

        Args:
            input_id (str): Identity of a previously accepted input.

        Raises:
            ValueError: If the input is unknown or already settled.
        """
        if not any(item.input_id == input_id for item in self.pending_inputs):
            raise ValueError(f"Input '{input_id}' is not pending.")
        self.events.append(
            InputRejectedEvent(id=str(new_uuid()), created_at=utc_now(), input_id=input_id),
        )

    def request_interaction(self, event: InteractionRequestedEvent) -> None:
        """Persist a correlated interaction request and safe decision question.

        Args:
            event (InteractionRequestedEvent): Request identity and safe decision metadata.

        Raises:
            ValueError: If the request belongs to another session or its ID was used before.
        """
        if event.session_id != self.id:
            raise ValueError("Interaction request belongs to another session.")
        if any(request.request_id == event.request_id for request in self.pending_interactions):
            raise ValueError(f"Interaction request '{event.request_id}' is already pending.")
        if any(
            isinstance(current, InteractionRequestedEvent)
            and current.request_id == event.request_id
            for current in self.events
        ):
            raise ValueError(f"Interaction request '{event.request_id}' was already recorded.")
        self.events.append(event)

    def settle_interaction(
        self,
        request_id: str,
        outcome: str,
        selection: str | None = None,
    ) -> None:
        """Close one pending interaction with a safe finite-choice selection when available.

        Args:
            request_id (str): Identity of the pending request.
            outcome (str): Answered, revoked, or failed lifecycle outcome.
            selection (str | None): Displayed choice label, or ``None`` if not applicable.

        Raises:
            ValueError: If the request is unknown, already settled, or has an invalid outcome.
        """
        if outcome not in {"answered", "revoked", "failed"}:
            raise ValueError("Invalid interaction outcome.")
        if not any(request.request_id == request_id for request in self.pending_interactions):
            raise ValueError(f"Interaction request '{request_id}' is not pending.")
        self.events.append(
            InteractionSettledEvent(
                id=str(new_uuid()),
                created_at=utc_now(),
                request_id=request_id,
                outcome=outcome,
                selection=selection,
            ),
        )

    def _unresolved_execution_ids(self) -> set[str]:
        """Keep execution markers only until their tool or run is durably resolved."""
        started = set()
        for event in self.events:
            if isinstance(event, ToolExecutionStartedEvent):
                started.add(event.call_id)
            elif isinstance(event, ToolExecutionCompletedEvent):
                started.discard(event.call_id)
            elif isinstance(event, RunCompletedEvent) and (
                event.stop_reason == AgentRunStopReason.COMPLETED
            ):
                started.clear()
        return started

    @staticmethod
    def _get_message(message: ConversationItem) -> ConversationItem:
        """Return a validated conversation item for storage."""
        if not isinstance(message, ConversationItem):
            raise ValueError(  # noqa: TRY004 - preserve the public deserialization contract.
                f"Expected a conversation item, got {type(message)}",
            )
        return message.for_storage() if isinstance(message, ToolCall) else message

    def serialize(self) -> str:
        """Serialize the session into its versioned JSON format.

        Returns:
            str: Compact JSON representation of the session.

        Raises:
            UnsupportedConversationItemError: If a conversation item type is not supported.
            ValueError: If transient reference content conflicts with its durable identity.
        """
        return self.persistence_snapshot().payload

    def persistence_snapshot(self) -> SessionPersistenceSnapshot:
        """Project the session payload and immutable artifacts for one atomic save.

        Returns:
            SessionPersistenceSnapshot: JSON payload and deduplicated reference artifacts.

        Raises:
            UnsupportedConversationItemError: If a conversation item type is not supported.
            ValueError: If reference occurrence metadata or transient content conflicts with its
                durable identity.
        """
        try:
            self._validate_reference_metadata(self.messages)
        except TypeError as error:
            raise ValueError(str(error)) from error

        messages = []
        artifacts = {}
        for message in self.messages:
            item_type = type(message)
            if item_type not in _TYPE_NAMES:
                raise UnsupportedConversationItemError(
                    f"Unsupported conversation item type: {item_type.__name__}.",
                )
            messages.append(
                SerializedMessage(
                    type=_TYPE_NAMES[item_type],
                    data=message.model_dump(mode="json"),
                ),
            )
            if not isinstance(message, Message):
                continue
            for reference in message.context:
                if not reference.content and reference.size_bytes != 0:
                    continue
                content = get_binary(reference.content)
                digest = content_digest(content)
                if reference.version != digest or reference.size_bytes != len(content):
                    raise ValueError(
                        f"Referenced snapshot '{reference.path}' failed integrity validation.",
                    )
                artifacts.setdefault(
                    digest,
                    ReferenceArtifact(handle=reference.handle, digest=digest, content=content),
                )

        payload = json.dumps(
            SerializedSession(
                version=_SCHEMA_VERSION,
                id=self.id,
                name=self.name,
                name_source=self.name_source,
                messages=messages,
                compactions=[compaction.model_dump(mode="json") for compaction in self.compactions],
                windows=[window.model_dump(mode="json") for window in self.windows],
                dispatches=[record.model_dump(mode="json") for record in self.dispatches],
                pending_dispatch=self.pending_dispatch,
                tokens=self.tokens,
                usage_boundary=self.usage_boundary,
                model=self.model,
                context_window=self.context_window,
                workspace_id=self.workspace_id,
                instruction_working_directory=self.instruction_working_directory,
                active_skills=[list(identity) for identity in self.active_skills],
                events=[event.model_dump(mode="json") for event in self.events],
                **(
                    {"model_preference": self.model_preference.model_dump(mode="json")}
                    if self.model_preference is not None
                    else {}
                ),
            ),
            separators=(",", ":"),
        )
        return SessionPersistenceSnapshot(
            payload=payload,
            reference_artifacts=tuple(artifacts.values()),
        )

    @staticmethod
    def requires_migration(value: str) -> bool:
        """Return whether a serialized session needs normalization before use.

        Args:
            value (str): JSON representation of a session.

        Returns:
            bool: Whether the persisted snapshot needs a storage migration before use.

        Raises:
            UnsupportedSessionVersionError: If the snapshot uses an unsupported schema.
            InvalidSessionSnapshotError: If the serialized session is invalid.
        """
        _, version = _read_snapshot(value)
        return version in _MIGRATED_VERSIONS

    @staticmethod
    def _validate_snapshot_metadata(
        *,
        session_id: object,
        name: object,
        name_source: object,
        tokens: object,
        model: object,
        context_window: object,
        workspace_id: object,
        instruction_working_directory: object,
        active_skills: object,
    ) -> None:
        """Validate scalar and instruction metadata from a current snapshot."""
        if not isinstance(session_id, str) or not session_id:
            raise TypeError("Invalid session identifier.")
        if name is not None and (not isinstance(name, str) or not normalize_session_name(name)):
            raise TypeError("Invalid serialized session name.")
        validate_session_source(name_source, allow_none=True)
        if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 0:
            raise TypeError("Invalid tokens count.")
        if model is not None and not isinstance(model, str):
            raise TypeError("Invalid serialized model name.")
        if context_window is not None and (
            not isinstance(context_window, int)
            or isinstance(context_window, bool)
            or context_window <= 0
        ):
            raise TypeError("Invalid serialized context window.")
        if workspace_id is not None and (not isinstance(workspace_id, str) or not workspace_id):
            raise TypeError("Invalid serialized workspace identifier.")
        if instruction_working_directory is not None and not isinstance(
            instruction_working_directory,
            str,
        ):
            raise TypeError("Invalid serialized instruction working directory.")
        if not isinstance(active_skills, list) or any(
            not isinstance(identity, list)
            or len(identity) != 2
            or not all(isinstance(value, str) for value in identity)
            for identity in active_skills
        ):
            raise TypeError("Invalid serialized active skills.")

    @staticmethod
    def _validate_timeline(
        messages: list[ConversationItem],
        compactions: list[Compaction],
        events: list[SessionEvent],
        session_id: str,
    ) -> None:
        """Validate canonical checkpoint and event references."""
        previous_boundary = -1
        for compaction in compactions:
            if compaction.boundary > len(messages) or (
                not compaction.context and compaction.coverage is None
            ):
                raise TypeError("Invalid serialized compaction.")
            if compaction.coverage is not None:
                compaction.coverage.validate_frontier(compaction.boundary)
            if compaction.boundary < previous_boundary or (
                compaction.coverage is None and compaction.boundary == previous_boundary
            ):
                raise TypeError("Invalid serialized compaction order.")
            previous_boundary = compaction.boundary
        for event in events:
            if isinstance(event, ConversationItemEvent) and event.item_index >= len(messages):
                raise TypeError("Invalid serialized conversation event.")
            if isinstance(event, CompactionEvent) and event.compaction_index >= len(compactions):
                raise TypeError("Invalid serialized compaction event.")
            if isinstance(
                event,
                (ToolExecutionStartedEvent, ToolExecutionCompletedEvent),
            ) and not any(
                isinstance(item, ToolCall) and item.call_id == event.call_id for item in messages
            ):
                raise TypeError("Invalid serialized tool execution event.")
        queued_inputs = {}
        settled_inputs = set()
        delivered_inputs = set()
        requested_interactions = set()
        settled_interactions = set()
        active_run_id = None
        started_runs = set()
        failed_run_id = None
        for event in events:
            if isinstance(event, InputQueuedEvent):
                if event.session_id != session_id or event.input_id in queued_inputs:
                    raise TypeError("Invalid serialized input admission.")
                queued_inputs[event.input_id] = event
            elif isinstance(event, InputPriorityChangedEvent):
                current = queued_inputs.get(event.input_id)
                if (
                    current is None
                    or event.input_id in settled_inputs
                    or event.input_id in delivered_inputs
                    or event.sequence != current.sequence
                ):
                    raise TypeError("Invalid serialized input priority change.")
                queued_inputs[event.input_id] = current.model_copy(
                    update={"priority": event.priority, "sequence": event.sequence},
                )
            elif isinstance(event, InputDeliveredEvent):
                if event.input_id not in queued_inputs or event.input_id in settled_inputs:
                    raise TypeError("Invalid serialized input delivery.")
                delivered_inputs.add(event.input_id)
            elif isinstance(event, InputConsumedEvent):
                if event.input_id not in queued_inputs or event.input_id in settled_inputs:
                    raise TypeError("Invalid serialized input consumption.")
                if event.item_index >= len(messages):
                    raise TypeError("Invalid serialized input message reference.")
                message = messages[event.item_index]
                if (
                    not isinstance(message, Message)
                    or message.role != "user"
                    or message.content != queued_inputs[event.input_id].content
                ):
                    raise TypeError("Invalid serialized input message binding.")
                settled_inputs.add(event.input_id)
            elif isinstance(event, InputRejectedEvent):
                if event.input_id not in queued_inputs or event.input_id in settled_inputs:
                    raise TypeError("Invalid serialized input rejection.")
                settled_inputs.add(event.input_id)
            elif isinstance(event, InputRecalledEvent):
                if (
                    event.input_id not in queued_inputs
                    or event.input_id in settled_inputs
                    or event.input_id in delivered_inputs
                ):
                    raise TypeError("Invalid serialized input recall.")
                settled_inputs.add(event.input_id)
            elif isinstance(event, TurnRecalledEvent):
                for input_id in event.input_ids:
                    if input_id not in queued_inputs or input_id in settled_inputs:
                        raise TypeError("Invalid serialized turn recall.")
                    settled_inputs.add(input_id)
            elif isinstance(event, InteractionRequestedEvent):
                if event.session_id != session_id or event.request_id in requested_interactions:
                    raise TypeError("Invalid serialized interaction request.")
                requested_interactions.add(event.request_id)
            elif isinstance(event, InteractionSettledEvent):
                if (
                    event.request_id not in requested_interactions
                    or event.request_id in settled_interactions
                ):
                    raise TypeError("Invalid serialized interaction settlement.")
                settled_interactions.add(event.request_id)
            elif isinstance(event, RunStartedEvent):
                if active_run_id is not None or event.run_id in started_runs:
                    raise TypeError("Invalid serialized run start.")
                active_run_id = event.run_id
                started_runs.add(event.run_id)
                failed_run_id = None
            elif isinstance(event, RunFailedEvent):
                if event.run_id != active_run_id or failed_run_id is not None:
                    raise TypeError("Invalid serialized run failure.")
                failed_run_id = event.run_id
            elif isinstance(event, RunRetryStartedEvent):
                if event.run_id != active_run_id or failed_run_id != event.run_id:
                    raise TypeError("Invalid serialized run retry.")
                failed_run_id = None
            elif isinstance(event, ModelRequestCompletedEvent):
                if event.run_id != active_run_id or failed_run_id is not None:
                    raise TypeError("Invalid serialized model request completion.")
            elif isinstance(event, RunSegmentCompletedEvent):
                if event.run_id != active_run_id:
                    raise TypeError("Invalid serialized run segment completion.")
            elif isinstance(event, RunCompletedEvent):
                if (
                    event.run_id is not None and event.run_id != active_run_id
                ) or failed_run_id is not None:
                    raise TypeError("Invalid serialized run completion.")
                active_run_id = None
                failed_run_id = None
        item_event_indices = [
            event.item_index for event in events if isinstance(event, ConversationItemEvent)
        ]
        compaction_event_indices = [
            event.compaction_index for event in events if isinstance(event, CompactionEvent)
        ]
        required_item_indices = {
            index for index, item in enumerate(messages) if not isinstance(item, ToolCall)
        }
        duplicate_items = len(item_event_indices) != len(set(item_event_indices))
        missing_items = not required_item_indices.issubset(item_event_indices)
        if duplicate_items or missing_items:
            raise TypeError("Invalid serialized conversation event coverage.")
        if sorted(compaction_event_indices) != list(range(len(compactions))):
            raise TypeError("Serialized compaction events do not cover every checkpoint once.")

    @classmethod
    def deserialize(cls, value: str) -> Self:
        """Deserialize and validate a session from its versioned JSON format.

        Args:
            value (str): JSON representation of a complete session.

        Returns:
            Session: Reconstructed session state.

        Raises:
            UnsupportedConversationItemError: If a serialized conversation item type is not
                supported.
            UnsupportedSessionVersionError: If the snapshot uses an unsupported schema.
            InvalidSessionSnapshotError: If the serialized session is invalid.
        """
        payload, version = _read_snapshot(value)
        legacy_compactions = version < 18
        legacy_reasoning = version in {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
        if version in {4, 5, 6, 7, 8, 9, 10, 11}:
            try:
                payload = cls._externalize_legacy_references(payload)
            except (KeyError, TypeError, ValueError) as error:
                raise InvalidSessionSnapshotError("Invalid serialized session.") from error
        if version == 9:
            payload["workspace_id"] = None
        elif version in {1, 2, 3, 4, 5, 6, 7, 8}:
            try:
                payload = cls._upcast_payload(payload)
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                raise InvalidSessionSnapshotError("Invalid serialized session.") from error

        try:
            messages = []
            for item in payload["messages"]:
                item_type = item["type"]
                if item_type not in _ITEM_TYPES:
                    raise UnsupportedConversationItemError(
                        f"Unsupported conversation item type: {item_type!r}.",
                    )
                model = _ITEM_TYPES[item_type]
                data = item["data"]
                if legacy_reasoning and item_type == "reasoning" and "summary" not in data:
                    data = dict(data)
                    data.update(content="", summary=data.get("content", ""))
                messages.append(model.model_validate(data))

            windows = [ModelWindow.model_validate(item) for item in payload.get("windows", [])]
            dispatches = [
                ModelDispatch.model_validate(item) for item in payload.get("dispatches", [])
            ]
            pending_dispatch = payload.get("pending_dispatch")
            tokens = payload["tokens"]
            usage_boundary = payload.get("usage_boundary")
            if usage_boundary is not None and (
                not isinstance(usage_boundary, int)
                or isinstance(usage_boundary, bool)
                or not 0 <= usage_boundary <= len(messages)
            ):
                raise TypeError("Invalid serialized context usage boundary.")
            model = payload["model"]
            context_window = payload["context_window"]
            workspace_id = payload["workspace_id"]
            compactions = [
                Compaction.model_validate(
                    cls._read_legacy_checkpoint(item) if legacy_compactions else item,
                )
                for item in payload["compactions"]
            ]
            instruction_working_directory = payload["instruction_working_directory"]
            active_skills = payload["active_skills"]
            events = [_EVENT_ADAPTER.validate_python(item) for item in payload["events"]]
            session_id = payload["id"]
            name = payload["name"]
            name_source = payload["name_source"]
            cls._validate_snapshot_metadata(
                session_id=session_id,
                name=name,
                name_source=name_source,
                tokens=tokens,
                model=model,
                context_window=context_window,
                workspace_id=workspace_id,
                instruction_working_directory=instruction_working_directory,
                active_skills=active_skills,
            )
            cls._validate_reference_metadata(messages)
            cls._validate_timeline(messages, compactions, events, session_id)
            cls._validate_dispatches(
                windows,
                dispatches,
                compactions,
                pending_dispatch,
                len(messages),
            )

            model_preference = (
                ModelPreference.model_validate(payload["model_preference"])
                if "model_preference" in payload
                else None
            )
        except InvalidSessionSnapshotError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise InvalidSessionSnapshotError("Invalid serialized session.") from error

        return cls(
            id=session_id,
            name=name,
            name_source=name_source,
            messages=messages,
            compactions=compactions,
            windows=windows,
            dispatches=dispatches,
            pending_dispatch=pending_dispatch,
            tokens=tokens,
            usage_boundary=usage_boundary,
            model=model,
            context_window=context_window,
            model_preference=model_preference,
            workspace_id=workspace_id,
            instruction_working_directory=instruction_working_directory,
            active_skills=[tuple(identity) for identity in active_skills],
            events=events,
            created_at=None,
        )

    @staticmethod
    def _read_legacy_checkpoint(checkpoint: dict) -> dict:
        """Decode the shipped portable wrapper and retain saved native provenance."""
        items = []
        route = checkpoint.get("route")
        for item in checkpoint["context"]:
            data = item["data"]
            if item["provider"] == "loop":
                items.append({"role": data["role"], "content": data["content"]})
                continue
            native = {"data": data}
            if item["provider"] == "openai" and route:
                native.update(route=route, model=checkpoint["model"])
            items.append(native)
        return {**checkpoint, "context": items}

    @staticmethod
    def _validate_dispatches(
        windows: list[ModelWindow],
        dispatches: list[ModelDispatch],
        compactions: list[Compaction],
        pending: str | None,
        message_count: int,
    ) -> None:
        """Validate that durable model-only entries refer to captured windows and positions."""
        checkpoints = {checkpoint.id: checkpoint.boundary for checkpoint in compactions}
        frontiers = {}
        for window in windows:
            if (
                window.id in frontiers
                or window.provider_state_start > message_count
                or (window.checkpoint_id is not None and window.checkpoint_id not in checkpoints)
            ):
                raise TypeError("Invalid serialized model window.")
            frontiers[window.id] = checkpoints.get(window.checkpoint_id, 0)
        record_ids = set()
        last = 0
        for record in dispatches:
            if (
                record.id in record_ids
                or record.window_id not in frontiers
                or not max(last, frontiers[record.window_id]) <= record.position <= message_count
            ):
                raise TypeError("Invalid serialized model dispatch.")
            last = record.position
            record_ids.add(record.id)
        if pending is not None and (not dispatches or pending != dispatches[-1].id):
            raise TypeError("Invalid pending model dispatch.")

    @staticmethod
    def _validate_reference_metadata(
        messages: Iterable[ConversationItem],
    ) -> None:
        """Reject reference occurrences whose metadata cannot describe their payload."""
        handles = {}
        for message in messages:
            if not isinstance(message, Message):
                continue
            for reference in message.context:
                if not 0 <= reference.included_bytes <= reference.size_bytes:
                    raise TypeError("Invalid serialized reference included bytes.")
                if reference.tail_start_byte is not None and not (
                    reference.included_bytes < reference.tail_start_byte < reference.size_bytes
                ):
                    raise TypeError("Invalid serialized reference tail range.")
                if reference.truncated != (reference.included_bytes < reference.size_bytes):
                    raise TypeError("Invalid serialized reference truncation metadata.")
                if reference.handle is None or reference.version is None:
                    raise TypeError("Invalid serialized reference artifact identity.")
                validate_content_handle(reference.handle)
                existing = handles.setdefault(reference.handle, reference.version)
                if existing != reference.version:
                    raise TypeError("Invalid serialized reference artifact handle binding.")
                expected_cursor = (
                    encode_content_cursor(reference.handle, reference.included_bytes)
                    if reference.truncated
                    else None
                )
                if reference.next_cursor != expected_cursor:
                    raise TypeError("Invalid serialized reference continuation cursor.")

    @staticmethod
    def _externalize_legacy_references(payload: dict) -> dict:
        """Convert legacy inline snapshots into canonical contentless occurrences."""
        value = dict(payload)
        messages = value.get("messages")
        if not isinstance(messages, list):
            raise TypeError
        normalized_messages = []
        for item in messages:
            if not isinstance(item, dict):
                raise TypeError
            copied_item = dict(item)
            if copied_item.get("type") != "message":
                normalized_messages.append(copied_item)
                continue
            data = copied_item.get("data")
            if not isinstance(data, dict):
                raise TypeError
            copied_data = dict(data)
            references = copied_data.get("context", [])
            if not isinstance(references, list):
                raise TypeError
            normalized_references = []
            for candidate in references:
                if not isinstance(candidate, dict):
                    raise TypeError
                reference = dict(candidate)
                preview = reference.pop("content")
                complete = reference.pop("snapshot_content", None)
                truncated = reference["truncated"]
                size_bytes = reference["size_bytes"]
                included_bytes = reference["included_bytes"]
                path = reference["path"]
                if not truncated and complete is None:
                    complete = preview
                if (
                    not isinstance(preview, str)
                    or not isinstance(complete, str)
                    or not isinstance(truncated, bool)
                    or not isinstance(path, str)
                    or not isinstance(size_bytes, int)
                    or isinstance(size_bytes, bool)
                    or not isinstance(included_bytes, int)
                    or isinstance(included_bytes, bool)
                ):
                    raise TypeError
                encoded = complete.encode("utf-8")
                preview_bytes = preview.encode("utf-8")
                if (
                    len(encoded) != size_bytes
                    or len(preview_bytes) != included_bytes
                    or not encoded.startswith(preview_bytes)
                    or truncated != (included_bytes < size_bytes)
                ):
                    raise ValueError("Invalid shipped reference snapshot metadata.")
                handle, digest = content_identity(encoded)
                reference.update(
                    content=complete,
                    handle=handle,
                    next_cursor=(
                        encode_content_cursor(handle, included_bytes) if truncated else None
                    ),
                    version=digest,
                    media_type=guess_type(path)[0] or "text/plain",
                )
                normalized_references.append(reference)
            copied_data["context"] = normalized_references
            copied_item["data"] = copied_data
            normalized_messages.append(copied_item)
        value["messages"] = normalized_messages
        return value

    @staticmethod
    def _upcast_payload(payload: dict) -> dict:
        """Return a current in-memory representation of one legacy snapshot."""
        value = dict(payload)
        version = value["version"]
        messages = value.get("messages", [])
        compactions = value.get("compactions", []) if version >= 4 else []
        if (
            not isinstance(messages, list)
            or not isinstance(compactions, list)
            or any(not isinstance(item, dict) for item in messages)
            or any(not isinstance(item, dict) for item in compactions)
        ):
            raise ValueError("Invalid serialized session.")
        if version in {5, 6}:
            stored_events = value.get("events")
            if not isinstance(stored_events, list) or any(
                not isinstance(event, dict) for event in stored_events
            ):
                raise ValueError("Invalid serialized session.")
            events = []
            for stored_event in stored_events:
                event = dict(stored_event)
                if version == 5 and event.get("type") == "run_completed":
                    model_duration = event.pop("model_duration_seconds", 0)
                    tool_duration = event.pop("tool_duration_seconds", 0)
                    elapsed_duration = event.pop("duration_seconds", None)
                    event["metrics"] = {
                        "active_duration_seconds": model_duration + tool_duration,
                        "elapsed_duration_seconds": elapsed_duration,
                        "model_duration_seconds": model_duration,
                        "tool_duration_seconds": tool_duration,
                        "model_calls": event.pop("model_calls", []),
                        "tools": event.pop("tools", []),
                        "message_count": event.pop("message_count", 0),
                        "item_count": event.pop("item_count", 0),
                        "usage": event.pop("usage", {}),
                        "model": event.pop("model", None),
                        "context_tokens": event.pop("context_tokens", None),
                        "context_window": event.pop("context_window", None),
                    }
                events.append(event)
        elif version == 8:
            events = value.get("events")
            if not isinstance(events, list) or any(not isinstance(event, dict) for event in events):
                raise ValueError("Invalid serialized session.")
        else:
            created_at = datetime.fromtimestamp(0, UTC)
            events = []
            checkpoints = {item.get("boundary"): index for index, item in enumerate(compactions)}
            for index in range(len(messages) + 1):
                if index in checkpoints:
                    events.append(
                        CompactionEvent(
                            id=str(new_uuid()),
                            created_at=created_at,
                            compaction_index=checkpoints[index],
                        ).model_dump(mode="json"),
                    )
                if index < len(messages):
                    events.append(
                        ConversationItemEvent(
                            id=str(new_uuid()),
                            created_at=created_at,
                            item_index=index,
                        ).model_dump(mode="json"),
                    )
        first_user = next(
            (
                data.get("content", "")
                for item in messages
                if isinstance((data := item.get("data")), dict)
                if item.get("type") == "message" and data.get("role") == "user"
            ),
            "",
        )
        if not isinstance(first_user, str):
            raise TypeError("Invalid serialized user message content.")
        value.update(
            version=_SCHEMA_VERSION,
            id=value.get("id", str(new_uuid())),
            name=value.get("name", initial_session_name(first_user) if first_user else None),
            name_source=value.get(
                "name_source",
                SESSION_NAME_SOURCE_INITIAL if first_user else None,
            ),
            compactions=compactions,
            context_window=value.get("context_window"),
            workspace_id=None,
            instruction_working_directory=value.get("instruction_working_directory"),
            active_skills=value.get("active_skills", []),
            events=events,
        )
        return value
