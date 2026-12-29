"""Define passive session persistence models."""

from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Literal, NotRequired, Protocol, TypedDict

from pydantic import BaseModel, Field, field_validator

from .. import constants
from ..instructions.models import CapturedInstruction
from ..models import (
    AgentRunStopReason,
    CompactionItem,
    ModelCallMetrics,
    Response,
    RunMetrics,
    RunTiming,
    ToolCall,
)
from ..permissions import AuthorizationResult
from ..utils import as_utc
from .window import CompactionCoverage

SessionNameSource = Literal["initial", "generated", "user"]
SESSION_NAME_SOURCE_INITIAL: SessionNameSource = "initial"
SESSION_NAME_SOURCE_GENERATED: SessionNameSource = "generated"
SESSION_NAME_SOURCE_USER: SessionNameSource = "user"
SESSION_NAME_SOURCES: set[SessionNameSource] = {
    SESSION_NAME_SOURCE_INITIAL,
    SESSION_NAME_SOURCE_GENERATED,
    SESSION_NAME_SOURCE_USER,
}


@dataclass(frozen=True)
class SessionNameContext:
    """Capture the immutable session data used for one title request.

    Args:
        session_id (str): Identity of the session whose provisional name may be replaced.
        user_message (str): First user message supplied to the title generator.
        assistant_message (str): First non-empty assistant message supplied to the generator.
        model (str | None): Selected conversation model, or ``None`` for the backend default.
    """

    session_id: str
    user_message: str
    assistant_message: str
    model: str | None


@dataclass(frozen=True)
class ResponsePersisted:
    """Describe a response after its session commit has succeeded.

    Args:
        session_id (str): Identity of the session that now contains the response.
        response (Response): Complete backend response that was persisted.
    """

    session_id: str
    response: Response


class SessionNotFoundError(ValueError):
    """Report that a requested persisted session does not exist."""


class SessionWorkspaceMismatchError(ValueError):
    """Report that a session belongs to a different workspace."""


class ModelWindowConflictError(ValueError):
    """Report that the captured session window or checkpoint is no longer active."""


class SessionRevisionConflictError(ValueError):
    """Report that a stale session snapshot cannot replace newer persisted state.

    Args:
        session_id (str): Identifier of the conflicting session.
        expected_revision (int): Persisted revision on which the attempted save was based.
        current_revision (int): Revision currently held by the store.
    """

    session_id: str
    expected_revision: int
    current_revision: int

    def __init__(
        self,
        session_id: str,
        expected_revision: int,
        current_revision: int,
    ) -> None:
        self.session_id = session_id
        self.expected_revision = expected_revision
        self.current_revision = current_revision
        super().__init__(
            f"Session '{session_id}' changed from revision {expected_revision} "
            f"to {current_revision}; reload it before saving again.",
        )


class SessionExecutionConflictError(RuntimeError):
    """Report that a logical session already has an execution owner.

    Args:
        session_id (str): Identifier of the session whose execution is already owned.
    """

    session_id: str

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        super().__init__(f"Session '{session_id}' is already executing.")


class InvalidSessionSnapshotError(ValueError):
    """Report a saved session that cannot be decoded and validated."""


class UnsupportedConversationItemError(InvalidSessionSnapshotError):
    """Report an unsupported conversation item type in a serialized context."""


class UnsupportedSessionVersionError(InvalidSessionSnapshotError):
    """Report a snapshot schema that this version of Loop cannot read."""


@dataclass(frozen=True)
class ReferenceArtifact:
    """Describe immutable reference content extracted from one session snapshot.

    Args:
        handle (str): Short opaque handle used by bounded-content tools.
        digest (str): Algorithm-qualified full content digest.
        content (bytes): Complete immutable content.
    """

    handle: str
    digest: str
    content: bytes


@dataclass(frozen=True)
class SessionPersistenceSnapshot:
    """Contain one atomic session persistence projection.

    Args:
        payload (str): Compact versioned JSON session representation.
        reference_artifacts (tuple[ReferenceArtifact, ...]): Deduplicated immutable content that
            must be committed with the payload.
    """

    payload: str
    reference_artifacts: tuple[ReferenceArtifact, ...]


class GeneratedSessionName(BaseModel):
    """Validate structured output from the auxiliary title request."""

    title: str = Field(
        description=(
            f"Concise session title of at most {constants.SESSION_TITLE_MAX_WORDS} words."
        ),
    )


class InstructionSnapshot(BaseModel):
    """Preserve the effective instruction state at a compaction boundary.

    Args:
        working_directory (str): Effective instruction-discovery directory.
        content (str | None): Complete instructions supplied to the backend.
        digest (str): SHA-256 digest of the complete instruction content.
        active_skills (tuple[tuple[str, str], ...]): Active skill names and canonical locations.
        references (tuple[CapturedInstruction, ...]): Immutable instruction-file provenance.
    """

    working_directory: str
    content: str | None
    digest: str
    active_skills: tuple[tuple[str, str], ...] = ()
    references: tuple[CapturedInstruction, ...] = ()


class Compaction(BaseModel):
    """Record one durable replacement-context checkpoint.

    Args:
        id (str): Stable compaction identifier.
        boundary (int): Exclusive full-history index represented by the checkpoint.
        created_at (datetime): Time at which the checkpoint was created.
        model (str): Model used to create the checkpoint.
        context (tuple[CompactionItem, ...]): Exact portable or native replacement context.
        instructions (InstructionSnapshot): Instruction state used for compaction.
        input_tokens_before (int | None): Last known context usage before compaction.
        input_tokens_after (int | None): Estimated input tokens in the saved replay.
        coverage (CompactionCoverage | None): Retained references, absent for legacy windows.
        empty_summary (bool): The covered middle was deliberately summarized to no items.
    """

    id: str
    boundary: int = Field(ge=0)
    created_at: datetime
    model: str
    context: tuple[CompactionItem, ...]
    instructions: InstructionSnapshot
    input_tokens_before: int | None = Field(default=None, ge=0)
    input_tokens_after: int | None = Field(default=None, ge=0)

    coverage: CompactionCoverage | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    empty_summary: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)

    _normalize_created_at = field_validator("created_at")(as_utc)


class SessionEventModel(BaseModel):
    """Provide identity and time shared by durable session events.

    Args:
        id (str): Stable event identifier.
        created_at (datetime): UTC time at which the event occurred.
    """

    id: str
    created_at: datetime

    _normalize_created_at = field_validator("created_at")(as_utc)


class ConversationItemEvent(SessionEventModel):
    """Place one canonical conversation item in the replay timeline.

    Args:
        type (Literal["conversation_item"]): Event discriminator.
        item_index (int): Index into the session's canonical conversation items.
    """

    type: Literal["conversation_item"] = "conversation_item"
    item_index: int = Field(ge=0)


class PermissionEvent(SessionEventModel):
    """Record one atomic operation authorization.

    Args:
        type (Literal["permission"]): Event discriminator.
        result (AuthorizationResult): Policy, approval, and effective outcome.
    """

    type: Literal["permission"] = "permission"
    result: AuthorizationResult


class InputQueuedEvent(SessionEventModel):
    """Persist one accepted user input before acknowledging it to the conversation owner.

    Args:
        type (Literal["input_queued"]): Event discriminator.
        input_id (str): Stable identity used to deduplicate later delivery and consumption.
        session_id (str): Session that accepted the input.
        content (str): User-provided message retained until consumption or rejection.
        priority (int): Mailbox priority used to restore accepted inputs in order.
        sequence (int): Admission sequence used to order inputs with equal priority.
        bypass_commands (bool): Whether this input was already classified as message content.
        run_id (str | None): Active run when this follow-up was admitted.
    """

    type: Literal["input_queued"] = "input_queued"
    input_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    content: str
    priority: int
    sequence: int = Field(ge=0)
    bypass_commands: bool = False
    run_id: str | None = None


class InputPriorityChangedEvent(SessionEventModel):
    """Persist a mailbox priority change without assigning a new admission order.

    Args:
        type (Literal["input_priority_changed"]): Event discriminator.
        input_id (str): Stable identity of the waiting input.
        priority (int): New mailbox priority.
        sequence (int): Original admission sequence retained for FIFO ordering.
    """

    type: Literal["input_priority_changed"] = "input_priority_changed"
    input_id: str = Field(min_length=1)
    priority: int
    sequence: int = Field(ge=0)


class InputDeliveredEvent(SessionEventModel):
    """Record delivery of an accepted input to the session owner.

    Args:
        type (Literal["input_delivered"]): Event discriminator.
        input_id (str): Identity of the accepted input.
    """

    type: Literal["input_delivered"] = "input_delivered"
    input_id: str = Field(min_length=1)


class InputConsumedEvent(SessionEventModel):
    """Atomically associate an accepted input with its canonical user message.

    Args:
        type (Literal["input_consumed"]): Event discriminator.
        input_id (str): Identity of the accepted input.
        item_index (int): Canonical user-message index created by consumption.
    """

    type: Literal["input_consumed"] = "input_consumed"
    input_id: str = Field(min_length=1)
    item_index: int = Field(ge=0)


class InputRejectedEvent(SessionEventModel):
    """Close an accepted input that could not be admitted or resolved.

    Args:
        type (Literal["input_rejected"]): Event discriminator.
        input_id (str): Identity of the rejected input.
    """

    type: Literal["input_rejected"] = "input_rejected"
    input_id: str = Field(min_length=1)


class InputRecalledEvent(SessionEventModel):
    """Close a waiting input after moving its text back to the editor.

    Args:
        type (Literal["input_recalled"]): Event discriminator.
        input_id (str): Identity of the accepted input removed from the mailbox.
    """

    type: Literal["input_recalled"] = "input_recalled"
    input_id: str = Field(min_length=1)


class TurnRecalledEvent(SessionEventModel):
    """Record a conversation rewind and close the inputs it removed.

    Args:
        type (Literal["turn_recalled"]): Event discriminator.
        input_ids (tuple[str, ...]): Durable input identities removed by the rewind.
    """

    type: Literal["turn_recalled"] = "turn_recalled"
    input_ids: tuple[str, ...] = ()


class InteractionRequestedEvent(SessionEventModel):
    """Record a pending UI request with its nonsecret decision question.

    Args:
        type (Literal["interaction_requested"]): Event discriminator.
        request_id (str): Stable identity of the pending interaction.
        session_id (str): Session that owns the request.
        run_id (str | None): Active run that owns the request.
        operation_id (str | None): Related operation identity, when available.
        kind (Literal["confirm", "prompt", "terminal"]): Type of user interaction.
        question (str | None): Displayed finite-choice question, excluding secret and free-text
            prompts. Defaults to ``None`` when no safe decision question is available.
    """

    type: Literal["interaction_requested"] = "interaction_requested"
    request_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    run_id: str | None = None
    operation_id: str | None = None
    kind: Literal["confirm", "prompt", "terminal"]
    question: str | None = None


class InteractionSettledEvent(SessionEventModel):
    """Close a pending interaction with its nonsecret finite-choice selection.

    Args:
        type (Literal["interaction_settled"]): Event discriminator.
        request_id (str): Identity of the settled request.
        outcome (Literal["answered", "revoked", "failed"]): How the request ended.
        selection (str | None): Displayed decision label, or ``None`` for free-text, secret,
            terminal, failed, and revoked interactions.
    """

    type: Literal["interaction_settled"] = "interaction_settled"
    request_id: str = Field(min_length=1)
    outcome: Literal["answered", "revoked", "failed"]
    selection: str | None = None


class RunStartedEvent(SessionEventModel):
    """Persist run identity before invoking model or tool work.

    Args:
        type (Literal["run_started"]): Event discriminator.
        run_id (str): Stable identity for this agent run.
        started_at (datetime): UTC time at which execution began.
    """

    type: Literal["run_started"] = "run_started"
    run_id: str = Field(min_length=1)
    started_at: datetime

    _normalize_started_at = field_validator("started_at")(as_utc)


class ModelRequestCompletedEvent(SessionEventModel):
    """Record one measured generation request at its response boundary.

    Args:
        type (Literal["model_request_completed"]): Event discriminator.
        run_id (str | None): Identity of the active run, when the response belongs to one.
        metrics (ModelCallMetrics): Timing and provider-reported usage for this request.
    """

    type: Literal["model_request_completed"] = "model_request_completed"
    run_id: str | None = None
    metrics: ModelCallMetrics


class RunCompletedEvent(SessionEventModel):
    """Record aggregate and operation-level statistics for one agent run.

    Args:
        type (Literal["run_completed"]): Event discriminator.
        stop_reason (AgentRunStopReason): Reason the run returned control.
        started_at (datetime): UTC time at which execution began.
        metrics (RunMetrics): Complete durable statistics and current context occupancy.
        run_id (str | None): Identity of the run, or ``None`` for legacy completion events.
    """

    type: Literal["run_completed"] = "run_completed"
    stop_reason: AgentRunStopReason
    started_at: datetime
    metrics: RunMetrics
    run_id: str | None = None

    _normalize_started_at = field_validator("started_at")(as_utc)


class RunSegmentCompletedEvent(SessionEventModel):
    """Keep measured time when execution stops before the durable run settles.

    Args:
        type (Literal["run_segment_completed"]): Event discriminator.
        run_id (str): Durable run whose execution can still be resumed.
        timing (RunTiming): Exclusive stage durations for this execution segment.
    """

    type: Literal["run_segment_completed"] = "run_segment_completed"
    run_id: str = Field(min_length=1)
    timing: RunTiming


class RunFailedEvent(SessionEventModel):
    """Record that an active run stopped at a recoverable failure boundary.

    Args:
        type (Literal["run_failed"]): Event discriminator.
        run_id (str): Identity of the failed durable run.
    """

    type: Literal["run_failed"] = "run_failed"
    run_id: str = Field(min_length=1)


class RunRetryStartedEvent(SessionEventModel):
    """Record explicit authorization to retry a failed run boundary.

    Args:
        type (Literal["run_retry_started"]): Event discriminator.
        run_id (str): Identity of the run authorized for retry.
    """

    type: Literal["run_retry_started"] = "run_retry_started"
    run_id: str = Field(min_length=1)


class ToolExecutionStartedEvent(SessionEventModel):
    """Record that one local tool invocation crossed its execution boundary.

    Args:
        type (Literal["tool_execution_started"]): Event discriminator.
        call_id (str): Identifier of the model tool call being executed.
    """

    type: Literal["tool_execution_started"] = "tool_execution_started"
    call_id: str


class ToolExecutionCompletedEvent(SessionEventModel):
    """Record one durably resolved local tool request.

    Args:
        type (Literal["tool_execution_completed"]): Event discriminator.
        call_id (str): Identifier of the resolved model tool call.
        succeeded (bool): Whether the serialized result reports success.
        duration_seconds (float): Tool-function execution duration in seconds.
    """

    type: Literal["tool_execution_completed"] = "tool_execution_completed"
    call_id: str
    succeeded: bool
    duration_seconds: float = Field(ge=0)


class CompactionEvent(SessionEventModel):
    """Place one compaction checkpoint in the replay timeline.

    Args:
        type (Literal["compaction"]): Event discriminator.
        compaction_index (int): Index into the session's canonical compactions.
    """

    type: Literal["compaction"] = "compaction"
    compaction_index: int = Field(ge=0)


SessionEvent = Annotated[
    ConversationItemEvent
    | PermissionEvent
    | InputQueuedEvent
    | InputPriorityChangedEvent
    | InputDeliveredEvent
    | InputConsumedEvent
    | InputRejectedEvent
    | InputRecalledEvent
    | TurnRecalledEvent
    | InteractionRequestedEvent
    | InteractionSettledEvent
    | RunStartedEvent
    | ModelRequestCompletedEvent
    | RunCompletedEvent
    | RunSegmentCompletedEvent
    | RunFailedEvent
    | RunRetryStartedEvent
    | ToolExecutionStartedEvent
    | ToolExecutionCompletedEvent
    | CompactionEvent,
    Field(discriminator="type"),
]


ToolRecoveryStatus = Literal["not_started", "outcome_unknown", "result_available"]
SessionRecoveryAction = Literal[
    "query_model",
    "execute_tools",
    "resolve_uncertain_tools",
    "finalize_run",
]


@dataclass(frozen=True)
class PendingToolCall:
    """Describe the durable recovery status of one model tool request.

    Args:
        call (ToolCall): Canonical model tool request.
        status (ToolRecoveryStatus): Safest conclusion supported by durable history.
    """

    call: ToolCall
    status: ToolRecoveryStatus


@dataclass(frozen=True)
class SessionRecoveryState:
    """Describe how an interrupted session can safely continue.

    Args:
        action (SessionRecoveryAction): Next durable agent-loop boundary to enter.
        pending_calls (tuple[PendingToolCall, ...]): Tool requests belonging to the unfinished
            exchange, in model order.
        superseded (bool): Whether newer user input supersedes the last saved generation.
            Defaults to ``False``.
    """

    action: SessionRecoveryAction
    pending_calls: tuple[PendingToolCall, ...] = ()
    superseded: bool = False


class SessionNameGenerator(Protocol):
    """Generate an improved name from the first conversation exchange."""

    def generate(
        self,
        user_message: str,
        assistant_message: str,
        model: str | None,
        *,
        automatic: bool = False,
    ) -> str | None:
        """Generate a session name for one exchange.

        Args:
            user_message (str): First user message.
            assistant_message (str): First completed assistant answer.
            model (str | None): Conversation model, or ``None`` to use the backend default.
            automatic (bool): Whether the request is a background or post-run automatic title.

        Returns:
            str | None: Generated name, or ``None`` when no valid name was produced.
        """


@dataclass(frozen=True)
class SessionInfo:
    """Describe a persisted session without loading its complete context.

    Args:
        id (str): Persistent session identifier.
        name (str): Human-readable session name.
        updated_at (datetime): Time of the latest activity reflected in the listing.
        message_count (int): Number of conversation items in the session.
    """

    id: str
    name: str
    updated_at: datetime
    message_count: int


class SerializedMessage(TypedDict):
    """Define the JSON format for a serialized conversation item."""

    type: str
    data: dict


class SerializedSession(TypedDict):
    """Define the JSON format for a persisted session."""

    version: int
    id: str
    name: str | None
    name_source: SessionNameSource | None
    messages: list[SerializedMessage]
    compactions: list[dict]
    windows: list[dict]
    dispatches: list[dict]
    pending_dispatch: str | None
    tokens: int
    usage_boundary: NotRequired[int | None]
    model: str | None
    context_window: int | None
    model_preference: NotRequired[dict]
    workspace_id: str | None
    instruction_working_directory: str | None
    active_skills: list[list[str]]
    events: list[dict]


class StoredSession(TypedDict):
    """Define the JSON format for a persisted session snapshot."""

    id: str
    name: str
    name_source: SessionNameSource
    created_at: datetime
    updated_at: datetime
    message_count: int
    session: str
    revision: int
