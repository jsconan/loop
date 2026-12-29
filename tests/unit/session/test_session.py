"""Tests for session state, serialization, and persistence contracts."""

import json
import uuid
from datetime import UTC, datetime, timedelta, timezone

import pytest

from loop import (
    Agent,
    Compaction,
    CompactionContextItem,
    ContentArtifact,
    ContextReference,
    InputConsumedEvent,
    InputDeliveredEvent,
    InputPriorityChangedEvent,
    InputQueuedEvent,
    InputRecalledEvent,
    InputRejectedEvent,
    InstructionSnapshot,
    InteractionRequestedEvent,
    InteractionSettledEvent,
    Message,
    ModelAssignment,
    ModelCallMetrics,
    ModelRequestCompletedEvent,
    Reasoning,
    Response,
    ResponseMetadata,
    ResponseMetrics,
    RunFailedEvent,
    RunMetrics,
    RunRetryStartedEvent,
    RunStartedEvent,
    Session,
    SessionInfo,
    TokenTiming,
    ToolCall,
    ToolExecutionCompletedEvent,
    ToolExecutionStartedEvent,
    ToolResult,
    TurnRecalledEvent,
    UnsupportedConversationItemError,
    Usage,
)
from loop.instructions import InstructionsManager
from loop.models import RunTiming
from loop.session import CompactionCoverage, ModelDispatch, ModelWindow, WindowSettings
from loop.session.models import (
    SESSION_NAME_SOURCE_INITIAL,
    SESSION_NAME_SOURCE_USER,
    RunCompletedEvent,
    RunSegmentCompletedEvent,
    UnsupportedSessionVersionError,
)
from loop.utils import content_identity


def function_call() -> ToolCall:
    """Build a completed local function-tool call."""
    return ToolCall(
        call_id="call_123",
        name="get_current_datetime",
        arguments="{}",
        id="fc_123",
    )


def test_session_info_describes_a_persisted_session():
    """Session summaries expose stable persistence metadata."""
    updated_at = datetime(2026, 8, 4, tzinfo=UTC)

    info = SessionInfo(id="session-id", name="Useful title", updated_at=updated_at, message_count=2)

    assert info == SessionInfo("session-id", "Useful title", updated_at, 2)


def test_session_generates_a_stable_uuid_identifier():
    """Fresh sessions use the runtime's UUID7 generator or its UUID4 fallback."""
    session = Session()

    assert session.id is not None
    assert uuid.UUID(session.id).version == (7 if hasattr(uuid, "uuid7") else 4)


def test_session_exposes_exact_nonblank_user_text_in_conversation_order():
    """Prompt history preserves repeated and multiline submissions amid other items."""
    first = "Review this:\n  café.py"
    session = Session(
        messages=[
            Message(role="user", content=first),
            Message(role="assistant", content="Here are my findings."),
            function_call(),
            Message(role="user", content=" \n "),
            Message(role="user", content="Thanks."),
            Message(role="user", content="Thanks."),
        ],
    )

    assert session.user_message_texts == (first, "Thanks.", "Thanks.")


def test_session_deserialization_rejects_an_empty_identifier():
    """Current snapshots require a non-empty session identifier."""
    payload = json.loads(Session().serialize())
    payload["id"] = ""

    with pytest.raises(ValueError, match="Invalid serialized session"):
        Session.deserialize(json.dumps(payload))


def test_session_adds_one_or_multiple_messages():
    """Sessions append individual and iterable conversation items in order."""
    session = Session()
    user = Message(role="user", content="hello")
    answer = Message(role="assistant", content="hi")

    session.add_message(user)
    session.add_messages(message for message in [function_call(), answer])

    assert session.messages == [user, function_call(), answer]


def test_session_rename_validates_name_and_source():
    """Session renaming rejects empty names and unknown provenance values."""
    session = Session()

    with pytest.raises(ValueError, match="cannot be empty"):
        session.rename("  ")
    with pytest.raises(ValueError, match="Invalid session name source"):
        session.rename("Valid", source="unknown")


def test_session_has_name_returns_false_when_no_name_or_source():
    """A freshly created session has no name and no source."""
    session = Session()

    assert session.has_name() is False


def test_session_has_name_returns_true_when_name_and_source_set():
    """A renamed session has both a name and a source, so has_name is true."""
    session = Session()
    session.rename("My Session", source=SESSION_NAME_SOURCE_USER)

    assert session.has_name() is True


def test_session_has_initial_name_returns_false_when_no_source():
    """A session with no name source does not have an initial name."""
    session = Session()

    assert session.has_initial_name() is False


def test_session_has_initial_name_returns_true_after_initial_rename():
    """A session renamed with the initial source reports has_initial_name as true."""
    session = Session()
    session.rename("Draft", source=SESSION_NAME_SOURCE_INITIAL)

    assert session.has_initial_name() is True


def test_session_has_initial_name_returns_false_for_non_initial_sources():
    """A session renamed with a non-initial source reports has_initial_name as false."""
    session = Session()
    session.rename("My Session", source=SESSION_NAME_SOURCE_USER)

    assert session.has_initial_name() is False


def test_session_updates_instruction_state():
    """Sessions replace their effective directory and materialize active skill identities."""
    session = Session()
    active_skills = iter([("review", "/skills/review/SKILL.md")])

    session.update_instruction_state("/project", active_skills)

    assert session.instruction_working_directory == "/project"
    assert session.active_skills == [("review", "/skills/review/SKILL.md")]


def test_session_adds_response_items_without_managing_model_assignment():
    """Completed responses append history and usage without changing durable assignment state."""
    session = Session(tokens=10, model="model-a")
    answer = Message(role="assistant", content="done")
    response = Response(
        answer="done",
        reasoning="",
        items=(function_call(), answer),
        usage=Usage(total_tokens=42),
        model="model-b",
    )

    session.add_message(response)

    assert session.messages == [function_call(), answer]
    assert session.tokens == 42
    assert Session.deserialize(session.serialize()).usage_boundary == 2
    assert session.model == "model-a"


def test_measured_response_keeps_stats_even_without_a_conversation_item_or_active_run():
    """A measured empty response persists one receipt using its resolved model assignment."""
    session = Session()
    session.add_message(
        Response(
            answer="",
            reasoning="",
            assignment=ModelAssignment(model="requested-model"),
            metrics=ResponseMetrics(duration_seconds=0.25),
            usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0),
        ),
    )

    restored = Session.deserialize(session.serialize())

    assert restored.messages == []
    (receipt,) = restored.events
    assert isinstance(receipt, ModelRequestCompletedEvent)
    assert receipt.run_id is None
    assert receipt.metrics == ModelCallMetrics(
        model="requested-model",
        duration_seconds=0.25,
        usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0),
    )
    assert restored.active_run_model_metrics() == ()


def test_saved_request_retains_legacy_decode_timing():
    """Preserve historical decode measurements when reopening and saving their session."""
    session = Session()
    answer = Message(role="assistant", content="Done.")
    response = Response(
        answer=answer.content,
        reasoning="",
        items=(answer,),
        metrics=ResponseMetrics(
            duration_seconds=1,
            stream_timing=TokenTiming(tokens=10, seconds=0.5),
        ),
    )

    session.add_message(response)
    snapshot = json.loads(session.serialize())
    stored = next(
        event["metrics"]
        for event in snapshot["events"]
        if event["type"] == "model_request_completed"
    )
    stored.pop("estimated_output_tokens")
    stored["generation_timing"] = {"decode": {"tokens": 30, "seconds": 0.25}}
    restored = Session.deserialize(json.dumps(snapshot))

    receipt = next(
        event for event in restored.events if isinstance(event, ModelRequestCompletedEvent)
    )
    assert receipt.metrics.reported_output_tokens == 30
    assert receipt.metrics.stream_timing == TokenTiming(tokens=10, seconds=0.5)
    assert receipt.metrics.estimated_output_tokens is None
    assert receipt.metrics.usage.output_tokens is None
    assert receipt.metrics.generation_timing.decode == TokenTiming(tokens=30, seconds=0.25)


def test_session_groups_model_metadata_as_one_assignment():
    """The session exposes and replaces its durable model metadata as one assignment."""
    session = Session()

    assert session.assignment is None
    session.assignment = ModelAssignment(model="model", context_window=8192)

    assert session.assignment == ModelAssignment(model="model", context_window=8192)


def test_session_recovers_initial_reasoning_from_a_legacy_model_window():
    """A window's recorded effort is usable when no completed settings were recorded."""
    window = ModelWindow(
        id="window",
        route="route",
        model="model",
        layout="inline",
        settings=WindowSettings(agent_name="Loop"),
        baseline=InstructionsManager().prepare(Agent("Loop")),
        tools=(),
        initial_reasoning_effort="low",
    )
    receipt = ModelRequestCompletedEvent(
        id="receipt",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        metrics=ModelCallMetrics(model="model", duration_seconds=1),
    )
    session = Session(windows=[window], events=[receipt])

    preference = session.saved_reasoning("model")

    assert preference is not None
    assert preference.model == "model"
    assert preference.reasoning_effort == "low"


def test_session_tool_call_index_identifies_the_latest_occurrence():
    """A provider identifier reused in a later response denotes a distinct history item."""
    first = ToolCall(call_id="reused", name="run_command", arguments="{}")
    second = ToolCall(call_id="reused", name="run_command", arguments="{}")
    session = Session()
    assert session.tool_call_index("reused") is None
    session.add_message(first)
    assert session.tool_call_index("reused") == 0
    session.add_message(ToolResult(call_id="reused", output="done"))
    session.add_message(second)
    assert session.tool_call_index("reused") == 2


def test_session_places_response_tool_calls_when_they_are_executed():
    """Multiple model tool calls replay beside their sequential local results."""
    first = ToolCall(call_id="first", name="one", arguments="{}")
    second = ToolCall(call_id="second", name="two", arguments="{}")
    session = Session()
    session.add_message(
        Response(answer="", reasoning="", tool_calls=(first, second), items=(first, second)),
    )

    assert session.events == []
    session.add_tool_call_event("first")
    session.add_message(ToolResult(call_id="first", output="one"))
    session.add_tool_call_event("second")
    session.add_message(ToolResult(call_id="second", output="two"))

    assert [session.messages[event.item_index] for event in session.events] == [
        first,
        ToolResult(call_id="first", output="one"),
        second,
        ToolResult(call_id="second", output="two"),
    ]
    with pytest.raises(ValueError, match="already"):
        session.add_tool_call_event("first")
    with pytest.raises(ValueError, match="Unknown"):
        session.add_tool_call_event("missing")


def test_terminal_input_is_not_persisted_in_session_response() -> None:
    """Session snapshots and replay retain terminal call identity without its input."""
    call = ToolCall(
        call_id="secret-call",
        name="control_command_terminal",
        arguments='{"action":"write","content":"private-secret"}',
    )
    session = Session()
    session.add_message(Response(answer="", reasoning="", tool_calls=(call,), items=(call,)))
    assert session.messages[-1].arguments == "{}"
    assert "private-secret" not in session.serialize()
    assert call.arguments.endswith('"private-secret"}')


@pytest.mark.parametrize(
    ("messages", "events", "action", "statuses"),
    [
        ([Message(role="user", content="question")], [], "query_model", []),
        (
            [
                Message(role="user", content="question"),
                ToolCall(call_id="call", name="demo", arguments="{}"),
            ],
            [],
            "execute_tools",
            ["not_started"],
        ),
        (
            [
                Message(role="user", content="question"),
                ToolCall(call_id="call", name="demo", arguments="{}"),
            ],
            [
                ToolExecutionStartedEvent(
                    id="started",
                    created_at=datetime(2026, 8, 26, tzinfo=UTC),
                    call_id="call",
                ),
            ],
            "resolve_uncertain_tools",
            ["outcome_unknown"],
        ),
        (
            [
                Message(role="user", content="question"),
                ToolCall(call_id="call", name="demo", arguments="{}"),
                ToolResult(call_id="call", output="done"),
            ],
            [],
            "query_model",
            ["result_available"],
        ),
        (
            [
                Message(role="user", content="question"),
                Message(role="assistant", content="answer"),
            ],
            [],
            "finalize_run",
            [],
        ),
    ],
)
def test_session_classifies_every_interrupted_agent_boundary(messages, events, action, statuses):
    """Recovery derives the safest continuation from canonical items and lifecycle events."""
    calls = tuple(item for item in messages if isinstance(item, ToolCall))
    if calls:
        session = Session()
        for item in messages:
            if isinstance(item, Message):
                session.add_message(item)
        session.add_message(Response(answer="", reasoning="", tool_calls=calls, items=calls))
        for item in messages:
            if isinstance(item, ToolResult):
                session.add_message(item)
        session.events.extend(events)
    else:
        session = Session(messages=messages, events=events)

    state = session.recovery_state()

    assert state is not None
    assert state.action == action
    assert [pending.status for pending in state.pending_calls] == statuses


@pytest.mark.parametrize("has_call", [False, True])
def test_recovery_preserves_superseding_input_across_serialization(has_call):
    """A saved correction survives restart and applies only to the preceding generation."""
    session = Session()
    session.add_message(Message(role="user", content="original request"))
    call = ToolCall(call_id="old", name="effect", arguments="{}")
    session.add_message(
        Response(
            answer="old answer",
            reasoning="",
            items=(call,) if has_call else (Message(role="assistant", content="old answer"),),
            tool_calls=(call,) if has_call else (),
        ),
    )
    session.add_message(Message(role="user", content="corrected request"))
    restored = Session.deserialize(session.serialize())

    assert restored.recovery_state().superseded is True
    assert restored.recovery_state().action == ("execute_tools" if has_call else "query_model")
    if has_call:
        restored.add_message(ToolResult(call_id="old", output="cancelled"))
        assert restored.recovery_state().action == "query_model"
    restored.add_message(Message(role="assistant", content="new answer"))
    assert restored.recovery_state().superseded is False
    assert restored.recovery_state().action == "finalize_run"


def test_session_treats_cancelled_legacy_calls_as_uncertain():
    """Cancelled runs preserve conservative treatment of legacy tool calls."""
    call = ToolCall(call_id="call", name="demo", arguments="{}")
    session = Session(messages=[Message(role="user", content="question"), call])

    assert session.recovery_state().pending_calls[0].status == "outcome_unknown"

    session.events.append(
        RunCompletedEvent(
            id="run",
            created_at=datetime(2026, 8, 26, tzinfo=UTC),
            stop_reason="cancelled",
            started_at=datetime(2026, 8, 26, tzinfo=UTC),
            metrics=RunMetrics(
                active_duration_seconds=0,
                model_duration_seconds=0,
                tool_duration_seconds=0,
                message_count=1,
                item_count=2,
            ),
        ),
    )

    assert session.recovery_state().action == "resolve_uncertain_tools"
    assert session.recovery_state().pending_calls[0].status == "outcome_unknown"


def test_max_turn_completion_remains_continuable_from_its_last_checkpoint():
    """A max-turn boundary remains available even though the run has a completion event."""
    session = Session(messages=[Message(role="user", content="question")])
    created_at = datetime(2026, 10, 21, tzinfo=UTC)
    session.events.append(
        RunStartedEvent(
            id="max-turn-started",
            created_at=created_at,
            run_id="max-turn-run",
            started_at=created_at,
        ),
    )
    session.events.append(
        RunCompletedEvent(
            id="max-turn-completed",
            created_at=created_at,
            run_id="max-turn-run",
            stop_reason="max_turns",
            started_at=created_at,
            metrics=RunMetrics(
                active_duration_seconds=0,
                model_duration_seconds=0,
                tool_duration_seconds=0,
                message_count=1,
                item_count=1,
            ),
        ),
    )

    assert session.active_run_id is None
    assert session.recovery_state() is not None
    assert session.recovery_state().action == "query_model"


@pytest.mark.parametrize("stop_reason", ["cancelled", "max_turns", "steered"])
def test_incomplete_run_remains_recoverable_after_serialization(stop_reason):
    """An incomplete historical run remains recoverable until a later run completes."""
    session = Session()
    session.add_message(Message(role="user", content="question"))
    created_at = datetime(2026, 10, 21, tzinfo=UTC)
    metrics = RunMetrics(
        active_duration_seconds=0,
        model_duration_seconds=0,
        tool_duration_seconds=0,
        message_count=1,
        item_count=1,
    )
    session.events.extend(
        [
            RunStartedEvent(id="start", created_at=created_at, run_id="run", started_at=created_at),
            RunCompletedEvent(
                id="cancel",
                created_at=created_at,
                run_id="run",
                started_at=created_at,
                stop_reason=stop_reason,
                metrics=metrics,
            ),
        ],
    )
    restored = Session.deserialize(session.serialize())
    assert restored.recovery_state().action == "query_model"
    restored.events.extend(
        [
            RunStartedEvent(
                id="start-2",
                created_at=created_at,
                run_id="run-2",
                started_at=created_at,
            ),
            RunCompletedEvent(
                id="complete",
                created_at=created_at,
                run_id="run-2",
                started_at=created_at,
                stop_reason="completed",
                metrics=metrics,
            ),
        ],
    )
    assert Session.deserialize(restored.serialize()).recovery_state() is None


def test_session_retry_state_follows_failure_and_retry_events():
    """Only a recorded failure allows retry, and authorization clears that state."""
    session = Session(messages=[Message(role="user", content="question")])
    created_at = datetime(2026, 10, 21, tzinfo=UTC)
    session.events.append(
        RunStartedEvent(
            id="run-started",
            created_at=created_at,
            run_id="run-1",
            started_at=created_at,
        ),
    )

    session.record_run_failure()

    assert session.retry_pending is True
    restored = Session.deserialize(session.serialize())
    assert restored.retry_pending is True
    session.begin_run_retry()
    assert session.retry_pending is False
    assert Session.deserialize(session.serialize()).retry_pending is False
    session.record_run_failure()
    assert session.retry_pending is True
    assert isinstance(session.events[-1], RunFailedEvent)
    assert isinstance(session.events[-2], RunRetryStartedEvent)

    with pytest.raises(RuntimeError, match="active run awaiting a failure"):
        session.record_run_failure()

    with pytest.raises(RuntimeError, match="no failed run"):
        Session().begin_run_retry()


def test_session_finalizes_a_response_that_followed_durable_tool_results():
    """A final assistant item after consumed tool results needs only run bookkeeping."""
    call = ToolCall(call_id="call", name="demo", arguments="{}")
    session = Session()
    session.add_message(Message(role="user", content="question"))
    session.add_message(Response(answer="", reasoning="", tool_calls=(call,), items=(call,)))
    session.add_message(ToolResult(call_id="call", output="done"))
    session.add_message(Message(role="assistant", content="answer"))

    assert session.recovery_state().action == "finalize_run"


def test_session_recovery_uses_complete_history_after_a_compaction():
    """Compaction does not hide an unfinished tool request from recovery classification."""
    call = ToolCall(call_id="call", name="demo", arguments="{}")
    session = Session()
    session.add_message(Message(role="user", content="question"))
    session.add_compaction(
        Compaction(
            id="checkpoint",
            boundary=1,
            created_at=datetime(2026, 8, 26, tzinfo=UTC),
            model="model",
            context=(CompactionContextItem(data={}),),
            instructions=InstructionSnapshot(
                working_directory="/project",
                content=None,
                digest="digest",
            ),
        ),
    )
    session.add_message(Response(answer="", reasoning="", tool_calls=(call,), items=(call,)))

    state = session.recovery_state()

    assert state.action == "execute_tools"
    assert state.pending_calls[0].call == call


def test_recovery_does_not_reuse_an_earlier_result_for_a_repeated_call_id():
    """Results acknowledge their own call occurrence, even when identifiers repeat later."""
    session = Session()
    previous = ToolCall(call_id="reused", name="edit_text_file", arguments='{"content":"old"}')
    pending = ToolCall(call_id="reused", name="edit_text_file", arguments='{"content":"new"}')
    session.add_message(
        Response(answer="", reasoning="", items=(previous,), tool_calls=(previous,)),
    )
    session.add_message(ToolResult(call_id="reused", output="done"))
    session.add_message(Response(answer="", reasoning="", items=(pending,), tool_calls=(pending,)))
    state = session.recovery_state()
    assert state.action == "execute_tools"
    assert [item.status for item in state.pending_calls] == ["result_available", "not_started"]


@pytest.mark.parametrize("completion", ["tool", "run"])
def test_recovery_does_not_reuse_resolved_execution_markers(completion):
    """Resolved execution starts cannot mark a later occurrence of the same identifier uncertain."""
    session = Session()
    call = ToolCall(call_id="reused", name="demo", arguments="{}")
    session.add_message(Response(answer="", reasoning="", items=(call,), tool_calls=(call,)))
    stamp = datetime(2026, 8, 26, tzinfo=UTC)
    session.events.append(
        ToolExecutionStartedEvent(id="started", created_at=stamp, call_id="reused"),
    )
    session.add_message(ToolResult(call_id="reused", output="done"))
    if completion == "tool":
        session.events.append(
            ToolExecutionCompletedEvent(
                id="completed",
                created_at=stamp,
                call_id="reused",
                succeeded=True,
                duration_seconds=0,
            ),
        )
    else:
        session.events.append(
            RunCompletedEvent(
                id="run",
                created_at=stamp,
                started_at=stamp,
                stop_reason="completed",
                metrics=RunMetrics(
                    active_duration_seconds=0,
                    model_duration_seconds=0,
                    tool_duration_seconds=0,
                    item_count=len(session.messages),
                    message_count=0,
                ),
            ),
        )
    session.add_message(Response(answer="", reasoning="", items=(call,), tool_calls=(call,)))
    state = session.recovery_state()
    assert state.action == "execute_tools"
    assert state.pending_calls[-1].status == "not_started"


def test_session_round_trips_and_validates_tool_execution_lifecycle_events():
    """Tool lifecycle checkpoints survive persistence and must reference known calls."""
    call = ToolCall(call_id="call", name="demo", arguments="{}")
    session = Session(messages=[call, ToolResult(call_id="call", output="done")])
    session.events.extend(
        [
            ToolExecutionStartedEvent(
                id="start",
                created_at=datetime(2026, 8, 26, tzinfo=UTC),
                call_id="call",
            ),
            ToolExecutionCompletedEvent(
                id="end",
                created_at=datetime(2026, 8, 26, tzinfo=UTC),
                call_id="call",
                succeeded=True,
                duration_seconds=0.5,
            ),
        ],
    )

    assert Session.deserialize(session.serialize()) == session

    payload = json.loads(session.serialize())
    lifecycle = next(
        event for event in payload["events"] if event["type"] == "tool_execution_started"
    )
    lifecycle["call_id"] = "missing"
    with pytest.raises(ValueError, match="Invalid serialized session"):
        Session.deserialize(json.dumps(payload))


@pytest.mark.parametrize(
    ("usage", "occupancy"),
    [
        (Usage(), None),
        (Usage(total_tokens=0, input_tokens=0, output_tokens=0), None),
        (Usage(input_tokens=40), None),
        (Usage(output_tokens=2), None),
        (Usage(input_tokens=-1, output_tokens=42), None),
        (Usage(input_tokens=40, output_tokens=2), 42),
        (Usage(input_tokens=40, output_tokens=0, total_tokens=0), 40),
        (Usage(input_tokens=40, output_tokens=2, total_tokens=44), 44),
    ],
)
def test_session_uses_complete_usage_to_update_occupancy(usage, occupancy):
    """Update the replay position only with usable usage and retain the provider's raw receipt."""
    user = Message(role="user", content="Continue the task.")
    answer = Message(role="assistant", content="Done.")
    session = Session(messages=[user], tokens=10, usage_boundary=1, model="model-a")
    response = Response(
        answer=answer.content,
        reasoning="",
        items=(answer,),
        usage=usage,
        metrics=ResponseMetrics(),
    )

    session.add_message(response)
    restored = Session.deserialize(session.serialize())

    assert restored.messages == [user, answer]
    assert restored.tokens == (10 if occupancy is None else occupancy)
    assert restored.context_tokens == restored.tokens
    assert restored.usage_boundary == (1 if occupancy is None else 2)
    assert restored.model == "model-a"
    (receipt,) = (
        event for event in restored.events if isinstance(event, ModelRequestCompletedEvent)
    )
    assert receipt.metrics.usage == usage


@pytest.mark.parametrize("method", ["add_message", "add_messages"])
def test_session_rejects_invalid_message_types(method):
    """Both message insertion interfaces reject non-conversation values atomically."""
    session = Session(messages=[Message(role="user", content="existing")])
    value = object() if method == "add_message" else [Message(role="user", content="new"), object()]

    with pytest.raises(ValueError, match="Expected a conversation item"):
        getattr(session, method)(value)

    assert session.messages == [Message(role="user", content="existing")]


def test_session_serializes_and_deserializes_all_conversation_items():
    """Session snapshots round-trip every supported item type and response metadata."""
    metadata = ResponseMetadata(
        response_id="response_1",
        model="model-a",
        usage=Usage(input_tokens=30, output_tokens=12, total_tokens=42),
    )
    session = Session(
        messages=[
            Message(
                role="user",
                content="hello",
                context=(
                    ContextReference(
                        kind="file",
                        path="src/app.py",
                        size_bytes=15,
                        included_bytes=15,
                        truncated=False,
                        handle="0123456789abcdef0123456789abcdef",
                        version="a" * 64,
                    ),
                ),
            ),
            Reasoning(content="thinking", id="reasoning", metadata=metadata),
            function_call(),
            ToolResult(
                call_id="call_123",
                output="done",
                artifacts=(
                    ContentArtifact(
                        handle="0123456789abcdef0123456789abcdef",
                        source="https://my-host.local/source.txt",
                        reloadable=True,
                    ),
                ),
            ),
        ],
        tokens=42,
        model="model-a",
        context_window=128000,
    )

    assert Session.deserialize(session.serialize()) == session


def test_session_externalizes_shipped_v11_inline_references():
    """Deserializing v11 produces canonical occurrences and session-owned artifacts."""
    payload = json.loads(Session(messages=[Message(role="user", content="review")]).serialize())
    payload["version"] = 11
    payload["messages"][0]["data"]["context"] = [
        {
            "kind": "file",
            "path": "large.txt",
            "content": "pre",
            "size_bytes": 7,
            "included_bytes": 3,
            "truncated": True,
            "handle": "legacy-random-handle",
            "next_cursor": "legacy-cursor",
            "snapshot_content": "preview",
        },
    ]

    restored = Session.deserialize(json.dumps(payload))
    reference = restored.messages[0].context[0]
    _, version = content_identity(b"preview")

    assert reference.content == "preview"
    assert reference.handle and reference.handle != content_identity(b"preview")[0]
    assert reference.version == version
    assert reference.next_cursor is not None
    assert reference.media_type == "text/plain"
    assert restored.persistence_snapshot().reference_artifacts[0].content == b"preview"
    assert json.loads(restored.serialize())["version"] == 21


def test_session_migrates_v13_snapshots_without_changing_existing_history():
    """Version 13 migration preserves recorded command output without reconstructing it."""
    recorded = json.dumps(
        {"ok": True, "result": {"stdout": {"content": "<external>/old path", "truncated": False}}},
    )
    original = Session(
        messages=[
            Message(role="user", content="question"),
            ToolCall(call_id="old-command", name="run_command", arguments='{"command":"pwd"}'),
            ToolResult(call_id="old-command", output=recorded),
        ],
    )
    payload = json.loads(original.serialize())
    payload["version"] = 13

    restored = Session.deserialize(json.dumps(payload))

    assert restored.messages == original.messages
    assert restored.messages[-1].output == recorded
    assert "decoding_loss" not in json.loads(restored.messages[-1].output)["result"]["stdout"]
    assert json.loads(restored.serialize())["version"] == 21


def test_session_persistence_snapshot_deduplicates_transient_reference_content():
    """One projection owns contentless JSON and deduplicated immutable artifacts."""
    handle, version = content_identity(b"snapshot")
    reference = ContextReference(
        kind="file",
        path="source.txt",
        content="snapshot",
        size_bytes=8,
        included_bytes=8,
        truncated=False,
        handle=handle,
        version=version,
    )
    session = Session(
        messages=[
            Message(role="user", content="first", context=(reference,)),
            Message(role="user", content="second", context=(reference,)),
        ],
    )

    snapshot = session.persistence_snapshot()

    assert len(snapshot.reference_artifacts) == 1
    assert snapshot.reference_artifacts[0].content == b"snapshot"
    assert "snapshot" not in snapshot.payload
    assert [message.context[0].content for message in session.messages] == [
        "snapshot",
        "snapshot",
    ]


def test_session_persistence_snapshot_rejects_a_handle_bound_to_different_artifacts():
    """A serialized session cannot bind one capability to different immutable content."""
    handle, first_version = content_identity("first")
    _, second_version = content_identity("second")
    first = ContextReference(
        kind="file",
        path="first.txt",
        content="first",
        size_bytes=5,
        included_bytes=5,
        truncated=False,
        handle=handle,
        version=first_version,
    )
    second = first.model_copy(
        update={
            "path": "second.txt",
            "content": "second",
            "size_bytes": 6,
            "included_bytes": 6,
            "version": second_version,
        },
    )
    session = Session(messages=[Message(role="user", content="review", context=(first, second))])

    with pytest.raises(ValueError, match="handle binding"):
        session.persistence_snapshot()


def test_session_persistence_snapshot_retains_empty_reference_artifacts():
    """An empty file remains a durable artifact rather than a missing reference."""
    handle, version = content_identity(b"")
    reference = ContextReference(
        kind="file",
        path="empty.txt",
        size_bytes=0,
        included_bytes=0,
        truncated=False,
        handle=handle,
        version=version,
    )

    snapshot = Session(
        messages=[Message(role="user", content="review", context=(reference,))],
    ).persistence_snapshot()

    assert snapshot.reference_artifacts[0].content == b""


@pytest.mark.parametrize(
    "updates",
    [
        {"included_bytes": 8},
        {"tail_start_byte": 3},
        {"truncated": True},
        {"next_cursor": "malformed"},
    ],
)
def test_session_rejects_invalid_reference_occurrences_before_serialization(updates):
    """Malformed occurrence ranges, flags, and cursors cannot reach a session store."""
    handle, version = content_identity(b"content")
    reference = ContextReference(
        kind="file",
        path="source.txt",
        content="content",
        size_bytes=7,
        included_bytes=7,
        truncated=False,
        handle=handle,
        version=version,
    ).model_copy(update=updates)
    session = Session(messages=[Message(role="user", content="review", context=(reference,))])

    with pytest.raises(ValueError, match="Invalid serialized reference"):
        session.persistence_snapshot()


def test_session_reports_whether_serialized_state_requires_migration():
    """Schema inspection distinguishes current and supported legacy snapshots."""
    current = Session().serialize()
    legacy = json.loads(current)
    legacy["version"] = 11
    previous = json.loads(current)
    previous["version"] = 14
    readable = json.loads(current)
    assert Session.requires_migration(current) is False
    for version in (19, 20):
        readable["version"] = version
        assert Session.requires_migration(json.dumps(readable)) is False
    assert Session.requires_migration(json.dumps(legacy)) is True
    assert Session.requires_migration(json.dumps(previous)) is True


def test_session_migrates_v12_snapshots_without_changing_existing_history():
    """Version 12 sessions retain canonical history while adopting the current schema."""
    original = Session(messages=[Message(role="user", content="question")])
    payload = json.loads(original.serialize())
    payload["version"] = 12

    restored = Session.deserialize(json.dumps(payload))

    assert restored.messages == original.messages
    assert json.loads(restored.serialize())["version"] == 21


@pytest.mark.parametrize("version", [14, 18, 19, 20])
def test_session_migrates_recent_snapshots_without_changing_existing_history(version):
    """Recent session versions retain canonical history while adopting the current schema."""
    original = Session(messages=[Message(role="user", content="question")])
    payload = json.loads(original.serialize())
    payload["version"] = version

    restored = Session.deserialize(json.dumps(payload))

    assert restored.messages == original.messages
    assert json.loads(restored.serialize())["version"] == 21


@pytest.mark.parametrize("value", ["not-json", "[]", '{"version":99}'])
def test_session_rejects_invalid_versions_during_migration_inspection(value):
    """Schema inspection shares deserialization's invalid-version contract."""
    with pytest.raises(ValueError, match="Invalid serialized session|Unsupported session version"):
        Session.requires_migration(value)


def test_session_uses_the_same_unsupported_version_error_for_inspection_and_loading():
    """Scan callers can skip an unsupported format while still detecting malformed data."""
    for read in (Session.requires_migration, Session.deserialize):
        with pytest.raises(UnsupportedSessionVersionError, match="Unsupported session version 99"):
            read('{"version":99}')
        with pytest.raises(ValueError, match="Unsupported session version list") as error:
            read('{"version":[]}')
        assert not isinstance(error.value, UnsupportedSessionVersionError)


def test_session_tracks_input_interaction_and_run_lifecycles():
    """Lifecycle records stay correlated and close without retaining interaction answers."""
    session = Session()
    created_at = datetime(2026, 10, 21, tzinfo=UTC)
    queued = InputQueuedEvent(
        id="event-queued",
        created_at=created_at,
        input_id="input-1",
        session_id=session.id,
        content="question",
        priority=1,
        sequence=0,
        bypass_commands=True,
        run_id="run-1",
    )
    session.events.append(queued)
    session.mark_input_delivered(queued.input_id)
    assert isinstance(session.events[-1], InputDeliveredEvent)
    session.add_message(Message(role="user", content="question"))
    session.consume_input(queued.input_id, 0)
    assert isinstance(session.events[-1], InputConsumedEvent)

    rejected = InputQueuedEvent(
        id="event-queued-2",
        created_at=created_at,
        input_id="input-2",
        session_id=session.id,
        content="unavailable",
        priority=2,
        sequence=1,
    )
    session.events.append(rejected)
    session.reject_input(rejected.input_id)
    assert isinstance(session.events[-1], InputRejectedEvent)
    assert session.pending_inputs == ()

    request = InteractionRequestedEvent(
        id="event-requested",
        created_at=created_at,
        request_id="request-1",
        session_id=session.id,
        run_id="run-1",
        operation_id="operation-1",
        kind="confirm",
    )
    session.request_interaction(request)
    assert session.pending_interactions == (request,)
    session.settle_interaction(request.request_id, "answered")
    assert isinstance(session.events[-1], InteractionSettledEvent)
    assert session.pending_interactions == ()

    run = RunStartedEvent(
        id="event-run-started",
        created_at=created_at,
        run_id="run-1",
        started_at=created_at,
    )
    session.events.append(run)
    assert session.active_run_id == run.run_id
    session.events.append(
        RunCompletedEvent(
            id="event-run-completed",
            created_at=created_at,
            run_id=run.run_id,
            stop_reason="completed",
            started_at=created_at,
            metrics=RunMetrics(
                active_duration_seconds=0,
                model_duration_seconds=0,
                tool_duration_seconds=0,
                message_count=0,
                item_count=1,
            ),
        ),
    )
    assert session.active_run is None
    assert "secret answer" not in session.serialize()
    assert Session.deserialize(session.serialize()) == session


def test_session_projects_latest_priority_and_retains_fifo_sequence():
    """Priority transitions reorder pending inputs while equal priorities retain admission order."""
    session = Session()
    created_at = datetime(2026, 10, 21, tzinfo=UTC)
    first = InputQueuedEvent(
        id="event-queued-1",
        created_at=created_at,
        input_id="input-1",
        session_id=session.id,
        content="first",
        priority=1,
        sequence=0,
    )
    second = InputQueuedEvent(
        id="event-queued-2",
        created_at=created_at,
        input_id="input-2",
        session_id=session.id,
        content="second",
        priority=1,
        sequence=1,
    )
    session.events.extend((first, second))

    session.change_input_priority(second.input_id, 0)

    assert [(item.content, item.priority, item.sequence) for item in session.pending_inputs] == [
        ("second", 0, 1),
        ("first", 1, 0),
    ]
    assert isinstance(session.events[-1], InputPriorityChangedEvent)
    session.change_input_priority(second.input_id, 1)

    assert [(item.content, item.priority, item.sequence) for item in session.pending_inputs] == [
        ("first", 1, 0),
        ("second", 1, 1),
    ]
    restored = Session.deserialize(session.serialize())
    assert restored.pending_inputs == session.pending_inputs

    event_count = len(session.events)
    session.change_input_priority(second.input_id, 1)
    assert len(session.events) == event_count


def test_session_recall_closes_only_an_undelivered_pending_input():
    """Recall records a durable terminal outcome and removes its input from restoration."""
    session = Session()
    queued = InputQueuedEvent(
        id="event-queued",
        created_at=datetime(2026, 10, 21, tzinfo=UTC),
        input_id="input-1",
        session_id=session.id,
        content="message",
        priority=1,
        sequence=0,
        bypass_commands=True,
    )
    session.events.append(queued)

    session.recall_input(queued.input_id)

    assert isinstance(session.events[-1], InputRecalledEvent)
    assert session.pending_inputs == ()
    assert Session.deserialize(session.serialize()).events == session.events
    with pytest.raises(ValueError, match="not waiting"):
        session.recall_input(queued.input_id)

    with pytest.raises(ValueError, match="not waiting"):
        session.recall_input("unknown")

    delivered_session = Session()
    delivered = queued.model_copy(update={"session_id": delivered_session.id})
    delivered_session.events.append(delivered)
    delivered_session.mark_input_delivered(delivered.input_id)
    with pytest.raises(ValueError, match="not waiting"):
        delivered_session.recall_input(delivered.input_id)


def test_session_edits_a_waiting_input_at_its_existing_priority_and_sequence():
    """Changing an undelivered message preserves its identity and mailbox order."""
    session = Session()
    queued = InputQueuedEvent(
        id="accepted",
        created_at=datetime(2026, 10, 21, tzinfo=UTC),
        input_id="waiting",
        session_id=session.id,
        content="original",
        priority=1,
        sequence=7,
    )
    session.events.append(queued)
    session.change_input_priority(queued.input_id, 0)

    session.edit_waiting_input(queued.input_id, "/help as literal text")

    restored = Session.deserialize(session.serialize())
    assert restored.pending_inputs == (
        queued.model_copy(
            update={"content": "/help as literal text", "priority": 0, "bypass_commands": True},
        ),
    )
    restored.mark_input_delivered(queued.input_id)
    with pytest.raises(ValueError, match="not waiting"):
        restored.edit_waiting_input(queued.input_id, "too late")


def test_session_rewind_requires_the_selected_event_even_for_identical_user_text():
    """An exact user message identity defines the rewind even when subsequent text matches."""
    session = Session()
    assert session.latest_user_message is None
    prompt = Message(role="user", content="same words")
    session.add_message(prompt)
    first, text = session.latest_user_message
    assert text == prompt.content and session.can_rewind_user_message(None, first)
    session.add_message(prompt)
    second, _ = session.latest_user_message

    assert first != second
    assert session.can_rewind_user_message(None, first)
    assert session.rewind_user_message(message_event_id=first) == text
    assert session.latest_user_message is None
    assert session.rewind_user_message(message_event_id=second) is None


@pytest.mark.parametrize("route", ["same-route", "new-route"])
def test_session_rewinds_a_committed_turn_and_its_model_state(route):
    """Rewind prunes the turn and its checkpoint while protecting retained model context."""
    session = Session()
    now = datetime(2026, 10, 21, tzinfo=UTC)
    earlier = [
        Message(role="user", content="earlier prompt"),
        Message(role="assistant", content="earlier answer"),
    ]
    session.add_messages(earlier)
    checkpoint = Compaction(
        id="earlier-checkpoint",
        boundary=len(earlier),
        created_at=now,
        model="model",
        context=(Message(role="assistant", content="earlier summary"),),
        instructions=InstructionSnapshot(working_directory="/project", content="", digest="digest"),
    )
    session.add_compaction(checkpoint)
    window = ModelWindow(
        id="window",
        route="same-route",
        model="model",
        layout="leading",
        settings=WindowSettings(agent_name="Loop"),
        baseline=InstructionsManager().prepare(Agent("Loop")),
        tools=(),
        checkpoint_id=checkpoint.id,
    )
    session.windows.append(window)
    dispatch = ModelDispatch(id="earlier-request", window_id=window.id, position=len(earlier))
    session.dispatches.append(dispatch)
    accepted = InputQueuedEvent(
        id="accepted",
        created_at=now,
        input_id="target",
        session_id=session.id,
        content="/help literal",
        priority=0,
        sequence=0,
        bypass_commands=True,
    )
    session.events.append(accepted)
    session.mark_input_delivered(accepted.input_id)
    session.add_message(Message(role="user", content=accepted.content))
    session.consume_input(accepted.input_id, len(earlier))
    session.add_messages([function_call(), Message(role="assistant", content="discarded answer")])
    session.events.append(
        ToolExecutionStartedEvent(id="tool-marker", created_at=now, call_id="call_123"),
    )
    discarded = checkpoint.model_copy(
        update={
            "id": "new-checkpoint",
            "boundary": len(session.messages),
            "context": (Message(role="assistant", content="discarded summary"),),
        },
    )
    session.add_compaction(discarded)
    latest_window = window.model_copy(
        update={
            "id": "new-window",
            "route": route,
            "checkpoint_id": discarded.id,
            "provider_state_start": len(session.messages),
            "follows_default": True,
        },
    )
    session.windows.append(latest_window)
    session.dispatches.append(
        ModelDispatch(
            id="discarded-request",
            window_id=latest_window.id,
            position=len(session.messages),
        ),
    )
    session.pending_dispatch = "discarded-request"
    session.tokens = 400
    session.usage_boundary = len(session.messages)
    pending = accepted.model_copy(
        update={"id": "waiting", "input_id": "waiting", "content": "queued next", "sequence": 1},
    )
    session.events.append(pending)

    assert session.rewind_user_message(accepted.input_id) == accepted.content

    restored = Session.deserialize(session.serialize())
    assert restored.messages == earlier
    assert restored.compactions == [checkpoint]
    assert restored.dispatches == [dispatch]
    assert restored.pending_dispatch is None
    assert restored.tokens == 0 and restored.usage_boundary is None
    assert restored.window.route == route
    assert restored.window.follows_default
    expected_checkpoint = checkpoint if route == window.route else None
    assert restored.checkpoint() == expected_checkpoint
    assert restored.model_context() == (
        list(checkpoint.context) if expected_checkpoint is not None else earlier
    )
    assert restored.pending_inputs == (pending,)
    assert all(not isinstance(event, ToolExecutionStartedEvent) for event in restored.events)
    assert isinstance(restored.events[-1], TurnRecalledEvent)
    assert restored.events[-1].input_ids == (accepted.input_id,)


@pytest.mark.parametrize("settled", [False, True])
def test_session_rewind_preserves_outcomes_of_earlier_calls(settled):
    """Calls owned by retained history keep their outcome even if resolved after the cutoff."""
    session = Session()
    now = datetime(2026, 10, 21, tzinfo=UTC)
    original = Message(role="user", content="earlier")
    tool = function_call()
    session.add_message(original)
    session.add_message(Response(answer="", reasoning="", items=(tool,), tool_calls=(tool,)))
    session.add_message(Message(role="user", content="correction"))
    session.add_tool_call_event(tool.call_id)
    earlier_start = ToolExecutionStartedEvent(
        id="earlier-start",
        created_at=now,
        call_id=tool.call_id,
    )
    session.events.append(earlier_start)
    result = ToolResult(call_id=tool.call_id, output="earlier result")
    if settled:
        session.add_message(result)
        session.events.append(
            ToolExecutionCompletedEvent(
                id="earlier-finish",
                created_at=now,
                call_id=tool.call_id,
                duration_seconds=1,
                succeeded=True,
            ),
        )
    session.add_message(tool)
    session.add_message(ToolResult(call_id=tool.call_id, output="discarded result"))
    session.events.append(
        ToolExecutionStartedEvent(id="discarded-start", created_at=now, call_id=tool.call_id),
    )

    event_id, _ = session.latest_user_message
    assert session.rewind_user_message(message_event_id=event_id) == "correction"

    restored = Session.deserialize(session.serialize())
    assert restored.messages == ([original, tool, result] if settled else [original, tool])
    assert [event for event in restored.events if isinstance(event, ToolExecutionStartedEvent)] == [
        earlier_start,
    ]
    assert [item.status for item in restored.recovery_state().pending_calls] == [
        "result_available" if settled else "outcome_unknown",
    ]


def test_session_recall_targets_the_delivered_input_even_before_consumption():
    """Recall closes a delivered admission by identity without touching earlier messages."""
    session = Session()
    earlier = Message(role="user", content="earlier")
    session.add_message(earlier)
    queued = InputQueuedEvent(
        id="queued",
        created_at=datetime(2026, 10, 21, tzinfo=UTC),
        input_id="input",
        session_id=session.id,
        content="preparing",
        priority=1,
        sequence=0,
    )
    session.events.append(queued)
    session.mark_input_delivered(queued.input_id)

    assert session.rewind_user_message("unknown") is None
    assert session.rewind_user_message(queued.input_id, message_event_id="wrong") is None
    assert session.rewind_user_message(queued.input_id) == queued.content
    assert session.rewind_user_message(queued.input_id) is None
    restored = Session.deserialize(session.serialize())
    assert restored.messages == [earlier]
    assert restored.pending_inputs == ()

    payload = json.loads(session.serialize())
    payload["events"][-1]["input_ids"].append(queued.input_id)
    with pytest.raises(ValueError, match="Invalid serialized session"):
        Session.deserialize(json.dumps(payload))


@pytest.mark.parametrize("early_consumption", [False, True])
def test_session_rewind_removes_subsequent_consumptions_and_preserves_waiting_inputs(
    early_consumption,
):
    """The selected admission defines the cutoff and removed inputs cannot run again."""
    session = Session()
    assert session.rewind_user_message() is None
    earlier, selected, later, waiting = (
        InputQueuedEvent(
            id=f"queued-{text}",
            created_at=datetime(2026, 10, 21, tzinfo=UTC),
            input_id=f"input-{text}",
            session_id=session.id,
            content=text,
            priority=1,
            sequence=sequence,
        )
        for sequence, text in enumerate(("earlier", "selected", "later", "waiting"))
    )
    for admission in (earlier, selected, later):
        session.events.append(admission)
        session.mark_input_delivered(admission.input_id)
        timeline_index = len(session.events)
        item_index = len(session.messages)
        session.add_message(Message(role="user", content=admission.content))
        if admission is not earlier:
            session.consume_input(admission.input_id, item_index)
            if early_consumption and admission is selected:
                session.events.insert(timeline_index, session.events.pop())
        session.add_message(Message(role="assistant", content=f"Answer to {admission.content}"))
    session.consume_input(earlier.input_id, 0)
    session.events.append(waiting)
    session.tokens = 10
    session.usage_boundary = 1

    session = Session.deserialize(session.serialize())
    assert session.rewind_user_message("missing") is None
    assert session.rewind_user_message() is None
    assert session.user_message_texts == ("earlier", "selected", "later")
    assert session.rewind_user_message(selected.input_id) == "selected"

    restored = Session.deserialize(session.serialize())
    assert [message.content for message in restored.messages] == ["earlier", "Answer to earlier"]
    assert restored.pending_inputs == (waiting,)
    assert restored.events[-1].input_ids == (selected.input_id, later.input_id)
    assert restored.rewind_user_message(selected.input_id) is None
    assert restored.tokens == 10 and restored.usage_boundary == 1


@pytest.mark.parametrize(
    "outcome, selection",
    [("answered", "Yes"), ("answered", "No"), ("revoked", None)],
)
def test_session_rewind_keeps_settlements_for_retained_requests(outcome, selection):
    """Rewinding a later message preserves the exact outcome of an earlier approval."""
    session = Session(messages=[Message(role="user", content="earlier")])
    earlier = InteractionRequestedEvent(
        id="earlier-request-event",
        created_at=datetime(2026, 10, 21, tzinfo=UTC),
        request_id="earlier",
        session_id=session.id,
        kind="confirm",
    )
    later = earlier.model_copy(update={"id": "later-request-event", "request_id": "later"})
    session.request_interaction(earlier)
    session.add_message(Message(role="user", content="selected"))
    selected, _ = session.latest_user_message
    session.settle_interaction(earlier.request_id, outcome, selection)
    session.request_interaction(later)
    session.settle_interaction(later.request_id, "answered", "Yes")
    session = Session.deserialize(session.serialize())

    assert session.rewind_user_message(message_event_id=selected) == "selected"

    restored = Session.deserialize(session.serialize())
    assert restored.pending_interactions == ()
    assert [event for event in restored.events if isinstance(event, InteractionRequestedEvent)] == [
        earlier,
    ]
    assert [
        (event.request_id, event.outcome, event.selection)
        for event in restored.events
        if isinstance(event, InteractionSettledEvent)
    ] == [(earlier.request_id, outcome, selection)]


def test_session_rejects_priority_changes_for_inputs_not_waiting():
    """Delivered and unknown inputs cannot be changed after leaving the mailbox."""
    session = Session()
    queued = InputQueuedEvent(
        id="event-queued",
        created_at=datetime(2026, 10, 21, tzinfo=UTC),
        input_id="input-1",
        session_id=session.id,
        content="message",
        priority=1,
        sequence=0,
    )
    session.events.append(queued)

    with pytest.raises(ValueError, match="not waiting"):
        session.change_input_priority("unknown", 0)

    session.mark_input_delivered(queued.input_id)
    with pytest.raises(ValueError, match="not waiting"):
        session.change_input_priority(queued.input_id, 0)


def test_session_deserialization_rejects_priority_changes_with_new_sequences():
    """Priority transitions cannot alter a message's original admission sequence."""
    session = Session()
    queued = InputQueuedEvent(
        id="event-queued",
        created_at=datetime(2026, 10, 21, tzinfo=UTC),
        input_id="input-1",
        session_id=session.id,
        content="message",
        priority=1,
        sequence=0,
    )
    session.events.append(queued)
    session.change_input_priority(queued.input_id, 0)
    session.events[-1] = session.events[-1].model_copy(update={"sequence": 1})

    with pytest.raises(ValueError, match="Invalid serialized session"):
        Session.deserialize(session.serialize())


def test_session_rejects_invalid_lifecycle_transitions():
    """Input and interaction transitions require their original pending identities."""
    session = Session()

    with pytest.raises(ValueError, match="not pending"):
        session.mark_input_delivered("missing")
    with pytest.raises(ValueError, match="not pending"):
        session.consume_input("missing", 0)
    with pytest.raises(ValueError, match="not pending"):
        session.reject_input("missing")
    with pytest.raises(ValueError, match="no canonical message"):
        pending = InputQueuedEvent(
            id="queued-event",
            created_at=datetime(2026, 10, 21, tzinfo=UTC),
            input_id="pending",
            session_id=session.id,
            content="missing message",
            priority=1,
            sequence=0,
        )
        session.events.append(pending)
        session.consume_input(pending.input_id, 0)
    with pytest.raises(ValueError, match="already pending"):
        request = InteractionRequestedEvent(
            id="first-request-event",
            created_at=datetime(2026, 10, 21, tzinfo=UTC),
            request_id="request",
            session_id=session.id,
            kind="prompt",
        )
        session.request_interaction(request)
        session.request_interaction(request.model_copy(update={"id": "second-request-event"}))
    with pytest.raises(ValueError, match="another session"):
        session.request_interaction(
            InteractionRequestedEvent(
                id="request-event",
                created_at=datetime(2026, 10, 21, tzinfo=UTC),
                request_id="request",
                session_id="different-session",
                kind="prompt",
            ),
        )
    with pytest.raises(ValueError, match="Invalid interaction outcome"):
        session.settle_interaction("missing", "unknown")

    with pytest.raises(ValueError, match="not bound to a user message"):
        session = Session(messages=[Message(role="assistant", content="answer")])
        pending = InputQueuedEvent(
            id="assistant-queued-event",
            created_at=datetime(2026, 10, 21, tzinfo=UTC),
            input_id="assistant-input",
            session_id=session.id,
            content="answer",
            priority=1,
            sequence=0,
        )
        session.events.append(pending)
        session.consume_input(pending.input_id, 0)

    with pytest.raises(ValueError, match="does not match"):
        session = Session(messages=[Message(role="user", content="actual")])
        pending = InputQueuedEvent(
            id="mismatch-queued-event",
            created_at=datetime(2026, 10, 21, tzinfo=UTC),
            input_id="mismatch-input",
            session_id=session.id,
            content="expected",
            priority=1,
            sequence=0,
        )
        session.events.append(pending)
        session.consume_input(pending.input_id, 0)

    request = InteractionRequestedEvent(
        id="settled-request-event",
        created_at=datetime(2026, 10, 21, tzinfo=UTC),
        request_id="settled-request",
        session_id=session.id,
        kind="prompt",
    )
    session.request_interaction(request)
    session.settle_interaction(request.request_id, "answered")
    with pytest.raises(ValueError, match="was already recorded"):
        session.request_interaction(request.model_copy(update={"id": "reused-request-event"}))
    with pytest.raises(ValueError, match="not pending"):
        session.settle_interaction("missing", "answered")


def test_session_deserialization_rejects_invalid_lifecycle_event_timelines():
    """Deserialized lifecycle events must reference unique active records and messages."""
    created_at = datetime(2026, 10, 21, tzinfo=UTC)
    session = Session(messages=[Message(role="user", content="actual")])
    queued = InputQueuedEvent(
        id="queued-event",
        created_at=created_at,
        input_id="input-1",
        session_id=session.id,
        content="actual",
        priority=1,
        sequence=0,
    )
    recalled = InputRecalledEvent(
        id="recall-event",
        created_at=created_at,
        input_id="input-1",
    )
    request = InteractionRequestedEvent(
        id="request-event",
        created_at=created_at,
        request_id="request-1",
        session_id=session.id,
        kind="prompt",
    )
    settlement = InteractionSettledEvent(
        id="settlement-event",
        created_at=created_at,
        request_id=request.request_id,
        outcome="answered",
    )
    run = RunStartedEvent(
        id="run-event",
        created_at=created_at,
        run_id="run-1",
        started_at=created_at,
    )
    completed = RunCompletedEvent(
        id="completed-event",
        created_at=created_at,
        run_id="run-1",
        stop_reason="completed",
        started_at=created_at,
        metrics=RunMetrics(
            active_duration_seconds=0,
            model_duration_seconds=0,
            tool_duration_seconds=0,
            message_count=1,
            item_count=1,
        ),
    )
    failed = RunFailedEvent(
        id="failed-event",
        created_at=created_at,
        run_id=run.run_id,
    )
    retry_started = RunRetryStartedEvent(
        id="retry-started-event",
        created_at=created_at,
        run_id=run.run_id,
    )
    receipt = ModelRequestCompletedEvent(
        id="request-receipt",
        created_at=created_at,
        run_id=run.run_id,
        metrics=ModelCallMetrics(duration_seconds=0.25),
    )
    invalid_timelines = {
        "input_session": [queued.model_copy(update={"session_id": "different-session"})],
        "duplicate_input": [queued, queued.model_copy(update={"id": "duplicate-event"})],
        "delivery_unknown": [
            InputDeliveredEvent(id="delivery-event", created_at=created_at, input_id="unknown"),
        ],
        "delivery_after_rejection": [
            queued,
            InputRejectedEvent(id="reject-event", created_at=created_at, input_id="input-1"),
            InputDeliveredEvent(id="delivery-event", created_at=created_at, input_id="input-1"),
        ],
        "consume_unknown": [
            InputConsumedEvent(
                id="consume-event",
                created_at=created_at,
                input_id="unknown",
                item_index=0,
            ),
        ],
        "consume_out_of_range": [
            queued,
            InputConsumedEvent(
                id="consume-event",
                created_at=created_at,
                input_id="input-1",
                item_index=2,
            ),
        ],
        "consume_mismatch": [
            queued.model_copy(update={"content": "different"}),
            InputConsumedEvent(
                id="consume-event",
                created_at=created_at,
                input_id="input-1",
                item_index=0,
            ),
        ],
        "reject_unknown": [
            InputRejectedEvent(id="reject-event", created_at=created_at, input_id="unknown"),
        ],
        "recall_unknown": [
            InputRecalledEvent(id="recall-event", created_at=created_at, input_id="unknown"),
        ],
        "recall_after_delivery": [
            queued,
            InputDeliveredEvent(id="delivery-event", created_at=created_at, input_id="input-1"),
            recalled,
        ],
        "duplicate_recall": [queued, recalled, recalled.model_copy(update={"id": "recall-2"})],
        "request_session": [request.model_copy(update={"session_id": "different-session"})],
        "duplicate_request": [request, request.model_copy(update={"id": "duplicate-request"})],
        "settle_unknown": [settlement],
        "duplicate_settlement": [
            request,
            settlement,
            settlement.model_copy(update={"id": "duplicate-settlement"}),
        ],
        "duplicate_run": [run, completed, run.model_copy(update={"id": "duplicate-run"})],
        "completion_run": [
            run,
            completed.model_copy(update={"run_id": "different-run"}),
        ],
        "model_request_wrong_run": [run, receipt.model_copy(update={"run_id": "different-run"})],
        "model_request_failed_run": [run, failed, receipt],
        "segment_without_run": [
            RunSegmentCompletedEvent(
                id="segment",
                created_at=created_at,
                run_id=run.run_id,
                timing=RunTiming.total(()),
            ),
        ],
        "failure_without_run": [failed],
        "duplicate_failure": [run, failed, failed.model_copy(update={"id": "failed-again"})],
        "retry_without_failure": [run, retry_started],
        "retry_for_other_run": [
            run,
            failed,
            retry_started.model_copy(update={"run_id": "different-run"}),
        ],
        "completion_before_retry": [run, failed, completed],
    }

    for events in invalid_timelines.values():
        payload = json.loads(session.serialize())
        payload["events"] = [event.model_dump(mode="json") for event in events]
        with pytest.raises(ValueError, match="Invalid serialized session"):
            Session.deserialize(json.dumps(payload))


@pytest.mark.parametrize(
    ("field", "value"),
    [("data", "invalid"), ("context", ["invalid"])],
)
def test_session_rejects_malformed_legacy_reference_items(field, value):
    """Legacy migration rejects malformed message metadata and reference occurrences."""
    payload = json.loads(Session(messages=[Message(role="user", content="review")]).serialize())
    payload["version"] = 11
    if field == "data":
        payload["messages"][0]["data"] = value
    else:
        payload["messages"][0]["data"]["context"] = value

    with pytest.raises(ValueError, match="Invalid serialized session"):
        Session.deserialize(json.dumps(payload))


def test_session_upcasts_legacy_collapsed_reasoning_as_display_only():
    """Legacy reasoning summaries are not replayed as canonical provider reasoning text."""
    session = Session(messages=[Reasoning(content="legacy display summary")])
    payload = json.loads(session.serialize())
    payload["version"] = 10

    restored = Session.deserialize(json.dumps(payload))

    assert restored.messages == [Reasoning(content="", summary="legacy display summary")]


def test_session_round_trips_instruction_context_and_events():
    """Persistence retains workspace ownership, instruction state, and the replay timeline."""
    session = Session(
        workspace_id="workspace",
        instruction_working_directory="/project/src",
        active_skills=[("review", "/project/.agents/skills/review/SKILL.md")],
    )

    assert Session.deserialize(session.serialize()) == session


def test_session_rejects_an_invalid_serialized_workspace_identifier():
    """Workspace ownership accepts only a non-empty identifier or null."""
    payload = json.loads(Session().serialize())
    payload["workspace_id"] = 42

    with pytest.raises(ValueError, match="Invalid serialized session"):
        Session.deserialize(json.dumps(payload))


def test_session_upcasts_version_six_events_without_rewriting_them():
    """The previous event schema retains its typed timeline during in-memory migration."""
    session = Session(messages=[Message(role="user", content="question")])
    payload = json.loads(session.serialize())
    payload["version"] = 6

    assert Session.deserialize(json.dumps(payload)) == session


def test_session_upcasts_version_five_run_metrics_without_rewriting_history():
    """Legacy wall duration remains distinct from reconstructed active checkpoint time."""
    now = datetime(2026, 8, 20, tzinfo=UTC)
    metrics = RunMetrics(
        active_duration_seconds=3,
        model_duration_seconds=2,
        tool_duration_seconds=1,
        message_count=0,
        item_count=0,
    )
    session = Session(messages=[Message(role="user", content="question")])
    session.events.append(
        RunCompletedEvent(
            id="run",
            created_at=now,
            started_at=now,
            stop_reason="completed",
            metrics=metrics,
        ),
    )
    payload = json.loads(session.serialize())
    payload["version"] = 5
    event = payload["events"][1]
    legacy_metrics = event.pop("metrics")
    event.update(legacy_metrics, duration_seconds=8)
    event.pop("active_duration_seconds")
    event.pop("elapsed_duration_seconds")

    restored = Session.deserialize(json.dumps(payload))

    restored_metrics = restored.events[1].metrics
    assert restored_metrics.active_duration_seconds == 3
    assert restored_metrics.elapsed_duration_seconds == 8


def test_session_serialization_normalizes_durable_event_timestamps_to_utc():
    """Durable event timestamps are persisted in UTC regardless of their input offset."""
    offset_time = datetime(2026, 8, 20, 12, tzinfo=timezone(timedelta(hours=2)))
    session = Session(messages=[Message(role="user", content="question")])
    session.events.append(
        RunCompletedEvent(
            id="run",
            created_at=offset_time,
            started_at=offset_time,
            stop_reason="completed",
            metrics=RunMetrics(
                active_duration_seconds=0,
                model_duration_seconds=0,
                tool_duration_seconds=0,
                message_count=0,
                item_count=0,
            ),
        ),
    )

    event = json.loads(session.serialize())["events"][1]

    assert event["created_at"] == "2026-08-20T10:00:00Z"
    assert event["started_at"] == "2026-08-20T10:00:00Z"


def test_session_rejects_malformed_version_five_run_metrics():
    """Legacy run upcasting normalizes invalid arithmetic fields to the session error contract."""
    payload = json.loads(Session().serialize())
    payload["version"] = 5
    payload["events"] = [
        {
            "id": "run",
            "created_at": "2026-08-20T00:00:00Z",
            "type": "run_completed",
            "stop_reason": "completed",
            "started_at": "2026-08-20T00:00:00Z",
            "duration_seconds": 1,
            "model_duration_seconds": "invalid",
            "tool_duration_seconds": 0,
            "message_count": 0,
            "item_count": 0,
        },
    ]

    with pytest.raises(ValueError, match="Invalid serialized session"):
        Session.deserialize(json.dumps(payload))


def test_session_retains_full_history_while_latest_compaction_bounds_model_context():
    """Preserve every checkpoint and keep the latest whole when taking a shorter replay."""
    messages = [Message(role="user", content=str(index)) for index in range(4)]
    session = Session(messages=messages)
    instructions = InstructionSnapshot(
        working_directory="/project",
        content="rules",
        digest="digest",
        active_skills=(("review", "/skills/review/SKILL.md"),),
    )
    first = Compaction(
        id="first",
        boundary=2,
        created_at=datetime(2026, 8, 16, tzinfo=UTC),
        model="model",
        context=(CompactionContextItem(data={"type": "compaction"}),),
        instructions=instructions,
    )
    second = first.model_copy(
        update={
            "id": "second",
            "boundary": 3,
            "context": (CompactionContextItem(data={"type": "compaction", "id": "2"}),),
        },
    )

    session.add_compaction(first)
    session.add_compaction(second)
    restored = Session.deserialize(session.serialize())

    assert restored.messages == messages
    assert restored.compactions == [first, second]
    assert restored.model_context() == [*second.context, messages[3]]
    assert restored.model_context(before=3) == list(second.context)
    for boundary in (2, 5):
        with pytest.raises(ValueError, match="cutoff must follow checkpointed history"):
            restored.model_context(before=boundary)


@pytest.mark.parametrize(
    "compaction, message",
    [
        (
            Compaction(
                id="empty",
                boundary=0,
                created_at=datetime(2026, 8, 16, tzinfo=UTC),
                model="model",
                context=(),
                instructions=InstructionSnapshot(
                    working_directory="/project",
                    content=None,
                    digest="digest",
                ),
            ),
            "cannot be empty",
        ),
        (
            Compaction(
                id="past-end",
                boundary=2,
                created_at=datetime(2026, 8, 16, tzinfo=UTC),
                model="model",
                context=(CompactionContextItem(data={}),),
                instructions=InstructionSnapshot(
                    working_directory="/project",
                    content=None,
                    digest="digest",
                ),
            ),
            "exceeds",
        ),
    ],
)
def test_session_rejects_invalid_compaction_boundaries(compaction, message):
    """Checkpoints must contain replacement context and cover only stored history."""
    session = Session(messages=[Message(role="user", content="one")])

    with pytest.raises(ValueError, match=message):
        session.add_compaction(compaction)


def test_session_rejects_a_checkpoint_that_does_not_advance():
    """A later checkpoint must cover new full-history items."""
    session = Session(messages=[Message(role="user", content="one")])
    checkpoint = Compaction(
        id="first",
        boundary=1,
        created_at=datetime(2026, 8, 16, tzinfo=UTC),
        model="model",
        context=(CompactionContextItem(data={}),),
        instructions=InstructionSnapshot(working_directory="/project", content=None, digest="d"),
    )
    session.add_compaction(checkpoint)

    with pytest.raises(ValueError, match="must advance"):
        session.add_compaction(checkpoint.model_copy(update={"id": "second"}))


@pytest.mark.parametrize("mutation", ["window", "empty", "boundary", "order"])
def test_session_deserialization_validates_compaction_metadata(mutation):
    """Version-four snapshots reject invalid capacity, boundaries, and checkpoint ordering."""
    session = Session(messages=[Message(role="user", content="one")], context_window=100)
    checkpoint = Compaction(
        id="first",
        boundary=1,
        created_at=datetime(2026, 8, 16, tzinfo=UTC),
        model="model",
        context=(CompactionContextItem(data={}),),
        instructions=InstructionSnapshot(working_directory="/project", content=None, digest="d"),
    )
    session.add_compaction(checkpoint)
    payload = json.loads(session.serialize())
    if mutation == "window":
        payload["context_window"] = 0
    elif mutation == "empty":
        payload["compactions"][0]["context"] = []
    elif mutation == "boundary":
        payload["compactions"][0]["boundary"] = 2
    else:
        payload["compactions"].append(payload["compactions"][0] | {"id": "second"})

    with pytest.raises(ValueError, match="Invalid serialized session"):
        Session.deserialize(json.dumps(payload))


def test_session_serialization_identifies_unsupported_item_types():
    """Serialization reports the unsupported Python conversation item type."""
    session = Session(messages=[object()])

    with pytest.raises(
        UnsupportedConversationItemError,
        match="Unsupported conversation item type: object\\.",
    ):
        session.serialize()


@pytest.mark.parametrize(
    "payload, message",
    [
        ("not-json", "Invalid serialized session"),
        ("[]", "Invalid serialized session"),
        ('{"version":8,"messages":[]}', "Invalid serialized session"),
        ('{"version":10,"messages":[],"tokens":0,"model":null}', "Invalid serialized session"),
        ('{"messages":[],"tokens":0,"model":null}', "Unsupported session version None"),
        ('{"version":5,"messages":[]}', "Invalid serialized session"),
    ],
)
def test_session_deserialization_rejects_invalid_data(payload, message):
    """Deserialization rejects malformed, incomplete, and incorrectly typed snapshots."""
    with pytest.raises(ValueError, match=message):
        Session.deserialize(payload)


def test_session_deserialization_identifies_unsupported_item_types():
    """Deserialization reports the unsupported serialized conversation item type."""
    payload = json.loads(Session().serialize())
    payload["messages"] = [{"type": "unknown", "data": {}}]

    with pytest.raises(
        UnsupportedConversationItemError,
        match="Unsupported conversation item type: 'unknown'\\.",
    ):
        Session.deserialize(json.dumps(payload))


@pytest.mark.parametrize(
    "mutation",
    [
        "name",
        "tokens",
        "usage_type",
        "usage_frontier",
        "model",
        "window",
        "directory",
        "skills",
        "item_range",
        "item_coverage",
        "compaction_range",
        "compaction_coverage",
    ],
)
def test_session_deserialization_rejects_invalid_event_and_snapshot_metadata(mutation):
    """Current snapshots reject malformed metadata and incomplete event references."""
    session = Session(messages=[Message(role="user", content="question")])
    checkpoint = Compaction(
        id="checkpoint",
        boundary=1,
        created_at=datetime(2026, 8, 20, tzinfo=UTC),
        model="model",
        context=(CompactionContextItem(data={}),),
        instructions=InstructionSnapshot(working_directory="/project", content=None, digest="d"),
    )
    session.add_compaction(checkpoint)
    payload = json.loads(session.serialize())
    if mutation == "name":
        payload["name"] = ""
    elif mutation == "tokens":
        payload["tokens"] = True
    elif mutation == "usage_type":
        payload["usage_boundary"] = True
    elif mutation == "usage_frontier":
        payload["usage_boundary"] = len(session.messages) + 1
    elif mutation == "model":
        payload["model"] = 42
    elif mutation == "window":
        payload["context_window"] = 0
    elif mutation == "directory":
        payload["instruction_working_directory"] = 42
    elif mutation == "skills":
        payload["active_skills"] = [["incomplete"]]
    elif mutation == "item_range":
        payload["events"][0]["item_index"] = 2
    elif mutation == "item_coverage":
        payload["events"] = payload["events"][1:]
    elif mutation == "compaction_range":
        payload["events"][1]["compaction_index"] = 2
    else:
        payload["events"] = payload["events"][:1]

    with pytest.raises(ValueError, match="Invalid serialized session"):
        Session.deserialize(json.dumps(payload))


@pytest.mark.parametrize(
    "corruption",
    ["window", "duplicate", "position", "pending", "checkpoint", "provider_state_start"],
)
def test_session_archive_validates_dispatch_replay_boundaries(corruption):
    """Model-only records cannot reference other windows or uncaptured history."""
    window = ModelWindow(
        id="window",
        route="route",
        model="model",
        layout="inline",
        settings=WindowSettings(agent_name="Loop"),
        baseline=InstructionsManager().prepare(Agent("Loop")),
        tools=(),
    )
    session = Session(
        windows=[window],
        messages=[Message(role="user", content="input")],
        dispatches=[ModelDispatch(id="request", window_id="window", position=1)],
        pending_dispatch="request",
    )
    complete = json.loads(session.serialize())
    restored = Session.deserialize(json.dumps(complete))
    assert restored.pending_dispatch == "request"
    assert restored.window == window
    if corruption == "window":
        complete["dispatches"][0]["window_id"] = "other"
    elif corruption == "duplicate":
        complete["windows"].append(complete["windows"][0])
    elif corruption == "position":
        complete["dispatches"][0]["position"] = 2
    elif corruption == "pending":
        complete["pending_dispatch"] = "other"
    elif corruption == "checkpoint":
        complete["windows"][0]["checkpoint_id"] = "missing checkpoint"
    else:
        complete["windows"][0]["provider_state_start"] = 2
    with pytest.raises(ValueError, match="Invalid serialized session"):
        Session.deserialize(json.dumps(complete))


def test_schema_16_session_loads_without_establishing_a_model_window():
    """Legacy durable conversations remain readable until their first new-layout dispatch."""
    session = Session(messages=[Message(role="user", content="Old conversation")])
    payload = json.loads(session.serialize())
    payload["version"] = 16
    for key in ("windows", "dispatches", "pending_dispatch"):
        del payload[key]
    encoded = json.dumps(payload)
    assert Session.requires_migration(encoded)
    restored = Session.deserialize(encoded)
    assert restored.model_context() == session.messages
    assert restored.window is None and restored.dispatches == []


@pytest.mark.parametrize(
    "version, route",
    [
        (16, None),
        (17, "OpenAIBackend:"),
        (17, "OpenAIBackend:http://localhost:8000/v1:auto"),
    ],
)
def test_committed_checkpoint_formats_preserve_routes_and_wire_items(version, route):
    """Legacy portable text and native wire state retain their committed meanings."""
    message = Message(role="user", content="saved history")
    session = Session(messages=[message, Message(role="assistant", content="saved reply")])
    portable = Compaction(
        id="portable",
        boundary=1,
        model="model",
        created_at=datetime.now(UTC),
        context=(message,),
        instructions=InstructionSnapshot(working_directory="/project", content=None, digest="d"),
    )
    session.add_compaction(portable)
    session.add_compaction(portable.model_copy(update={"id": "native", "boundary": 2}))
    if route is not None:
        session.windows.append(
            ModelWindow(
                id="window",
                route=route,
                model="model",
                layout="leading",
                checkpoint_id="native",
                settings=WindowSettings(agent_name="Loop"),
                baseline=InstructionsManager().prepare(Agent("Loop")),
                tools=(),
            ),
        )
    payload = json.loads(session.serialize())
    payload["version"] = version
    payload["compactions"][0]["context"] = [
        {"provider": "loop", "data": {"role": "user", "content": "portable summary"}},
    ]
    wire = {"type": "compaction", "encrypted_content": "untouched", "id": "cmp_unchanged"}
    native = payload["compactions"][1]
    native["context"] = [{"provider": "openai", "data": wire}]
    if route is not None:
        native["route"] = route

    saved = json.dumps(payload)
    assert Session.requires_migration(saved)
    restored = Session.deserialize(saved)

    assert restored.windows == session.windows
    assert [checkpoint.boundary for checkpoint in restored.compactions] == [1, 2]
    assert restored.compactions[0].context == (Message(role="user", content="portable summary"),)
    assert restored.checkpoint().context == (
        CompactionContextItem(data=wire, route=route, model="model" if route else None),
    )


def test_rebuilt_archive_preserves_coverage_and_drops_later_orphan_outputs():
    """Unpaired outputs never travel across a rebuilt prefix after the captured index."""
    first = Message(role="user", content="opening")
    orphan = ToolResult(call_id="orphan", output="no original call")
    checkpoint = Compaction(
        id="rebuilt",
        created_at=datetime.now(UTC),
        boundary=1,
        model="model",
        context=(),
        coverage=CompactionCoverage(cut=0, opening=(), tail=(0,)),
        instructions=InstructionSnapshot(working_directory="/project", content=None, digest=""),
    )
    session = Session(
        messages=[first, orphan],
        compactions=[checkpoint],
    )
    restored = Session.deserialize(session.serialize())
    assert restored.compactions[0].coverage == checkpoint.coverage
    assert restored.messages == [first, orphan]
    assert restored.model_context() == [first]


@pytest.mark.parametrize(
    ("text", "message_metadata", "call_metadata", "attached", "omitted"),
    [
        ("...", "model-reply", "model-reply", False, True),
        (" …\n", "model-reply", "model-reply", False, True),
        ("I found the historical entry.", "model-reply", "model-reply", False, False),
        ("...", "earlier-reply", "model-reply", False, False),
        ("...", None, "model-reply", False, False),
        ("...", "", "model-reply", False, False),
        ("...", "model-reply", None, False, False),
        ("...", "model-reply", "model-reply", True, False),
    ],
)
def test_portable_replay_only_omits_placeholders_from_the_same_tool_response(
    text,
    message_metadata,
    call_metadata,
    attached,
    omitted,
):
    """Keep a pending call and its later result while preserving substantive transcript text."""
    query = Message(role="user", content="Check the record.")
    handle, version = content_identity("record")
    preamble = Message(
        role="assistant",
        content=text,
        metadata=ResponseMetadata(response_id=message_metadata)
        if message_metadata is not None
        else None,
        context=(
            ContextReference(
                kind="file",
                path="record.txt",
                size_bytes=6,
                included_bytes=6,
                truncated=False,
                handle=handle,
                version=version,
            ),
        )
        if attached
        else (),
    )
    call = function_call().model_copy(
        update={"metadata": ResponseMetadata(response_id=call_metadata) if call_metadata else None},
    )
    checkpoint = Compaction(
        id="portable",
        boundary=3,
        model="model",
        created_at=datetime.now(UTC),
        context=(),
        coverage=CompactionCoverage(cut=0, opening=(), tail=(0, 1, 2)),
        instructions=InstructionSnapshot(working_directory="/project", content=None, digest=""),
    )
    session = Session(messages=[query, preamble, call], compactions=[checkpoint])
    restored = Session.deserialize(session.serialize())

    pending = restored.model_context()
    result = ToolResult(call_id=call.call_id, output="The requested record is available.")
    restored.add_message(result)

    replayed_call = call.model_copy(update={"id": None, "call_id": "call_loop_2"})
    assert pending == ([query, replayed_call] if omitted else [query, preamble, replayed_call])
    assert restored.model_context() == [
        *pending,
        result.model_copy(update={"call_id": replayed_call.call_id}),
    ]
    assert restored.messages == [query, preamble, call, result]


def test_compatible_native_checkpoint_retains_reasoning_and_matching_call_ids():
    """Native replay keeps the original reasoning and completed tool pair in a retained tail."""
    query = Message(role="user", content="original task")
    reasoning = Reasoning(content="", encrypted_content="provider state")
    metadata = ResponseMetadata(response_id="model-reply")
    preamble = Message(role="assistant", content="...", metadata=metadata)
    call = ToolCall(
        call_id="original-call",
        name="search",
        arguments="{}",
        id="original-id",
        metadata=metadata,
    )
    output = ToolResult(call_id=call.call_id, output="complete")
    item = CompactionContextItem(
        route="route",
        model="model",
        data={"type": "compaction", "encrypted_content": "opaque"},
    )
    checkpoint = Compaction(
        id="native",
        boundary=5,
        model="model",
        created_at=datetime.now(UTC),
        context=(item,),
        coverage=CompactionCoverage(
            cut=1,
            opening=(0,),
            tail=(1, 2, 3, 4),
            preserve_reasoning=True,
        ),
        instructions=InstructionSnapshot(working_directory="/project", content=None, digest=""),
    )
    session = Session(messages=[query, reasoning, preamble, call, output], compactions=[checkpoint])

    restored = Session.deserialize(session.serialize())

    assert restored.model_context() == [query, item, reasoning, preamble, call, output]
