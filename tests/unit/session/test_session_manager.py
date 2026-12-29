"""Tests for session coordination and persistence."""

import asyncio
import json
import shutil
import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing, closing, nullcontext
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from threading import Barrier, Event, get_ident
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, call, patch
from uuid import uuid4

import pytest

from loop import (
    Action,
    Agent,
    AnswerCompleted,
    AnswerDelta,
    ApprovalChoice,
    AuthorizationResult,
    BackendResponseError,
    Compaction,
    CompactionContextItem,
    ConsoleInteraction,
    ContentArtifact,
    ContextReference,
    Decision,
    FileTarget,
    InstructionsManager,
    InstructionSnapshot,
    InteractionRequestedEvent,
    MemorySessionStore,
    Message,
    ModelAssignment,
    ModelCallMetrics,
    ModelRequestCompletedEvent,
    Operation,
    PolicyDecision,
    Reasoning,
    ReasoningCompleted,
    ReasoningDelta,
    Response,
    ResponseCompleted,
    ResponsePersisted,
    RunMetrics,
    Session,
    SessionExecutionConflictError,
    SessionManager,
    SessionNameContext,
    SessionRevisionConflictError,
    SessionWorkspaceMismatchError,
    SQLiteSessionStore,
    ToolCall,
    ToolCallCompleted,
    ToolResult,
    Usage,
)
from loop.constants import MAX_TOOL_RESULT_BYTES
from loop.errors import ProblemException
from loop.instructions import CapturedInstruction, PreparedInstructions
from loop.interaction import Interaction, InteractionOutput
from loop.models import (
    ModelPreference,
    RequestedGenerationSettings,
    ResponseMetrics,
    RunTiming,
    TokenTiming,
)
from loop.session import (
    BackendSessionNameGenerator,
    ModelDispatch,
    ModelWindow,
    PermissionEvent,
    RunCompletedEvent,
    SessionStore,
    ToolExecutionCompletedEvent,
    ToolExecutionStartedEvent,
    WindowSettings,
)
from loop.session import session_manager as session_manager_module
from loop.session.store import WorkingDirectoryBinding
from loop.telemetry import MemoryTelemetryAdapter, Telemetry, set_telemetry
from loop.utils import (
    cached_metadata,
    cached_owner_allows,
    cached_path,
    content_identity,
    encode_content_cursor,
    ensure_private_directory,
    register_cached_metadata,
    sha256_digest,
    store_content,
    utc_now,
)
from tests.scheduling import deliver_callbacks


def response_interaction() -> MagicMock:
    """Build an interaction mock backed by a no-op response scope."""
    interaction = MagicMock(spec=Interaction)
    interaction.response_context.return_value = nullcontext()
    return interaction


def persist_reference(store, content: bytes, path: str = "large.txt"):
    """Persist one reference through the atomic session boundary."""
    handle, version = content_identity(content)
    reference = ContextReference(
        kind="file",
        path=path,
        content=content.decode(),
        size_bytes=len(content),
        included_bytes=0,
        truncated=True,
        handle=handle,
        next_cursor=encode_content_cursor(handle, 0),
        version=version,
        media_type="text/plain",
    )
    manager = SessionManager(session_store=store)
    manager.add_user_message(f"Review @{path}", context=(reference,))
    store_content(content, f"mentioned file {path}", handle=handle)
    return manager.session, handle, version


def test_manager_creates_default_services_and_an_empty_session():
    """Managers provide usable defaults when no collaborators are supplied."""
    manager = SessionManager()

    assert isinstance(manager.interaction, ConsoleInteraction)
    assert isinstance(manager.store, MemorySessionStore)
    assert manager.session.id is not None
    assert manager.session.messages == []
    assert manager.session.name is None
    assert manager.messages == []
    assert manager.model is None


def test_manager_uses_injected_services_and_session():
    """Managers expose the exact interaction, store, and session supplied by callers."""
    interaction = Mock(spec=Interaction)
    store = Mock(spec=SessionStore)
    session = Session(messages=[Message(role="user", content="hello")], model="model-a")

    manager = SessionManager(interaction=interaction, session=session, session_store=store)

    assert manager.interaction is interaction
    assert manager.store is store
    assert manager.session is session
    assert manager.messages is session.messages
    assert manager.model == "model-a"


def test_session_working_directory_rejects_empty_identifiers():
    """An empty session identity cannot create its store's working storage."""
    store = MemorySessionStore()
    manager = SessionManager(session=Session(id=""), session_store=store)
    with pytest.raises(ValueError, match="must not be empty"):
        _ = manager.temporary_directory
    assert not list(store.temporary_root.iterdir())


@pytest.mark.parametrize("identifier", [".", "..", "a/b", "a\\b", "a\x00b", "x" * 300, "\ud800"])
def test_session_working_directory_contains_arbitrary_persisted_identifiers(identifier):
    """Existing identifiers remain resumable without becoming path or filename authority."""
    store = MemorySessionStore()
    manager = SessionManager(session=Session(id=identifier), session_store=store)
    directory = manager.temporary_directory.get()
    unrelated = SessionManager(session=Session(id="ordinary"), session_store=store)
    reopened = SessionManager(session=Session(id=identifier), session_store=store)

    assert directory.parent.parent == store.temporary_root
    assert directory != unrelated.temporary_directory.get()
    assert directory == reopened.temporary_directory.get()


@pytest.mark.parametrize("parent_name", ["scratch", "ordinary"])
def test_memory_working_storage_accepts_shared_temporary_parents(
    tmp_path,
    monkeypatch,
    parent_name,
):
    """Private memory-store roots do not require a private system temporary parent."""
    parent = tmp_path / parent_name
    parent.mkdir(mode=0o755)
    parent.chmod(0o755)
    monkeypatch.setattr(tempfile, "tempdir", str(parent))
    manager = SessionManager()

    with manager.execution() as directory:
        assert directory.is_dir()
        assert directory.stat().st_mode & 0o777 == 0o700
        assert manager.store.temporary_root.stat().st_mode & 0o777 == 0o700
    assert parent.stat().st_mode & 0o777 == 0o755


def test_new_saved_namespace_is_validated_before_binding(tmp_path, monkeypatch):
    """A namespace parent that becomes unsafe during creation cannot publish working storage."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    root = store.temporary_root
    manager = SessionManager(session_store=store)

    def prepare_directory(directory, **kwargs):
        """Expose an unsafe parent immediately after namespace creation."""
        ensure_private_directory(directory, **kwargs)
        if directory == root:
            root.parent.chmod(0o755)

    monkeypatch.setattr(session_manager_module, "ensure_private_directory", prepare_directory)
    with pytest.raises(ValueError, match="private real directory"):
        _ = manager.temporary_directory
    assert not store.path.exists()
    assert root.parent.stat().st_mode & 0o777 == 0o755


def test_manager_seeds_references_from_a_supplied_in_memory_session():
    """Managers persist transient reference bytes supplied by an active session."""
    content = b"snapshot"
    handle, version = content_identity(content)
    session = Session(
        messages=[
            Message(
                role="user",
                content="Review @source.txt",
                context=(
                    ContextReference(
                        kind="file",
                        path="source.txt",
                        content=content.decode(),
                        size_bytes=len(content),
                        included_bytes=len(content),
                        truncated=False,
                        handle=handle,
                        version=version,
                    ),
                ),
            ),
        ],
    )
    store = MemorySessionStore()

    manager = SessionManager(session=session, session_store=store)

    assert manager.session is session
    assert store.load_reference(version) == content
    assert manager.model_context[0].context[0].content == content.decode()
    assert session.revision == 0
    assert store.list() == []


def test_manager_rejects_corrupt_reference_bytes_from_a_supplied_session():
    """Managers do not seed or save an in-memory session with mismatched reference bytes."""
    handle, version = content_identity(b"expected")
    session = Session(
        messages=[
            Message(
                role="user",
                content="Review @source.txt",
                context=(
                    ContextReference(
                        kind="file",
                        path="source.txt",
                        content="changed",
                        size_bytes=len(b"changed"),
                        included_bytes=len(b"changed"),
                        truncated=False,
                        handle=handle,
                        version=version,
                    ),
                ),
            ),
        ],
    )
    store = MemorySessionStore()

    with pytest.raises(ValueError, match="integrity validation"):
        SessionManager(session=session, session_store=store)

    assert store.list() == []
    assert store.load_reference(version) is None


@pytest.fixture(params=["sync", "async"])
def collect_response(request):
    """Exercise identical presentation and validation contracts for both stream types."""

    def collect(manager, events, **kwargs):
        """Collect a supplied event sequence through the selected public entry point."""
        if request.param == "sync":
            return manager.response(events, **kwargs)

        async def stream():
            """Yield events through an asynchronous backend boundary."""
            for event in events:
                yield event

        return asyncio.run(manager.response_async(stream(), **kwargs))

    return collect


def test_manager_response_uses_terminal_text_and_an_interaction_override(collect_response):
    """Response collection renders events and returns authoritative terminal metadata."""
    configured = response_interaction()
    interaction = MagicMock(spec=InteractionOutput)
    interaction.response_context.return_value = nullcontext()
    manager = SessionManager(interaction=configured)
    tool_call = ToolCall(call_id="call", name="tool", arguments="{}", id="fc")
    items = (
        Reasoning(content="think again", id="r"),
        Message(role="assistant", content="hello world"),
    )
    events = [
        ReasoningDelta(text="incomplete "),
        ReasoningDelta(text="thought"),
        AnswerDelta(text="incomplete "),
        AnswerDelta(text="answer"),
        ReasoningCompleted(text="incomplete thought"),
        AnswerCompleted(text="incomplete answer"),
        ToolCallCompleted(call=tool_call),
        SimpleNamespace(ignored=True),
        ResponseCompleted(
            items=items,
            usage=Usage(total_tokens=230),
            model="served-model",
            answer="  hello world  ",
            reasoning="  think again  ",
            structured_output={"message": "hello world"},
        ),
    ]

    response = collect_response(manager, events, debug=True, interaction=interaction)

    assert response == Response(
        answer="  hello world  ",
        reasoning="  think again  ",
        tool_calls=(tool_call,),
        items=items,
        usage=Usage(total_tokens=230),
        model="served-model",
        structured_output={"message": "hello world"},
    )
    assert [call.args for call in interaction.reasoning_delta.call_args_list] == [
        ("incomplete ",),
        ("thought",),
    ]
    assert [call.args for call in interaction.answer_delta.call_args_list] == [
        ("incomplete ",),
        ("answer",),
    ]
    interaction.reasoning.assert_not_called()
    interaction.answer.assert_not_called()
    interaction.response_context.assert_called_once_with()
    assert interaction.debug.call_count == len(events)
    configured.response_context.assert_not_called()


def test_manager_response_displays_completed_text_with_its_configured_interaction(collect_response):
    """Completed response text is rendered through the manager's interaction."""
    interaction = response_interaction()
    manager = SessionManager(interaction=interaction)

    response = collect_response(
        manager,
        [
            ReasoningCompleted(text="think"),
            AnswerCompleted(text="answer"),
            ResponseCompleted(answer="answer", reasoning="think"),
        ],
    )

    assert response == Response(answer="answer", reasoning="think")
    interaction.reasoning.assert_called_once_with("think")
    interaction.answer.assert_called_once_with("answer")
    interaction.response_context.assert_called_once_with()


def test_manager_response_defaults_missing_metadata(collect_response):
    """A completion without metadata returns default response values."""
    interaction = response_interaction()
    manager = SessionManager(interaction=interaction)

    response = collect_response(manager, [ResponseCompleted()])

    assert response == Response(answer="", reasoning="")


def test_manager_response_rejects_missing_and_duplicate_completion_events(collect_response):
    """The shared collector accepts exactly one explicit response completion."""
    manager = SessionManager(interaction=response_interaction())

    with pytest.raises(BackendResponseError, match="without an explicit completion"):
        collect_response(manager, [AnswerDelta(text="partial")])
    with pytest.raises(BackendResponseError, match="more than one"):
        collect_response(manager, [ResponseCompleted(), ResponseCompleted()])
    with pytest.raises(BackendResponseError, match="event after response completion"):
        collect_response(manager, [ResponseCompleted(), AnswerDelta(text="late")])


def test_manager_response_finalizes_presentation_on_source_failure(collect_response):
    """Producer failures finalize output without persisting or returning partial responses."""
    interaction = response_interaction()
    scope = MagicMock()
    interaction.response_context.return_value = scope
    store = Mock(spec=SessionStore)
    manager = SessionManager(interaction=interaction, session_store=store)

    def broken_events():
        """Expose output before the producer fails."""
        yield AnswerDelta(text="partial")
        raise RuntimeError("source failed")

    with pytest.raises(RuntimeError, match="source failed"):
        collect_response(manager, broken_events())

    interaction.answer_delta.assert_called_once_with("partial")
    scope.__exit__.assert_called_once()
    assert scope.__exit__.call_args.args[0] is RuntimeError
    assert manager.messages == []
    store.save.assert_not_called()


def test_manager_response_rejects_late_output_before_presenting_it(collect_response):
    """Invalid trailing events are debugged but never rendered or executed."""
    interaction = response_interaction()
    scope = MagicMock()
    interaction.response_context.return_value = scope
    manager = SessionManager(interaction=interaction)
    completion = ResponseCompleted(answer="final")
    late = AnswerDelta(text="late")

    with pytest.raises(BackendResponseError, match="event after response completion"):
        collect_response(manager, [completion, late], debug=True)

    assert interaction.debug.call_args_list == [call(completion), call(late)]
    interaction.answer_delta.assert_not_called()
    scope.__exit__.assert_called_once()
    assert scope.__exit__.call_args.args[0] is BackendResponseError


def test_manager_response_async_remains_responsive_while_waiting_for_events():
    """An asynchronous stream can pause while its already accepted output remains visible."""
    interaction = response_interaction()
    manager = SessionManager(interaction=interaction)

    async def scenario():
        """Control the stream boundary without clocks or scheduling delays."""
        waiting, release = asyncio.Event(), asyncio.Event()

        async def events():
            """Suspend after partial output until another task releases the producer."""
            yield AnswerDelta(text="partial")
            waiting.set()
            await release.wait()
            yield ResponseCompleted(answer="final")

        task = asyncio.create_task(manager.response_async(events()))
        try:
            await waiting.wait()
            assert not task.done()
            interaction.answer_delta.assert_called_once_with("partial")
            release.set()
            return await task
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    assert asyncio.run(scenario()) == Response(answer="final", reasoning="")
    assert manager.messages == []


def test_manager_response_async_propagates_cancellation_and_finalizes_output():
    """Cancellation unwinds presentation and lets the producer close its owned stream."""
    interaction = response_interaction()
    scope = MagicMock()
    interaction.response_context.return_value = scope
    manager = SessionManager(interaction=interaction)
    closed = Mock()

    async def scenario():
        """Cancel collection at a controlled suspension boundary."""
        waiting = asyncio.Event()

        async def events():
            """Keep an active partial response until its consumer is cancelled."""
            try:
                yield AnswerDelta(text="partial")
                waiting.set()
                await asyncio.Event().wait()
            finally:
                closed()

        async def collect():
            """Own the producer's stream lifecycle around the collection adapter."""
            async with aclosing(events()) as stream:
                await manager.response_async(stream)

        task = asyncio.create_task(collect())
        try:
            await waiting.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    closed.assert_called_once_with()
    scope.__exit__.assert_called_once()
    assert scope.__exit__.call_args.args[0] is asyncio.CancelledError
    assert manager.messages == []


def test_manager_replays_visible_session_items_in_durable_order():
    """Replay mirrors live output, compactions, and intentionally hidden tool results."""
    interaction = MagicMock(spec=Interaction)
    items = (
        Message(role="user", content="question"),
        Reasoning(content="thought"),
        ToolCall(call_id="known", name="search", arguments='{"query":"term"}'),
        ToolResult(call_id="known", output="result"),
        Message(role="assistant", content="answer"),
    )
    instructions = InstructionSnapshot(working_directory="/project", content=None, digest="digest")
    compactions = (
        Compaction(
            id="first",
            boundary=0,
            created_at=datetime(2026, 8, 16, tzinfo=UTC),
            model="model",
            context=(CompactionContextItem(data={}),),
            instructions=instructions,
        ),
        Compaction(
            id="second",
            boundary=3,
            created_at=datetime(2026, 8, 16, tzinfo=UTC),
            model="model",
            context=(CompactionContextItem(data={}),),
            instructions=instructions,
            input_tokens_before=12_345,
            input_tokens_after=678,
        ),
    )
    session = Session(messages=list(items), compactions=list(compactions))
    session.events.extend(
        [
            ToolExecutionStartedEvent(
                id="start",
                created_at=datetime(2026, 8, 16, tzinfo=UTC),
                call_id="known",
            ),
            ToolExecutionCompletedEvent(
                id="end",
                created_at=datetime(2026, 8, 16, tzinfo=UTC),
                call_id="known",
                succeeded=True,
                duration_seconds=0.1,
            ),
        ],
    )
    manager = SessionManager(session=session)

    manager.replay(interaction=interaction)

    assert interaction.method_calls == [
        call.info("Compacted session context."),
        call.user("question"),
        call.reasoning("thought"),
        call.tool_call("search", '{"query":"term"}'),
        call.info("Compacted session context from 12,345 to 678 tokens."),
        call.answer("answer"),
    ]


def test_manager_replays_permissions_and_run_statistics():
    """Replay displays prompted approvals and one summary for a run with request measurements."""
    interaction = MagicMock(spec=Interaction)
    now = datetime(2026, 8, 20, tzinfo=UTC)
    operation = Operation(
        tool_id="read",
        action=Action.FILESYSTEM_READ,
        target=FileTarget(path="$WORKSPACE_ROOT/file.txt"),
    )
    result = AuthorizationResult(
        operations=(operation,),
        policy=PolicyDecision(
            decision=Decision.ASK,
            reason="approval required",
            sources=("default:filesystem.read",),
        ),
        decision=Decision.ALLOW,
        prompted=True,
        reason="allowed",
        source="user",
        approval_choice=ApprovalChoice.SESSION,
    )
    prompted = PermissionEvent(
        id="permission",
        created_at=now,
        result=result,
    )
    metrics = RunMetrics(
        active_duration_seconds=1,
        model_duration_seconds=1,
        tool_duration_seconds=0,
        message_count=0,
        item_count=0,
    )
    manager = SessionManager(
        interaction=interaction,
        session=Session(
            events=[
                prompted,
                prompted.model_copy(
                    update={
                        "id": "legacy",
                        "result": result.model_copy(update={"approval_choice": None}),
                    },
                ),
                prompted.model_copy(
                    update={
                        "id": "automatic",
                        "result": result.model_copy(update={"prompted": False}),
                    },
                ),
                ModelRequestCompletedEvent(
                    id="request-receipt",
                    created_at=now,
                    metrics=ModelCallMetrics(duration_seconds=1),
                ),
                RunCompletedEvent(
                    id="run",
                    created_at=now,
                    started_at=now,
                    stop_reason="completed",
                    metrics=metrics,
                ),
            ],
        ),
    )

    manager.replay()

    assert interaction.permission.call_args_list == [
        call("Permission requested.", "allow (session)"),
        call("Permission requested.", "allow"),
    ]
    interaction.run_metrics.assert_called_once_with(metrics)


def test_manager_replay_skips_durable_failure_and_retry_events():
    """Run failure transitions are control history, not conversation items."""
    interaction = MagicMock(spec=Interaction)
    manager = SessionManager(interaction=interaction)
    manager.begin_run()
    manager.record_run_failure()
    manager.begin_run_retry()

    manager.replay()

    assert interaction.method_calls == []


def test_manager_loads_a_session_identifier_during_initialization():
    """A session identifier is resolved through the configured store at construction."""
    store = Mock(spec=SessionStore)
    loaded = Session(id="session-id")
    store.load.return_value = loaded

    manager = SessionManager(session="session-id", session_store=store)

    assert manager.session is loaded
    store.load.assert_called_once_with("session-id")


def test_manager_rejects_an_empty_workspace_identifier():
    """A configured workspace identity must be non-empty."""
    with pytest.raises(ValueError, match="must not be empty"):
        SessionManager(workspace_id="")


def test_manager_binds_new_and_unowned_sessions_to_its_workspace():
    """A workspace-aware manager assigns its durable ID to every accepted session."""
    manager = SessionManager(workspace_id="workspace")
    assert manager.session.workspace_id == "workspace"

    loaded = Session(id="loaded")
    manager.load_session(loaded)
    assert loaded.workspace_id == "workspace"

    owned = Session(id="owned", workspace_id="workspace")
    manager.load_session(owned)
    assert manager.session is owned

    manager.new_session()
    assert manager.session.workspace_id == "workspace"


def test_manager_rejects_sessions_owned_by_another_workspace():
    """Cross-workspace session loading fails before replacing the active session."""
    manager = SessionManager(workspace_id="workspace")
    original = manager.session

    with pytest.raises(SessionWorkspaceMismatchError, match="belongs to workspace"):
        manager.load_session(Session(workspace_id="another-workspace"))

    assert manager.session is original


def test_manager_reads_a_persisted_session_without_activating_it():
    """Persisted-session reads validate workspace ownership and leave active state untouched."""
    store = Mock(spec=SessionStore)
    active = Session(id="active-id", workspace_id="workspace")
    persisted = Session(id="stored-id", workspace_id="workspace")
    store.load.return_value = persisted
    manager = SessionManager(
        session=active,
        session_store=store,
        workspace_id="workspace",
    )

    loaded = manager.load_persisted_session("stored-id")

    assert loaded is persisted
    assert manager.session is active
    store.load.assert_called_once_with("stored-id", migrate=True)


def test_manager_rejects_a_persisted_session_from_another_workspace():
    """Persisted-session reads reject cross-workspace data without changing active state."""
    store = Mock(spec=SessionStore)
    active = Session(id="active-id", workspace_id="workspace")
    store.load.return_value = Session(id="stored-id", workspace_id="another-workspace")
    manager = SessionManager(
        session=active,
        session_store=store,
        workspace_id="workspace",
    )

    with pytest.raises(SessionWorkspaceMismatchError, match="belongs to workspace"):
        manager.load_persisted_session("stored-id")

    assert manager.session is active


def test_manager_replaces_the_active_session_when_loading():
    """Explicit loading replaces the active session with the stored snapshot."""
    store = Mock(spec=SessionStore)
    loaded = Session(id="stored-id")
    store.load.return_value = loaded
    manager = SessionManager(session=Session(id="original-id"), session_store=store)

    manager.load_session("stored-id")

    assert manager.session is loaded
    store.load.assert_called_once_with("stored-id")


def test_manager_accepts_a_session_object_when_loading():
    """Loading a session object replaces the active session without consulting the store."""
    store = Mock(spec=SessionStore)
    loaded = Session(id="replacement-id")
    manager = SessionManager(session_store=store)

    manager.load_session(loaded)

    assert manager.session is loaded
    store.load.assert_not_called()


def test_manager_rejects_an_invalid_session_type():
    """Loading rejects values that are neither sessions nor persisted identifiers."""
    manager = SessionManager()

    with pytest.raises(ValueError, match="Invalid session type"):
        manager.load_session(object())


def test_manager_exposes_durable_recovery_classification():
    """The manager exposes session-owned recovery state without applying execution policy."""
    session = Session(messages=[Message(role="user", content="unfinished")])
    manager = SessionManager(session=session)

    assert manager.recovery_state.action == "query_model"
    assert manager.recovery_pending is True
    assert manager.continuable is True
    assert manager.retry_pending is False
    manager.new_session()
    assert manager.recovery_state is None
    assert manager.recovery_pending is False
    assert manager.continuable is False
    assert manager.retry_pending is False


def test_manager_projects_retry_and_continue_from_durable_run_events():
    """Recovery visibility follows persisted events rather than mutable runtime flags."""
    manager = SessionManager()
    manager.add_user_message("active request")
    run = manager.begin_run()

    assert manager.recovery_state is not None
    assert manager.recovery_pending is True
    assert manager.continuable is True
    assert manager.retry_pending is False

    manager.record_run_failure()

    assert manager.retry_pending is True
    assert manager.continuable is True

    manager.begin_run_retry()

    assert manager.retry_pending is False
    assert manager.continuable is True
    assert manager.session.active_run_id == run.run_id


@pytest.mark.parametrize(
    ("reason", "allowed"),
    [("cancelled", True), ("steered", True), ("completed", False), ("max_turns", False)],
)
def test_manager_allows_queued_input_after_interruption(reason, allowed):
    """Queued input resumes interrupted or steered runs, but stays parked at other boundaries."""
    manager = SessionManager()
    assert manager.queued_input_can_resume is False
    run = manager.begin_run()
    assert manager.queued_input_can_resume is False
    manager.record_run(
        reason,
        run.started_at,
        RunMetrics(
            active_duration_seconds=0,
            model_duration_seconds=0,
            tool_duration_seconds=0,
            message_count=0,
            item_count=0,
        ),
    )
    assert manager.queued_input_can_resume is allowed
    manager.begin_run()
    assert manager.queued_input_can_resume is False


def test_manager_persists_retry_transitions_asynchronously():
    """Async failure and retry transitions update the persisted event projection."""
    manager = SessionManager(session_store=MemorySessionStore())
    manager.add_user_message("active request")
    asyncio.run(manager.begin_run_async())

    async def record_transitions():
        """Persist failure, authorization, and another denied retry."""
        await manager.record_run_failure_async()
        assert manager.retry_pending is True
        await manager.begin_run_retry_async()
        assert manager.retry_pending is False
        await manager.record_run_failure_async()

    asyncio.run(record_transitions())

    assert manager.retry_pending is True
    assert manager.session.events[-1].type == "run_failed"


def test_manager_rejects_overlapping_execution_and_releases_normal_ownership():
    """One process cannot own the same logical session twice and releases a completed lease."""
    store = MemorySessionStore()
    first = SessionManager(
        session=Session(id="shared", workspace_id="workspace"),
        session_store=store,
    )
    second = SessionManager(
        session=Session(id="shared", workspace_id="workspace"),
        session_store=store,
    )

    with (
        first.execution(),
        pytest.raises(SessionExecutionConflictError, match="already executing"),
        second.execution(),
    ):
        pass

    with second.execution():
        pass


@pytest.mark.parametrize("error", [RuntimeError("failed"), KeyboardInterrupt()])
def test_manager_releases_execution_ownership_after_failure_or_cancellation(error):
    """Exceptions and cancellation cannot strand a process-local session lease."""
    store = MemorySessionStore()
    first = SessionManager(
        session=Session(id="shared", workspace_id="workspace"),
        session_store=store,
    )
    second = SessionManager(
        session=Session(id="shared", workspace_id="workspace"),
        session_store=store,
    )

    with pytest.raises(type(error)), first.execution():
        raise error

    with second.execution():
        pass


def test_manager_allows_separate_sessions_to_execute_concurrently():
    """Ownership isolation does not serialize executions of different logical sessions."""
    first = SessionManager(session=Session(id="first", workspace_id="workspace"))
    second = SessionManager(session=Session(id="second", workspace_id="workspace"))

    with first.execution(), second.execution():
        pass


@pytest.mark.parametrize("error", [None, RuntimeError("storage failed"), asyncio.CancelledError()])
def test_stalled_storage_admission_keeps_other_sessions_independent(monkeypatch, error):
    """Storage waits reserve only their session and release resources after failed admission."""
    store = MemorySessionStore()
    first = SessionManager(session_store=store)
    contender = SessionManager(session=first.session, session_store=store)
    original = first.temporary_directory.get()
    independent = SessionManager()
    settling = SessionManager()
    waiting, release = Event(), Event()
    active, settle = Event(), Event()
    read_binding = store.working_binding

    def blocked_binding(session_id):
        """Suspend validation after native ownership has been acquired."""
        waiting.set()
        if not release.wait(timeout=5):
            raise TimeoutError("Storage admission was not released.")
        if error is not None:
            raise error
        return read_binding(session_id)

    def admit():
        """Finish admission or surface the configured validation failure."""
        with first.execution() as directory:
            assert directory == original

    def hold_independent():
        """Keep an unrelated lease live until the stalled admission is challenged."""
        with settling.execution():
            active.set()
            if not settle.wait(timeout=5):
                raise TimeoutError("Independent settlement was not released.")

    def challenge():
        """Admit another store while rejecting the reserved session's contender."""
        with independent.execution():
            pass
        with pytest.raises(SessionExecutionConflictError), contender.execution():
            pytest.fail("A reserved session admitted a competing owner.")

    with ThreadPoolExecutor(max_workers=3) as executor:
        held = executor.submit(hold_independent)
        assert active.wait(timeout=5)
        monkeypatch.setattr(store, "working_binding", blocked_binding)
        pending = executor.submit(admit)
        try:
            assert waiting.wait(timeout=5)
            executor.submit(challenge).result(timeout=2)
            settle.set()
            held.result(timeout=2)
        finally:
            settle.set()
            release.set()
        if error is None:
            pending.result(timeout=5)
        else:
            with pytest.raises(type(error)) as failure:
                pending.result(timeout=5)
            assert failure.value is error
    monkeypatch.setattr(store, "working_binding", read_binding)
    with contender.execution() as directory:
        assert directory == original
    first.new_session()


def test_interaction_ownership_rejects_other_sessions_and_other_managers():
    """Interactions cannot borrow another manager's lease or retarget a captured request."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    contender = SessionManager(session=manager.session, session_store=store)
    with pytest.raises(ValueError, match="another session"), manager.interaction_execution("other"):
        pytest.fail("foreign session admitted")
    with (
        manager.execution(),
        pytest.raises(SessionExecutionConflictError),
        contender.interaction_execution(),
    ):
        pytest.fail("foreign manager admitted")
    with contender.execution():
        pass


def test_interaction_retains_ownership_after_its_execution_task_finishes():
    """UI settlement retains the captured native lease even after the original owner exits."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    contender = SessionManager(session=manager.session, session_store=store)

    async def scenario():
        """Release the original task while a distinct UI task still owns its request cleanup."""
        ready, release = asyncio.Event(), asyncio.Event()

        async def owner():
            """Hold ordinary execution until interaction cleanup has retained its resource."""
            with manager.execution():
                ready.set()
                await release.wait()

        task = asyncio.create_task(owner())
        try:
            await ready.wait()
            with manager.interaction_execution(manager.session.id):
                release.set()
                await task
                with pytest.raises(SessionExecutionConflictError), contender.execution():
                    pytest.fail("native ownership released before interaction settlement")
                with pytest.raises(SessionExecutionConflictError), manager.execution():
                    pytest.fail("unrelated task borrowed interaction ownership")
                with pytest.raises(SessionExecutionConflictError):
                    manager.new_session()
            with contender.execution():
                pass
            manager.new_session()
        finally:
            release.set()
            await task

    asyncio.run(scenario())


def test_manager_does_not_conflate_sessions_from_independent_memory_stores():
    """Equal IDs without workspace identity remain independent across isolated stores."""
    first = SessionManager(session=Session(id="shared"))
    second = SessionManager(session=Session(id="shared"))

    with first.execution(), second.execution():
        pass


def test_detached_job_retains_storage_without_occupying_the_next_foreground_turn():
    """After the launching owner exits, jobs retain the generation and a single foreground slot."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    contender = SessionManager(session=manager.session, session_store=store)
    session_id = manager.session.id

    async def scenario():
        """Start a job under a distinct task and poll its storage after the launcher settles."""
        started, finished = asyncio.Event(), asyncio.Event()

        async def hold_job():
            """Keep the detached native command alive while other tasks request ownership."""
            with manager.command_job_storage(session_id):
                started.set()
                await finished.wait()

        async def launch():
            """Release the launcher's foreground role before the next model turn."""
            with manager.interaction_execution(session_id):
                job = asyncio.create_task(hold_job())
                await started.wait()
                return job

        job = await asyncio.create_task(launch())
        try:
            with pytest.raises(SessionExecutionConflictError), contender.execution():
                pytest.fail("A different manager acquired a running command's storage.")
            with pytest.raises(SessionExecutionConflictError):
                manager.discard_working_directory()
            with pytest.raises(SessionExecutionConflictError):
                manager.new_session()
            with manager.execution() as directory:
                assert directory == manager.temporary_directory.get()

                async def competing_turn():
                    """Reject a second ordinary foreground turn from this same manager."""
                    with pytest.raises(SessionExecutionConflictError), manager.execution():
                        pytest.fail("Two foreground turns were admitted concurrently.")

                await asyncio.create_task(competing_turn())
                finished.set()
                await job
                with pytest.raises(SessionExecutionConflictError), contender.execution():
                    pytest.fail("Finishing the job released a live turn's storage.")
            with contender.execution() as directory:
                assert directory == manager.temporary_directory.get()
        finally:
            finished.set()
            await job

    asyncio.run(scenario())


def test_manager_rejects_same_session_execution_across_threads():
    """A second thread cannot inherit or bypass an active session owner."""
    store = MemorySessionStore()
    first = SessionManager(
        session=Session(id="shared", workspace_id="workspace"),
        session_store=store,
    )
    second = SessionManager(
        session=Session(id="shared", workspace_id="workspace"),
        session_store=store,
    )
    acquired = Event()
    release = Event()

    def hold_execution() -> None:
        """Hold ownership until the competing execution has been attempted."""
        with first.execution():
            acquired.set()
            release.wait(timeout=5)

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(hold_execution)
        assert acquired.wait(timeout=5)
        with pytest.raises(SessionExecutionConflictError), second.execution():
            pass
        release.set()
        future.result(timeout=5)


def test_manager_allows_different_sessions_across_threads():
    """Distinct session ownership does not suppress actual threaded concurrency."""
    barrier = Barrier(2)
    managers = [
        SessionManager(session=Session(id=session_id, workspace_id="workspace"))
        for session_id in ("first", "second")
    ]

    def overlap(manager: SessionManager) -> None:
        """Reach a shared boundary while retaining the session lease."""
        with manager.execution():
            barrier.wait(timeout=5)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(overlap, manager) for manager in managers]
        for future in futures:
            future.result(timeout=5)


def test_manager_adds_and_persists_one_conversation_item():
    """Adding one item updates the active session before persisting it."""
    store = Mock(spec=SessionStore)
    session = Session()
    manager = SessionManager(session=session, session_store=store)
    message = Message(role="assistant", content="answer")

    manager.add_message(message)

    assert manager.messages == [message]
    store.save.assert_called_once_with(session, validate=None, preserve_updated_at=False)


def test_manager_adds_and_persists_an_iterable_of_items():
    """Adding an iterable consumes it in order and persists the completed session once."""
    store = Mock(spec=SessionStore)
    session = Session()
    manager = SessionManager(session=session, session_store=store)
    messages = (
        item
        for item in [
            Message(role="user", content="question"),
            Message(role="assistant", content="answer"),
        ]
    )

    manager.add_messages(messages)

    assert manager.messages == [
        Message(role="user", content="question"),
        Message(role="assistant", content="answer"),
    ]
    store.save.assert_called_once_with(session, validate=None, preserve_updated_at=False)


def test_manager_constructs_and_persists_complete_user_messages():
    """User-message creation remains owned by the session boundary."""
    store = Mock(spec=SessionStore)
    session = Session()
    manager = SessionManager(session=session, session_store=store)
    reference = ContextReference(
        kind="file",
        path="app.py",
        content="pass\n",
        size_bytes=5,
        included_bytes=5,
        truncated=False,
    )

    manager.add_user_message("Review @app.py", context=iter([reference]))

    _, version = content_identity("pass\n")
    assert manager.messages == [
        Message(
            role="user",
            content="Review @app.py",
            context=(
                reference.model_copy(
                    update={
                        "file_sources": (),
                        "handle": manager.messages[0].context[0].handle,
                        "version": version,
                    },
                ),
            ),
        ),
    ]
    assert session.name == "Review @app.py"
    assert session.name_source == "initial"
    store.save.assert_called_once()


def test_async_session_commit_uses_a_bounded_worker_and_detached_session():
    """Keep the previous published snapshot readable while async persistence uses a worker."""
    store = MemorySessionStore()
    executor = ThreadPoolExecutor(max_workers=1)
    worker_sessions = []
    published_before_save = []

    async def run_blocking_async(function, *args):
        """Run persistence on the controlled worker and capture submitted sessions."""
        loop = asyncio.get_running_loop()
        submitted = [argument for argument in args if isinstance(argument, Session)]
        if submitted:
            worker_sessions.extend(submitted)
            published_before_save.append(
                await asyncio.wait_for(
                    loop.run_in_executor(executor, manager.snapshot_active_session),
                    timeout=5,
                ),
            )
        return await loop.run_in_executor(executor, function, *args)

    manager = SessionManager(
        session_store=store,
        async_blocking_runner=run_blocking_async,
    )
    active = manager.session

    try:
        asyncio.run(manager.add_user_message_async("persisted input"))
    finally:
        executor.shutdown(wait=True)

    assert manager.session is active
    assert len(published_before_save) == 1
    assert published_before_save[0].messages == []
    assert published_before_save[0].updated_at is None
    assert len(worker_sessions) == 1
    assert worker_sessions[0] is not active
    assert worker_sessions[0].messages == active.messages
    assert store.load(active.id).messages == active.messages


def test_concurrent_async_session_commits_serialize_candidate_creation():
    """Sibling async commits publish both updates in order instead of racing revisions."""
    store = MemorySessionStore()
    first_started = asyncio.Event()
    second_requested = asyncio.Event()
    release_first = asyncio.Event()
    save_count = 0

    async def run_blocking_async(function, *args):
        """Hold the first save while a second owner requests a commit."""
        nonlocal save_count
        if getattr(function, "__name__", "") == "acquire":
            return function(*args)
        save_count += 1
        if save_count == 1:
            first_started.set()
            await release_first.wait()
        return function(*args)

    manager = SessionManager(
        session_store=store,
        async_blocking_runner=run_blocking_async,
    )

    async def commit_second():
        """Request the sibling update while the first snapshot is saving."""
        second_requested.set()
        await manager.add_message_async(Message(role="assistant", content="second"))

    async def scenario():
        """Run overlapping commits with deterministic store admission."""
        first = asyncio.create_task(
            manager.add_message_async(Message(role="assistant", content="first")),
        )
        await first_started.wait()
        second = asyncio.create_task(commit_second())
        await second_requested.wait()
        assert save_count == 1
        release_first.set()
        await asyncio.gather(first, second)

    asyncio.run(scenario())

    assert [message.content for message in manager.messages] == ["first", "second"]
    assert store.load(manager.session.id).messages == manager.messages
    assert save_count == 2


def test_sync_and_async_session_commits_serialize_without_blocking_the_event_loop():
    """Cross-mode commits preserve both updates while slow storage leaves the loop responsive."""
    store = MemorySessionStore()
    save_started = Event()
    release_save = Event()
    original_save = store.save
    executor = ThreadPoolExecutor(max_workers=1)
    manager = SessionManager(session_store=store)

    def slow_save(session, **options):
        """Hold the first async snapshot while the synchronous writer waits."""
        if session.messages and session.messages[0].content == "async":
            save_started.set()
            if not release_save.wait(timeout=5):
                raise TimeoutError("The test did not release the async session write.")
        return original_save(session, **options)

    sync_started = Event()

    def commit_sync():
        """Submit a synchronous mutation while async persistence owns the transaction."""
        sync_started.set()
        manager.add_message(Message(role="assistant", content="sync"))

    async def scenario():
        """Run both writers and one event-loop control callback deterministically."""
        async_commit = asyncio.create_task(
            manager.add_message_async(Message(role="assistant", content="async")),
        )
        assert await asyncio.to_thread(save_started.wait, 5)
        sync_commit = asyncio.get_running_loop().run_in_executor(executor, commit_sync)
        assert await asyncio.to_thread(sync_started.wait, 5)
        control_processed = asyncio.Event()
        asyncio.get_running_loop().call_soon(control_processed.set)
        await asyncio.wait_for(control_processed.wait(), timeout=1)
        assert [message.content for message in manager.messages] == []
        assert not sync_commit.done()
        release_save.set()
        await async_commit
        await sync_commit

    try:
        with patch.object(store, "save", side_effect=slow_save):
            asyncio.run(scenario())
    finally:
        release_save.set()
        executor.shutdown(wait=True)

    expected = [
        Message(role="assistant", content="async"),
        Message(role="assistant", content="sync"),
    ]
    assert manager.messages == expected
    assert store.load(manager.session.id).messages == expected


def test_cancelled_async_commit_releases_a_lock_acquired_after_cancellation():
    """A cancelled lock waiter settles and releases the lock before returning."""
    acquisition_started = asyncio.Event()
    release_acquisition = asyncio.Event()

    async def delayed_worker(function, *args):
        """Delay lock acquisition until the owning task has been cancelled."""
        if getattr(function, "__name__", "") == "acquire" and not release_acquisition.is_set():
            acquisition_started.set()
            await release_acquisition.wait()
        return function(*args)

    manager = SessionManager(async_blocking_runner=delayed_worker)

    async def scenario():
        """Cancel a queued commit, then prove the next owner can persist."""
        pending = asyncio.create_task(
            manager.add_message_async(Message(role="assistant", content="cancelled")),
        )
        await acquisition_started.wait()
        pending.cancel()
        asyncio.get_running_loop().call_soon(pending.cancel)
        done, _ = await asyncio.wait({pending}, timeout=0)
        assert not done
        release_acquisition.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
        await manager.add_message_async(Message(role="assistant", content="accepted"))

    asyncio.run(scenario())

    assert [message.content for message in manager.messages] == ["accepted"]


@pytest.mark.parametrize("cancelled", [False, True])
def test_async_commit_lock_worker_failure_preserves_cancellation(cancelled):
    """A failed lock worker propagates its error or the already-requested cancellation."""
    acquisition_started = asyncio.Event()
    release_acquisition = asyncio.Event()

    async def failing_worker(function, *args):
        """Fail lock admission after an optional cancellation request."""
        if getattr(function, "__name__", "") == "acquire":
            acquisition_started.set()
            if cancelled:
                await release_acquisition.wait()
            raise RuntimeError("lock worker unavailable")
        return function(*args)

    manager = SessionManager(async_blocking_runner=failing_worker)

    async def scenario():
        """Observe lock-worker failure through the public async mutation."""
        pending = asyncio.create_task(
            manager.add_message_async(Message(role="assistant", content="not committed")),
        )
        await acquisition_started.wait()
        if cancelled:
            pending.cancel()
            done, _ = await asyncio.wait({pending}, timeout=0)
            assert not done
            release_acquisition.set()
            with pytest.raises(asyncio.CancelledError) as captured:
                await pending
            assert any("RuntimeError" in note for note in captured.value.__notes__)
        else:
            with pytest.raises(RuntimeError, match="lock worker unavailable"):
                await pending

    asyncio.run(scenario())

    assert manager.messages == []


def test_slow_async_session_store_leaves_the_event_loop_available_for_control():
    """A slow synchronous store write does not block other owner-loop work."""

    class SlowStore(MemorySessionStore):
        """Hold one save until the async owner confirms it can process control input."""

        started: Event
        release: Event

        def __init__(self):
            """Initialize a memory store with a deterministic save gate."""
            super().__init__()
            self.started = Event()
            self.release = Event()

        def save(self, session: Session, **options) -> str:
            """Wait for test release before persisting the detached snapshot."""
            self.started.set()
            if not self.release.wait(timeout=2):
                raise TimeoutError("The async owner did not release the slow test store.")
            return super().save(session, **options)

    store = SlowStore()
    executor = ThreadPoolExecutor(max_workers=1)

    async def run_blocking_async(function, *args):
        """Run SQLite-like storage work on one controlled bounded worker."""
        return await asyncio.get_running_loop().run_in_executor(executor, function, *args)

    manager = SessionManager(session_store=store, async_blocking_runner=run_blocking_async)

    async def verify_owner_progress():
        """Process a control callback while the session snapshot is still being saved."""
        pending = asyncio.create_task(manager.add_user_message_async("durable input"))
        while not store.started.is_set():
            await deliver_callbacks()
        control_processed = asyncio.Event()
        asyncio.get_running_loop().call_soon(control_processed.set)
        await asyncio.wait_for(control_processed.wait(), timeout=1)
        assert not pending.done()
        store.release.set()
        await pending

    try:
        asyncio.run(verify_owner_progress())
    finally:
        store.release.set()
        executor.shutdown(wait=True)

    assert store.load(manager.session.id).messages == manager.messages


def test_async_session_commit_keeps_visible_state_after_store_failure():
    """A failed async write leaves the active session unchanged."""
    store = Mock(spec=SessionStore)
    store.save.side_effect = OSError("store unavailable")
    manager = SessionManager(session_store=store)
    active = manager.session

    with pytest.raises(OSError, match="store unavailable"):
        asyncio.run(manager.add_message_async(Message(role="assistant", content="answer")))

    assert manager.session is active
    assert manager.messages == []
    assert active.revision == 0


def test_async_session_commit_rejects_a_stale_revision_without_publishing():
    """A stale async snapshot cannot overwrite or publish over a newer revision."""
    store = MemorySessionStore()
    initial = SessionManager(session_store=store)
    initial.add_user_message("first")
    session_id = initial.session.id
    stale = SessionManager(session=store.load(session_id), session_store=store)
    current = SessionManager(session=store.load(session_id), session_store=store)
    current.add_message(Message(role="assistant", content="newer"))

    with pytest.raises(SessionRevisionConflictError):
        asyncio.run(stale.add_message_async(Message(role="assistant", content="stale")))

    assert [message.content for message in stale.messages if isinstance(message, Message)] == [
        "first",
    ]
    stored_messages = store.load(session_id).messages
    assert [message.content for message in stored_messages if isinstance(message, Message)] == [
        "first",
        "newer",
    ]


def test_response_observers_receive_persisted_notifications_and_unsubscribe_by_scope():
    """Response observers fan out after persistence and are removed when their scopes exit."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    first_events: list[ResponsePersisted] = []
    second_events: list[ResponsePersisted] = []
    response = Response(
        answer="answer",
        reasoning="",
        items=(Message(role="assistant", content="answer"),),
    )
    next_response = Response(
        answer="next",
        reasoning="",
        items=(Message(role="assistant", content="next"),),
    )

    def observe_first(event: ResponsePersisted) -> None:
        """Capture the event after the session and stored snapshot both contain it."""
        first_events.append(event)
        assert manager.messages[-1] == event.response.items[-1]
        assert store.load(event.session_id).messages[-1] == event.response.items[-1]

    def observe_second(event: ResponsePersisted) -> None:
        """Capture notifications only while the nested subscription is active."""
        second_events.append(event)

    with manager.observe_responses(observe_first):
        with manager.observe_responses(observe_second):
            asyncio.run(manager.add_response_async(response))
        manager.add_response(next_response)

    assert [event.response for event in first_events] == [response, next_response]
    assert [event.response for event in second_events] == [response]
    assert all(event.session_id == manager.session.id for event in (*first_events, *second_events))


def test_response_observer_failure_is_reported_without_interrupting_fan_out():
    """A failing observer cannot block later observers or a successful response commit."""
    interaction = response_interaction()
    manager = SessionManager(interaction=interaction)
    received: list[ResponsePersisted] = []
    response = Response(
        answer="answer",
        reasoning="",
        items=(Message(role="assistant", content="answer"),),
    )

    def fail(_event: ResponsePersisted) -> None:
        """Raise to confirm observer failures are isolated."""
        raise RuntimeError("observer details stay private")

    def receive(event: ResponsePersisted) -> None:
        """Receive the event after the earlier observer fails."""
        received.append(event)

    with manager.observe_responses(fail), manager.observe_responses(receive):
        asyncio.run(manager.add_response_async(response))

    assert received[0].response is response
    assert manager.messages[-1] == response.items[-1]
    interaction.report.assert_called_once()
    problem = interaction.report.call_args.args[0]
    assert problem.code == "session.response_observer_failed"
    assert problem.detail == "A response observer failed after the response was persisted."


def test_response_observer_reporting_failure_does_not_interrupt_fan_out():
    """A broken warning reporter cannot interrupt the response persistence boundary."""
    interaction = response_interaction()
    interaction.report.side_effect = RuntimeError("reporter unavailable")
    manager = SessionManager(interaction=interaction)
    received: list[ResponsePersisted] = []
    response = Response(
        answer="answer",
        reasoning="",
        items=(Message(role="assistant", content="answer"),),
    )

    def fail(_event: ResponsePersisted) -> None:
        """Raise to reach the warning reporter."""
        raise RuntimeError("observer unavailable")

    def receive(event: ResponsePersisted) -> None:
        """Continue receiving events when reporting the earlier failure also fails."""
        received.append(event)

    with manager.observe_responses(fail), manager.observe_responses(receive):
        asyncio.run(manager.add_response_async(response))

    assert len(received) == 1
    assert manager.messages == [response.items[0]]
    interaction.report.assert_called_once()


def test_failed_response_persistence_does_not_notify_observers():
    """A response notification is emitted only after its durable save succeeds."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    events: list[ResponsePersisted] = []
    response = Response(
        answer="answer",
        reasoning="",
        items=(Message(role="assistant", content="answer"),),
    )

    def observe(event: ResponsePersisted) -> None:
        """Record any notification that crosses the persistence boundary."""
        events.append(event)

    with (
        manager.observe_responses(observe),
        patch.object(
            store,
            "save",
            side_effect=OSError("store unavailable"),
        ),
        pytest.raises(OSError, match="store unavailable"),
    ):
        asyncio.run(manager.add_response_async(response))

    assert events == []
    assert manager.messages == []


def test_async_session_transitions_persist_tool_boundaries_and_run_completion():
    """Async responses and tool events retain durable execution order and audit measurements."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    call = ToolCall(call_id="call-1", name="inspect", arguments='{"content":"private arguments"}')
    response = Response(
        answer="private answer",
        reasoning="private reasoning",
        tool_calls=(call,),
        items=(call,),
        usage=Usage(input_tokens=20, output_tokens=10, cached_tokens=15),
        metrics=ResponseMetrics(
            duration_seconds=2,
            time_to_first_chunk_seconds=0.25,
            stream_timing=TokenTiming(tokens=5, seconds=0.5),
        ),
    )
    started_at = datetime(2025, 1, 1, tzinfo=UTC)
    timing = RunTiming(
        model=2,
        tools=0.25,
        compaction=0,
        sizing=0,
        retry_wait=0,
        overhead=0.1,
        user_wait=30,
    )
    metrics = RunMetrics(
        active_duration_seconds=timing.active_seconds,
        model_duration_seconds=2,
        tool_duration_seconds=0.25,
        message_count=0,
        item_count=1,
        timing=timing,
    )

    async def persist_run():
        """Persist each async execution boundary before recording run completion."""
        await manager.record_run_segment_async(timing)
        await manager.begin_run_async()
        await manager.add_response_async(response)
        await manager.add_tool_call_event_async(call.call_id)
        await manager.record_tool_execution_started_async(call.call_id)
        await manager.add_tool_call_async(
            call.call_id,
            '{"ok": true}',
            "/project",
            (),
            succeeded=True,
            duration_seconds=0.25,
        )
        await manager.record_run_segment_async(timing)
        await manager.add_response_async(
            Response(answer="", reasoning="", metrics=ResponseMetrics()),
        )
        await manager.record_run_async("completed", started_at, metrics)

    adapter = MemoryTelemetryAdapter()
    telemetry = Telemetry(adapter)
    set_telemetry(telemetry)
    try:
        asyncio.run(persist_run())
    finally:
        set_telemetry(None)
        assert telemetry.close(1)

    stored = store.load(manager.session.id)
    assert stored.messages == manager.messages
    assert any(isinstance(event, ToolExecutionStartedEvent) for event in stored.events)
    assert any(isinstance(event, ToolExecutionCompletedEvent) for event in stored.events)
    assert isinstance(stored.events[-1], RunCompletedEvent)
    audited = [record for record in adapter.records if record.signal == "audit"]
    assert [record.event_name for record in audited] == [
        "usage.model_request_completed",
        "usage.tool_execution_completed",
        "usage.run_segment_completed",
        "usage.model_request_completed",
        "usage.run_completed",
    ]
    assert all(record.attributes["session_id"] == stored.id for record in audited)
    assert {record.attributes["run_id"] for record in audited} == {stored.events[-1].run_id}
    request, tool, segment, _, run = (record.attributes for record in audited)
    assert request["stream_tokens"] == 5
    assert request["stream_seconds"] == 0.5
    assert request["time_to_first_chunk_seconds"] == 0.25
    assert request["cached_tokens"] == 15
    assert tool["duration_seconds"] == 0.25
    assert segment["user_wait_seconds"] == run["user_wait_seconds"] == 30
    assert all(record.payload is None for record in audited)
    assert "private" not in repr(audited)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_prefill_only_reuses_successfully_committed_measurements(asynchronous):
    """Keep failed writes out of later reports and audit the reference that was actually used."""
    window = ModelWindow(
        id="primary",
        route="provider:primary",
        model="fixture",
        layout="inline",
        settings=WindowSettings(agent_name="Loop"),
        baseline=InstructionsManager().prepare(Agent("Loop")),
        tools=(),
    )
    store = MemorySessionStore()
    manager = SessionManager(session=Session(windows=[window]), session_store=store)
    adapter = MemoryTelemetryAdapter()
    telemetry = Telemetry(adapter)

    def persist(fresh, ttft):
        """Record one response through the selected public writer."""
        response = Response(
            answer="private answer",
            reasoning="",
            model="fixture",
            usage=Usage(input_tokens=1200 + fresh, cached_tokens=1200, output_tokens=1),
            requested_settings=RequestedGenerationSettings(),
            metrics=ResponseMetrics(duration_seconds=0.5, time_to_first_chunk_seconds=ttft),
        )
        if asynchronous:
            asyncio.run(manager.add_response_async(response))
        else:
            manager.add_response(response)

    set_telemetry(telemetry)
    try:
        persist(5, 0.038)
        with (
            patch.object(store, "save", side_effect=OSError("disk full")),
            pytest.raises(OSError, match="disk full"),
        ):
            persist(4, 0.002)
        persist(5, 0.042)
        persist(105, 0.138)
    finally:
        set_telemetry(None)
        assert telemetry.close(1)

    stored = store.load(manager.session.id)
    requests = [
        event.metrics for event in stored.events if isinstance(event, ModelRequestCompletedEvent)
    ]
    assert len(requests) == 3
    assert all(call.prefill_baseline is None for call in requests[:2])
    assert requests[2].prefill_timing.rate == pytest.approx(1000)
    audit = [record for record in adapter.records if record.signal == "audit"]
    assert len(audit) == 3
    assert audit[-1].attributes["prefill_baseline_seconds"] == 0.038
    assert audit[-1].attributes["prefill_baseline_tokens"] == 5
    assert audit[-1].attributes["prefill_baseline_spread_seconds"] == pytest.approx(0.004)
    assert "private answer" not in repr(audit)


def test_accepted_input_survives_restart_and_consumes_with_canonical_history():
    """Delivery survives restart, and message insertion settles the input atomically."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    accepted = manager.queue_input(
        "review this",
        priority=1,
        bypass_commands=True,
    )

    manager.mark_input_delivered(accepted.input_id)
    restored = SessionManager(session=manager.session.id, session_store=store)

    assert [event.input_id for event in restored.session.pending_inputs] == [accepted.input_id]
    assert restored.session.events[-1].type == "input_delivered"

    restored.add_user_message("review this", input_id=accepted.input_id)
    reloaded = SessionManager(session=manager.session.id, session_store=store)

    assert reloaded.session.pending_inputs == ()
    assert [message.content for message in reloaded.messages if isinstance(message, Message)] == [
        "review this",
    ]
    assert reloaded.session.events[-1].type == "input_consumed"


def test_manager_persists_priority_changes_synchronously():
    """Synchronous transitions update the durable pending-input projection."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    first = manager.queue_input("first", priority=1)
    second = manager.queue_input("second", priority=1)

    manager.change_input_priority(second.input_id, 0)
    restored = SessionManager(session=manager.session.id, session_store=store)

    assert [
        (event.content, event.priority, event.sequence) for event in restored.session.pending_inputs
    ] == [
        ("second", 0, second.sequence),
        ("first", 1, first.sequence),
    ]


def test_manager_persists_priority_changes_asynchronously_to_sqlite(tmp_path):
    """Async transitions survive SQLite reload with the original admission sequence."""
    workspace_id = "workspace"
    store = SQLiteSessionStore(tmp_path / "sessions.sqlite3", workspace_id=workspace_id)
    manager = SessionManager(session_store=store, workspace_id=workspace_id)

    async def change_priority():
        """Admit two messages and reprioritize the latest through the async writer."""
        first = await manager.queue_input_async("first", priority=1)
        second = await manager.queue_input_async("second", priority=1)
        await manager.change_input_priority_async(second.input_id, 0)
        return first, second

    first, second = asyncio.run(change_priority())
    restored = SessionManager(
        session=manager.session.id,
        session_store=SQLiteSessionStore(store.path, workspace_id=workspace_id),
        workspace_id=workspace_id,
    )

    assert [
        (event.content, event.priority, event.sequence) for event in restored.session.pending_inputs
    ] == [
        ("second", 0, second.sequence),
        ("first", 1, first.sequence),
    ]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_manager_priority_write_failure_preserves_previous_projection(monkeypatch, asynchronous):
    """A failed priority write leaves the in-memory event history untouched."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    accepted = manager.queue_input("waiting", priority=1)
    original = manager.session.serialize()

    def fail_save(_session, **_options):
        """Simulate a durable store refusing the transition."""
        raise OSError("disk full")

    monkeypatch.setattr(store, "save", fail_save)

    if asynchronous:
        with pytest.raises(OSError, match="disk full"):
            asyncio.run(manager.change_input_priority_async(accepted.input_id, 0))
    else:
        with pytest.raises(OSError, match="disk full"):
            manager.change_input_priority(accepted.input_id, 0)

    assert manager.session.serialize() == original


@pytest.mark.parametrize("asynchronous", [False, True])
def test_manager_recall_closes_pending_input_in_the_durable_projection(asynchronous):
    """Synchronous and async recalls survive reloading the owning session."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    accepted = manager.queue_input("waiting", priority=1, bypass_commands=True)

    if asynchronous:
        asyncio.run(manager.recall_input_async(accepted.input_id))
    else:
        manager.recall_input(accepted.input_id)

    restored = SessionManager(session=manager.session.id, session_store=store)
    assert restored.session.pending_inputs == ()
    assert restored.session.events[-1].type == "input_recalled"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_manager_recall_write_failure_preserves_the_pending_input(monkeypatch, asynchronous):
    """A failed recall write leaves both the durable snapshot and projection unchanged."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    accepted = manager.queue_input("waiting", priority=1)
    original = manager.session.serialize()

    def fail_save(_session, **_options):
        """Simulate a durable store refusing the recall transition."""
        raise OSError("disk full")

    monkeypatch.setattr(store, "save", fail_save)

    if asynchronous:
        with pytest.raises(OSError, match="disk full"):
            asyncio.run(manager.recall_input_async(accepted.input_id))
    else:
        with pytest.raises(OSError, match="disk full"):
            manager.recall_input(accepted.input_id)

    assert manager.session.serialize() == original


def test_manager_rewind_commits_and_replays_only_the_retained_turn():
    """Replaying a rewound session shows the retained exchange and a recall marker."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    session_id = manager.session.id
    manager.add_user_message("earlier prompt")
    manager.add_message(Message(role="assistant", content="earlier answer"))
    manager.add_user_message("recalled prompt")
    recalled_id, _ = manager.session.latest_user_message
    manager.add_message(Message(role="assistant", content="recalled answer"))
    manager.add_user_message("later prompt")
    manager.add_message(Message(role="assistant", content="later answer"))

    assert asyncio.run(
        manager.rewind_user_message_async(session_id, message_event_id=recalled_id),
    ) == ("recalled prompt", None)

    restored = SessionManager(session=session_id, session_store=store)
    output = response_interaction()
    restored.replay(interaction=output)
    output.user.assert_called_once_with("earlier prompt")
    output.answer.assert_called_once_with("earlier answer")
    output.info.assert_called_once_with("A user message was recalled.")
    assert restored.session.serialize() == manager.session.serialize()


def test_manager_edit_fences_the_session_and_saves_the_original_queue_position():
    """Only the selected session receives a submitted edit to its queued message."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    session_id = manager.session.id
    queued = manager.queue_input("original", priority=0)

    with pytest.raises(ValueError, match="active session changed"):
        asyncio.run(manager.edit_waiting_input_async("other", queued.input_id, "edited"))
    assert store.load(session_id).pending_inputs == (queued,)

    asyncio.run(manager.edit_waiting_input_async(session_id, queued.input_id, "edited"))

    assert store.load(session_id).pending_inputs == (
        queued.model_copy(update={"content": "edited", "bypass_commands": True}),
    )


@pytest.mark.parametrize("write_fails", [False, True])
def test_manager_saves_the_rewind_and_edited_admission_together(monkeypatch, write_fails):
    """The prior turn and its replacement change together in one persisted revision."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    manager.add_user_message("original")
    manager.add_message(Message(role="assistant", content="original reply"))
    session_id = manager.session.id
    event_id, _ = manager.session.latest_user_message
    previous = store.load(session_id)
    options = {"message_event_id": event_id, "replacement": ("edited", -1)}
    if write_fails:
        monkeypatch.setattr(store, "save", Mock(side_effect=OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            asyncio.run(manager.rewind_user_message_async(session_id, **options))
        assert store.load(session_id) == manager.session == previous
    else:
        original, accepted = asyncio.run(manager.rewind_user_message_async(session_id, **options))
        restored = store.load(session_id)
        assert original == "original"
        assert restored.revision == previous.revision + 1
        assert restored.messages == []
        assert restored.pending_inputs == (accepted,)
        assert accepted.content == "edited" and accepted.bypass_commands


def test_manager_rewind_fences_session_selection_and_preserves_history_on_failure(monkeypatch):
    """A stale recall request or rejected write leaves the original snapshot intact."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    assert asyncio.run(manager.rewind_user_message_async(manager.session.id)) is None
    manager.add_user_message("keep this prompt")
    session_id = manager.session.id
    event_id, _ = manager.session.latest_user_message
    original = manager.session.serialize()

    with pytest.raises(ValueError, match="active session changed"):
        asyncio.run(manager.rewind_user_message_async("other-session", message_event_id=event_id))

    monkeypatch.setattr(store, "save", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        asyncio.run(manager.rewind_user_message_async(session_id, message_event_id=event_id))

    assert manager.session.serialize() == store.load(session_id).serialize() == original


def test_sqlite_input_acknowledgement_and_consumption_survive_restarts(tmp_path):
    """SQLite reloads accepted input until one atomic canonical message consumes it."""
    path = tmp_path / "sessions.sqlite3"
    workspace_id = "workspace"
    manager = SessionManager(
        session_store=SQLiteSessionStore(path, workspace_id=workspace_id),
        workspace_id=workspace_id,
    )
    session_id = manager.session.id

    async def exercise_restart_boundaries():
        """Reload after admission and delivery before consuming the durable input."""
        accepted = await manager.queue_input_async(
            "review this",
            priority=1,
            bypass_commands=True,
        )
        after_acceptance = SessionManager(
            session=session_id,
            session_store=SQLiteSessionStore(path, workspace_id=workspace_id),
            workspace_id=workspace_id,
        )
        assert [event.input_id for event in after_acceptance.session.pending_inputs] == [
            accepted.input_id,
        ]

        await after_acceptance.mark_input_delivered_async(accepted.input_id)
        after_delivery = SessionManager(
            session=session_id,
            session_store=SQLiteSessionStore(path, workspace_id=workspace_id),
            workspace_id=workspace_id,
        )
        assert [event.input_id for event in after_delivery.session.pending_inputs] == [
            accepted.input_id,
        ]
        assert after_delivery.session.events[-1].type == "input_delivered"

        await after_delivery.add_user_message_async("review this", input_id=accepted.input_id)
        with pytest.raises(ValueError, match="not pending"):
            await after_delivery.add_user_message_async("review this", input_id=accepted.input_id)

    asyncio.run(exercise_restart_boundaries())

    restored = SessionManager(
        session=session_id,
        session_store=SQLiteSessionStore(path, workspace_id=workspace_id),
        workspace_id=workspace_id,
    )
    user_messages = [
        message
        for message in restored.messages
        if isinstance(message, Message) and message.role == "user"
    ]
    consumed = [event for event in restored.session.events if event.type == "input_consumed"]

    assert restored.session.pending_inputs == ()
    assert [message.content for message in user_messages] == ["review this"]
    assert len(consumed) == 1
    assert consumed[0].item_index == 0


def test_sqlite_recalled_input_stays_closed_after_restart(tmp_path):
    """SQLite does not restore an input whose text was returned to the editor."""
    path = tmp_path / "sessions.sqlite3"
    workspace_id = "workspace"
    store = SQLiteSessionStore(path, workspace_id=workspace_id)
    manager = SessionManager(session_store=store, workspace_id=workspace_id)

    async def recall_input():
        """Persist one input and close it through the async session boundary."""
        accepted = await manager.queue_input_async(
            "edit this",
            priority=1,
            bypass_commands=True,
        )
        await manager.recall_input_async(accepted.input_id)
        return accepted.input_id

    input_id = asyncio.run(recall_input())
    restored = SessionManager(
        session=manager.session.id,
        session_store=SQLiteSessionStore(path, workspace_id=workspace_id),
        workspace_id=workspace_id,
    )

    assert restored.session.pending_inputs == ()
    assert any(
        event.type == "input_recalled" and event.input_id == input_id
        for event in restored.session.events
    )


def test_sqlite_uncertain_tool_execution_requires_recovery_after_restart(tmp_path):
    """An interrupted SQLite tool intent reloads as uncertain work requiring resolution."""
    path = tmp_path / "sessions.sqlite3"
    workspace_id = "workspace"
    manager = SessionManager(
        session_store=SQLiteSessionStore(path, workspace_id=workspace_id),
        workspace_id=workspace_id,
    )
    call = ToolCall(call_id="uncertain-call", name="write_file", arguments="{}")

    async def persist_uncertain_effect():
        """Persist the model call and execution intent before the simulated crash."""
        run = await manager.begin_run_async()
        await manager.add_response_async(
            Response(answer="", reasoning="", tool_calls=(call,), items=(call,)),
        )
        await manager.add_tool_call_event_async(call.call_id)
        await manager.record_tool_execution_started_async(call.call_id)
        return run.run_id

    run_id = asyncio.run(persist_uncertain_effect())

    restored = SessionManager(
        session=manager.session.id,
        session_store=SQLiteSessionStore(path, workspace_id=workspace_id),
        workspace_id=workspace_id,
    )
    recovery = restored.recovery_state

    assert recovery is not None
    assert recovery.action == "resolve_uncertain_tools"
    assert restored.session.active_run_id == run_id
    assert [(pending.call.call_id, pending.status) for pending in recovery.pending_calls] == [
        (call.call_id, "outcome_unknown"),
    ]


def test_sqlite_interaction_restart_revokes_pending_request_durably(tmp_path):
    """Restart revokes a pending interaction durably and leaves session chronology intact."""
    path = tmp_path / "sessions.sqlite3"
    workspace_id = "workspace"
    store = SQLiteSessionStore(path, workspace_id=workspace_id)
    manager = SessionManager(
        session_store=store,
        workspace_id=workspace_id,
    )

    async def request_confirmation():
        """Persist a confirmation tied to the active run and operation."""
        run = await manager.begin_run_async()
        before = store.list()
        await manager.record_interaction_requested_async(
            "confirmation-request",
            kind="confirm",
            session_id=manager.session.id,
            run_id=run.run_id,
            operation_id="write-operation",
        )
        assert store.list() == before
        return before

    before = asyncio.run(request_confirmation())
    session_id = manager.session.id
    restored = SessionManager(
        session=session_id,
        session_store=SQLiteSessionStore(path, workspace_id=workspace_id),
        workspace_id=workspace_id,
    )
    settled = [
        event
        for event in restored.session.events
        if event.type == "interaction_settled" and event.request_id == "confirmation-request"
    ]

    assert restored.session.pending_interactions == ()
    assert len(settled) == 1
    assert settled[0].outcome == "revoked"
    assert store.list() == before

    reopened = SessionManager(
        session=session_id,
        session_store=SQLiteSessionStore(path, workspace_id=workspace_id),
        workspace_id=workspace_id,
    )
    assert reopened.session.pending_interactions == ()
    assert [
        event
        for event in reopened.session.events
        if event.type == "interaction_settled" and event.request_id == "confirmation-request"
    ] == settled

    async def decline_recovery():
        """Journal a declined recovery confirmation without recording new work."""
        await reopened.record_interaction_requested_async(
            "recovery-prompt",
            kind="confirm",
            session_id=session_id,
            run_id=reopened.session.active_run_id,
            operation_id=None,
        )
        await reopened.record_interaction_settled_async("recovery-prompt", "answered", "No")

    asyncio.run(decline_recovery())

    assert store.list() == before
    assert store.load(session_id).events[-1].selection == "No"


@pytest.mark.parametrize("supplied_session", [False, True])
def test_loading_an_owned_session_preserves_live_interactions(tmp_path, supplied_session):
    """Rejected loaders cannot revoke or mutate an owner's live pending confirmation."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    manager = SessionManager(session_store=store)
    contender = SessionManager(session_store=store)
    _ = contender.temporary_directory
    previous = contender.session
    with manager.execution():
        asyncio.run(
            manager.record_interaction_requested_async(
                "live-confirmation",
                kind="confirm",
                session_id=None,
                run_id=None,
                operation_id=None,
            ),
        )
        snapshot = store.load(manager.session.id).serialize()
        target = manager.session if supplied_session else manager.session.id
        with pytest.raises(SessionExecutionConflictError):
            contender.load_session(target)
        assert contender.session is previous
        assert store.load(manager.session.id).serialize() == snapshot
        assert manager.session.pending_interactions[0].request_id == "live-confirmation"
        asyncio.run(manager.record_interaction_settled_async("live-confirmation", "answered"))
    assert store.load(manager.session.id).pending_interactions == ()
    assert manager.session.events[-1].outcome == "answered"


def test_interaction_recovery_reloads_after_acquiring_ownership(tmp_path, monkeypatch):
    """Recovery keeps a confirmation already answered before ownership was acquired."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    manager = SessionManager(session_store=store)
    asyncio.run(
        manager.record_interaction_requested_async(
            "confirmation",
            kind="confirm",
            session_id=None,
            run_id=None,
            operation_id=None,
        ),
    )
    load = store.load

    def load_before_settlement(session_id):
        """Return an earlier snapshot while the prior owner commits its final answer."""
        snapshot = load(session_id)
        asyncio.run(manager.record_interaction_settled_async("confirmation", "answered"))
        monkeypatch.setattr(store, "load", load)
        return snapshot

    contender = SessionManager(session_store=store)
    _ = contender.temporary_directory
    monkeypatch.setattr(store, "load", load_before_settlement)
    contender.load_session(manager.session.id)

    assert contender.session.pending_interactions == ()
    assert contender.session.events[-1].outcome == "answered"
    assert contender.session.revision == manager.session.revision
    assert contender.temporary_directory.get() == manager.temporary_directory.get()


@pytest.mark.parametrize("error", [OSError("disk full"), BlockingIOError("snapshot busy")])
def test_failed_interaction_recovery_preserves_state_and_releases_ownership(tmp_path, error):
    """Persistence failures retain pending requests and release the lease for a later recovery."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    manager = SessionManager(session_store=store)
    asyncio.run(
        manager.record_interaction_requested_async(
            "confirmation",
            kind="confirm",
            session_id=None,
            run_id=None,
            operation_id=None,
        ),
    )
    snapshot = store.load(manager.session.id).serialize()
    with patch.object(store, "save", side_effect=error), pytest.raises(type(error)) as failure:
        SessionManager(session=manager.session.id, session_store=store)
    assert failure.value is error
    assert store.load(manager.session.id).serialize() == snapshot
    restored = SessionManager(session=manager.session.id, session_store=store)
    assert restored.session.pending_interactions == ()
    assert restored.session.events[-1].outcome == "revoked"


def test_sqlite_input_write_failure_is_not_acknowledged_or_published(tmp_path):
    """A failed SQLite snapshot leaves the prior durable session and admission unchanged."""
    path = tmp_path / "sessions.sqlite3"
    workspace_id = "workspace"
    store = SQLiteSessionStore(path, workspace_id=workspace_id)
    manager = SessionManager(session_store=store, workspace_id=workspace_id)
    manager.add_user_message("already committed")
    session_id = manager.session.id

    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            """
            CREATE TRIGGER reject_session_update BEFORE UPDATE ON sessions
            BEGIN
                SELECT RAISE(ABORT, 'injected snapshot failure');
            END
            """,
        )

    async def fail_to_admit():
        """Reject async admission when SQLite aborts the owning snapshot transaction."""
        with pytest.raises(sqlite3.IntegrityError, match="injected snapshot failure"):
            await manager.queue_input_async("not accepted", priority=1)

    asyncio.run(fail_to_admit())

    restored = SessionManager(
        session=session_id,
        session_store=SQLiteSessionStore(path, workspace_id=workspace_id),
        workspace_id=workspace_id,
    )

    assert manager.session.pending_inputs == ()
    assert restored.session.pending_inputs == ()
    assert [message.content for message in restored.messages if isinstance(message, Message)] == [
        "already committed",
    ]


def test_async_input_transitions_correlate_runs_and_revoke_stale_interactions():
    """Async durability preserves run identity and revokes an unanswered request on reload."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    started_at = datetime(2026, 10, 21, tzinfo=UTC)
    metrics = RunMetrics(
        active_duration_seconds=0,
        model_duration_seconds=0,
        tool_duration_seconds=0,
        message_count=0,
        item_count=0,
    )
    queued_ids = []

    async def persist() -> None:
        """Persist run, queued input, and interaction state through async APIs."""
        run = await manager.begin_run_async()
        queued = await manager.queue_input_async("follow up", priority=1)
        queued_ids.append(queued.input_id)
        await manager.mark_input_delivered_async(queued.input_id)
        rejected = await manager.queue_input_async("declined", priority=2)
        await manager.reject_input_async(rejected.input_id)
        await manager.record_interaction_requested_async(
            "request-1",
            kind="confirm",
            session_id=manager.session.id,
            run_id=run.run_id,
            operation_id="operation-1",
        )

    asyncio.run(persist())

    assert manager.session.active_run_id is not None
    assert manager.session.pending_inputs[0].content == "follow up"
    assert manager.session.pending_interactions[0].operation_id == "operation-1"

    asyncio.run(manager.record_run_async("completed", started_at, metrics))
    completed = store.load(manager.session.id)
    assert completed.active_run_id is None
    assert completed.events[-1].run_id == manager.session.events[0].run_id

    restored = SessionManager(session=manager.session.id, session_store=store)
    assert restored.session.pending_interactions == ()
    assert restored.session.events[-1].outcome == "revoked"
    asyncio.run(restored.add_user_message_async("follow up", input_id=queued_ids[0]))
    assert restored.session.pending_inputs == ()


def test_input_commit_failure_never_publishes_an_accepted_input():
    """A failed snapshot write leaves the in-memory admission state unchanged."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    with (
        patch.object(store, "save", side_effect=OSError("store unavailable")),
        pytest.raises(OSError, match="store unavailable"),
    ):
        manager.queue_input("not accepted", priority=1)

    assert manager.session.pending_inputs == ()
    assert store.list() == []


def test_async_input_commit_failure_does_not_acknowledge_the_input():
    """Async snapshot failure leaves no pending record that could be mistaken for acceptance."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)

    async def fail_to_persist() -> None:
        """Reject async admission when the session store cannot save."""
        with (
            patch.object(store, "save", side_effect=OSError("store unavailable")),
            pytest.raises(OSError, match="store unavailable"),
        ):
            await manager.queue_input_async("not accepted", priority=1)

    asyncio.run(fail_to_persist())

    assert manager.session.pending_inputs == ()
    assert store.list() == []


def test_manager_replays_durable_runtime_lifecycle_without_rendering_it():
    """Lifecycle records stay invisible during session history replay."""
    interaction = MagicMock(spec=Interaction)
    manager = SessionManager(interaction=interaction, session_store=MemorySessionStore())
    accepted = manager.queue_input("visible user text", priority=1)
    manager.mark_input_delivered(accepted.input_id)
    manager.add_user_message("visible user text", input_id=accepted.input_id)
    rejected = manager.queue_input("rejected text", priority=1)
    manager.reject_input(rejected.input_id)
    run = manager.begin_run()
    asyncio.run(
        manager.record_interaction_requested_async(
            "request-id",
            kind="confirm",
            session_id=manager.session.id,
            run_id=run.run_id,
            operation_id="operation-id",
        ),
    )
    asyncio.run(manager.record_interaction_settled_async("request-id", "answered"))

    manager.replay()

    interaction.method_calls.clear()
    manager.replay(interaction=interaction)
    assert interaction.method_calls == [call.user("visible user text")]


def test_manager_lifecycle_api_rejects_duplicate_runs_and_non_text_inputs():
    """Run ownership and message typing are enforced by both persistence APIs."""
    manager = SessionManager(session_store=MemorySessionStore())
    manager.begin_run()
    with pytest.raises(RuntimeError, match="already active"):
        manager.begin_run()
    with pytest.raises(TypeError, match="must be text"):
        manager.queue_input(None, priority=1)

    async def scenario():
        """Verify async paths enforce the same active run and input contracts."""
        with pytest.raises(RuntimeError, match="already active"):
            await manager.begin_run_async()
        with pytest.raises(TypeError, match="must be text"):
            await manager.queue_input_async(None, priority=1)

    asyncio.run(scenario())


def test_manager_sync_input_rejection_closes_pending_admission():
    """Synchronous queue backpressure is durably recorded as an input rejection."""
    manager = SessionManager(session_store=MemorySessionStore())
    accepted = manager.queue_input("cannot enqueue", priority=1)

    manager.reject_input(accepted.input_id)

    assert manager.session.pending_inputs == ()
    assert manager.session.events[-1].type == "input_rejected"


def test_load_session_revokes_in_memory_interactions_without_store_write():
    """Loading an unpersisted session revokes stale UI grants in memory."""
    session = Session()
    session.request_interaction(
        InteractionRequestedEvent(
            id="stale-event",
            created_at=datetime(2026, 10, 21, tzinfo=UTC),
            request_id="stale-request",
            session_id=session.id,
            kind="confirm",
        ),
    )
    manager = SessionManager()

    manager.load_session(session)

    assert manager.session.pending_interactions == ()
    assert manager.session.events[-1].type == "interaction_settled"
    assert manager.session.events[-1].outcome == "revoked"


def _model_window_candidate(
    *,
    content=None,
    working_directory="/project",
    skills=(),
    references=(),
    tokens=None,
):
    """Build a captured baseline and matching replacement context for session writes."""
    item = Message(role="user", content="summary")
    baseline = PreparedInstructions(
        content=content or "",
        generation=0,
        working_directory=Path(working_directory),
        active_skills=skills,
        sections=(),
        digest=sha256_digest(content or ""),
    )
    window = ModelWindow(
        id="new-window",
        route="test",
        model="model",
        layout="leading",
        settings=WindowSettings(agent_name="Loop"),
        baseline=baseline,
        tools=(),
        checkpoint_id="captured-checkpoint",
    )
    checkpoint = Compaction(
        id="captured-checkpoint",
        boundary=1,
        created_at=utc_now(),
        model="model",
        context=(item,),
        instructions=InstructionSnapshot(
            working_directory=working_directory,
            content=content,
            digest=baseline.digest,
            active_skills=skills,
            references=references,
        ),
        input_tokens_before=90,
        input_tokens_after=tokens,
    )
    return window, checkpoint


def test_async_compaction_without_token_estimate_preserves_session_usage():
    """The async writer persists the checkpoint and preserves existing usage if absent."""
    session = Session(messages=[Message(role="user", content="question")], tokens=48)
    store = MemorySessionStore()
    manager = SessionManager(session=session, session_store=store)
    skills = (("guide", "/project/.agents/skills/guide"),)
    window, checkpoint = _model_window_candidate(skills=skills)

    asyncio.run(
        manager.commit_model_window_async(session.id, None, None, window, checkpoint=checkpoint),
    )

    stored = store.load(session.id)
    assert stored.tokens == 48
    assert stored.window == window
    assert stored.compactions == [checkpoint]
    assert stored.active_skills == list(skills)


def test_async_tool_result_bounds_large_output_without_a_matching_call():
    """Large async tool results are cached and do not invent completion events."""
    interaction = Mock(spec=Interaction)
    manager = SessionManager(interaction=interaction)
    output = "x" * (MAX_TOOL_RESULT_BYTES + 1)

    asyncio.run(
        manager.add_tool_call_async(
            "unmatched",
            output,
            "/project",
            (),
            succeeded=True,
            duration_seconds=0.1,
        ),
    )

    assert isinstance(manager.messages[-1], ToolResult)
    assert manager.messages[-1].output != output
    assert not any(
        isinstance(event, ToolExecutionCompletedEvent) for event in manager.session.events
    )
    interaction.info.assert_called_once()


def test_async_execution_start_rejects_an_unknown_call_without_persisting():
    """Async effect intent cannot be recorded for a call absent from canonical history."""
    store = Mock(spec=SessionStore)
    manager = SessionManager(session_store=store)

    with pytest.raises(ValueError, match="Unknown tool call 'missing'"):
        asyncio.run(manager.record_tool_execution_started_async("missing"))

    assert manager.session.events == []
    store.save.assert_not_called()


def test_async_authorization_observation_is_persisted_as_a_permission_event():
    """Async authorization events become durable timeline entries on the session owner."""
    manager = SessionManager(session_store=MemorySessionStore())
    operation = Operation(
        tool_id="read",
        action=Action.FILESYSTEM_READ,
        target=FileTarget(path="/project/file.txt"),
    )
    result = AuthorizationResult(
        operations=(operation,),
        policy=PolicyDecision(
            decision=Decision.ASK,
            reason="approval required",
            sources=("default:filesystem.read",),
        ),
        decision=Decision.ALLOW,
        prompted=True,
        reason="approved once",
        source="user",
        approval_choice=ApprovalChoice.ONCE,
    )

    asyncio.run(manager.record_authorization_async(result))

    stored = manager.store.load(manager.session.id)
    assert isinstance(stored.events[-1], PermissionEvent)
    assert stored.events[-1].result == result


def test_async_authorization_precedes_a_later_interaction_in_the_timeline():
    """A scheduled authorization records before a subsequently scheduled interaction."""
    store = MemorySessionStore()

    async def run_blocking_async(function, *args):
        """Execute in-memory persistence without leaving the event loop."""
        return function(*args)

    manager = SessionManager(session_store=store, async_blocking_runner=run_blocking_async)
    result = AuthorizationResult(
        operations=(),
        policy=PolicyDecision(decision=Decision.DENY, reason="denied", sources=()),
        decision=Decision.DENY,
        prompted=False,
        reason="denied",
        source="policy",
    )

    async def record_events():
        """Schedule both events in their intended timeline order."""
        authorization = asyncio.create_task(manager.record_authorization_async(result))
        interaction = asyncio.create_task(
            manager.record_interaction_requested_async(
                "confirmation-request",
                kind="confirm",
                session_id=None,
                run_id=None,
                operation_id=None,
            ),
        )
        await asyncio.gather(authorization, interaction)

    asyncio.run(record_events())

    events = store.load(manager.session.id).events
    assert [type(event) for event in events] == [PermissionEvent, InteractionRequestedEvent]
    assert events[0].result == result
    assert events[1].request_id == "confirmation-request"


def test_async_session_commit_finishes_persistence_before_propagating_cancellation():
    """Cancellation waits for the owned write and publishes its committed result."""
    store = MemorySessionStore()
    executor = ThreadPoolExecutor(max_workers=1)
    started = asyncio.Event()
    release = asyncio.Event()
    response = Response(
        answer="committed",
        reasoning="",
        items=(Message(role="assistant", content="committed"),),
    )

    async def run_blocking_async(function, *args):
        """Hold worker admission until the test cancels and releases the operation."""
        if getattr(function, "__name__", "") == "acquire":
            return function(*args)
        started.set()
        await release.wait()
        return await asyncio.get_running_loop().run_in_executor(executor, function, *args)

    manager = SessionManager(
        session_store=store,
        async_blocking_runner=run_blocking_async,
    )
    events: list[ResponsePersisted] = []

    async def cancel_after_admission():
        """Cancel an active commit and wait for its durable result to settle."""
        pending = asyncio.create_task(manager.add_response_async(response))
        await started.wait()
        pending.cancel()
        await deliver_callbacks()
        pending.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await pending

    try:
        with manager.observe_responses(events.append):
            asyncio.run(cancel_after_admission())
    finally:
        executor.shutdown(wait=True)

    assert [message.content for message in manager.messages if isinstance(message, Message)] == [
        "committed",
    ]
    assert store.load(manager.session.id).messages == manager.messages
    assert [event.response for event in events] == [response]


def test_async_session_commit_preserves_cancellation_and_reports_a_save_failure():
    """A failed detached save remains visible on cancellation without publishing its candidate."""
    store = Mock(spec=SessionStore)
    store.save.side_effect = OSError("disk unavailable")
    started = asyncio.Event()
    release = asyncio.Event()

    async def run_blocking_async(function, *args):
        """Hold the detached persistence operation until cancellation is requested."""
        if getattr(function, "__name__", "") == "acquire":
            return function(*args)
        started.set()
        await release.wait()
        return function(*args)

    manager = SessionManager(session_store=store, async_blocking_runner=run_blocking_async)
    active = manager.session

    async def cancel_failed_commit():
        """Cancel a pending save and then let its failure settle."""
        pending = asyncio.create_task(
            manager.add_message_async(Message(role="assistant", content="not committed")),
        )
        await started.wait()
        pending.cancel()
        await deliver_callbacks()
        release.set()
        with pytest.raises(asyncio.CancelledError) as captured:
            await pending
        assert any("OSError" in note for note in captured.value.__notes__)

    asyncio.run(cancel_failed_commit())

    assert manager.session is active
    assert manager.messages == []
    assert active.revision == 0


@pytest.mark.parametrize("cancelled", [False, True])
def test_async_session_commit_does_not_publish_over_a_replacement_session(cancelled):
    """A late detached snapshot cannot mutate a newly selected active session."""
    store = MemorySessionStore()
    started = asyncio.Event()
    release = asyncio.Event()

    async def run_blocking_async(function, *args):
        """Delay storage until the active session changes."""
        if getattr(function, "__name__", "") == "acquire":
            return function(*args)
        started.set()
        await release.wait()
        return function(*args)

    manager = SessionManager(session_store=store, async_blocking_runner=run_blocking_async)
    replacement = Session(name="Replacement", name_source="user")

    async def replace_while_saving():
        """Replace active state before allowing the detached save to finish."""
        pending = asyncio.create_task(
            manager.add_message_async(Message(role="assistant", content="late")),
        )
        await started.wait()
        manager.load_session(replacement)
        if cancelled:
            pending.cancel()
            await deliver_callbacks()
        release.set()
        with pytest.raises(asyncio.CancelledError if cancelled else RuntimeError):
            await pending

    asyncio.run(replace_while_saving())

    assert manager.session is replacement
    assert manager.messages == []


def test_manager_does_not_commit_when_reference_cache_activation_fails():
    """A cache failure leaves both the active session and durable store unchanged."""
    store = Mock(spec=SessionStore)
    manager = SessionManager(session_store=store)
    reference = ContextReference(
        kind="file",
        path="app.py",
        content="pass\n",
        size_bytes=5,
        included_bytes=5,
        truncated=False,
    )

    with (
        patch("loop.session.session_manager.store_content", side_effect=OSError("cache failed")),
        pytest.raises(OSError, match="cache failed"),
    ):
        manager.add_user_message("Review @app.py", context=(reference,))

    assert manager.messages == []
    store.save.assert_not_called()


def test_manager_rejects_mismatched_reference_before_overwriting_its_cache():
    """Rejected reference bytes leave an existing immutable cache entry untouched."""
    trusted = b"trusted"
    handle, version = content_identity(trusted)
    store_content(trusted, "mentioned file source.txt", handle=handle)
    store = Mock(spec=SessionStore)
    manager = SessionManager(session_store=store)
    reference = ContextReference(
        kind="file",
        path="source.txt",
        content="changed",
        size_bytes=len(trusted),
        included_bytes=len(trusted),
        truncated=False,
        handle=handle,
        version=version,
    )

    with pytest.raises(ValueError, match="integrity validation"):
        manager.add_user_message("Review @source.txt", context=(reference,))

    assert cached_path(handle)[0].read_bytes() == trusted
    assert manager.messages == []
    store.save.assert_not_called()


def test_manager_rejects_a_handle_rebound_to_different_content_before_cache_activation():
    """A duplicate capability cannot overwrite another reference's cached content."""
    store = Mock(spec=SessionStore)
    manager = SessionManager(session_store=store)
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

    with pytest.raises(ValueError, match="reuses an artifact handle"):
        manager.add_user_message("Review", context=(first, second))

    assert manager.messages == []
    store.save.assert_not_called()


def test_manager_generates_names_regardless_of_the_current_name_source():
    """A completed exchange may replace both provisional and user-controlled names."""
    interaction = Mock(spec=Interaction)
    store = Mock(spec=SessionStore)
    generator = Mock()
    generator.generate.return_value = "Review application architecture"
    session = Session()
    manager = SessionManager(interaction=interaction, session=session, session_store=store)
    manager.add_user_message("Please review this app")
    manager.add_message(Message(role="assistant", content="The architecture is sound."))

    manager.generate_session_name(generator)

    assert session.name == "Review application architecture"
    assert session.name_source == "generated"
    generator.generate.assert_called_once_with(
        "Please review this app",
        "The architecture is sound.",
        None,
        automatic=False,
    )
    manager.rename_session("My review")
    manager.generate_session_name(generator)
    assert session.name == "Review application architecture"
    assert session.name_source == "generated"
    assert generator.generate.call_count == 2
    assert store.save.call_count == 5
    assert interaction.info.call_args_list == [
        call("Generating a session name..."),
        call("Session name: Review application architecture"),
        call("Generating a session name..."),
        call("Session name: Review application architecture"),
    ]


def test_manager_captures_first_usable_exchange_only_for_provisional_names():
    """Automatic title context skips blank assistant text and user-named sessions."""
    manager = SessionManager(session=Session(model="model-a"))
    manager.add_user_message("Question")
    manager.add_message(Message(role="assistant", content="  "))
    manager.add_message(Message(role="assistant", content="Answer"))

    context = manager.session_name_context()

    assert context is not None
    assert isinstance(context, SessionNameContext)
    assert context.session_id == manager.session.id
    assert context.user_message == "Question"
    assert context.assistant_message == "Answer"
    assert context.model == "model-a"
    manager.rename_session("Chosen title")
    assert manager.session_name_context() is None


def test_sync_automatic_name_ignores_stale_context_and_session_switches():
    """A captured automatic title cannot apply after a session switch."""
    interaction = Mock(spec=Interaction)
    original = Session()
    other = Session(id="other", name="Other", name_source="user")
    manager = SessionManager(interaction=interaction, session=original)
    manager.add_user_message("Question")
    manager.add_message(Message(role="assistant", content="Answer"))
    context = manager.session_name_context()
    manager.load_session(other)
    generator = Mock()

    manager.generate_session_name(generator, context=context)

    generator.generate.assert_not_called()
    manager.load_session(original)

    def switch_during_generation(*_args, **_kwargs):
        """Switch sessions before returning a generated title."""
        manager.load_session(other)
        return "Stale title"

    generator.generate.side_effect = switch_during_generation
    manager.generate_session_name(generator, context=context)

    assert manager.session is other
    assert other.name == "Other"
    assert other.name_source == "user"
    assert interaction.info.call_args_list == [
        call("Generating a session name..."),
        call("Generating a session name..."),
    ]


def test_async_automatic_name_does_not_overwrite_a_user_rename():
    """A generated title cannot replace a user rename made while generation is pending."""
    started = asyncio.Event()
    release = asyncio.Event()
    manager = SessionManager(session_store=MemorySessionStore())
    manager.add_user_message("Question")
    manager.add_message(Message(role="assistant", content="Answer"))
    context = manager.session_name_context()

    async def generate_async(*_args, **_kwargs):
        """Wait until the test makes the active title user-controlled."""
        started.set()
        await release.wait()
        return "Generated title"

    async def scenario():
        """Rename while generation is suspended, then verify its stale result is ignored."""
        task = asyncio.create_task(
            manager.generate_session_name_async(
                SimpleNamespace(generate_async=generate_async),
                context=context,
            ),
        )
        await started.wait()
        manager.rename_session("User title")
        release.set()
        await task

    asyncio.run(scenario())

    assert manager.session.name == "User title"
    assert manager.session.name_source == "user"


def test_async_automatic_name_does_not_cross_a_session_switch():
    """A stale generated title never writes to the replacement session."""
    started = asyncio.Event()
    release = asyncio.Event()
    calls = []
    original = Session()
    manager = SessionManager(session=original, session_store=MemorySessionStore())
    other = Session(
        id="other",
        name="Other",
        name_source="user",
        messages=[Message(role="user", content="Review previous work")],
    )
    manager.store.save(other)
    manager.add_user_message("Question")
    manager.add_message(Message(role="assistant", content="Answer"))
    context = manager.session_name_context()

    async def generate_async(*_args, **_kwargs):
        """Wait until another session becomes active."""
        calls.append("started")
        started.set()
        await release.wait()
        return "Generated title"

    async def scenario():
        """Switch sessions while title generation is pending."""
        task = asyncio.create_task(
            manager.generate_session_name_async(
                SimpleNamespace(generate_async=generate_async),
                context=context,
            ),
        )
        await started.wait()
        manager.load_session(other.id)
        manager.refresh_model_context("route", ModelAssignment(model="current-model"))
        release.set()
        await task
        await manager.generate_session_name_async(
            SimpleNamespace(generate_async=generate_async),
            context=context,
        )

    asyncio.run(scenario())

    assert original.name_source == "initial"
    assert manager.session.id == other.id
    assert manager.session.model == "current-model"
    assert manager.store.load(other.id) == other
    assert manager.session.revision == other.revision
    assert calls == ["started"]


def test_manager_renames_persisted_sessions_without_switching_the_active_session():
    """Renaming stored sessions preserves the active session unless it is the target."""
    store = MemorySessionStore()
    active = Session(name="Active", name_source="user")
    stored = Session(name="Stored", name_source="user")
    active.add_message(Message(role="user", content="Current question"))
    stored.add_message(Message(role="user", content="Prior question"))
    store.save(active)
    stored_id = store.save(stored)
    manager = SessionManager(session=active, session_store=store)

    manager.rename_persisted_session(stored_id, "Renamed stored")
    manager.rename_persisted_session(active.id, "Renamed active")

    assert manager.session is active
    assert manager.session.name == "Renamed active"
    assert store.load(stored_id).name == "Renamed stored"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_backend_title_request_checks_the_saved_model_route(asynchronous):
    """A restored session's title request requires the same route approval as generation."""
    interaction = Mock(spec=Interaction)
    manager = SessionManager(interaction=interaction)
    manager.add_user_message("Question")
    manager.add_message(Message(role="assistant", content="Answer"))
    window = ModelWindow(
        id="window",
        route="origin",
        model="model",
        layout="leading",
        settings=WindowSettings(agent_name="Loop"),
        baseline=InstructionsManager().prepare(Agent("Loop")),
        tools=(),
    )
    dispatch = ModelDispatch(id="dispatch", window_id=window.id, position=2)
    manager.commit_model_window(manager.session.id, None, None, window, dispatch=dispatch)
    backend = MagicMock(route="replacement")
    generator = BackendSessionNameGenerator(backend)

    if asynchronous:
        asyncio.run(manager.generate_session_name_async(generator))
    else:
        manager.generate_session_name(generator)

    backend.get_response.assert_not_called()
    backend.get_response_async.assert_not_called()
    assert interaction.report.call_args.args[0].code == "agent.route_unavailable"
    assert manager.session.name_source == "initial"


def test_manager_reports_name_generation_failures(monkeypatch):
    """Name generation reports a retryable problem and preserves the current name on failure."""
    interaction = Mock(spec=Interaction)
    generator = Mock()
    error = RuntimeError("Generator is unavailable")
    generator.generate.side_effect = error
    logger = Mock()
    monkeypatch.setattr(session_manager_module, "_LOGGER", logger)
    session = Session()
    manager = SessionManager(interaction=interaction, session=session)
    manager.add_user_message("Please review this app")
    manager.add_message(Message(role="assistant", content="The architecture is sound."))

    manager.generate_session_name(generator)

    problem = interaction.report.call_args.args[0]
    assert problem.code == "session.name_generation_failed"
    assert problem.title == "Could not generate session name"
    assert problem.detail == "Could not generate the session name."
    assert problem.severity == "warning"
    assert problem.retryable is True
    assert problem.operation == "generate_session_name"
    assert session.name == "Please review this app"
    interaction.info.assert_called_once_with("Generating a session name...")
    assert logger.log.call_args.kwargs["extra"]["exception.type"] == "builtins.RuntimeError"
    assert "exc_info" not in logger.log.call_args.kwargs


def test_manager_keeps_provisional_name_without_a_usable_exchange_or_generated_name():
    """Missing exchange text and empty generation results do not cause extra persistence."""
    store = Mock(spec=SessionStore)
    generator = Mock()
    generator.generate.return_value = None
    session = Session(name="Initial", name_source="initial")
    manager = SessionManager(session=session, session_store=store)

    manager.add_user_message("question")
    manager.generate_session_name(generator)
    manager.add_message(Message(role="assistant", content="answer"))
    manager.generate_session_name(generator)

    assert session.name == "Initial"
    generator.generate.assert_called_once_with("question", "answer", None, automatic=False)
    assert store.save.call_count == 2

    empty = SessionManager(
        session=Session(name="Initial", name_source="initial"),
        session_store=store,
    )
    empty.generate_session_name(generator)


def test_manager_generates_session_names_asynchronously_and_keeps_sync_generators_compatible():
    """Async naming persists native results and still accepts existing synchronous generators."""
    interaction = Mock(spec=Interaction)
    store = Mock(spec=SessionStore)
    session = Session(model="model-a")
    manager = SessionManager(interaction=interaction, session=session, session_store=store)
    manager.add_user_message("Question")
    manager.add_message(Message(role="assistant", content="Answer"))
    generator = Mock()
    generator.generate_async = AsyncMock(return_value="Generated title")

    asyncio.run(manager.generate_session_name_async(generator))

    assert session.name == "Generated title"
    assert session.name_source == "generated"
    generator.generate_async.assert_awaited_once_with(
        "Question",
        "Answer",
        "model-a",
        automatic=False,
    )
    generator.generate.assert_not_called()
    interaction.info.assert_has_calls(
        [call("Generating a session name..."), call("Session name: Generated title")],
    )

    fallback_threads = []

    def generate(*_args, **_kwargs):
        """Record the thread used for a legacy blocking generator."""
        fallback_threads.append(get_ident())

    fallback = SimpleNamespace(generate=generate)
    owner = get_ident()
    asyncio.run(manager.generate_session_name_async(fallback))

    assert fallback_threads and fallback_threads[0] != owner
    assert session.name == "Generated title"


def test_async_session_name_generation_reports_legacy_worker_failure(monkeypatch):
    """A synchronous name generator failure is reported after its worker settles."""
    interaction = Mock(spec=Interaction)
    logger = Mock()
    monkeypatch.setattr(session_manager_module, "_LOGGER", logger)
    manager = SessionManager(interaction=interaction)
    manager.add_user_message("Question")
    manager.add_message(Message(role="assistant", content="Answer"))

    def fail_generation(*_args, **_kwargs):
        """Raise a representative legacy generator failure."""
        raise RuntimeError("generator unavailable")

    asyncio.run(manager.generate_session_name_async(SimpleNamespace(generate=fail_generation)))

    problem = interaction.report.call_args.args[0]
    assert problem.code == "session.name_generation_failed"
    assert logger.log.call_args.kwargs["extra"]["exception.type"] == "builtins.RuntimeError"


@pytest.mark.parametrize("worker_fails", [False, True])
def test_async_session_name_generation_settles_legacy_worker_before_cancellation(worker_fails):
    """Cancelling legacy naming waits for the synchronous generator without applying its result."""
    started = asyncio.Event()
    release = asyncio.Event()

    async def run_blocking_async(function, *args):
        """Wait for the test to cancel before completing detached name generation."""
        started.set()
        await release.wait()
        return function(*args)

    manager = SessionManager(async_blocking_runner=run_blocking_async)
    manager.add_user_message("Question")
    manager.add_message(Message(role="assistant", content="Answer"))

    def generate(*_args, **_kwargs):
        """Return a title or fail after the worker is released."""
        if worker_fails:
            raise RuntimeError("generator unavailable")
        return "Generated title"

    generator = SimpleNamespace(generate=generate)

    async def cancel_generation():
        """Cancel naming while its synchronous generator is still owned."""
        pending = asyncio.create_task(manager.generate_session_name_async(generator))
        await started.wait()
        pending.cancel()
        await deliver_callbacks()
        pending.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError) as captured:
            await pending
        if worker_fails:
            assert any("RuntimeError" in note for note in captured.value.__notes__)

    asyncio.run(cancel_generation())

    assert manager.session.name == "Question"
    assert manager.session.name_source == "initial"


def test_manager_async_name_generation_skips_incomplete_exchange_and_reports_failure(monkeypatch):
    """Async naming skips incomplete exchanges and reports generator errors safely."""
    interaction = Mock(spec=Interaction)
    logger = Mock()
    monkeypatch.setattr(session_manager_module, "_LOGGER", logger)
    generator = Mock()
    generator.generate_async = AsyncMock(side_effect=RuntimeError("Backend unavailable"))
    empty = SessionManager(interaction=interaction)

    asyncio.run(empty.generate_session_name_async(generator))

    generator.generate_async.assert_not_awaited()
    interaction.info.assert_has_calls(
        [
            call("Generating a session name..."),
            call("No completed exchange found to generate a session name."),
        ],
    )

    manager = SessionManager(interaction=interaction)
    manager.add_user_message("Question")
    manager.add_message(Message(role="assistant", content="Answer"))
    asyncio.run(manager.generate_session_name_async(generator))

    problem = interaction.report.call_args.args[0]
    assert problem.code == "session.name_generation_failed"
    assert manager.session.name != "Backend unavailable"
    assert logger.log.call_args.kwargs["extra"]["exception.type"] == "builtins.RuntimeError"


def test_manager_starts_a_fresh_unpersisted_session():
    """Starting over drops the prior assignment without creating a stored record."""
    store = Mock(spec=SessionStore)
    manager = SessionManager(
        session=Session(id="old", name="Old", name_source="user", model="original-model"),
        session_store=store,
    )

    manager.new_session()

    assert manager.session.id != "old"
    assert manager.session.messages == []
    assert manager.session.name is None
    assert manager.session.model is None
    store.save.assert_not_called()


def test_manager_adds_a_tool_result_with_its_instruction_state():
    """Tool results and their effective instruction state are persisted together."""
    store = Mock(spec=SessionStore)
    call = ToolCall(call_id="call-id", name="demo", arguments="{}")
    session = Session(messages=[call])
    manager = SessionManager(session=session, session_store=store)
    active_skills = iter([("review", "/skills/review/SKILL.md")])

    manager.add_tool_call(
        "call-id",
        "result",
        "/project",
        active_skills,
        succeeded=True,
        duration_seconds=0.25,
    )

    assert manager.messages == [call, ToolResult(call_id="call-id", output="result")]
    assert session.instruction_working_directory == "/project"
    assert session.active_skills == [("review", "/skills/review/SKILL.md")]
    completed = session.events[-1]
    assert isinstance(completed, ToolExecutionCompletedEvent)
    assert completed.call_id == "call-id"
    assert completed.succeeded is True
    assert completed.duration_seconds == 0.25
    store.save.assert_called_once_with(session, validate=None, preserve_updated_at=False)


def test_manager_records_tool_execution_start_only_for_known_calls():
    """Execution-start checkpoints are durable and reject unknown model requests."""
    store = Mock(spec=SessionStore)
    call = ToolCall(call_id="call", name="demo", arguments="{}")
    session = Session(messages=[call])
    manager = SessionManager(session=session, session_store=store)

    manager.record_tool_execution_started("call")

    assert isinstance(session.events[-1], ToolExecutionStartedEvent)
    assert session.events[-1].call_id == "call"
    store.save.assert_called_once_with(session, validate=None, preserve_updated_at=False)
    with pytest.raises(ValueError, match="Unknown tool call"):
        manager.record_tool_execution_started("missing")


def test_manager_caches_oversized_tool_results_before_persistence():
    """Oversized results persist only bounded previews with resumable artifact handles."""
    store = Mock(spec=SessionStore)
    interaction = Mock(spec=Interaction)
    session = Session()
    manager = SessionManager(interaction=interaction, session=session, session_store=store)

    manager.add_tool_call("large-call", "x" * (20 * 1024 + 1), "/project", [])

    output = manager.messages[0].output
    result = json.loads(output)
    assert len(output.encode("utf-8")) <= 20 * 1024
    assert result["size_bytes"] == 20 * 1024 + 1
    assert result["truncated"] is True
    assert result["handle"]
    assert manager.messages[0].artifacts == (
        ContentArtifact(
            handle=result["handle"],
            source="tool result large-call",
            reloadable=False,
            file_sources=(),
        ),
    )
    interaction.info.assert_called_once()
    store.save.assert_called_once_with(session, validate=None, preserve_updated_at=False)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_manager_keeps_oversized_tool_artifacts_within_the_active_lease(tmp_path, asynchronous):
    """Both result publication paths honor a bound scratch directory."""
    manager = SessionManager()
    directory = Path(manager.temporary_directory)
    args = ("large-call", "x" * (MAX_TOOL_RESULT_BYTES + 1), str(tmp_path), [])

    if asynchronous:
        asyncio.run(manager.add_tool_call_async(*args))
    else:
        manager.add_tool_call(*args)

    handle = manager.messages[0].artifacts[0].handle
    assert cached_owner_allows(handle, directory)
    assert not cached_owner_allows(handle, tmp_path)


@pytest.mark.parametrize("listing", [False, True])
def test_manager_restores_artifact_metadata_from_a_loaded_session(tmp_path, listing):
    """Loading a session restores the reload or listing authority of prior results."""
    handle = uuid4().hex
    source = "tool result list_folder" if listing else "https://my-host.local/source.txt"
    listing_sources = (str(tmp_path),) if listing else ()
    artifact = ContentArtifact(
        handle=handle,
        source=source,
        reloadable=not listing,
        file_sources=() if listing else None,
        listing_sources=listing_sources,
    )
    session = Session(messages=[ToolResult(call_id="call", output="result", artifacts=(artifact,))])

    SessionManager(session=session)

    expected = {"source": source, "reloadable": not listing}
    if listing:
        expected["listing_sources"] = listing_sources
    assert cached_metadata(handle) == expected


def test_manager_restores_digest_backed_mention_content_from_its_store():
    """Loading repairs a missing cache file from its durable store artifact."""
    store = MemorySessionStore()
    session, handle, _version = persist_reference(store, b"snapshot")
    cached_path(handle)[0].unlink()

    SessionManager(session=session, session_store=store).load_session(session)

    assert cached_path(handle)[0].read_text(encoding="utf-8") == "snapshot"


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("kind", ["file", "directory"])
def test_manager_restores_the_original_sources_of_a_mention(tmp_path, cached, kind):
    """Saved provenance is restored with either existing or newly hydrated bytes."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    reference = ContextReference(
        kind=kind,
        path="source.txt",
        file_sources=(str(tmp_path / "source.txt"),),
        content="snapshot",
        size_bytes=8,
        included_bytes=4,
        truncated=True,
    )
    manager.add_user_message("Review @source.txt", context=(reference,))
    [attached] = manager.messages[0].context
    field = "listing_sources" if kind == "directory" else "file_sources"
    assert cached_metadata(attached.handle)[field] == reference.file_sources
    if cached:
        register_cached_metadata(attached.handle, "snapshot", False)
    else:
        cached_path(attached.handle)[0].unlink()

    manager.load_session(manager.session.id)

    assert cached_metadata(attached.handle)[field] == reference.file_sources
    assert cached_path(attached.handle)[0].read_bytes() == b"snapshot"


def test_manager_restores_legacy_snapshot_bytes_with_unknown_source_authority():
    """Existing session previews can hydrate without granting new access to their remainder."""
    store = MemorySessionStore()
    content = b"snapshot"
    handle, version = content_identity(content)
    reference = ContextReference(
        kind="file",
        path="source.txt",
        size_bytes=len(content),
        included_bytes=4,
        truncated=True,
        handle=handle,
        version=version,
    )
    session = Session(
        messages=[Message(role="user", content="Review @source.txt", context=(reference,))],
    )
    store.store_reference(content, handle=handle, digest=version)

    manager = SessionManager(session=session, session_store=store)

    assert manager.model_context[0].context[0].content == "snap"
    assert cached_metadata(handle)["file_sources"] is None


def test_manager_repairs_tampered_cached_mention_content_from_its_store():
    """Loading replaces cached bytes that fail the reference integrity check."""
    store = MemorySessionStore()
    session, handle, _version = persist_reference(store, b"snapshot")
    cached_path(handle)[0].write_bytes(b"tampered")

    SessionManager(session=session, session_store=store).load_session(session)

    assert cached_path(handle)[0].read_bytes() == b"snapshot"


def test_manager_repairs_cached_mention_content_after_a_cache_read_failure():
    """Loading repairs a durable reference when cache verification cannot read its file."""
    store = MemorySessionStore()
    session, handle, _version = persist_reference(store, b"snapshot")

    with patch.object(type(cached_path(handle)[0]), "read_bytes", side_effect=OSError):
        SessionManager(session=session, session_store=store).load_session(session)

    assert cached_path(handle)[0].read_bytes() == b"snapshot"


def test_manager_rejects_missing_durable_content_despite_a_valid_cache():
    """Session activation requires durable content even when a matching cache file remains."""
    content = b"snapshot"
    handle, version = content_identity(content)
    store_content(content, "mentioned file source.txt", handle=handle)
    store = MagicMock(spec=SessionStore)
    store.load_reference.return_value = None
    session = Session(
        messages=[
            Message(
                role="user",
                content="Review @source.txt",
                context=(
                    ContextReference(
                        kind="file",
                        path="source.txt",
                        size_bytes=len(content),
                        included_bytes=0,
                        truncated=True,
                        handle=handle,
                        next_cursor=encode_content_cursor(handle, 0),
                        version=version,
                    ),
                ),
            ),
        ],
    )

    with pytest.raises(ValueError, match="unavailable"):
        SessionManager(session_store=store).load_session(session)


def test_manager_rejects_incomplete_artifact_identity_while_loading():
    """Session activation refuses a reference without both durable identity fields."""
    session = Session(
        messages=[
            Message(
                role="user",
                content="Review @source.txt",
                context=(
                    ContextReference(
                        kind="file",
                        path="source.txt",
                        size_bytes=0,
                        included_bytes=0,
                        truncated=False,
                    ),
                ),
            ),
        ],
    )

    with pytest.raises(ValueError, match="incomplete artifact identity"):
        SessionManager().load_session(session)


def test_manager_stores_and_activates_content_addressed_references():
    """Capturing a reference persists it and makes its immutable bytes immediately readable."""
    store = MemorySessionStore()
    _session, handle, version = persist_reference(store, b"snapshot", "source.txt")

    assert version == f"sha256:{sha256_digest(b'snapshot')}"
    assert handle and handle != version[7:39]
    assert store.load_reference(version) == b"snapshot"
    assert cached_path(handle)[0].read_bytes() == b"snapshot"


def test_manager_does_not_save_current_sessions_while_loading():
    """Loading current snapshots performs no migration save or version scan."""
    session = Session()
    store = Mock(spec=SessionStore)
    store.load.return_value = session

    SessionManager(session_store=store).load_session(session.id)

    store.save.assert_not_called()


def test_manager_persists_contentless_occurrences_and_hydrates_each_version_once():
    """Messages store only artifact metadata while active context supplies one verified payload."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    content = b"shared snapshot"
    handle, version = content_identity(content)
    reference = ContextReference(
        kind="file",
        path="source.txt",
        content=content.decode(),
        size_bytes=len(content),
        included_bytes=len(content),
        truncated=False,
        handle=handle,
        version=version,
        media_type="text/plain",
    )

    manager.add_user_message("Review @source.txt", context=(reference,))
    manager.add_message(Reasoning(content="considering"))
    manager.add_user_message("Revisit @source.txt", context=(reference,))

    persisted = store.load(manager.session.id)
    assert persisted.messages[0].context[0].content == ""
    assert "shared snapshot" not in persisted.serialize()
    first, reasoning, second = manager.model_context
    assert first.context[0].content == "shared snapshot"
    assert first.context[0].included_bytes == len(content)
    assert first.context[0].reused is False
    assert second.context[0].content == ""
    assert second.context[0].included_bytes == len(content)
    assert second.context[0].payload_start_bytes == len(content)
    assert second.context[0].reused is True
    assert reasoning == Reasoning(content="considering")


def test_manager_model_context_rejects_content_without_artifact_identity():
    """Hydration refuses a canonical occurrence without durable artifact identity."""
    manager = SessionManager()
    reference = ContextReference(
        kind="file",
        path="legacy.txt",
        content="legacy",
        size_bytes=6,
        included_bytes=6,
        truncated=False,
        version="a" * 64,
    )
    manager.session.add_message(Message(role="user", content="Review", context=(reference,)))
    with pytest.raises(ValueError, match="artifact handle"):
        _ = manager.model_context


def test_model_context_async_loads_reference_content_in_a_worker(monkeypatch):
    """Async context hydration reads immutable reference data off the owner thread."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    content = b"snapshot"
    handle, version = content_identity(content)
    reference = ContextReference(
        kind="file",
        path="source.txt",
        content="snapshot",
        size_bytes=len(content),
        included_bytes=len(content),
        truncated=False,
        handle=handle,
        version=version,
    )
    manager.add_user_message("Review @source.txt", context=(reference,))
    owner_thread = get_ident()
    load_threads = []
    original_load_reference = store.load_reference

    def track_load_reference(digest):
        load_threads.append(get_ident())
        return original_load_reference(digest)

    monkeypatch.setattr(store, "load_reference", track_load_reference)

    context = asyncio.run(manager.model_context_async())

    assert context[0].context[0].content == "snapshot"
    assert load_threads
    assert owner_thread not in load_threads


def test_manager_hydrates_a_payload_after_an_earlier_metadata_only_occurrence():
    """A lazy occurrence does not suppress a later requested payload of the same version."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    content = b"snapshot"
    handle, version = content_identity(content)
    lazy = ContextReference(
        kind="file",
        path="source.txt",
        content=content.decode(),
        size_bytes=len(content),
        included_bytes=0,
        truncated=True,
        handle=handle,
        next_cursor=encode_content_cursor(handle, 0),
        version=version,
    )
    eager = lazy.model_copy(
        update={"included_bytes": len(content), "truncated": False, "next_cursor": None},
    )
    manager.add_user_message("Note @source.txt", context=(lazy,))
    manager.add_user_message("Read @source.txt", context=(eager,))

    first, second = manager.model_context
    assert first.context[0].content == ""
    assert first.context[0].reused is False
    assert second.context[0].content == "snapshot"
    assert second.context[0].reused is False


def test_manager_hydrates_only_the_unseen_suffix_of_an_overlapping_reference():
    """A larger later prefix supplies only bytes not present in the earlier occurrence."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    content = b"abcdefgh"
    handle, version = content_identity(content)
    first = ContextReference(
        kind="file",
        path="source.txt",
        content=content.decode(),
        size_bytes=len(content),
        included_bytes=4,
        truncated=True,
        handle=handle,
        next_cursor=encode_content_cursor(handle, 4),
        version=version,
    )
    second = first.model_copy(
        update={
            "included_bytes": len(content),
            "truncated": False,
            "next_cursor": None,
        },
    )
    manager.add_user_message("Review @source.txt", context=(first,))
    manager.add_user_message("Read more @source.txt", context=(second,))

    first_message, second_message = manager.model_context
    first_reference = first_message.context[0]
    second_reference = second_message.context[0]
    assert first_reference.content == "abcd"
    assert first_reference.payload_start_bytes == 0
    assert second_reference.content == "efgh"
    assert second_reference.included_bytes == len(content)
    assert second_reference.payload_start_bytes == 4
    assert second_reference.reused is False


@pytest.mark.parametrize("earlier_full", [False, True])
def test_manager_hydrates_and_deduplicates_an_immutable_suffix(earlier_full):
    """A resumed later occurrence reuses the already supplied suffix of the same version."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    content = "αab..cd💡"
    size = len(content.encode())
    prefix_size, tail_start = 4, 6
    small = ContextReference(
        kind="file",
        path="report.txt",
        content=content,
        size_bytes=size,
        included_bytes=prefix_size,
        tail_start_byte=tail_start,
        truncated=True,
    )
    earlier = (
        small.model_copy(
            update={"included_bytes": size, "tail_start_byte": None, "truncated": False},
        )
        if earlier_full
        else small
    )
    manager.add_user_message("First", context=(earlier,))
    manager.add_user_message("Again", context=(small,))
    first, second = manager.model_context
    assert first.context[0].tail_content == (None if earlier_full else "cd💡")
    assert second.context[0].tail_content == ""
    saved = json.loads(manager.session.serialize())["messages"][1]["data"]["context"][0]
    assert saved["tail_start_byte"] == tail_start
    assert "tail_content" not in saved
    assert store.load_reference(second.context[0].version) == content.encode()


def test_manager_rejects_binary_or_invalid_reference_suffixes():
    """Suffix previews only describe disjoint ranges of UTF-8 text snapshots."""
    manager = SessionManager(session_store=MemorySessionStore())
    base = ContextReference(
        kind="file",
        path="report.txt",
        content="prefix💡end",
        size_bytes=13,
        included_bytes=6,
        tail_start_byte=7,
        truncated=True,
    )
    for invalid in (
        base.model_copy(update={"tail_start_byte": 6}),
        base.model_copy(update={"content": base.content.encode()}),
    ):
        with pytest.raises(ValueError, match="invalid tail range"):
            manager.add_user_message("Review", context=(invalid,))
    manager.add_user_message("Review", context=(base,))
    with pytest.raises(ValueError, match="UTF-8 boundary"):
        _ = manager.model_context


def test_manager_normalizes_occurrence_cursors_and_rejects_invalid_metadata():
    """Capture canonicalizes cursors and rejects bad identities, sizes, and UTF-8 boundaries."""
    manager = SessionManager()
    handle, version = content_identity("é")
    base = ContextReference(
        kind="file",
        path="source.txt",
        content="é",
        size_bytes=2,
        included_bytes=1,
        truncated=True,
        handle=handle,
        next_cursor=encode_content_cursor(handle, 1),
        version=version,
    )
    for reference, message in (
        (base.model_copy(update={"version": None}), "provided together"),
        (base.model_copy(update={"size_bytes": 3}), "size"),
        (base.model_copy(update={"included_bytes": 3}), "included bytes"),
        (base.model_copy(update={"truncated": False}), "truncation"),
    ):
        with pytest.raises(ValueError, match=message):
            manager.add_user_message("Review", context=(reference,))

    manager.add_user_message("Review", context=(base,))
    with pytest.raises(ValueError, match="UTF-8 boundary"):
        _ = manager.model_context

    normalized = SessionManager()
    normalized.add_user_message("Review", context=(base.model_copy(update={"next_cursor": None}),))
    assert normalized.messages[0].context[0].next_cursor == encode_content_cursor(handle, 1)


def test_manager_hydrates_binary_reference_payloads_as_bytes():
    """A non-text artifact preserves its exact bytes through active-context hydration."""
    manager = SessionManager(session_store=MemorySessionStore())
    content = b"\xff"
    handle, version = content_identity(content)
    reference = ContextReference(
        kind="file",
        path="binary.bin",
        content=content,
        size_bytes=len(content),
        included_bytes=len(content),
        truncated=False,
        handle=handle,
        version=version,
        media_type="application/octet-stream",
    )

    manager.add_user_message("Review @binary.bin", context=(reference,))

    assert manager.model_context[0].context[0].content == content


def test_manager_model_context_requires_a_complete_artifact_identity():
    """Hydration rejects a handle without its corresponding digest."""
    manager = SessionManager()
    manager.session.add_message(
        Message(
            role="user",
            content="Review",
            context=(
                ContextReference(
                    kind="file",
                    path="source.txt",
                    size_bytes=0,
                    included_bytes=0,
                    truncated=False,
                    handle=uuid4().hex,
                ),
            ),
        ),
    )
    with pytest.raises(ValueError, match="artifact identity"):
        _ = manager.model_context


def test_manager_rejects_noncapability_reference_handles():
    """Hydration and capture reject malformed content-read capabilities."""
    _, version = content_identity("source")
    reference = ContextReference(
        kind="file",
        path="source.txt",
        content="source",
        size_bytes=6,
        included_bytes=6,
        truncated=False,
        handle="invalid",
        version=version,
    )
    manager = SessionManager()
    manager.session.add_message(Message(role="user", content="Review", context=(reference,)))

    with pytest.raises(ValueError, match="invalid artifact handle"):
        _ = manager.model_context
    with pytest.raises(ValueError, match="invalid artifact handle"):
        manager.add_user_message("Review", context=(reference,))


@pytest.mark.parametrize("failure", ["missing", "wrong-size"])
def test_manager_model_context_rejects_unusable_artifacts(failure):
    """Hydration fails closed when durable occurrence content is absent or inconsistent."""
    content = b"snapshot"
    handle, version = content_identity(content)
    store = MagicMock(spec=SessionStore)
    store.load_reference.return_value = None if failure == "missing" else content
    manager = SessionManager(session_store=store)
    manager.session.add_message(
        Message(
            role="user",
            content="Review",
            context=(
                ContextReference(
                    kind="file",
                    path="source.txt",
                    size_bytes=len(content) + (failure == "wrong-size"),
                    included_bytes=len(content),
                    truncated=False,
                    handle=handle,
                    version=version,
                ),
            ),
        ),
    )

    with pytest.raises(ValueError, match="unavailable|integrity validation"):
        _ = manager.model_context


def test_manager_rejects_a_restored_reference_with_the_wrong_digest():
    """Session loading refuses durable reference bytes that do not match their manifest."""
    handle = "0123456789abcdef0123456789abcdef"
    store = MagicMock(spec=SessionStore)
    store.load_reference.return_value = b"tampered"
    session = Session(
        messages=[
            Message(
                role="user",
                content="Review @source.txt",
                context=(
                    ContextReference(
                        kind="file",
                        path="source.txt",
                        content="",
                        size_bytes=8,
                        included_bytes=0,
                        truncated=True,
                        handle=handle,
                        version=f"sha256:{'0' * 64}",
                    ),
                ),
            ),
        ],
    )

    with pytest.raises(ValueError, match="integrity validation"):
        SessionManager(session_store=store).load_session(session)


def test_manager_preserves_the_active_session_when_reference_restoration_fails():
    """A failed candidate load leaves the previously active session available."""
    handle = "0123456789abcdef0123456789abcdef"
    store = MagicMock(spec=SessionStore)
    store.load_reference.return_value = b"tampered"
    active = Session(messages=[Message(role="user", content="continue current work")])
    candidate = Session(
        messages=[
            Message(
                role="user",
                content="Review @source.txt",
                context=(
                    ContextReference(
                        kind="file",
                        path="source.txt",
                        size_bytes=8,
                        included_bytes=0,
                        truncated=True,
                        handle=handle,
                        version=f"sha256:{'0' * 64}",
                    ),
                ),
            ),
        ],
    )
    manager = SessionManager(session=active, session_store=store)

    with pytest.raises(ValueError, match="integrity validation"):
        manager.load_session(candidate)

    assert manager.session is active
    assert manager.messages == [Message(role="user", content="continue current work")]


def test_manager_rejects_a_restored_reference_with_an_invalid_store_digest():
    """Session loading verifies the durable digest, independent of the session manifest."""
    handle = "0123456789abcdef0123456789abcdef"
    content = b"snapshot"
    store = MagicMock(spec=SessionStore)
    store.load_reference.return_value = b"tampered"
    session = Session(
        messages=[
            Message(
                role="user",
                content="Review @source.txt",
                context=(
                    ContextReference(
                        kind="file",
                        path="source.txt",
                        content="",
                        size_bytes=len(content),
                        included_bytes=0,
                        truncated=True,
                        handle=handle,
                        version=f"sha256:{sha256_digest(content)}",
                    ),
                ),
            ),
        ],
    )

    with pytest.raises(ValueError, match="integrity validation"):
        SessionManager(session_store=store).load_session(session)


def test_manager_ignores_unregistered_handles_in_tool_output():
    """Untrusted output cannot invent session artifact metadata without registration."""
    manager = SessionManager()

    manager.add_tool_call(
        "call",
        json.dumps({"handle": uuid4().hex, "source": "private"}),
        "/project",
        [],
    )

    assert manager.messages[0].artifacts == ()


@pytest.mark.parametrize("failure", ["wrong-session", "store"])
def test_manager_keeps_model_settings_on_failed_session_save(failure):
    """A stale selection or failed store write leaves the previous session settings active."""
    previous = ModelPreference(model="model", reasoning_effort="low")
    session = Session(
        messages=[Message(role="user", content="History")],
        model_preference=previous,
    )
    store = Mock(spec=SessionStore)
    store.save.side_effect = OSError("private database path")
    manager = SessionManager(session=session, session_store=store)
    session_id = session.id if failure == "store" else "different"
    requested = ModelPreference(model="replacement", reasoning_effort="high")

    with pytest.raises(ProblemException) as error:
        manager.save_model_preference(session_id, requested)

    assert error.value.problem.code == "session.model_preference_save_failed"
    assert "private database path" not in error.value.problem.detail
    assert manager.session.model_preference == previous
    assert store.save.call_count == int(failure == "store")


def test_manager_saves_an_explicit_provider_default_once():
    """A saved default is restored independently of model history and repeated edits."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    manager.add_user_message("History")
    session_id = manager.session.id
    preference = ModelPreference(model="next-model")

    manager.save_model_preference(session_id, preference)
    saved = store.load(session_id)
    manager.save_model_preference(session_id, preference)

    assert saved.model_preference == preference
    assert saved.model is None
    assert store.load(session_id).revision == saved.revision


@pytest.mark.parametrize("with_history", [False, True])
def test_manager_retains_explicit_instruction_state_until_the_next_request(with_history):
    """Skill changes join existing history immediately or the first snapshot of a fresh session."""
    store = MemorySessionStore()
    session = Session()
    manager = SessionManager(session=session, session_store=store)
    active_skills = iter([("review", "/skills/review/SKILL.md")])
    if with_history:
        manager.add_user_message("First question")

    manager.update_instruction_state("/project", active_skills)

    assert session.instruction_working_directory == "/project"
    assert session.active_skills == [("review", "/skills/review/SKILL.md")]
    if not with_history:
        assert store.list() == []
        manager.add_user_message("First question")
    assert store.load(session.id).active_skills == session.active_skills


def test_manager_adds_a_response_without_reconciling_model_assignment():
    """Adding a response persists its items without independently managing the model."""
    store = Mock(spec=SessionStore)
    session = Session()
    manager = SessionManager(session=session, session_store=store)
    answer = Message(role="assistant", content="done")
    response = Response(answer="done", reasoning="", items=(answer,), model="model-b")

    manager.add_response(response)

    assert manager.messages == [answer]
    assert manager.model is None
    store.save.assert_called_once_with(session, validate=None, preserve_updated_at=False)


def test_manager_exposes_durable_assignment_metadata():
    """Session usage and last-used assignment metadata remain available."""
    session = Session(tokens=17)
    manager = SessionManager(session=session)

    manager.assignment = ModelAssignment(model="selected-model", context_window=128000)

    assert manager.assignment == ModelAssignment(model="selected-model", context_window=128000)
    assert manager.model == "selected-model"
    assert manager.tokens == 17
    assert manager.context_window == 128000


def test_manager_exposes_context_metadata_and_validates_window_selection():
    """Session usage, model, and context-window metadata remain available and validated."""
    session = Session(tokens=17)
    manager = SessionManager(session=session)

    manager.model = "selected-model"
    manager.context_window = 128000

    assert manager.model == "selected-model"
    assert manager.tokens == 17
    assert manager.context_window == 128000
    with pytest.raises(ValueError, match="must be positive"):
        manager.context_window = 0


def test_manager_refreshes_the_original_capacity_after_an_unanswered_switch():
    """Use live capacity when returning to the last model that completed a request."""
    window, checkpoint = _model_window_candidate()
    original = window.model_copy(
        update={"id": "original-window", "route": "original", "checkpoint_id": None},
    )
    manager = SessionManager(
        session=Session(
            messages=[Message(role="user", content="question")],
            windows=[original],
            model=original.model,
            context_window=32768,
        ),
    )
    manager.commit_model_window(
        manager.session.id,
        original.id,
        None,
        window,
        checkpoint=checkpoint,
    )

    assert manager.model_context_window(window, selected_capacity=16384) == 16384
    assert manager.context_window == 32768
    manager.refresh_model_context(
        original.route,
        ModelAssignment(model=original.model, context_window=8192),
    )
    assert manager.model_context_window(original, selected_capacity=8192) == 8192


def test_manager_attributes_an_explicit_capacity_to_the_active_window():
    """Apply an explicit limit to the new window even before its first response."""
    window, _ = _model_window_candidate()
    original = window.model_copy(update={"checkpoint_id": None})
    current = original.model_copy(update={"id": "replacement", "route": "replacement"})
    manager = SessionManager(session=Session(windows=[original], context_window=32768))
    manager.commit_model_window(manager.session.id, original.id, None, current)

    manager.context_window = 8192

    assert manager.model_context_window(current, selected_capacity=16384) == 8192
    assert manager.model_context_window(original, selected_capacity=32768) == 32768


def test_manager_persists_checkpoint_and_window_together():
    """Replacement context, exact instructions, provenance and usage share one write."""
    store = Mock(spec=SessionStore)
    session = Session(messages=[Message(role="user", content="hello")], tokens=90)
    manager = SessionManager(session=session, session_store=store)
    reference = CapturedInstruction.capture(
        "/project/AGENTS.md",
        "project rules",
        workspace_id="workspace-id",
        workspace_root="/project",
    )
    window, checkpoint = _model_window_candidate(
        content="project rules",
        tokens=20,
        references=(reference,),
        skills=(("review", "/skills/review/SKILL.md"),),
    )

    adapter = MemoryTelemetryAdapter()
    telemetry = Telemetry(adapter)
    set_telemetry(telemetry)
    try:
        manager.commit_model_window(session.id, None, None, window, checkpoint=checkpoint)
    finally:
        set_telemetry(None)
        assert telemetry.close(1)

    assert manager.model_context == list(checkpoint.context)
    assert session.window == window
    assert session.compactions == [checkpoint]
    assert session.tokens == 20
    restored = Session.deserialize(session.serialize())
    assert restored.compactions[0].instructions.references == (reference,)
    assert restored.active_skills == [("review", "/skills/review/SKILL.md")]
    store.save.assert_called_once_with(session, validate=None, preserve_updated_at=False)
    (event,) = (record for record in adapter.records if record.signal == "audit")
    assert event.event_name == "usage.compaction"
    assert event.attributes["input_tokens_after"] == 20


def test_manager_rolls_back_compaction_when_persistence_fails():
    """A failed checkpoint write restores all prior in-memory model state."""
    store = Mock(spec=SessionStore)
    store.save.side_effect = OSError("disk full")
    session = Session(
        messages=[Message(role="user", content="hello")],
        tokens=90,
        instruction_working_directory="/old",
        active_skills=[("old", "/skills/old/SKILL.md")],
    )
    manager = SessionManager(session=session, session_store=store)
    window, checkpoint = _model_window_candidate(
        content="new rules",
        working_directory="/new",
        tokens=20,
        skills=(("new", "/skills/new/SKILL.md"),),
    )
    with pytest.raises(OSError, match="disk full"):
        manager.commit_model_window(session.id, None, None, window, checkpoint=checkpoint)
    assert session.compactions == []
    assert session.window is None
    assert session.tokens == 90
    assert session.instruction_working_directory == "/old"
    assert session.active_skills == [("old", "/skills/old/SKILL.md")]


def test_model_window_writer_refuses_stale_captures():
    """A different owner, checkpoint or conversation frontier cannot publish a dispatch."""
    manager = SessionManager()
    manager.add_user_message("active")
    session = manager.session
    window, checkpoint = _model_window_candidate()
    with pytest.raises(ValueError, match="session context changed"):
        manager.commit_model_window("stale-owner", None, None, window)
    with pytest.raises(ValueError, match="checkpoint does not match"):
        manager.commit_model_window(
            session.id,
            None,
            None,
            window,
            checkpoint=checkpoint.model_copy(update={"model": "x"}),
        )
    dispatch = ModelDispatch(id="dispatch", window_id=window.id, position=0)
    with pytest.raises(ValueError, match="session history changed"):
        manager.commit_model_window(session.id, None, None, window, dispatch=dispatch)
    assert session.window is None and not session.dispatches


@pytest.mark.parametrize("method", ["add_message", "add_messages"])
def test_manager_does_not_persist_rejected_items(method):
    """Validation failures leave persistence untouched for both insertion interfaces."""
    store = Mock(spec=SessionStore)
    manager = SessionManager(session_store=store)
    value = object() if method == "add_message" else [object()]

    with pytest.raises(ValueError, match="Expected a conversation item"):
        getattr(manager, method)(value)

    store.save.assert_not_called()


@pytest.mark.parametrize("kind", ["run", "tool_call", "message"])
def test_manager_rolls_back_every_mutation_when_persistence_fails(kind):
    """Failed writes restore identical in-memory state for messages and timeline events."""
    store = Mock(spec=SessionStore)
    store.save.side_effect = OSError("disk full")
    session = Session(messages=[ToolCall(call_id="call", name="demo", arguments="{}")])
    session.events.clear()
    manager = SessionManager(session=session, session_store=store)

    with pytest.raises(OSError, match="disk full"):
        if kind == "run":
            manager.record_run(
                "completed",
                datetime(2026, 8, 20, tzinfo=UTC),
                RunMetrics(
                    active_duration_seconds=0,
                    model_duration_seconds=0,
                    tool_duration_seconds=0,
                    message_count=0,
                    item_count=1,
                ),
            )
        elif kind == "tool_call":
            manager.add_tool_call_event("call")
        else:
            manager.add_message(Message(role="assistant", content="answer"))

    assert session.events == []
    assert session.messages == [ToolCall(call_id="call", name="demo", arguments="{}")]


def test_manager_records_persistence_failure_without_changing_atomicity():
    """Session persistence emits isolated failure diagnostics without changing atomicity."""
    store = Mock(spec=SessionStore)
    manager = SessionManager(session_store=store)
    adapter = MemoryTelemetryAdapter()
    telemetry = Telemetry(adapter, flush_seconds=0.01)
    set_telemetry(telemetry)
    try:
        manager.add_message(Message(role="assistant", content="complete"))
        store.save.side_effect = OSError("disk full")
        with pytest.raises(OSError, match="disk full"):
            item = Message(role="assistant", content="not persisted")
            manager.add_response(
                Response(
                    answer=item.content,
                    reasoning="",
                    items=(item,),
                    metrics=ResponseMetrics(),
                ),
            )
        store.save.side_effect = None
        manager.record_run(
            "completed",
            utc_now(),
            RunMetrics(
                active_duration_seconds=1,
                model_duration_seconds=1,
                tool_duration_seconds=0,
                message_count=1,
                item_count=1,
            ),
        )
        assert telemetry.close(1)
    finally:
        set_telemetry(None)

    assert [record.event_name for record in adapter.records] == [
        "session.persistence.started",
        "session.persistence.completed",
        "session.persistence.started",
        "session.persistence.failed",
        "session.persistence.started",
        "session.persistence.completed",
        "usage.run_completed",
    ]
    assert manager.messages == [Message(role="assistant", content="complete")]


def test_session_working_directory_follows_selection_and_saved_resumes(tmp_path):
    """Saved conversations recover their original files through one stable path reference."""
    database = tmp_path / "workspaces" / "owner" / "sessions.db"
    store = SQLiteSessionStore(database, workspace_id="owner")
    manager = SessionManager(session_store=store, workspace_id="owner")
    reference = manager.temporary_directory
    first = reference.get()
    (first / "draft.txt").write_text("draft")
    manager.add_user_message("prepare")
    first_id = manager.session.id

    manager.new_session()
    assert manager.temporary_directory is reference
    assert reference.get() != first
    assert not (reference.get() / "draft.txt").exists()
    manager.load_session(first_id)
    assert reference.get() == first
    assert (first / "draft.txt").read_text() == "draft"

    reopened = SessionManager(
        session=first_id,
        session_store=SQLiteSessionStore(database, workspace_id="owner"),
        workspace_id="owner",
    )
    assert reopened.temporary_directory.get() == first
    assert (reopened.temporary_directory.get() / "draft.txt").read_text() == "draft"


def test_memory_session_working_files_follow_store_lifetime():
    """Managers sharing one memory store reopen files without sharing other stores' roots."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    directory = manager.temporary_directory.get()
    (directory / "draft").write_text("retained")
    manager.add_user_message("save")
    reopened = SessionManager(session=manager.session.id, session_store=store)
    unrelated = SessionManager(session=Session(id=manager.session.id))

    assert reopened.temporary_directory.get() == directory
    assert (directory / "draft").read_text() == "retained"
    assert unrelated.temporary_directory.get() != directory


def test_failed_working_directory_selection_keeps_the_active_session(tmp_path):
    """Unsafe saved storage cannot replace the current session or its working-directory binding."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="owner")
    manager = SessionManager(session_store=store)
    original_session = manager.session
    original_directory = manager.temporary_directory.get()
    saved = Session(workspace_id="owner", messages=[Message(role="user", content="Saved")])
    store.save(saved)
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o700)
    saved_directory = SessionManager(session=saved, session_store=store).temporary_directory.get()
    saved_directory.rmdir()
    saved_directory.symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="private real directory"):
        manager.load_session(saved.id)

    assert manager.session is original_session
    assert manager.temporary_directory.get() == original_directory


@pytest.mark.parametrize("operation", ["new", "load", "load_id"])
def test_session_selection_cannot_retarget_an_active_execution(operation):
    """Running sessions keep their history and working-directory binding until all leases end."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    original = manager.session
    reference = manager.temporary_directory
    directory = reference.get()
    replacement = Session(messages=[Message(role="user", content="Replacement prompt")])
    store.save(replacement)

    with manager.execution(), manager.execution():
        with pytest.raises(SessionExecutionConflictError, match="already executing"):
            if operation == "new":
                manager.new_session()
            else:
                manager.load_session(replacement.id if operation == "load_id" else replacement)
        assert manager.session is original
        assert reference.get() == directory
    manager.load_session(replacement.id)
    assert manager.session.id == replacement.id
    assert reference.get() != directory


def test_session_selection_is_rejected_from_another_thread_during_execution():
    """A concurrent session switch cannot redirect an execution owner's services."""
    manager = SessionManager()
    reference = manager.temporary_directory
    original = reference.get()
    with manager.execution(), ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(manager.new_session)
        with pytest.raises(SessionExecutionConflictError):
            future.result(timeout=5)
    assert reference.get() == original


def test_concurrent_temporary_directory_readers_share_one_following_reference():
    """Concurrent first access publishes one reference that follows all future session switches."""
    manager = SessionManager()
    barrier = Barrier(8)

    def access():
        """Request the shared path reference at the same admission boundary."""
        barrier.wait(timeout=5)
        return manager.temporary_directory

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(access) for _ in range(8)]
        references = [future.result(timeout=5) for future in futures]
    original = references[0].get()
    manager.new_session()
    assert all(reference is references[0] for reference in references)
    assert all(reference.get() != original for reference in references)


@pytest.mark.parametrize("fails", [False, True])
def test_sync_save_cannot_publish_or_rollback_over_a_replacement_session(fails):
    """A concurrent selection keeps its history and working directory after an old save settles."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    reference = manager.temporary_directory
    original_directory = reference.get()
    replacement = Session(name="Replacement", name_source="user")
    original_save = store.save

    def save(session, **options):
        """Switch sessions while the prior session's synchronous write is in progress."""
        manager.load_session(replacement)
        if fails:
            raise OSError("save failed")
        return original_save(session, **options)

    store.save = save
    with pytest.raises(OSError if fails else RuntimeError):
        manager.add_message(Message(role="assistant", content="old session only"))
    assert manager.session is replacement
    assert manager.messages == []
    assert reference.get() != original_directory


def test_idle_conversation_selection_is_scoped_and_blocked_by_nested_work():
    """Idle input may switch sessions, while nested execution cannot permit that switch."""
    manager = SessionManager()
    reference = manager.temporary_directory
    original = reference.get()
    with manager.execution(allow_session_selection=True):
        manager.new_session()
        selected = manager.session
        assert reference.get() != original
        with (
            manager.execution(),
            manager.execution(allow_session_selection=True),
            pytest.raises(SessionExecutionConflictError),
        ):
            manager.new_session()
        assert manager.session is selected
        manager.new_session()
    assert manager.session is not selected


def test_idle_conversation_selection_does_not_authorize_unrelated_threads():
    """Only an idle input's propagated context may switch its session while a lease is held."""
    manager = SessionManager()
    original = manager.session
    with (
        manager.execution(allow_session_selection=True),
        ThreadPoolExecutor(max_workers=1) as executor,
    ):
        pending = executor.submit(manager.new_session)
        with pytest.raises(SessionExecutionConflictError):
            pending.result(timeout=5)
    assert manager.session is original


def test_idle_conversation_selection_reaches_its_async_command_worker():
    """Context propagation permits synchronous lifecycle commands from an async conversation."""
    manager = SessionManager()
    original = manager.session

    async def select():
        """Run one synchronous selection in a worker belonging to the idle input context."""
        with manager.execution(allow_session_selection=True):
            await asyncio.to_thread(manager.new_session)

    asyncio.run(select())
    assert manager.session is not original


@pytest.mark.parametrize("lost", ["root", "namespace", "generation", "replacement", "mode"])
def test_bound_working_storage_refuses_missing_or_changed_identity(tmp_path, lost):
    """Committed working identity cannot silently become empty or gain broader access."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    manager = SessionManager(session_store=store)
    original = manager.temporary_directory.get()
    if lost == "replacement":
        original.rename(original.with_name("retained"))
        original.mkdir(mode=0o700)
    elif lost == "mode":
        original.chmod(0o755)
    else:
        original.rmdir()
        if lost in {"generation", "namespace"}:
            original.parent.rmdir()
        if lost == "namespace":
            shutil.rmtree(store.temporary_root)
    reopened = SessionManager(session=manager.session, session_store=store)
    with pytest.raises(ValueError, match="recovery failed|private real directory"):
        _ = reopened.temporary_directory
    if lost == "namespace":
        assert not store.temporary_root.exists()
    elif lost != "replacement" and lost != "mode":
        assert not original.exists()


def test_working_storage_creation_failure_leaves_the_session_unbound(tmp_path, monkeypatch):
    """A failed new generation can be retried without recovering a partial binding."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    manager = SessionManager(session_store=store)
    with monkeypatch.context() as unavailable:
        unavailable.setattr(
            session_manager_module,
            "open_private_directory",
            Mock(side_effect=OSError("test volume unavailable")),
        )
        with pytest.raises(OSError, match="test volume unavailable"):
            _ = manager.temporary_directory
    assert store.working_binding(manager.session.id) is None
    assert manager.temporary_directory.get().is_dir()


@pytest.mark.parametrize(
    "saved_volume, current_volume, renumbered, resumes",
    [
        ("scratch-volume", "scratch-volume", True, True),
        ("scratch-volume", "different-volume", False, False),
        ("scratch-volume", None, False, False),
        (None, "scratch-volume", True, False),
        (None, "scratch-volume", False, True),
    ],
)
@pytest.mark.parametrize("external", [False, True])
def test_working_storage_checks_durable_volume_identity(
    tmp_path,
    monkeypatch,
    saved_volume,
    current_volume,
    renumbered,
    resumes,
    external,
):
    """Verify durable identities and guide only eligible external legacy mismatches to recovery."""
    identify = Mock(return_value=saved_volume)
    audit = Mock()
    monkeypatch.setattr(session_manager_module, "filesystem_uuid", identify)
    monkeypatch.setattr(session_manager_module, "telemetry_audit", audit)
    store = SQLiteSessionStore(
        tmp_path / "sessions.db",
        workspace_id="workspace",
        scratch_roots=(tmp_path / "external",) if external else (),
    )
    manager = SessionManager(session_store=store)
    original = manager.temporary_directory.get()
    session_id = manager.session.id
    before = store.working_binding(session_id)
    assert before.volume_uuid == saved_volume
    if renumbered:
        store.bind_working_directory(session_id, replace(before, device=before.device + 1))
    identify.return_value = current_volume
    reopened = SessionManager(session=manager.session, session_store=store)
    audit.reset_mock()

    if not resumes:
        with pytest.raises(ValueError, match="identity changed") as failure:
            _ = reopened.temporary_directory
        assert ("loop recover --dry-run" in str(failure.value)) == (
            external and saved_volume is None and current_volume is not None
        )
        assert store.working_binding(session_id).volume_uuid == saved_volume
        audit.assert_not_called()
        return
    assert reopened.temporary_directory.get() == original
    assert reopened.working_directory_allows_private_names()
    assert store.working_binding(session_id).volume_uuid == current_volume
    if saved_volume is None:
        audit.assert_called_once_with(
            "session.working_directory.volume_bound",
            session_id=session_id,
        )
    else:
        audit.assert_not_called()


def test_existing_working_files_are_adopted_in_place(tmp_path):
    """Validated pre-generation working files retain their original path and bytes."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    session = Session(id="legacy")
    original = store.temporary_root / sha256_digest(session.id.encode())
    ensure_private_directory(original)
    (original / "report").write_text("retained")
    manager = SessionManager(session=session, session_store=store)
    assert manager.temporary_directory.get() == original
    assert (original / "report").read_text() == "retained"
    assert store.working_binding(session.id).generation == original.name
    with manager.execution() as captured:
        assert captured == original


@pytest.mark.parametrize("generation", ["/absolute", "../escape", "wrong", "wrong/files"])
def test_working_binding_rejects_unrecognized_relative_authority(tmp_path, generation):
    """Malformed durable bindings never select filesystem authority."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    store.bind_working_directory(manager.session.id, WorkingDirectoryBinding(generation, 1, 2))
    with pytest.raises(ValueError, match="invalid binding"):
        _ = manager.temporary_directory


def test_durable_short_scratch_uses_bound_location_and_retires_only_its_generation(tmp_path):
    """Short scratch is independent of the database path and isolated across sessions."""
    database = tmp_path / "Application Support" / "sessions.db"
    root = tmp_path / "scratch"
    store = SQLiteSessionStore(database, workspace_id="workspace", scratch_roots=(root,))
    manager = SessionManager(session_store=store)
    original = manager.temporary_directory.get()
    (original / ".env").write_text("retained")
    sibling = SessionManager(session_store=store).temporary_directory.get()
    assert original.parent.parent == sibling.parent.parent == root
    assert not any(character.isspace() for character in str(original))
    assert original != sibling
    restored = SessionManager(
        session=manager.session,
        session_store=SQLiteSessionStore(database, workspace_id="workspace", scratch_roots=(root,)),
    )
    assert restored.temporary_directory.get() == original
    assert restored.working_directory_allows_private_names()
    assert (original / ".env").read_text() == "retained"
    restored.discard_working_directory()
    assert not original.parent.exists()
    assert sibling.is_dir()
    assert restored.temporary_directory.get().parent.parent == root


def test_durable_short_scratch_preserves_existing_relative_bindings(tmp_path):
    """Both retained generations and adopted legacy files stay at their original paths."""
    database = tmp_path / "storage" / "sessions.db"
    previous = SQLiteSessionStore(database, workspace_id="workspace")
    new = SQLiteSessionStore(
        database,
        workspace_id="workspace",
        scratch_roots=(tmp_path / "short",),
    )
    legacy = Session(id="legacy")
    adopted = previous.temporary_root / sha256_digest(legacy.id.encode())
    ensure_private_directory(adopted)
    existing = SessionManager(session_store=previous)
    original = existing.temporary_directory.get()
    assert (
        SessionManager(session=existing.session, session_store=new).temporary_directory == original
    )
    assert SessionManager(session=legacy, session_store=new).temporary_directory == adopted


def test_durable_short_scratch_reopens_an_eligible_previously_selected_root(tmp_path):
    """A newly eligible preferred root cannot relocate an existing working generation."""
    database = tmp_path / "storage" / "sessions.db"
    preferred = tmp_path / "preferred"
    fallback = tmp_path / "fallback"
    previous = SQLiteSessionStore(database, workspace_id="workspace", scratch_roots=(fallback,))
    manager = SessionManager(session_store=previous)
    original = manager.temporary_directory.get()
    (original / "artifact").write_text("retained")
    updated = SQLiteSessionStore(
        database,
        workspace_id="workspace",
        scratch_roots=(preferred, fallback),
    )
    reopened = SessionManager(session=manager.session, session_store=updated)
    assert reopened.temporary_directory.get() == original
    assert (reopened.temporary_directory.get() / "artifact").read_text() == "retained"
    assert (
        SessionManager(session_store=updated).temporary_directory.get().parent.parent == preferred
    )


@pytest.mark.parametrize("occupied", ["file", "unsafe-directory"])
def test_durable_short_scratch_selects_an_available_private_namespace(tmp_path, occupied):
    """A fresh session can use its fallback without modifying an unsafe preferred path."""
    preferred = tmp_path / "preferred"
    if occupied == "file":
        preferred.write_text("existing file")
    else:
        preferred.mkdir()
        preferred.chmod(0o755)
    before = preferred.lstat()
    fallback = tmp_path / "usable fallback"
    store = SQLiteSessionStore(
        tmp_path / "sessions.db",
        workspace_id="workspace",
        scratch_roots=(preferred, fallback),
    )
    assert SessionManager(session_store=store).temporary_directory.get().parent.parent == fallback
    assert preferred.lstat() == before
    fallback.chmod(0o755)
    with pytest.raises(ValueError, match="no private namespace available"):
        _ = SessionManager(session_store=store).temporary_directory


@pytest.mark.parametrize(
    "failure",
    ["missing", "unsafe", "replacement", "location", "binding", "leaf"],
)
def test_durable_short_scratch_rejects_changed_authority(tmp_path, failure):
    """Lost or changed namespaces and malformed bindings cannot replace retained working files."""
    database = tmp_path / "storage" / "sessions.db"
    root = tmp_path / "short"
    store = SQLiteSessionStore(database, workspace_id="workspace", scratch_roots=(root,))
    manager = SessionManager(session_store=store)
    original = manager.temporary_directory.get()
    if failure == "missing":
        root.rename(root.with_name("preserved"))
    elif failure == "unsafe":
        root.chmod(0o755)
    elif failure == "replacement":
        original.rename(original.with_name("preserved"))
        original.mkdir(mode=0o700)
    elif failure == "location":
        store = SQLiteSessionStore(
            database,
            workspace_id="workspace",
            scratch_roots=(tmp_path / "other",),
        )
    else:
        binding = store.working_binding(manager.session.id)
        invalid = (
            root / "invalid" / "files" if failure == "binding" else original.with_name("other")
        )
        store.bind_working_directory(manager.session.id, replace(binding, generation=str(invalid)))
    with pytest.raises(ValueError, match="recovery failed|private real directory"):
        _ = SessionManager(session=manager.session, session_store=store).temporary_directory


@pytest.mark.parametrize("bound", [False, True])
def test_working_retirement_creates_a_fresh_generation_and_preserves_history(bound):
    """Retirement commits new authority without reusing a former writable location."""
    manager = SessionManager()
    manager.add_user_message("retained history")
    reference = manager.temporary_directory if bound else None
    original = reference.get() if reference else None
    manager.discard_working_directory()
    replacement = manager.temporary_directory.get()
    assert manager.messages == [Message(role="user", content="retained history")]
    if reference:
        assert manager.temporary_directory is reference
        assert reference.get() == replacement
        assert original != replacement
        assert not original.exists()
        assert not original.parent.exists()
    assert replacement.is_dir()


def test_retiring_adopted_storage_preserves_the_namespace_and_other_sessions(tmp_path):
    """Legacy retirement removes only its leaf while preserving other session authority."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    session = Session(id="legacy")
    original = store.temporary_root / sha256_digest(session.id.encode())
    ensure_private_directory(original)
    (original / "report").write_text("retired")
    manager = SessionManager(session=session, session_store=store)
    sibling = SessionManager(session=Session(id="other"), session_store=store)
    sibling_directory = sibling.temporary_directory.get()
    (sibling_directory / "report").write_text("preserved")
    assert manager.temporary_directory.get() == original
    manager.discard_working_directory()
    assert not original.exists()
    assert store.temporary_root.is_dir()
    assert (sibling_directory / "report").read_text() == "preserved"
    assert manager.temporary_directory.get().is_dir()


def test_retirement_preserves_unexpected_generation_parent_contents():
    """Cleanup reports an incomplete generation rather than removing unrelated parent data."""
    manager = SessionManager()
    original = manager.temporary_directory.get()
    retained = original.parent / "unexpected"
    retained.write_text("recoverable")
    with pytest.raises(OSError, match="not empty"):
        manager.discard_working_directory()
    assert not original.exists()
    assert retained.read_text() == "recoverable"
    assert manager.temporary_directory.get() != original


def test_working_retirement_cleanup_failure_preserves_new_binding(monkeypatch):
    """Cleanup failure cannot reactivate or reuse a retired writable generation."""
    manager = SessionManager()
    reference = manager.temporary_directory
    original = reference.get()
    removal = Mock(side_effect=OSError("busy"))
    monkeypatch.setattr(session_manager_module, "shutil", SimpleNamespace(rmtree=removal))

    with pytest.raises(OSError, match="busy"):
        manager.discard_working_directory()

    removal.assert_called_once_with(original)
    assert reference.get() != original
    assert original.is_dir()


@pytest.mark.parametrize("operation", ["prepare", "execute", "discard"])
def test_native_working_ownership_conflicts_are_bounded(monkeypatch, operation):
    """Native lock conflicts fail before tools or retirement can touch working files."""
    manager = SessionManager()
    original = manager.temporary_directory.get()
    lock = Mock(side_effect=BlockingIOError("owned"))
    monkeypatch.setattr(session_manager_module, "private_directory_lock", lock)
    with pytest.raises(SessionExecutionConflictError):
        if operation == "prepare":
            _ = SessionManager(
                session=manager.session,
                session_store=manager.store,
            ).temporary_directory
        elif operation == "execute":
            with manager.execution():
                pytest.fail("conflicting execution admitted")
        else:
            manager.discard_working_directory()
    assert original.is_dir()


def test_failed_execution_admission_releases_native_resources(monkeypatch):
    """Validation failure after locking cannot strand an operation or session-selection guard."""
    manager = SessionManager()
    directory = manager.temporary_directory.get()
    directory.rmdir()
    with pytest.raises(ValueError, match="recovery failed"), manager.execution():
        pytest.fail("missing generation admitted")
    manager.new_session()
    with manager.execution() as captured:
        assert captured == manager.temporary_directory.get()


def test_working_retirement_holds_ownership_through_replacement(monkeypatch):
    """Another manager cannot execute between retirement and replacement binding."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    contender = SessionManager(session=manager.session, session_store=store)
    original = manager.temporary_directory.get()
    bind = store.bind_working_directory

    def bind_while_owned(session_id, binding):
        """Challenge native admission while the new generation is being committed."""
        with pytest.raises(SessionExecutionConflictError), contender.execution():
            pytest.fail("retiring generation admitted a competing owner")
        bind(session_id, binding)

    monkeypatch.setattr(store, "bind_working_directory", bind_while_owned)
    manager.discard_working_directory()
    assert not original.exists()
    with contender.execution() as replacement:
        assert replacement == manager.temporary_directory.get()


def test_failed_generation_commit_preserves_unbound_data_and_retries_fresh(monkeypatch):
    """Filesystem creation preceding a failed metadata commit leaves recoverable unbound data."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    with monkeypatch.context() as change:
        change.setattr(store, "bind_working_directory", Mock(side_effect=OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            _ = manager.temporary_directory
    assert store.working_binding(manager.session.id) is None
    unbound = next(path for path in store.temporary_root.iterdir() if path.name != ".locks")
    (unbound / "files/recoverable").write_text("preserved")
    assert manager.temporary_directory.get().parent != unbound
    assert (unbound / "files/recoverable").read_text() == "preserved"


def test_retirement_cleanup_refuses_a_substituted_symlink(monkeypatch, tmp_path):
    """Cleanup cannot follow a retired root replaced with a link to unrelated data."""
    manager = SessionManager()
    original = manager.temporary_directory.get()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "preserved").write_text("safe")
    cleanup = shutil.rmtree

    def substitute(path):
        """Replace only the retired pathname immediately before the safe cleanup boundary."""
        assert path == original
        path.rename(path.with_name("retained"))
        path.symlink_to(outside, target_is_directory=True)
        cleanup(path)

    with monkeypatch.context() as change:
        change.setattr(session_manager_module, "shutil", SimpleNamespace(rmtree=substitute))
        with pytest.raises(OSError) as failure:
            manager.discard_working_directory()
    assert failure.value.args == ("Cannot call rmtree on a symbolic link",)
    assert failure.value.filename in (None, original)
    assert original.is_symlink()
    assert (outside / "preserved").read_text() == "safe"
    assert manager.temporary_directory.get() != original


def test_execution_ownership_keeps_independent_database_namespaces_concurrent(tmp_path):
    """Equal IDs in distinct databases are independent even under one workspace identity."""
    managers = [
        SessionManager(
            session=Session(id="shared", workspace_id="workspace"),
            session_store=SQLiteSessionStore(tmp_path / name, workspace_id="workspace"),
        )
        for name in ("first.db", "second.db")
    ]
    with managers[0].execution(), managers[1].execution():
        assert managers[0].temporary_directory.get() != managers[1].temporary_directory.get()


def test_idle_selection_does_not_retain_ownership_of_a_previous_session():
    """Idle conversation admission owns its manager while actual operations own captured storage."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    previous = manager.session
    independent = SessionManager(session=previous, session_store=store)
    with manager.execution(allow_session_selection=True):
        manager.new_session()
        with independent.execution() as original, manager.execution() as selected:
            assert original != selected


def test_only_fresh_working_generations_allow_private_basenames(tmp_path):
    """Adoption and retained bindings stay restricted until explicit generation retirement."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    session = Session(id="legacy-data")
    legacy = store.temporary_root / sha256_digest(session.id.encode())
    ensure_private_directory(legacy)
    manager = SessionManager(session=session, session_store=store)
    assert not manager.working_directory_allows_private_names()
    manager.discard_working_directory()
    assert manager.working_directory_allows_private_names()
    assert store.working_binding(session.id).ordinary_names
    reopened = SessionManager(session=session, session_store=store)
    assert reopened.working_directory_allows_private_names()
    binding = store.working_binding(session.id)
    store.bind_working_directory(session.id, replace(binding, ordinary_names=False))
    assert not reopened.working_directory_allows_private_names()
    store.bind_working_directory(session.id, replace(binding, retired=True))
    assert not reopened.working_directory_allows_private_names()
    store.bind_working_directory(session.id, replace(binding, inode=binding.inode + 1))
    assert not reopened.working_directory_allows_private_names()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    ("session_id", "position", "diagnostic"),
    [
        ("stale-owner", 1, "session context changed"),
        (None, 0, "session history changed"),
    ],
)
def test_model_window_writer_rejects_stale_dispatches(
    asynchronous,
    session_id,
    position,
    diagnostic,
):
    """A different owner or conversation position cannot persist model-only changes."""
    manager = SessionManager()
    manager.add_user_message("active")
    session = manager.session
    window = ModelWindow(
        id="window",
        route="route",
        model="model",
        layout="inline",
        settings=WindowSettings(agent_name="Loop"),
        baseline=InstructionsManager().prepare(Agent("Loop")),
        tools=(),
    )
    dispatch = ModelDispatch(id="dispatch", window_id=window.id, position=position)
    with pytest.raises(ValueError, match=diagnostic):
        if asynchronous:
            asyncio.run(
                manager.commit_model_window_async(
                    session_id or session.id,
                    None,
                    None,
                    window,
                    dispatch=dispatch,
                ),
            )
        else:
            manager.commit_model_window(
                session_id or session.id,
                None,
                None,
                window,
                dispatch=dispatch,
            )
    assert session.window is None and not session.dispatches
