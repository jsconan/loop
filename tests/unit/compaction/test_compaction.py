"""Exercise captured compaction ranges, fallback, and atomic context publication."""

import asyncio
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, Mock, call

import pytest

from loop import Agent, MemorySessionStore, Message, ModelSelection, Session, SessionManager
from loop.agent import AgentContext
from loop.backend import (
    BackendCompactionInputLimitError,
    CompactionHeadroom,
    GenerationHyperparameters,
    OpenAIBackend,
    estimate_context,
)
from loop.compaction import ContextCompaction
from loop.compaction import compaction as compaction_module
from loop.configuration import ApplicationSettings, AppSettings, ContextSettings
from loop.errors import ProblemException
from loop.instructions import InstructionsManager
from loop.interaction import Interaction
from loop.models import (
    CompactionContextItem,
    CompactionResult,
    ContextReference,
    DeveloperInput,
    Reasoning,
    Response,
    ToolCall,
    ToolResult,
    Usage,
)
from loop.session import (
    ModelWindow,
    ModelWindowConflictError,
    SessionExecutionConflictError,
    SQLiteSessionStore,
    WindowSettings,
)
from loop.session.store import sqlite as sqlite_store_module
from loop.utils import PathHolder, content_identity
from tests.backend_doubles import model_backend


def _history(turns=7):
    """Build unmistakable complete turns with an unfinished current request."""
    return [
        Message(role="user", content="opening"),
        Message(role="user", content="opening addition"),
        Message(role="assistant", content="first answer"),
        *(
            item
            for turn in range(1, turns)
            for item in (
                Message(role="user", content=f"request {turn}"),
                Message(role="assistant", content=f"answer {turn}"),
            )
        ),
        Message(role="user", content="active request"),
    ]


def _result(*, native=False):
    """Produce a replacement block with billing distinct from generation context."""
    item = (
        CompactionContextItem(data={"type": "compaction", "encrypted_content": "opaque"})
        if native
        else Message(role="user", content="Middle summary")
    )
    return CompactionResult(
        items=(item,),
        usage=Usage(input_tokens=100, output_tokens=10, total_tokens=110),
    )


def _feature(tmp_path, *, session=None, session_store=None, **policy):
    """Compose a compactor around an isolated session and backend transport."""
    owner = SessionManager(session=session, session_store=session_store)
    backend = model_backend(
        get_context_window=Mock(return_value=32768),
        get_context_window_async=AsyncMock(return_value=32768),
        instruction_layout=lambda model: "inline",
    )
    selection = ModelSelection(backend, owner)
    interaction = Mock(spec=Interaction)
    instructions = InstructionsManager(project_instructions="project guidance")
    agent = Agent("Assistant")
    context = AgentContext(
        agent,
        backend,
        instructions,
        owner,
        selection,
        PathHolder(tmp_path),
        settings=ContextSettings(),
    )
    feature = ContextCompaction(owner, context, interaction, tmp_path, **policy)
    return feature, owner, backend, interaction, instructions, agent, context


def _summary_headroom(backend, tokens):
    """Provide one measured summary budget on both backend transports."""
    headroom = CompactionHeadroom(tokens, measured=True)
    backend.compaction_headroom.return_value = headroom
    backend.compaction_headroom_async.return_value = headroom


def _settle_generation(context, owner, request, response=None, *, window=None):
    """Record the admitted request, its renderer, and the fixture provider reply."""
    owner.commit_model_window(
        request.session_id,
        request.previous_window,
        request.previous_checkpoint,
        window or request.window,
        dispatch=request.dispatch,
    )
    context.remember_dispatch(request)
    response = response if response is not None else Response(answer="", reasoning="")
    context.remember_rendering(
        request,
        request.backend.token_count_scope(request.window.model),
        input_tokens=response.usage.input_tokens,
    )
    owner.add_response(response)


@pytest.mark.parametrize("reserve_tokens", [0, -1, True, 1.5])
def test_rejects_invalid_token_reserves(tmp_path, reserve_tokens):
    """The compaction reserve requires a positive whole number of tokens."""
    with pytest.raises(ValueError, match="Compaction reserve must be a positive integer"):
        _feature(tmp_path, reserve_tokens=reserve_tokens)


def test_explicit_reserve_applies_when_it_fits_the_window(tmp_path):
    """An explicit reserve starts compaction earlier when it fits the window."""
    session = Session(messages=[Message(role="user", content="request")])
    feature, manager, *_ = _feature(tmp_path, session=session, reserve_tokens=40)
    manager.context_window = 100

    assert not feature.needed(59)
    assert feature.needed(60)
    feature.reserve_tokens = 100
    assert not feature.needed(87)
    assert feature.needed(88)


def test_reserve_counts_projected_input_and_requires_known_capacity(tmp_path):
    """Projected input can use the reserve before the last observed usage reaches it."""
    session = Session(messages=[Message(role="user", content="hello")], tokens=87)
    feature, manager, *_ = _feature(tmp_path, session=session)
    manager.context_window = 100
    assert feature.reserve_tokens is None
    assert feature.can_compact() is True
    assert feature.needed() is False
    assert feature.needed(88) is True
    session.tokens = 88
    assert feature.needed() is True
    manager.context_window = None
    assert feature.needed(100) is False


@pytest.mark.parametrize(
    ("capacity", "generation_reserve", "trigger"),
    [(131_072, 2048, 129_024), (8192, 1024, 7168), (12_288, 4096, 8192)],
    ids=["wide-window", "small-window", "larger-output-budget"],
)
def test_automatic_compaction_honors_the_generation_budget(
    tmp_path,
    capacity,
    generation_reserve,
    trigger,
):
    """Reserve model output space even when a summary request would be small."""
    session = Session(messages=[Message(role="user", content="request")])
    feature, manager, backend, *_ = _feature(tmp_path, session=session)
    manager.context_window = capacity
    backend.generation_reserve = lambda capacity: generation_reserve

    assert not feature.needed(trigger - 1)
    assert feature.needed(trigger)


def test_token_reserve_can_change_for_the_next_request(tmp_path):
    """A live reserve edit is subject to the backend's minimum generation headroom."""
    session = Session(messages=[Message(role="user", content="request")])
    feature, manager, *_ = _feature(tmp_path, session=session, reserve_tokens=20_000)
    manager.context_window = 65_536

    assert feature.needed(50_000)
    feature.reserve_tokens = 1
    assert not feature.needed(63_487)
    assert feature.needed(63_488)


def _quoted_attachment():
    """Build a snapshot whose portable representation needs extra space for escaped text."""
    data = b'"' * 50_000
    handle, version = content_identity(data)
    return ContextReference(
        kind="file",
        path="table.csv",
        content=data.decode(),
        size_bytes=len(data),
        included_bytes=len(data),
        truncated=False,
        handle=handle,
        version=version,
    )


@pytest.mark.parametrize("asynchronous", [False, True])
def test_automatic_schedule_uses_the_projected_summary_history(tmp_path, asynchronous):
    """The same generation occupancy triggers only if the large attachment needs summarizing."""
    pending = Message(role="assistant", content="Recorded rows", context=(_quoted_attachment(),))
    older, recent = _history(), _history()
    older[2] = recent[-2] = pending
    old_history, old_owner, old_backend, *_, old_context = _feature(
        tmp_path,
        session=Session(messages=older),
    )
    new_history, new_owner, new_backend, *_, new_context = _feature(
        tmp_path,
        session=Session(messages=recent),
    )
    old_backend.compact.return_value = old_backend.compact_async.return_value = _result()
    _summary_headroom(old_backend, 0)

    if asynchronous:
        assert asyncio.run(
            old_history.compact_if_needed_async(23_000, request=old_context.prepare(None)),
        )
        assert not asyncio.run(
            new_history.compact_if_needed_async(23_000, request=new_context.prepare(None)),
        )
    else:
        assert old_history.compact_if_needed(23_000, request=old_context.prepare(None))
        assert not new_history.compact_if_needed(23_000, request=new_context.prepare(None))

    assert len(old_owner.session.compactions) == 1
    assert not new_owner.session.compactions
    measure = "compaction_headroom_async" if asynchronous else "compaction_headroom"
    old_preview = getattr(old_backend, measure)
    new_preview = getattr(new_backend, measure)
    assert pending in old_preview.call_args.args[0]
    assert pending not in new_preview.call_args.args[0]
    new_backend.compact.assert_not_called()
    new_backend.compact_async.assert_not_awaited()


@pytest.mark.parametrize("asynchronous", [False, True])
def test_missing_archived_attachment_does_not_block_a_fitting_checkpoint(
    tmp_path,
    monkeypatch,
    asynchronous,
):
    """An optional summary preview cannot stop generation from a self-contained checkpoint."""
    history = [
        item.model_copy(update={"content": item.content + " archive" * 250})
        if item.role == "assistant"
        else item
        for item in _history(turns=8)
    ]
    contents = "Old captured material"
    handle, version = content_identity(contents)
    reference = ContextReference(
        kind="file",
        path="old.txt",
        content=contents,
        size_bytes=len(contents),
        included_bytes=len(contents),
        truncated=False,
        handle=handle,
        version=version,
    )
    history[2] = Message(role="assistant", content="Snapshot captured", context=(reference,))
    store = MemorySessionStore()
    feature, owner, backend, *_, context = _feature(
        tmp_path,
        session=Session(messages=history),
        session_store=store,
    )
    owner.begin_run()
    owner.context_window = 3900
    backend.compact.return_value = _result()
    backend.count_generation = Mock(return_value=100)
    assert feature.compact()
    checkpoint = owner.session.checkpoint()
    owner.context_window = 32768
    owner.add_messages(
        (Message(role="assistant", content="Finished"), Message(role="user", content="Follow up")),
    )
    missing = Mock(return_value=None)
    monkeypatch.setattr(store, "load_reference", missing)
    assert checkpoint.context[0] in owner.model_context
    backend.compact.reset_mock()

    request = context.prepare(None)
    if asynchronous:
        compacted = asyncio.run(feature.compact_if_needed_async(1000, request=request))
    else:
        compacted = feature.compact_if_needed(1000, request=request)

    assert not compacted
    assert owner.session.checkpoint() == checkpoint
    missing.assert_called_once_with(version)
    backend.compaction_headroom.assert_not_called()
    backend.compaction_headroom_async.assert_not_awaited()
    backend.compact.assert_not_called()
    backend.compact_async.assert_not_called()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(("headroom", "expected"), [(1, False), (0, True)])
@pytest.mark.parametrize("attachment", [False, True], ids=["text", "large attachment"])
def test_automatic_schedule_confirms_portable_summary_pressure(
    tmp_path,
    asynchronous,
    headroom,
    expected,
    attachment,
):
    """The provider's count of the selected summary decides whether to compact early."""
    messages = _history()
    messages[2] = Message(
        role="assistant",
        content="Recorded rows",
        context=(_quoted_attachment(),) if attachment else (),
    )
    feature, owner, backend, *_, context = _feature(tmp_path, session=Session(messages=messages))
    owner.begin_run()
    backend.compact.return_value = backend.compact_async.return_value = _result()

    _summary_headroom(backend, headroom)
    counter = backend.compaction_headroom_async if asynchronous else backend.compaction_headroom

    request = context.prepare(None)
    if asynchronous:
        compacted = asyncio.run(feature.compact_if_needed_async(23_000, request=request))
    else:
        compacted = feature.compact_if_needed(23_000, request=request)

    assert compacted is expected
    assert bool(owner.session.compactions) is expected
    counter.assert_called_once()
    assert messages[2:7] == counter.call_args.args[0]
    assert counter.call_args.kwargs["prefix"]
    method = backend.compact_async if asynchronous else backend.compact
    assert method.call_count == int(expected)
    if expected:
        assert method.call_args.kwargs["native"] is False


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("occupied", [23_000, 31_000], ids=["summary-budget", "generation-budget"])
def test_automatic_dispatch_honors_fit_when_the_local_estimate_exceeds_capacity(
    tmp_path,
    asynchronous,
    occupied,
):
    """Let the provider measure the full portable request even after a generation trigger."""
    messages = _history()
    messages[2] = Message(role="assistant", content="saved report " * 12_000)
    feature, owner, backend, *_, context = _feature(tmp_path, session=Session(messages=messages))
    owner.begin_run()
    backend.native_compaction_support = Mock(return_value=False)
    _summary_headroom(backend, 0)
    dispatch = backend.compact_async if asynchronous else backend.compact
    dispatch.return_value = _result()
    request = context.prepare(None)

    if asynchronous:
        compacted = asyncio.run(feature.compact_if_needed_async(occupied, request=request))
    else:
        compacted = feature.compact_if_needed(occupied, request=request)

    assert compacted
    dispatch.assert_called_once()
    assert dispatch.call_args.args[0] == messages[2:7]
    assert dispatch.call_args.kwargs["native"] is False


def test_compaction_gives_the_active_request_priority_over_estimated_summary_space(tmp_path):
    """Use measured final headroom when the active request takes the tentative summary space."""
    history = _history(turns=1)[:-1]
    earlier_reply = Message(role="assistant", content=("Historical evidence. " * 200).rstrip())
    history[-1] = earlier_reply
    feature, owner, backend, *_, context = _feature(tmp_path, session=Session(messages=history))
    context.configure(ApplicationSettings(context=ContextSettings(mode="off")))
    window = context.capture()
    overhead = estimate_context([window.baseline_item(rebuilt=True)], tools=window.tools)
    capacity = owner.context_window
    available = capacity - backend.generation_reserve(capacity)
    active = "abc" * (available - overhead - 512)
    owner.add_user_message(active)
    owner.begin_run()
    backend.compact.return_value = _result()
    backend.count_generation = Mock(return_value=available - 100)

    assert feature.compact()

    source = backend.compact.call_args.args[0]
    assert source == [earlier_reply]
    assert owner.session.checkpoint().context == _result().items
    assert owner.model_context[-1] == Message(role="user", content=active)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("measured", ["fits", "over_limit", "unavailable"])
@pytest.mark.parametrize("oversized_estimate", ["combined", "instructions", "active_request"])
def test_compaction_measures_the_minimal_rebuild_when_its_estimate_is_too_large(
    tmp_path,
    asynchronous,
    measured,
    oversized_estimate,
):
    """Use a provider count to settle a doubtful active tail before requesting a summary."""
    history = _history(turns=1)[:-1]
    feature, owner, backend, *_, context = _feature(tmp_path, session=Session(messages=history))
    context.configure(ApplicationSettings(context=ContextSettings(mode="off")))
    window = context.capture()
    overhead = estimate_context([window.baseline_item(rebuilt=True)], tools=window.tools)
    capacity = owner.context_window
    available = capacity - backend.generation_reserve(capacity)
    if oversized_estimate == "instructions":
        backend.estimate_generation = Mock(return_value=available + 1)
        active = "Continue the current request."
    else:
        active = "x" * (
            3
            * (
                available + 100
                if oversized_estimate == "active_request"
                else available - overhead // 2
            )
        )
    owner.add_user_message(active)
    owner.begin_run()
    before_summary = {"fits": available - 512, "over_limit": available + 1, "unavailable": None}
    counts = [before_summary[measured], available - 256]
    if asynchronous:
        count = backend.count_generation_async = AsyncMock(side_effect=counts)
    else:
        count = backend.count_generation = Mock(side_effect=counts)
    summarize = backend.compact_async if asynchronous else backend.compact
    summarize.return_value = _result()

    assert not feature.needed(available - 1, request=context.prepare(None))
    compacted = asyncio.run(feature.compact_async()) if asynchronous else feature.compact()

    assert compacted == (measured == "fits")
    assert count.call_args_list[0].args[0][-1] == Message(role="user", content=active)
    if measured == "fits":
        summarize.assert_called_once()
        assert count.call_count == 2
        assert owner.session.checkpoint().context == _result().items
    else:
        summarize.assert_not_called()
        assert count.call_count == 1
        assert not owner.session.compactions


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    ("empty_checkpoint", "capacity_known"),
    [(False, True), (True, True), (True, False)],
    ids=["ordinary-checkpoint", "empty-checkpoint", "unknown-capacity"],
)
def test_portable_batches_only_load_the_uncovered_history(
    tmp_path,
    monkeypatch,
    asynchronous,
    empty_checkpoint,
    capacity_known,
):
    """Split the measured source with its previous summary and avoid reloading covered history."""
    messages = _history()
    reference = _quoted_attachment()
    messages[2] = Message(role="assistant", content="Archived report", context=(reference,))
    store = MemorySessionStore()
    feature, owner, backend, *_, context = _feature(
        tmp_path,
        session=Session(messages=messages),
        session_store=store,
    )
    backend.compact.return_value = CompactionResult(items=()) if empty_checkpoint else _result()
    assert feature.compact()
    checkpoint = owner.session.checkpoint()
    assert bool(checkpoint.context) is not empty_checkpoint
    owner.add_messages(
        (Message(role="assistant", content="Finished"), Message(role="user", content="Follow up")),
    )
    owner.begin_run()
    missing = Mock(return_value=None)
    monkeypatch.setattr(store, "load_reference", missing)
    dispatch = backend.compact_async if asynchronous else backend.compact
    dispatch.reset_mock()
    first = CompactionResult(
        items=(Message(role="user", content="Previously covered and request 3"),),
    )
    uncovered = [
        Message(role="user", content="request 3"),
        Message(role="assistant", content="answer 3"),
    ]
    if capacity_known:
        _summary_headroom(backend, -1)
        dispatch.side_effect = [first, _result()]
        request = context.prepare(None)
        compacted = (
            asyncio.run(feature.compact_if_needed_async(23_000, request=request))
            if asynchronous
            else feature.compact_if_needed(23_000, request=request)
        )
        expected = [[*checkpoint.context, uncovered[0]], [*first.items, uncovered[1]]]
    else:
        owner.context_window = None
        dispatch.return_value = _result()
        compacted = asyncio.run(feature.compact_async()) if asynchronous else feature.compact()
        expected = [uncovered]

    assert compacted
    missing.assert_not_called()
    assert [call.args[0] for call in dispatch.call_args_list] == expected
    assert all(call.kwargs["native"] is False for call in dispatch.call_args_list)
    assert owner.session.checkpoint().boundary > checkpoint.boundary


@pytest.mark.parametrize("mode", ["append", "prepend"])
def test_dropping_the_opening_preserves_empty_checkpoint_coverage(tmp_path, monkeypatch, mode):
    """Summarize the newly dropped opening without reloading history already discarded."""
    messages = _history()
    messages[2] = Message(
        role="assistant",
        content="Archived report",
        context=(_quoted_attachment(),),
    )
    store = MemorySessionStore()
    feature, owner, backend, *_, context = _feature(
        tmp_path,
        session=Session(messages=messages),
        session_store=store,
        mode=mode,
    )
    context.configure(ApplicationSettings(context=ContextSettings(mode="off")))
    backend.native_compaction_support = Mock(return_value=False)
    backend.compact.return_value = CompactionResult(items=())
    assert feature.compact()
    previous = owner.session.checkpoint()
    assert previous.empty_summary
    assert previous.coverage.opening == (0, 1)
    assert 2 < previous.coverage.cut and 2 not in previous.coverage.tail

    owner.add_messages(
        (Message(role="assistant", content="Finished"), Message(role="user", content="Follow up")),
    )
    owner.begin_run()
    pending = ToolCall(call_id="pending", name="lookup", arguments="{}")
    request = context.prepare(None)
    _settle_generation(
        context,
        owner,
        request,
        Response(answer="", reasoning="", items=(pending,), usage=Usage(input_tokens=4000)),
    )
    missing = Mock(return_value=None)
    monkeypatch.setattr(store, "load_reference", missing)
    backend.count_generation = Mock(
        side_effect=lambda items, **kwargs: 40_000 if messages[0] in items else 1_200,
    )
    backend.compact.reset_mock()
    backend.compact.side_effect = lambda items, *, replay, **kwargs: _result().model_copy(
        update={"replayed": replay is not None},
    )

    assert feature.compact()

    missing.assert_not_called()
    checkpoint = owner.session.checkpoint()
    assert checkpoint.coverage.opening == ()
    summary = backend.compact.call_args
    assert summary.args[0][:2] == messages[:2]
    assert summary.args[0][2:] == owner.messages[previous.coverage.cut : checkpoint.coverage.cut]
    first_replay = backend.compact.call_args_list[0].kwargs["replay"]
    if mode == "append":
        assert first_replay.items == request.input
    else:
        assert first_replay is None
    assert owner.session.recovery_state().pending_calls[0].call == pending


@pytest.mark.parametrize("mode", ["append", "prepend"])
@pytest.mark.parametrize("drop_opening", [False, True])
def test_wider_rebuild_keeps_empty_checkpoint_history_discarded(
    tmp_path,
    monkeypatch,
    mode,
    drop_opening,
):
    """Expanding the budget must not pull a discarded snapshot into the retained tail."""
    messages = _history()
    archived_index = 12
    messages[archived_index] = Message(
        role="assistant",
        content="Superseded report",
        context=(_quoted_attachment(),),
    )
    store = MemorySessionStore()
    feature, owner, backend, *_ = _feature(
        tmp_path,
        session=Session(messages=messages),
        session_store=store,
        mode=mode,
    )
    backend.compact.return_value = CompactionResult(items=())
    backend.count_generation = Mock(
        side_effect=lambda items, **kwargs: (
            40_000 if drop_opening and messages[0] in items else 1200
        ),
    )
    owner.context_window = 8192
    assert feature.compact()
    previous = owner.session.checkpoint()
    assert previous.empty_summary and archived_index < previous.coverage.cut
    assert archived_index not in previous.coverage.tail
    assert bool(previous.coverage.opening) is not drop_opening

    owner.context_window = 32768
    owner.add_messages(
        (
            Message(role="assistant", content="Finished"),
            Message(role="user", content="Follow-up request"),
        ),
    )
    owner.begin_run()
    pending = ToolCall(call_id="pending", name="lookup", arguments="{}")
    owner.add_message(pending)
    missing = Mock(return_value=None)
    monkeypatch.setattr(store, "load_reference", missing)

    assert feature.compact()

    missing.assert_not_called()
    current = owner.session.checkpoint()
    assert current.coverage.cut >= previous.coverage.cut
    assert archived_index not in current.coverage.tail
    assert current.coverage.opening == previous.coverage.opening
    assert owner.session.recovery_state().pending_calls[0].call == pending


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("mode", ["append", "prepend"])
def test_empty_portable_checkpoint_keeps_the_pending_tool_round(tmp_path, asynchronous, mode):
    """Publish an empty summary with its coverage and preserve the pending call on reload."""
    feature, owner, backend, interaction, *_, context = _feature(
        tmp_path,
        session=Session(messages=_history(), tokens=31_000),
        mode=mode,
    )
    context.configure(ApplicationSettings(context=ContextSettings(mode="off")))
    backend.native_compaction_support = Mock(return_value=False)
    owner.begin_run()
    pending = ToolCall(call_id="pending", name="lookup", arguments="{}")
    _settle_generation(
        context,
        owner,
        context.prepare(None),
        Response(answer="", reasoning="", items=(pending,), usage=Usage(input_tokens=4000)),
    )
    history = tuple(owner.session.messages)
    dispatch = backend.compact_async if asynchronous else backend.compact
    dispatch.return_value = CompactionResult(items=(), replayed=mode == "append")

    compacted = (
        asyncio.run(feature.compact_if_needed_async(31_000))
        if asynchronous
        else feature.compact_if_needed(31_000)
    )

    assert compacted
    dispatch.assert_called_once()
    assert (dispatch.call_args.kwargs["replay"] is not None) == (mode == "append")
    assert dispatch.call_args.args[0]
    restored = Session.deserialize(owner.session.serialize())
    assert tuple(restored.messages) == history
    assert restored.checkpoint().context == ()
    assert restored.checkpoint().empty_summary
    request, call = restored.model_context()[-2:]
    assert request == history[-2]
    assert isinstance(call, ToolCall)
    assert (call.name, call.arguments) == (pending.name, pending.arguments)
    assert restored.recovery_state().pending_calls[0].call == pending
    interaction.warning.assert_not_called()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("limit", [False, True])
def test_overflow_falls_back_to_canonical_history_if_checkpoint_update_fails(
    tmp_path,
    asynchronous,
    limit,
):
    """Retain canonical replay when a smaller update beside the checkpoint cannot finish."""
    history = _history()
    feature, owner, backend, *_, context = _feature(tmp_path, session=Session(messages=history))
    backend.compact.return_value = _result()
    assert feature.compact()
    checkpoint = owner.session.checkpoint()
    owner.add_messages(
        (Message(role="assistant", content="Finished"), Message(role="user", content="Follow up")),
    )
    owner.begin_run()
    _summary_headroom(backend, -1)
    dispatch = backend.compact_async if asynchronous else backend.compact
    dispatch.reset_mock()
    rejected = BackendCompactionInputLimitError("Summary too large") if limit else None
    dispatch.side_effect = [rejected, _result()]
    request = context.prepare(None)

    if asynchronous:
        compacted = asyncio.run(feature.compact_if_needed_async(23_000, request=request))
    else:
        compacted = feature.compact_if_needed(23_000, request=request)

    assert compacted
    first, fallback = dispatch.call_args_list
    assert first.args[0] == [*checkpoint.context, Message(role="user", content="request 3")]
    assert fallback.args[0] == history[2:9]
    assert owner.session.checkpoint().boundary > checkpoint.boundary


@pytest.mark.parametrize("asynchronous", [False, True])
def test_automatic_dispatch_splits_the_measured_overflow_before_sending(tmp_path, asynchronous):
    """An oversized preview goes straight to smaller requests and keeps tool rounds whole."""
    messages = _history()
    messages[2:2] = [
        ToolCall(name="read_report", call_id="archive", arguments="{}"),
        ToolResult(call_id="archive", output="The archive seal is saved in this result."),
    ]
    feature, owner, backend, *_, context = _feature(tmp_path, session=Session(messages=messages))
    owner.begin_run()
    _summary_headroom(backend, -1)
    method = backend.compact_async if asynchronous else backend.compact
    last_archived = Message(role="assistant", content="answer 2")

    def compact(items, **kwargs):
        """Reject the full preview if dispatch tries to submit it."""
        if any(isinstance(item, ToolCall) for item in items) and last_archived in items:
            raise BackendCompactionInputLimitError("Summary too large")
        return _result()

    method.side_effect = compact
    request = context.prepare(None)

    if asynchronous:
        outcome = asyncio.run(feature.compact_if_needed_async(23_000, request=request))
    else:
        outcome = feature.compact_if_needed(23_000, request=request)

    assert outcome
    assert method.call_count == 2
    first, second = method.call_args_list
    assert first.kwargs["native"] is second.kwargs["native"] is False
    call, tool_result, answer = first.args[0]
    assert isinstance(call, ToolCall) and call.name == "read_report"
    assert isinstance(tool_result, ToolResult) and tool_result.call_id == call.call_id
    assert tool_result.output == messages[3].output
    assert answer == messages[4]
    assert second.args[0] == [*_result().items, *messages[5:9]]
    assert owner.session.checkpoint().context == _result().items


@pytest.mark.parametrize("asynchronous", [False, True])
def test_automatic_dispatch_splits_the_large_items_in_a_measured_overflow(tmp_path, asynchronous):
    """Split the measured request before a smaller tail can mask its two oversized rounds."""
    messages = _history()
    messages[2:2] = [
        ToolCall(name="read_first", call_id="first", arguments="{}"),
        ToolResult(call_id="first", output="first record\n" + "\n" * 7000),
        ToolCall(name="read_second", call_id="second", arguments="{}"),
        ToolResult(call_id="second", output="second record\n" + "\n" * 7000),
    ]
    messages[6] = Message(role="assistant", content="The results were recorded. " * 20)
    feature, owner, backend, *_, context = _feature(tmp_path, session=Session(messages=messages))
    owner.begin_run()
    backend.portable_compaction_budget = Mock(return_value=estimate_context(messages[2:6]) + 40)
    _summary_headroom(backend, -1)
    dispatch = backend.compact_async if asynchronous else backend.compact

    def compact(items, **kwargs):
        """Accept only one large round alongside a rolling checkpoint."""
        if sum(isinstance(item, ToolResult) for item in items) > 1:
            raise BackendCompactionInputLimitError("Both reports exceed the summary budget.")
        return _result()

    dispatch.side_effect = compact
    request = context.prepare(None)

    if asynchronous:
        completed = asyncio.run(feature.compact_if_needed_async(23_000, request=request))
    else:
        completed = feature.compact_if_needed(23_000, request=request)

    assert completed
    assert [
        [item.name for item in call.args[0] if isinstance(item, ToolCall)]
        for call in dispatch.call_args_list
    ] == [["read_first"], ["read_second"]]
    assert owner.session.checkpoint().context == _result().items


def test_automatic_dispatch_keeps_an_indivisible_measured_overflow(tmp_path):
    """An oversized tool round leaves the previous window intact without a summary request."""
    messages = [
        Message(role="user", content="First request"),
        ToolCall(name="read_report", call_id="archive", arguments="{}"),
        ToolResult(call_id="archive", output="A large report"),
        *_history(turns=5)[3:],
    ]
    feature, owner, backend, interaction, *_, context = _feature(
        tmp_path,
        session=Session(messages=messages),
    )
    owner.begin_run()
    _summary_headroom(backend, -1)

    assert not feature.compact_if_needed(23_000, request=context.prepare(None))

    backend.compaction_headroom.assert_called_once()
    backend.compact.assert_not_called()
    backend.compaction_evidence.assert_not_called()
    assert not owner.session.compactions
    interaction.warning.assert_called_once_with(
        "A historical tool round or message exceeds the summary limit.",
    )


@pytest.mark.parametrize("cached", [False, True])
def test_async_compaction_slices_an_unmeasured_request_after_a_summary_preview(tmp_path, cached):
    """Use the same slicing policy for fresh and cached asynchronous previews."""
    messages = [
        Message(role="user", content="First request"),
        ToolCall(name="read_report", call_id="archive", arguments="{}"),
        ToolResult(call_id="archive", output="A large report"),
        *_history(turns=5)[3:],
    ]
    feature, owner, backend, *_, context = _feature(tmp_path, session=Session(messages=messages))
    owner.begin_run()
    _summary_headroom(backend, -1)
    backend.compaction_evidence = Mock(wraps=OpenAIBackend().compaction_evidence)
    backend.compact_async.return_value = _result()
    request = context.prepare(None)
    if cached:
        assert feature.needed(request=request)

    assert asyncio.run(feature.compact_if_needed_async(request=request))
    assert backend.compaction_headroom_async.await_count == (0 if cached else 1)
    backend.compaction_evidence.assert_called_once()
    assert backend.compact_async.await_count == 2
    assert owner.session.checkpoint().context == _result().items
    assert owner.session.messages == messages


@pytest.mark.parametrize("change", ["renderer", "native"])
def test_dispatch_does_not_split_from_a_stale_measurement(tmp_path, change):
    """An overflow measured for another render format or compaction route cannot force a split."""
    feature, owner, backend, *_, context = _feature(tmp_path, session=Session(messages=_history()))
    owner.begin_run()
    _summary_headroom(backend, -1)
    backend.token_count_scope = Mock(return_value="original renderer")
    backend.native_compaction_support = Mock(return_value=None if change == "native" else True)
    backend.compact.return_value = _result()

    assert feature.needed(23_000, request=context.prepare(None))
    if change == "renderer":
        backend.token_count_scope.return_value = "new renderer"
    else:
        backend.native_compaction_support.return_value = True
    assert feature.compact()

    backend.compact.assert_called_once()
    assert backend.compact.call_args.kwargs["native"] is True


@pytest.mark.parametrize("asynchronous", [False, True])
def test_summary_measurement_reuses_the_middle_across_tool_rounds(tmp_path, asynchronous):
    """An unchanged middle skips hydration and counting while a different middle is measured."""
    messages = _history()
    messages[2] = Message(role="assistant", content="Saved report", context=(_quoted_attachment(),))
    feature, owner, backend, *_, context = _feature(tmp_path, session=Session(messages=messages))
    owner.begin_run()
    _summary_headroom(backend, 1)
    owner.hydrate_context = Mock(wraps=owner.hydrate_context)
    owner.hydrate_context_async = AsyncMock(wraps=owner.hydrate_context_async)

    def check():
        """Check the planned summary before a continuation that fits."""
        request = context.prepare(None)
        if asynchronous:
            return asyncio.run(feature.compact_if_needed_async(23_000, request=request))
        return feature.compact_if_needed(23_000, request=request)

    assert not check()
    for call_id in ("first", "second"):
        items = (
            ToolCall(call_id=call_id, name="read_report", arguments="{}"),
            ToolResult(call_id=call_id, output="New result retained in the active turn"),
        )
        for item in items:
            if asynchronous:
                asyncio.run(owner.add_message_async(item))
            else:
                owner.add_message(item)
        assert not check()

    counter = backend.compaction_headroom_async if asynchronous else backend.compaction_headroom
    hydrate = owner.hydrate_context_async if asynchronous else owner.hydrate_context
    assert counter.call_count == hydrate.call_count == 1

    owner.add_messages(
        (Message(role="assistant", content="Settled"), Message(role="user", content="Next task")),
    )
    assert not check()
    assert counter.call_count == hydrate.call_count == 2
    assert Message(role="user", content="request 3") in counter.call_args.args[0]

    backend.token_count_scope = Mock(return_value="different renderer")
    assert not check()
    assert counter.call_count == hydrate.call_count == 3


def test_unavailable_summary_count_is_retried_with_the_same_history(tmp_path):
    """A fitting local estimate cannot suppress a later provider count of the same summary."""
    feature, owner, backend, *_, context = _feature(tmp_path, session=Session(messages=_history()))
    owner.begin_run()
    backend.compaction_headroom.side_effect = [
        CompactionHeadroom(1),
        CompactionHeadroom(0, measured=True),
    ]
    request = context.prepare(None)

    assert not feature.needed(23_000, request=request)
    assert feature.needed(23_000, request=request)
    assert backend.compaction_headroom.call_count == 2


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("change_during", ["hydration", "count"])
def test_summary_preview_rechecks_a_changed_generation_request(
    tmp_path,
    asynchronous,
    change_during,
):
    """A changed request cannot start a stale summary count or rebuild."""
    feature, owner, backend, *_, context = _feature(tmp_path, session=Session(messages=_history()))
    owner.begin_run()
    request = context.prepare(None)
    hydrate = owner.hydrate_context

    def hydrate_then_change(items):
        """Complete hydration before applying a live generation setting."""
        hydrated = hydrate(items)
        if change_during == "hydration":
            context.agent.hyperparameters.temperature = 0.5
        return hydrated

    def count_then_change(*args, **kwargs):
        """Return an overflowing count after a live generation setting may have changed."""
        if change_during == "count":
            context.agent.hyperparameters.temperature = 0.5
        return CompactionHeadroom(-1, measured=True)

    owner.hydrate_context = Mock(side_effect=hydrate_then_change)
    owner.hydrate_context_async = AsyncMock(side_effect=hydrate_then_change)
    backend.compaction_headroom.side_effect = count_then_change
    backend.compaction_headroom_async.side_effect = count_then_change
    backend.compact.return_value = backend.compact_async.return_value = _result()

    with pytest.raises(ProblemException, match="request changed before dispatch"):
        if asynchronous:
            asyncio.run(feature.compact_if_needed_async(23_000, request=request))
        else:
            feature.compact_if_needed(23_000, request=request)

    counter = backend.compaction_headroom_async if asynchronous else backend.compaction_headroom
    assert counter.call_count == (change_during == "count")
    backend.compact.assert_not_called()
    backend.compact_async.assert_not_awaited()
    assert not owner.session.compactions


@pytest.mark.parametrize("asynchronous", [False, True])
def test_summary_preview_uses_the_active_window_without_a_prepared_request(tmp_path, asynchronous):
    """The active window can be sized when no generation request has been prepared."""
    messages = _history()
    feature, owner, backend, *_, context = _feature(tmp_path, session=Session(messages=messages))
    owner.begin_run()
    owner.commit_model_window(owner.session.id, None, None, context.capture())
    _summary_headroom(backend, 1)

    if asynchronous:
        compacted = asyncio.run(feature.compact_if_needed_async(23_000))
        counter = backend.compaction_headroom_async
    else:
        compacted = feature.compact_if_needed(23_000)
        counter = backend.compaction_headroom

    assert not compacted
    counter.assert_called_once()
    assert counter.call_args.args[0] == messages[2:7]
    assert not owner.session.compactions


@pytest.mark.parametrize(
    "attachment",
    [False, True],
    ids=["unsplittable-turn", "retained-attachment"],
)
def test_automatic_schedule_can_wait_when_a_summary_would_not_help(tmp_path, attachment):
    """A large current request alone does not force compaction while generation can fit."""
    pending = (
        Message(role="user", content="Keep these rows", context=(_quoted_attachment(),))
        if attachment
        else Message(role="user", content="x" * 110_000)
    )
    feature, _, backend, *_, context = _feature(tmp_path, session=Session(messages=[pending]))

    assert not feature.compact_if_needed(23_000, request=context.prepare(None))
    backend.compact.assert_not_called()


@pytest.mark.parametrize("measured", [None, 1000, 30_000])
def test_automatic_schedule_prices_opaque_state_from_previous_usage(tmp_path, measured):
    """Opaque ciphertext size is irrelevant to the next native summary's token budget."""
    feature, owner, backend, *_ = _feature(tmp_path, session=Session(messages=_history()))
    backend.compact.return_value = _result(native=True)
    backend.count_generation = Mock(return_value=measured or 1000)
    assert feature.compact()
    if measured is None:
        old = owner.session.compactions[-1].model_copy(update={"input_tokens_after": None})
        owner.load_session(replace(owner.session, compactions=[old]))
    owner.add_message(Message(role="assistant", content="prior answer " * 1000))
    for index in range(5):
        owner.add_user_message(f"extra request {index}")
        owner.add_message(Message(role="assistant", content="Completed."))
    owner.add_user_message("Finish the current task")

    assert feature.needed(20_000) is (measured == 30_000)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_automatic_schedule_measures_portable_rebuild_when_native_update_is_unavailable(
    tmp_path,
    asynchronous,
):
    """An opaque replay can still need a canonical portable summary to advance."""
    history = _history()
    feature, owner, backend, *_, context = _feature(tmp_path, session=Session(messages=history))
    backend.compact.return_value = _result(native=True)
    backend.count_generation = Mock(return_value=1000)
    assert feature.compact()
    checkpoint = owner.session.checkpoint()
    owner.add_messages(
        (Message(role="assistant", content="Finished"), Message(role="user", content="Follow up")),
    )
    owner.begin_run()
    backend.native_compaction_support = Mock(return_value=False)
    assert checkpoint.context[0] in owner.model_context
    _summary_headroom(backend, -1)
    dispatch = backend.compact_async if asynchronous else backend.compact
    counter = backend.compaction_headroom_async if asynchronous else backend.compaction_headroom
    dispatch.reset_mock()
    dispatch.return_value = _result()
    request = context.prepare(None)

    if asynchronous:
        compacted = asyncio.run(feature.compact_if_needed_async(23_000, request=request))
    else:
        compacted = feature.compact_if_needed(23_000, request=request)

    assert compacted
    assert counter.call_args.args[0] == history[2:9]
    assert [call.args[0] for call in dispatch.call_args_list] == [
        history[2:5],
        [*_result().items, *history[5:9]],
    ]
    assert all(call.kwargs["native"] is False for call in dispatch.call_args_list)
    assert owner.session.checkpoint().boundary > checkpoint.boundary


def test_small_summary_can_wait_beyond_the_old_fixed_reserve(tmp_path):
    """Lightweight compaction can wait until the generation budget needs the space."""
    feature, manager, *_, context = _feature(tmp_path, session=Session(messages=_history()))
    manager.context_window = 131_072

    assert not feature.needed(114_688, request=context.prepare(None))
    assert not feature.needed(129_023, request=context.prepare(None))
    assert feature.needed(129_024, request=context.prepare(None))


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("attachment", [False, True])
def test_compaction_retires_the_completed_active_round_when_measured_replay_is_too_large(
    tmp_path,
    asynchronous,
    attachment,
):
    """Retire the completed round without resending a pinned request's attachment."""
    call = ToolCall(call_id="release", name="read", arguments="{}")
    result = ToolResult(call_id="release", output="The release seal is QUARTZ-82173.")
    feature, owner, backend, *_, context = _feature(tmp_path)
    owner.add_user_message(
        "Use the exact release seal from the report.",
        (_quoted_attachment(),) if attachment else (),
    )
    user = owner.session.messages[0]
    context.configure(ApplicationSettings(context=ContextSettings(mode="off")))
    owner.begin_run()
    admitted = context.prepare(None)
    _settle_generation(
        context,
        owner,
        admitted,
        Response(
            answer="",
            reasoning="",
            tool_calls=(call,),
            items=(call,),
            usage=Usage(total_tokens=30_000),
        ),
    )
    owner.add_message(result)
    request = context.prepare(None)
    backend.native_compaction_support = Mock(return_value=False)
    summary = Message(role="user", content="Conversation checkpoint: QUARTZ-82173.")
    dispatch = backend.compact_async if asynchronous else backend.compact
    dispatch.return_value = CompactionResult(items=(summary,))

    def measure(items, **kwargs):
        """Report overflow only while the original tool output stays in the replay."""
        return 31_000 if any(isinstance(item, ToolResult) for item in items) else 1000

    backend.count_generation = Mock(side_effect=measure)
    backend.count_generation_async = AsyncMock(side_effect=measure)

    if asynchronous:
        compacted = asyncio.run(feature.compact_if_needed_async(31_000, request=request))
    else:
        compacted = feature.compact_if_needed(31_000, request=request)

    assert compacted
    counts = backend.count_generation_async if asynchronous else backend.count_generation
    assert [
        any(isinstance(item, ToolResult) for item in counted.args[0])
        for counted in counts.call_args_list
    ] == [True, False]
    dispatch.assert_called_once()
    tool_call, tool_result = dispatch.call_args.args[0]
    assert tool_call.name == call.name
    assert tool_result.output == result.output
    assert tool_result.call_id == tool_call.call_id
    replay = dispatch.call_args.kwargs["replay"]
    if attachment:
        assert replay is None
    else:
        assert replay.items[-2:] == [call, result]
    assert owner.session.checkpoint().coverage.tail == (0,)
    assert owner.model_context[-2:] == [summary, user]
    assert owner.session.messages == [user, call, result]


def test_skips_no_context_and_empty_middle_needs_no_summary(tmp_path):
    """Warn about empty context and time a rebuild with no summary request."""
    feature, owner, backend, interaction, *_, context = _feature(tmp_path)
    assert feature.compact() is False
    interaction.warning.assert_called_once_with("There is no new session context to compact.")
    interaction.info.assert_not_called()
    owner.add_user_message("Only the active request")
    assert feature.compact_if_needed() is False
    assert feature.compact() is True
    backend.compact.assert_not_called()
    assert interaction.info.call_args.args[0].endswith("tokens in 0.00s.")
    checkpoint = owner.session.compactions[-1]
    assert checkpoint.context == ()
    assert checkpoint.coverage.tail == (0,)
    assert feature.compact() is False
    assert feature.can_compact() is False
    candidate = owner.session.window.model_copy(update={"checkpoint_id": None})
    request = replace(context.prepare(None), window=candidate)
    assert feature.needed(32768, request=request)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("outcome", ["unsupported", "empty"])
def test_empty_or_unsupported_middle_result_keeps_previous_window(tmp_path, asynchronous, outcome):
    """An unusable summary leaves the window eligible and produces no completion report."""
    feature, owner, backend, interaction, *_ = _feature(
        tmp_path,
        session=Session(messages=_history(), tokens=31_000),
    )
    method = backend.compact_async if asynchronous else backend.compact
    if outcome == "unsupported":
        method.side_effect = NotImplementedError
    else:
        method.return_value = None
    if asynchronous:
        completed = asyncio.run(feature.compact_if_needed_async())
    else:
        completed = feature.compact_if_needed()
    assert completed is False
    assert owner.session.window is None
    assert not owner.session.compactions
    assert owner.tokens == 31_000
    interaction.info.assert_called_once_with("Compacting session context...")
    problem = interaction.warning.call_args.args[0]
    assert (
        "does not support context compaction"
        if outcome == "unsupported"
        else "did not produce compacted context"
    ) in problem


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("automatic", [False, True], ids=["manual", "automatic"])
def test_reports_compaction_duration_through_checkpoint_commit(
    tmp_path,
    monkeypatch,
    asynchronous,
    automatic,
):
    """Report one elapsed duration including refitting and saving the replacement window."""
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(compaction_module, "perf_counter", lambda: clock.now)
    activity = Mock()
    monkeypatch.setattr(compaction_module, "telemetry_activity", activity)
    store = MemorySessionStore()
    feature, owner, backend, interaction, *_ = _feature(
        tmp_path,
        session=Session(messages=_history(), tokens=31_000),
        session_store=store,
    )
    save = store.save

    def summarize(*args, **kwargs):
        """Complete a summary after a controlled interval."""
        clock.now += 30.0
        return _result()

    def save_checkpoint(session, **options):
        """Advance the clock when the checkpoint save has completed."""
        session_id = save(session, **options)
        if session.compactions:
            clock.now += 2.5
        return session_id

    monkeypatch.setattr(store, "save", save_checkpoint)
    if asynchronous:
        backend.compact_async.side_effect = summarize
        backend.count_generation_async = AsyncMock(side_effect=[40_000, 1_200])
        compact = feature.compact_if_needed_async if automatic else feature.compact_async
        completed = asyncio.run(compact())
    else:
        backend.compact.side_effect = summarize
        backend.count_generation = Mock(side_effect=[40_000, 1_200])
        compact = feature.compact_if_needed if automatic else feature.compact
        completed = compact()

    assert completed
    assert len(store.load(owner.session.id).compactions) == 1
    assert interaction.info.call_args_list == [
        call("Compacting session context..."),
        call("Compacted session context to an estimated 1.2k tokens in 1min 2.5s."),
    ]
    assert activity.call_args_list == [
        call("compaction.started", component="compaction", model="default-model"),
        call(
            "compaction.completed",
            component="compaction",
            input_tokens_before=31_000,
            input_tokens_after=1_200,
            duration_seconds=62.5,
        ),
    ]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_retains_opening_and_recent_turns_around_middle(tmp_path, asynchronous):
    """Replace only the captured middle and pass the agent's portable summary controls."""
    messages = _history()
    feature, owner, backend, interaction, *_, context = _feature(
        tmp_path,
        session=Session(messages=messages, tokens=31_000),
    )
    controls = GenerationHyperparameters(temperature=0, reasoning_effort="none")
    context.replace_agent(replace(context.agent, hyperparameters=controls))
    method = backend.compact_async if asynchronous else backend.compact
    method.return_value = _result()
    if asynchronous:
        assert asyncio.run(feature.compact_if_needed_async())
    else:
        assert feature.compact_if_needed()
    submitted = method.call_args.args[0]
    assert [item.content for item in submitted] == [
        "first answer",
        "request 1",
        "answer 1",
        "request 2",
        "answer 2",
    ]
    assert method.call_args.kwargs == {
        "model": "default-model",
        "capacity": 32768,
        "native": True,
        "prefix": True,
        "replay": None,
        "hyperparameters": controls,
        "validate_target": ANY,
        "checkpoint_items": 0,
        "retained_request": None,
    }
    checkpoint = owner.session.compactions[-1]
    assert checkpoint.boundary == len(messages)
    assert checkpoint.coverage.opening == (0, 1)
    assert checkpoint.coverage.tail == tuple(range(7, len(messages)))
    assert checkpoint.input_tokens_before == 31_000
    assert checkpoint.input_tokens_after == owner.tokens > 10
    reconstructed = owner.session.model_context()
    assert isinstance(reconstructed[0], DeveloperInput)
    assert "project guidance" in reconstructed[0].content
    assert reconstructed[1:3] == messages[:2]
    assert reconstructed[3] == _result().items[0]
    assert reconstructed[4:] == messages[7:]
    request = context.prepare(None)
    assert checkpoint.input_tokens_after == estimate_context(
        reconstructed,
        instructions=request.leading,
        tools=request.window.tools,
    )
    assert owner.messages == messages
    assert "estimated" in interaction.info.call_args.args[0]


def test_native_headroom_failure_uses_only_canonical_middle_for_portable_fallback(tmp_path):
    """An unmeasurable opaque block never becomes durable continuation data."""
    feature, owner, backend, *_, context = _feature(
        tmp_path,
        session=Session(messages=_history(), tokens=30000),
    )
    context.configure(ApplicationSettings(context=ContextSettings(mode="off")))
    backend.compact.side_effect = [_result(native=True), _result()]
    backend.count_generation = Mock(side_effect=[None, 1200])
    assert feature.compact()
    assert backend.compact.call_count == 2
    assert backend.compact.call_args.kwargs["native"] is False
    assert all(isinstance(item, Message) for item in backend.compact.call_args.args[0])
    assert owner.session.compactions[-1].context == _result().items
    assert owner.tokens == 1200


@pytest.mark.parametrize("mandatory_tail_fits", [False, True])
def test_unfit_portable_candidate_keeps_original_context(tmp_path, mandatory_tail_fits):
    """Preserve the current context even when its mandatory tail fits only without a summary."""
    history = _history()
    feature, owner, backend, interaction, *_ = _feature(
        tmp_path,
        session=Session(messages=history, tokens=29000),
    )
    summary = _result()
    backend.compact.return_value = summary

    def count(items, **kwargs):
        """Reject every rebuild that includes a generated summary."""
        if mandatory_tail_fits and summary.items[0] not in items:
            return 1200
        return 40000

    backend.count_generation = Mock(side_effect=count)
    assert feature.compact() is False
    assert not owner.session.compactions
    assert (history[0] in backend.compact.call_args.args[0]) is mandatory_tail_fits
    assert "exceed the available context limit" in interaction.warning.call_args.args[0]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_unfit_opening_is_summarized_before_abandoning_a_pending_tool_round(tmp_path, asynchronous):
    """Use a measured minimal replay while retaining the active request and its pending call."""
    history = _history()
    call = ToolCall(name="read_reference", call_id="pending", arguments="{}")
    messages = [*history, call]
    feature, owner, backend, *_ = _feature(tmp_path, session=Session(messages=messages))
    owner.begin_run()
    backend.native_compaction_support = Mock(return_value=False)
    compact = backend.compact_async if asynchronous else backend.compact
    compact.return_value = _result()

    def count(items, **kwargs):
        """Price the retained opening at its provider size after rendering the request."""
        return 40_000 if history[0] in items else 1_200

    measure = AsyncMock(side_effect=count) if asynchronous else Mock(side_effect=count)
    if asynchronous:
        backend.count_generation_async = measure
    else:
        backend.count_generation = measure

    assert asyncio.run(feature.compact_async()) if asynchronous else feature.compact()

    checkpoint = owner.session.checkpoint()
    assert checkpoint.coverage.opening == ()
    assert checkpoint.coverage.tail == (len(history) - 1, len(history))
    assert compact.call_args.args[0] == history[:-1]
    assert owner.messages == messages
    assert owner.session.recovery_state().pending_calls[0].call == call


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("fallback", ["fits", "empty", "limited"])
def test_oversized_append_checkpoint_tries_prepend_before_retiring_more_history(
    tmp_path,
    asynchronous,
    fallback,
):
    """Try the standalone prompt before summarizing the opening alongside the middle."""
    history = _history(turns=1)
    answer = "Prior work and verified outcomes. " * 540
    pending = "Active requirements. " * 3600
    feature, owner, backend, interaction, *_, context = _feature(
        tmp_path,
        session=Session(messages=history[:2]),
    )
    context.configure(ApplicationSettings(context=ContextSettings(mode="off")))
    backend.native_compaction_support = Mock(return_value=False)
    request = context.prepare(None)
    reply = Message(role="assistant", content=answer)
    _settle_generation(
        context,
        owner,
        request,
        Response(answer=answer, reasoning="", items=(reply,), usage=Usage(total_tokens=6500)),
    )
    owner.add_user_message(pending)
    owner.begin_run()
    compact = backend.compact_async if asynchronous else backend.compact
    compact.side_effect = [
        CompactionResult(
            items=(Message(role="user", content="Continuation state. " * 1300),),
            replayed=True,
        ),
        {
            "fits": _result(),
            "empty": None,
            "limited": BackendCompactionInputLimitError("The portable summary cannot fit."),
        }[fallback],
        None,
    ]

    compacted = asyncio.run(feature.compact_async()) if asynchronous else feature.compact()
    assert compacted is (fallback == "fits"), interaction.warning.call_args

    append, prepend, *remaining = compact.call_args_list
    assert append.kwargs["replay"] is not None
    assert append.args[0] == prepend.args[0] == [reply]
    assert prepend.kwargs["replay"] is None
    assert prepend.kwargs["native"] is False
    checkpoint = owner.session.checkpoint()
    if compacted:
        assert not remaining
        assert checkpoint.context == _result().items
        assert owner.model_context[-1] == Message(role="user", content=pending)
    else:
        (minimum,) = remaining
        assert minimum.args[0] == [*history[:2], reply]
        assert minimum.kwargs["replay"] is None
        assert checkpoint is None
        assert owner.session.window == request.window


@pytest.mark.parametrize("asynchronous", [False, True])
def test_over_budget_checkpoint_retries_with_one_fewer_complete_turn(tmp_path, asynchronous):
    """Summarize the widened middle on a smaller rebuild without replaying the same fork."""
    messages = _history()
    feature, owner, backend, *_, context = _feature(
        tmp_path,
        session=Session(messages=messages[:-2]),
    )
    context.configure(ApplicationSettings(context=ContextSettings(mode="off")))
    backend.native_compaction_support = Mock(return_value=False)
    request = context.prepare(None)
    _settle_generation(
        context,
        owner,
        request,
        Response(
            answer=messages[-2].content,
            reasoning="",
            items=(messages[-2],),
            usage=Usage(total_tokens=25_000),
        ),
    )
    owner.add_user_message(messages[-1].content)
    compact = backend.compact_async if asynchronous else backend.compact
    compact.return_value = _result()
    measure = AsyncMock if asynchronous else Mock
    count = measure(side_effect=[40000, 1200])
    if asynchronous:
        backend.count_generation_async = count
    else:
        backend.count_generation = count

    assert asyncio.run(feature.compact_async()) if asynchronous else feature.compact()

    first, second = compact.call_args_list
    assert first.args[0] == messages[2:7]
    replay = first.kwargs["replay"]
    assert replay.items == request.input
    assert replay.items[: -replay.retained_tail][-1] == messages[6]
    assert second.args[0] == messages[2:9]
    assert second.kwargs["replay"] is None
    checkpoint = owner.session.checkpoint()
    assert checkpoint.coverage.opening == (0, 1)
    assert checkpoint.coverage.tail == tuple(range(9, len(messages)))
    assert checkpoint.boundary == len(messages)
    assert checkpoint.input_tokens_after == 1200
    assert count.call_count == 2
    assert owner.messages == messages

    count.side_effect = [40000, 1200]
    assert (
        asyncio.run(feature.compact_async(retry=True))
        if asynchronous
        else feature.compact(retry=True)
    )

    repair = compact.call_args
    assert repair.args[0] == [*_result().items, *messages[9:11]]
    assert repair.kwargs["checkpoint_items"] == len(_result().items)
    assert owner.session.checkpoint().coverage.tail == tuple(range(11, len(messages)))
    assert compact.call_count == 3
    assert owner.messages == messages


@pytest.mark.parametrize("layout", ["leading", "inline", "suffix"])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_rebuild_reserves_disclosure_headroom_without_sending_facts(tmp_path, layout, asynchronous):
    """Budget default disclosure while keeping the backend estimator's inputs stable."""
    feature, owner, backend, interaction, *_, context = _feature(
        tmp_path,
        session=Session(messages=_history()),
    )
    backend.instruction_layout = lambda model: layout
    backend.compact.return_value = backend.compact_async.return_value = _result()
    available = owner.context_window - backend.generation_reserve(owner.context_window)
    estimate = AsyncMock(return_value=available) if asynchronous else Mock(return_value=available)
    if asynchronous:
        backend.count_generation_async = estimate
    else:
        backend.count_generation = estimate

    outcome = asyncio.run(feature.compact_async()) if asynchronous else feature.compact()

    assert outcome is False
    assert not owner.session.compactions
    assert "exceed the available context limit" in interaction.warning.call_args.args[0]
    assert "<environment_context>" not in (estimate.call_args.kwargs["instructions"] or "")
    assert "<environment_context>" not in repr(estimate.call_args.args[0])

    context.configure(ApplicationSettings(context=ContextSettings(mode="off")))
    outcome = asyncio.run(feature.compact_async()) if asynchronous else feature.compact()

    assert outcome is True
    assert owner.tokens == available


@pytest.mark.parametrize("native", [False, True])
def test_async_compaction_rechecks_headroom_after_disclosure_changes(tmp_path, native):
    """An update during async instruction validation affects the fit of the candidate."""
    feature, owner, backend, interaction, *_, context = _feature(
        tmp_path,
        session=Session(messages=_history()),
    )
    context.configure(ApplicationSettings(context=ContextSettings(mode="off")))
    backend.compact.return_value = _result()
    assert feature.compact()
    previous = owner.session.checkpoint()
    owner.add_message(Message(role="assistant", content="Finished the previous request"))
    owner.add_user_message("Continue from the completed work")
    available = owner.context_window - backend.generation_reserve(owner.context_window)
    backend.compact_async.return_value = _result()
    if native:
        backend.compact_async.side_effect = [_result(native=True), _result()]
        backend.count_generation_async = AsyncMock(side_effect=[available, 1200])
    else:
        backend.count_generation_async = AsyncMock(return_value=available)

    async def compact_with_live_update():
        """Enable disclosure while the compactor is waiting for revalidation."""
        validating = asyncio.Event()
        updated = asyncio.Event()
        validate = context.check_rebuild_async

        async def wait_for_update(window):
            """Suspend instruction validation at its public async boundary."""
            validating.set()
            await updated.wait()
            return await validate(window)

        context.check_rebuild_async = wait_for_update
        async with asyncio.TaskGroup() as group:
            pending = group.create_task(feature.compact_async())
            await asyncio.wait_for(validating.wait(), timeout=5)
            context.configure(ApplicationSettings(context=ContextSettings(mode="basic")))
            updated.set()
        return pending.result()

    assert asyncio.run(compact_with_live_update()) is native
    if native:
        assert backend.compact_async.await_count == 2
        assert backend.compact_async.call_args.kwargs["native"] is False
        assert owner.session.checkpoint().context == _result().items
        assert owner.tokens == 1200
        assert 0 < context.rebuild_guidance_tokens(owner.session.window) <= available - owner.tokens
    else:
        assert backend.compact_async.await_count == 5
        assert owner.session.compactions == [previous]
        assert "exceed the available context limit" in interaction.warning.call_args.args[0]


@pytest.mark.parametrize("change", ["reasoning", "disclosure", "renderer"])
def test_async_checkpoint_commit_rejects_a_stale_generation_budget(tmp_path, change):
    """Preserve the previous checkpoint when live input invalidates a counted candidate."""
    feature, owner, backend, interaction, _, agent, context = _feature(
        tmp_path,
        session=Session(messages=_history()),
    )
    context.configure(ApplicationSettings(context=ContextSettings(mode="off")))
    backend.supports_reasoning_updates = lambda model: True
    backend.compact.return_value = _result()
    assert feature.compact()
    previous = owner.session.checkpoint()
    owner.add_message(Message(role="assistant", content="Finished the previous request"))
    owner.add_user_message("Continue from the completed work")
    backend.compact_async.return_value = _result()
    available = owner.context_window - backend.generation_reserve(owner.context_window)
    backend.count_generation_async = AsyncMock(return_value=available - 10)

    async def compact_with_live_update():
        """Pause either final validation or acquisition of the session writer lock."""
        waiting = asyncio.Event()
        updated = asyncio.Event()
        validate = context.check_rebuild_async

        async def wait_for_input_change(window):
            """Allow the effort or renderer to change after the candidate was counted."""
            if change in ("reasoning", "renderer"):
                waiting.set()
                await updated.wait()
            return await validate(window)

        async def blocking(function, *args):
            """Allow a disclosure change before the writer acquires the commit lock."""
            if change == "disclosure" and function.__name__ == "acquire":
                waiting.set()
                await updated.wait()
            return await asyncio.to_thread(function, *args)

        context.check_rebuild_async = wait_for_input_change
        owner.set_async_blocking_runner(blocking)
        async with asyncio.TaskGroup() as group:
            pending = group.create_task(feature.compact_async())
            await asyncio.wait_for(waiting.wait(), timeout=5)
            if change == "reasoning":
                agent.hyperparameters.reasoning_effort = "high"
            elif change == "renderer":
                backend.token_count_scope = lambda model: "changed renderer"
            else:
                context.configure(ApplicationSettings(context=ContextSettings(mode="basic")))
            updated.set()
        return pending.result()

    assert not asyncio.run(compact_with_live_update())
    assert owner.session.compactions == [previous]
    assert "changed during compaction" in interaction.warning.call_args.args[0]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("change", ["disclosure", "model", "capacity", "renderer"])
def test_checkpoint_rejects_invalidated_fit_before_publication(tmp_path, asynchronous, change):
    """Keep the earlier SQLite checkpoint when the counted request becomes stale."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="fixture")
    feature, owner, backend, interaction, *_, context = _feature(
        tmp_path,
        session=Session(messages=_history(), workspace_id="fixture"),
        session_store=store,
    )
    context.configure(ApplicationSettings(context=ContextSettings(mode="off")))
    backend.compact.return_value = _result()
    assert feature.compact()
    previous = owner.session.checkpoint()
    owner.add_message(Message(role="assistant", content="Finish the previous request"))
    owner.add_user_message("Continue after the previous checkpoint")
    saved = store.load(owner.session.id)
    available = owner.context_window - backend.generation_reserve(owner.context_window)
    backend.count_generation = Mock(return_value=available - 10)
    backend.compact_async.return_value = _result()
    backend.count_generation_async = AsyncMock(return_value=available - 10)

    def update():
        """Change the live state after counting the candidate."""
        if change == "disclosure":
            context.configure(ApplicationSettings(context=ContextSettings(mode="basic")))
        elif change == "model":
            backend.default_model = "other-model"
        elif change == "renderer":
            backend.token_count_scope = lambda model: "changed renderer"
        else:
            owner.context_window = 8192

    async def compact_with_late_change():
        """Change the next request while its candidate checkpoint waits for publication."""
        saving = asyncio.Event()
        updated = asyncio.Event()

        async def blocking(function, *args):
            """Delay the blocking work until the live settings have changed."""
            if any(isinstance(value, Session) and len(value.compactions) == 2 for value in args):
                saving.set()
                await updated.wait()
            return await asyncio.to_thread(function, *args)

        owner.set_async_blocking_runner(blocking)
        async with asyncio.TaskGroup() as group:
            attempt = group.create_task(feature.compact_async())
            await asyncio.wait_for(saving.wait(), timeout=5)
            update()
            updated.set()
        return attempt.result()

    check_rebuild = context.check_rebuild

    def check_rebuild_then_update(window):
        """Change the settings at the end of synchronous instruction validation."""
        current = check_rebuild(window)
        update()
        return current

    context.check_rebuild = check_rebuild_then_update
    assert not (asyncio.run(compact_with_late_change()) if asynchronous else feature.compact())
    assert owner.session.compactions == [previous]
    assert store.load(saved.id) == saved
    assert "changed during compaction" in interaction.warning.call_args.args[0]


def test_appended_input_replays_once_after_captured_frontier(tmp_path):
    """A turn admitted while the provider summarizes is outside the checkpoint coverage."""
    messages = _history()
    feature, owner, backend, *_ = _feature(
        tmp_path,
        session=Session(messages=messages, tokens=29000),
    )
    captured_end = len(messages)

    async def complete(*args, **kwargs):
        """Admit a new user item before the provider returns its summary."""
        await owner.add_user_message_async("while compacting")
        return _result()

    backend.compact_async.side_effect = complete
    assert asyncio.run(feature.compact_async())
    assert owner.session.compactions[-1].boundary == captured_end
    texts = [item.content for item in owner.model_context if isinstance(item, Message)]
    assert texts.count("while compacting") == 1
    assert texts[-2:] == ["active request", "while compacting"]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_compaction_refuses_a_competing_session_owner(tmp_path, asynchronous):
    """Refuse competing execution before sending any history to the backend."""
    store = MemorySessionStore()
    session = Session(messages=_history())
    contender = SessionManager(session=Session(id=session.id), session_store=store)
    feature, owner, backend, *_ = _feature(
        tmp_path,
        session=session,
        session_store=store,
    )
    backend.compact.return_value = backend.compact_async.return_value = _result()

    with (
        contender.execution(),
        pytest.raises(SessionExecutionConflictError, match="already executing"),
    ):
        if asynchronous:
            asyncio.run(feature.compact_async())
        else:
            feature.compact()

    assert not owner.session.compactions
    backend.compact.assert_not_called()
    backend.compact_async.assert_not_awaited()


@pytest.mark.parametrize("asynchronous", [False, True])
def test_compaction_keeps_its_session_selected_until_completion(tmp_path, asynchronous):
    """A compaction holds ownership of its selected session until the checkpoint is committed."""
    feature, owner, backend, *_ = _feature(
        tmp_path,
        session=Session(messages=_history()),
    )
    backend.compact.return_value = _result()
    assert feature.compact()
    original = owner.session
    checkpoint = original.checkpoint()
    owner.add_message(Message(role="assistant", content="finish earlier request"))
    owner.add_user_message("another request")
    replacement = Session(messages=[Message(role="user", content="Different conversation")])

    def provider_result(*args, **kwargs):
        """Check that the provider cannot be followed by a session replacement mid-operation."""
        with pytest.raises(SessionExecutionConflictError, match="already executing"):
            owner.load_session(replacement)
        return _result()

    if asynchronous:
        backend.compact_async = AsyncMock(side_effect=provider_result)
        assert asyncio.run(feature.compact_async())
    else:
        backend.compact.side_effect = provider_result
        assert feature.compact()

    assert owner.session is original
    assert original.compactions[0] == checkpoint
    assert original.checkpoint().boundary == len(original.messages)
    owner.load_session(replacement)
    assert owner.session is replacement and not replacement.compactions


def test_sync_compaction_keeps_the_window_when_checkpoint_publication_conflicts(tmp_path):
    """Keep the original window and withhold success if the writer rejects a checkpoint."""
    feature, owner, backend, interaction, *_, context = _feature(
        tmp_path,
        session=Session(messages=_history()),
    )
    window = context.capture()
    owner.commit_model_window(owner.session.id, None, None, window)
    owner.commit_model_window = Mock(
        side_effect=ModelWindowConflictError("The captured window was superseded."),
    )
    backend.compact.return_value = _result()

    assert not feature.compact()

    assert owner.session.window == window
    assert not owner.session.compactions
    interaction.info.assert_called_once_with("Compacting session context...")
    interaction.warning.assert_called_once_with(
        "The session, model settings, or instruction sources changed during compaction.",
    )


def test_async_cancellation_keeps_checkpoint_and_effective_window(tmp_path):
    """Cancelling before provider completion leaves the committed prefix in place."""
    feature, owner, backend, *_ = _feature(
        tmp_path,
        session=Session(messages=_history(), tokens=29000),
    )
    backend.compact.return_value = _result()
    assert feature.compact()
    window = owner.session.window
    checkpoint = owner.session.compactions[-1]
    owner.add_message(Message(role="assistant", content="The active answer"))
    owner.add_user_message("a new active request")

    async def cancel_attempt():
        """Cancel the task after the provider has received the captured plan."""
        started = asyncio.Event()

        async def wait_for_cancellation(*args, **kwargs):
            """Leave provider completion pending until cancelled."""
            started.set()
            await asyncio.Event().wait()

        backend.compact_async.side_effect = wait_for_cancellation
        attempt = asyncio.create_task(feature.compact_async())
        await started.wait()
        attempt.cancel()
        with pytest.raises(asyncio.CancelledError):
            await attempt

    asyncio.run(cancel_attempt())
    assert owner.session.window == window
    assert owner.session.compactions == [checkpoint]


@pytest.mark.parametrize("outcome", ["queued", "persisted", "restore_fails"])
def test_async_cancellation_at_sqlite_checkpoint_replacement(tmp_path, monkeypatch, outcome):
    """Keep cancellation free of success output and restore consistent checkpoint state."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="fixture")
    feature, owner, backend, interaction, *_, context = _feature(
        tmp_path,
        session=Session(messages=_history(), workspace_id="fixture"),
        session_store=store,
    )
    backend.compact.return_value = backend.compact_async.return_value = _result()
    assert feature.compact()
    interaction.info.reset_mock()
    owner.add_message(Message(role="assistant", content="Finish the previous turn"))
    owner.add_user_message("Continue from the saved context")
    saved = store.load(owner.session.id)
    monkeypatch.setattr(
        sqlite_store_module,
        "utc_now",
        Mock(return_value=saved.updated_at + timedelta(seconds=1)),
    )
    context.configure(ApplicationSettings(app=AppSettings(agent_name="Pending name")))
    if outcome == "restore_fails":
        save = store.save

        def fail_restore(session, **options):
            """Inject a storage failure only for the compensating write."""
            if session.revision > saved.revision and session.compactions == saved.compactions:
                raise OSError("Restoration failed")
            return save(session, **options)

        monkeypatch.setattr(store, "save", fail_restore)

    async def cancel_at_write():
        """Request cancellation immediately before or after the replacement is saved."""
        waiting = asyncio.Event()
        release = asyncio.Event()

        async def blocking(function, *args):
            """Expose the replacement save at its asynchronous worker boundary."""
            if not any(isinstance(part, Session) and len(part.compactions) == 2 for part in args):
                return await asyncio.to_thread(function, *args)
            if outcome != "queued":
                value = await asyncio.to_thread(function, *args)
            waiting.set()
            await release.wait()
            return value if outcome != "queued" else await asyncio.to_thread(function, *args)

        owner.set_async_blocking_runner(blocking)
        attempt = asyncio.create_task(feature.compact_async())
        await asyncio.wait_for(waiting.wait(), 5)
        attempt.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError) as error:
            await attempt
        if outcome == "restore_fails":
            assert error.value.__notes__ == [
                "Restoring the previous checkpoint failed with OSError.",
            ]
            return
        restored = await asyncio.to_thread(store.load, saved.id)
        assert owner.session.created_at == restored.created_at
        assert owner.session.updated_at == restored.updated_at
        await owner.add_user_message_async("The writer can continue after cancellation")

    asyncio.run(cancel_at_write())
    interaction.info.assert_called_once_with("Compacting session context...")
    restored = store.load(saved.id)
    assert restored.compactions == owner.session.compactions
    assert restored.window == owner.session.window
    if outcome == "restore_fails":
        assert restored.compactions[:-1] == saved.compactions
        assert restored.window.settings.agent_name == "Pending name"
        return
    assert restored.compactions == saved.compactions
    assert restored.window == saved.window
    assert restored.messages[:-1] == saved.messages
    assert restored.messages[-1].content == "The writer can continue after cancellation"
    assert context.pending("app.agent_name") is not None
    assert context.capture().settings.agent_name == "Pending name"


def test_bound_candidate_changes_are_atomic_with_validation(tmp_path):
    """A stale instruction candidate never adopts its pending settings."""
    feature, owner, backend, interaction, instructions, agent, context = _feature(tmp_path)
    owner.add_user_message("opening")
    assert feature.compact()
    original = owner.session.window
    candidate = ModelWindow(
        id="candidate",
        route=backend.route,
        model="default-model",
        layout="inline",
        settings=WindowSettings(agent_name="Updated"),
        baseline=instructions.prepare(replace(agent, identity="Updated")),
        tools=(),
    )
    context.capture = Mock(return_value=candidate)
    context.capture_async = AsyncMock(return_value=candidate)
    context.check_rebuild = Mock(return_value=False)
    context.apply_window = Mock()
    assert not feature.compact()
    assert owner.session.window == original
    context.apply_window.assert_not_called()
    assert "changed during compaction" in interaction.warning.call_args.args[0]
    context.check_rebuild_async = AsyncMock(return_value=True)
    assert asyncio.run(feature.compact_async())
    assert owner.session.window.settings.agent_name == "Updated"
    assert owner.session.compactions[0].boundary == owner.session.compactions[1].boundary
    context.apply_window.assert_called_once_with(owner.session.window)


def test_async_portable_rebuild_resumes_from_canonical_middle_when_native_count_is_unavailable(
    tmp_path,
):
    """Async fallback estimates the portable rebuild before publishing the same capture."""
    feature, owner, backend, *_ = _feature(
        tmp_path,
        session=Session(messages=_history(), tokens=30000),
    )
    backend.compact_async.side_effect = [_result(native=True), _result()]
    backend.count_generation_async = AsyncMock(side_effect=[None, 1200])
    assert asyncio.run(feature.compact_async())
    assert backend.compact_async.await_count == 2
    assert backend.compact_async.call_args.kwargs["native"] is False
    assert owner.session.compactions[-1].context == _result().items


@pytest.mark.parametrize("asynchronous", [False, True])
def test_lower_capacity_abandons_unfit_pending_prefix(tmp_path, asynchronous):
    """An oversized instruction and tool prefix fails before any inference."""
    feature, owner, backend, interaction, *_ = _feature(
        tmp_path,
        session=Session(messages=_history(), tokens=30000),
    )
    owner.context_window = 16
    if asynchronous:
        assert not asyncio.run(feature.compact_async())
    else:
        assert not feature.compact()
    interaction.warning.assert_called_once_with(
        "The rebuilt request would exceed the available context limit.",
    )
    assert not owner.session.compactions
    backend.compact.assert_not_called()
    backend.compact_async.assert_not_called()


def test_repeated_compaction_reuses_eligible_coverage_once(tmp_path):
    """A later summary includes the checkpoint and each newly uncovered item once."""
    feature, owner, backend, *_, context = _feature(
        tmp_path,
        session=Session(messages=_history(), tokens=30000),
    )
    context.configure(ApplicationSettings(context=ContextSettings(mode="off")))
    backend.compact.return_value = _result()
    assert feature.compact()
    old = owner.session.compactions[-1]
    owner.add_message(Message(role="assistant", content="finish active"))
    owner.add_user_message("new active")
    request = context.prepare(None)
    _settle_generation(context, owner, request)
    backend.native_compaction_support = Mock(return_value=False)

    assert feature.compact()

    input_items = backend.compact.call_args.args[0]
    assert input_items[0] == old.context[0]
    assert [item.content for item in input_items[1:]] == ["request 3", "answer 3"]
    replay = backend.compact.call_args.kwargs["replay"]
    assert replay.items == request.input[:6]
    assert replay.items[3] == old.context[0]
    assert owner.session.compactions[-1].boundary > old.boundary


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    ("state", "text"),
    [
        ("dispatched", "Find the exact identifiers in the earlier report."),
        ("undispatched", "This request has not been sent."),
        ("pending", "This request has been admitted but has no reply."),
        ("large", "A" * 1025),
        ("large", "é" * 600),
        ("blank", " "),
        ("no user", "An imported assistant message."),
    ],
    ids=["sent", "unsent", "pending", "long", "multibyte", "blank", "assistant"],
)
def test_standalone_update_uses_only_bounded_dispatched_user_text(
    tmp_path,
    asynchronous,
    state,
    text,
):
    """Use a reference during summarization without making it affect compaction scheduling."""
    history = (
        _history() if state != "no user" else [Message(role="assistant", content="Earlier work")]
    )
    feature, owner, backend, *_, context = _feature(
        tmp_path,
        session=Session(messages=history, tokens=30000),
        mode="prepend",
    )
    owner.begin_run()
    backend.compact.return_value = backend.compact_async.return_value = _result()
    assert feature.compact()
    first_checkpoint = owner.session.checkpoint()
    assert backend.compact.call_args.kwargs["retained_request"] is None
    owner.add_message(Message(role="assistant", content="Previous turn completed"))
    if state == "undispatched":
        owner.add_user_message("Earlier request")
        _settle_generation(context, owner, context.prepare(None))
    message = Message(role="assistant" if state == "no user" else "user", content=text)
    owner.add_message(message)
    request = context.prepare(None)
    if state == "pending":
        owner.commit_model_window(
            request.session_id,
            request.previous_window,
            request.previous_checkpoint,
            request.window,
            dispatch=request.dispatch,
        )
    elif state != "undispatched":
        _settle_generation(context, owner, request)
    _summary_headroom(backend, 0)

    if asynchronous:
        assert asyncio.run(feature.compact_if_needed_async(2000, request=context.prepare(None)))
        dispatch = backend.compact_async
        preview = backend.compaction_headroom_async
    else:
        assert feature.compact_if_needed(2000, request=context.prepare(None))
        dispatch = backend.compact
        preview = backend.compaction_headroom

    expected = text if state == "dispatched" else None
    assert "retained_request" not in preview.call_args.kwargs
    assert dispatch.call_args.kwargs["retained_request"] == expected
    if expected is not None:
        assert message not in dispatch.call_args.args[0]
        assert message in owner.session.model_context()
    assert owner.session.checkpoint() != first_checkpoint


def test_initial_standalone_summary_can_use_the_dispatched_request(tmp_path):
    """The active question can guide relevance before there is a previous checkpoint."""
    feature, owner, backend, *_, context = _feature(
        tmp_path,
        session=Session(messages=_history(), tokens=30000),
        mode="prepend",
    )
    owner.begin_run()
    call = ToolCall(call_id="call_lookup", name="lookup", arguments="{}")
    response = Response(answer="", reasoning="", items=(call,))
    _settle_generation(context, owner, context.prepare(None), response)
    backend.compact.return_value = _result()

    assert feature.compact()

    assert backend.compact.call_args.kwargs["retained_request"] == "active request"
    tail = owner.session.checkpoint().coverage.tail
    assert owner.session.messages.index(call) in tail


@pytest.mark.parametrize("mode", ["append", "prepend"])
@pytest.mark.parametrize(
    ("question", "expected"),
    [
        (
            "Which identifier was approved in the earlier report?",
            "Which identifier was approved in the earlier report?\n\nKeep the answer brief.",
        ),
        ("é" * 510, None),
    ],
    ids=["complete-group", "over-budget"],
)
def test_compaction_focus_uses_the_whole_dispatched_request_group(
    tmp_path,
    mode,
    question,
    expected,
):
    """Quote every part of the bound request or summarize without a lookup scope."""
    feature, owner, backend, *_, context = _feature(
        tmp_path,
        session=Session(messages=_history()[:-1]),
        mode=mode,
    )
    context.configure(ApplicationSettings(context=ContextSettings(mode="off")))
    backend.native_compaction_support = Mock(return_value=False)
    owner.add_user_message(question)
    owner.add_user_message("Keep the answer brief.")
    user_messages = owner.session.messages[-2:]
    owner.begin_run()
    call = ToolCall(call_id="pending", name="lookup", arguments="{}")
    _settle_generation(
        context,
        owner,
        context.prepare(None),
        Response(answer="", reasoning="", items=(call,), usage=Usage(input_tokens=4000)),
    )
    backend.compact.return_value = _result()

    assert feature.compact()

    summary = backend.compact.call_args
    assert summary.kwargs["retained_request"] == expected
    assert (summary.kwargs["replay"] is not None) == (mode == "append")
    assert all(message not in summary.args[0] for message in user_messages)
    assert owner.session.model_context()[-3:-1] == user_messages


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("complete", [False, True])
def test_full_prefix_replay_preserves_the_pending_tool_round(tmp_path, asynchronous, complete):
    """Use the settled input only when it ends after a complete tool round."""
    history = _history()
    call = ToolCall(call_id="earlier", name="lookup", arguments="{}")
    output = ToolResult(call_id=call.call_id, output="Approved handoff")
    pending = ToolCall(call_id="pending", name="lookup", arguments="{}")
    history.append(call)
    if complete:
        history.append(output)
    feature, owner, backend, *_, context = _feature(tmp_path, session=Session(messages=history))
    context.configure(ApplicationSettings(context=ContextSettings(mode="off")))
    backend.native_compaction_support = Mock(return_value=False)
    owner.begin_run()
    request = context.prepare(None)
    _settle_generation(
        context,
        owner,
        request,
        Response(answer="", reasoning="", usage=Usage(input_tokens=4000)),
    )
    if not complete:
        owner.add_message(output)
    owner.add_response(Response(answer="", reasoning="", tool_calls=(pending,), items=(pending,)))
    expected_history = tuple(owner.session.messages)
    dispatch = backend.compact_async if asynchronous else backend.compact
    dispatch.return_value = _result()

    compacted = asyncio.run(feature.compact_async()) if asynchronous else feature.compact()

    assert compacted
    replay = dispatch.call_args.kwargs["replay"]
    if complete:
        assert replay.items == request.input
        assert replay.retained_tail >= 2
        replayed_call, replayed_result = replay.items[-2:]
        assert isinstance(replayed_call, ToolCall)
        assert isinstance(replayed_result, ToolResult)
        assert replayed_result.call_id == replayed_call.call_id
        assert replayed_result.output == output.output
    else:
        assert replay.retained_tail == 0
        assert not any(isinstance(item, (ToolCall, ToolResult)) for item in replay.items)
    assert all(
        not isinstance(item, ToolCall) or item.call_id != pending.call_id for item in replay.items
    )
    assert tuple(owner.session.messages) == expected_history
    retained = owner.session.checkpoint().coverage.tail
    assert [owner.session.messages[index] for index in retained][-3:] == [call, output, pending]
    assert owner.session.recovery_state().pending_calls[-1].call == pending


@pytest.mark.parametrize("asynchronous", [False, True])
def test_append_replays_the_safe_tail_before_a_retained_attachment(tmp_path, asynchronous):
    """Keep the previous dispatch reusable and retain the whole private pending turn."""
    feature, owner, backend, *_, context = _feature(
        tmp_path,
        session=Session(messages=_history()),
    )
    context.configure(ApplicationSettings(context=ContextSettings(mode="off")))
    backend.native_compaction_support = Mock(return_value=False)
    owner.begin_run()
    prior = context.prepare(None)
    answer = Message(role="assistant", content="The historical record is available.")
    _settle_generation(
        context,
        owner,
        prior,
        Response(
            answer=answer.content,
            reasoning="",
            items=(answer,),
            usage=Usage(input_tokens=4000),
        ),
    )
    owner.add_user_message("Look up the current record", (_quoted_attachment(),))
    attached = owner.session.messages[-1]
    latest = context.prepare(None)
    pending = ToolCall(call_id="pending", name="lookup", arguments="{}")
    _settle_generation(
        context,
        owner,
        latest,
        Response(answer="", reasoning="", items=(pending,), usage=Usage(input_tokens=4200)),
    )
    dispatch = backend.compact_async if asynchronous else backend.compact
    dispatch.return_value = _result()

    compacted = asyncio.run(feature.compact_async()) if asynchronous else feature.compact()

    assert compacted
    replay = dispatch.call_args.kwargs["replay"]
    assert replay.items == latest.input[:-1] == [*prior.input, answer]
    assert replay.retained_tail > 0
    assert attached not in dispatch.call_args.args[0]
    request, call = owner.session.model_context()[-2:]
    assert request == attached
    assert isinstance(call, ToolCall)
    assert (call.name, call.arguments) == (pending.name, pending.arguments)
    assert owner.session.recovery_state().pending_calls[-1].call == pending


@pytest.mark.parametrize("missing_summary", [False, True])
def test_repeated_compaction_requires_content_for_the_previously_covered_middle(
    tmp_path,
    missing_summary,
):
    """Reuse a fully retained prefix and recover canonical history if a summary is missing."""
    messages = _history(turns=13)
    initial_end = 11 if missing_summary else 3
    feature, owner, backend, *_, context = _feature(
        tmp_path,
        session=Session(messages=messages[:initial_end]),
    )
    context.configure(ApplicationSettings(context=ContextSettings(mode="off")))
    backend.native_compaction_support = Mock(return_value=False)
    backend.compact.return_value = _result()
    assert feature.compact()
    previous = owner.session.checkpoint()
    assert bool(previous.context) is missing_summary
    if missing_summary:
        owner.session.compactions[-1] = previous.model_copy(update={"context": ()})
    for item in messages[initial_end:]:
        owner.add_message(item)
    request = context.prepare(None)
    _settle_generation(context, owner, request)

    assert feature.compact()

    summary = backend.compact.call_args
    assert summary.args[0][0] == messages[2]
    if missing_summary:
        assert summary.kwargs["replay"] is None
    else:
        assert messages[2] in summary.kwargs["replay"].items
    assert owner.session.messages == messages


@pytest.mark.parametrize("asynchronous", [False, True])
def test_portable_compaction_reports_reasoning_fallback(tmp_path, asynchronous):
    """Portable summary generation exposes fallback warnings and keeps the configured effort."""
    feature, owner, backend, interaction, _, agent, _ = _feature(
        tmp_path,
        session=Session(messages=_history()),
        mode="prepend",
    )
    owner.context_window = 32768
    backend.native_compaction_support = Mock(return_value=False)
    agent.hyperparameters.reasoning_effort = "high"
    warning = "Configured reasoning effort 'high' was rejected by the provider."
    reporter = None

    @contextmanager
    def generation_warnings(report):
        """Attach the summary request's user-facing warning sink."""
        nonlocal reporter
        reporter = report
        try:
            yield
        finally:
            reporter = None

    def compact(*_args, hyperparameters, **_kwargs):
        """Simulate a completed summary after falling back."""
        if reporter is not None:
            reporter(warning)
        assert hyperparameters.reasoning_effort == "high"
        return _result()

    backend.generation_warnings = generation_warnings
    backend.compact.side_effect = compact
    backend.compact_async = AsyncMock(side_effect=compact)

    compacted = asyncio.run(feature.compact_async()) if asynchronous else feature.compact()

    assert compacted
    interaction.warning.assert_called_once_with(warning)
    assert reporter is None
    assert agent.hyperparameters.reasoning_effort == "high"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "history_kind",
    ["tool-round", "encrypted", "binary", "unavailable", "revoked", "route-changed", "prepend"],
)
def test_compaction_forks_only_an_eligible_ordered_prefix(tmp_path, asynchronous, history_kind):
    """Replay resolved history in order and retain the isolated path when replay is unsafe."""
    history = _history()
    call = ToolCall(call_id="call_lookup", name="lookup", arguments="{}")
    tool_output = ToolResult(call_id=call.call_id, output="The handoff label is BLUE")
    history[2:2] = [call, tool_output]
    if history_kind == "encrypted":
        history.insert(2, Reasoning(content="", encrypted_content="private state"))
    if history_kind == "binary":
        content = b"\x89PNG\r\n\x1a\n"
        handle, version = content_identity(content)
        history[4] = Message(
            role="assistant",
            content="Saved image",
            context=(
                ContextReference(
                    kind="file",
                    path="snapshot.png",
                    content=content,
                    included_bytes=len(content),
                    size_bytes=len(content),
                    truncated=False,
                    handle=handle,
                    version=version,
                    media_type="image/png",
                ),
            ),
        )
    feature, owner, backend, *_, context = _feature(tmp_path, session=Session(messages=history))
    context.configure(ApplicationSettings(context=ContextSettings(mode="off")))
    if history_kind == "prepend":
        feature.mode = "prepend"
    owner.context_window = 32768
    backend.native_compaction_support = Mock(return_value=False)
    request = context.prepare(None)
    window = (
        request.window.model_copy(update={"provider_state_start": 0})
        if history_kind == "encrypted"
        else request.window
    )
    _settle_generation(context, owner, request, window=window)
    hydrate = owner.hydrate_context

    def hydrate_prefix(items):
        """Change or deny replay at the artifact loading boundary when requested."""
        if items and isinstance(items[0], DeveloperInput) and items[0] == request.input[0]:
            if history_kind == "unavailable":
                raise ValueError("Historical artifact unavailable for replay")
            if history_kind == "revoked":
                backend.token_count_scope = lambda _model: "changed request format"
        return hydrate(items)

    owner.hydrate_context = Mock(side_effect=hydrate_prefix)
    owner.hydrate_context_async = AsyncMock(side_effect=hydrate_prefix)
    dispatch = backend.compact_async if asynchronous else backend.compact

    def compact(*_args, validate_target, **_kwargs):
        """Check admission if the selected backend changes after sizing."""
        if history_kind == "route-changed":
            context.replace_backend(model_backend(route="replacement:model"))
            validate_target()
        return _result()

    dispatch.side_effect = compact
    compacted = asyncio.run(feature.compact_async()) if asynchronous else feature.compact()

    assert compacted is (history_kind != "route-changed")
    dispatch.assert_called_once()
    replay = dispatch.call_args.kwargs["replay"]
    if history_kind == "tool-round":
        cut = owner.session.checkpoint().coverage.cut
        assert replay.items == request.input[: cut + 1]
        assert call not in replay.items  # The seeded provider IDs were rewritten on admission.
        assert any(
            isinstance(item, ToolResult) and item.output == tool_output.output
            for item in replay.items
        )
        assert replay.instructions == request.instructions
        assert history[cut] not in replay.items
    elif history_kind == "route-changed":
        assert not owner.session.compactions
    else:
        assert replay is None


@pytest.mark.parametrize("asynchronous", [False, True])
def test_native_size_estimate_does_not_rule_out_append_compaction(tmp_path, asynchronous):
    """Let the backend size an eligible appendix when the speculative native input cannot fit."""
    history = _history()
    history[2] = Message(role="assistant", content="A report with an earlier decision. " * 4000)
    feature, owner, backend, *_, context = _feature(tmp_path, session=Session(messages=history))
    context.configure(ApplicationSettings(context=ContextSettings(mode="off")))
    backend.native_compaction_support = Mock(return_value=None)
    dispatch = backend.compact_async if asynchronous else backend.compact
    dispatch.return_value = _result()
    request = context.prepare(None)
    _settle_generation(
        context,
        owner,
        request,
        Response(answer="", reasoning="", usage=Usage(total_tokens=30_000)),
    )

    assert asyncio.run(feature.compact_async()) if asynchronous else feature.compact()

    dispatch.assert_called_once()
    assert not dispatch.call_args.kwargs["native"]
    cut = owner.session.checkpoint().coverage.cut
    assert dispatch.call_args.kwargs["replay"].items == request.input[: cut + 1]


def test_compaction_preserves_the_prefix_across_a_tool_round(tmp_path):
    """Keep the rebuilt prefix stable as the pending call receives its result."""
    feature, owner, backend, *_, context = _feature(tmp_path, session=Session(messages=_history()))
    backend.compact.return_value = _result()
    owner.begin_run()
    call = ToolCall(call_id="call_lookup", name="lookup", arguments="{}")
    owner.add_response(Response(answer="", reasoning="", items=(call,), tool_calls=(call,)))

    assert feature.compact()
    rebuilt = owner.session.window
    guidance = context.prepare(None).input[0].content

    assert "A recorded tool result completes its matching call" in guidance
    owner.add_message(ToolResult(call_id=call.call_id, output="Verified"))
    assert context.prepare(None).input[0].content == guidance
    assert Session.deserialize(owner.session.serialize()).window == rebuilt


def test_async_compaction_declines_to_pin_empty_fresh_history(tmp_path):
    """Manual compaction before any input leaves the agent window unpinned."""
    feature, owner, backend, *_ = _feature(tmp_path)
    assert not asyncio.run(feature.compact_async())
    assert owner.session.window is None
    backend.compact_async.assert_not_called()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("phase", ["summary", "rebuild"])
def test_standalone_compaction_rechecks_the_target_after_hydrating(tmp_path, asynchronous, phase):
    """Prevent stale summary dispatch and token counting after a live backend change."""
    feature, owner, backend, interaction, *_, context = _feature(
        tmp_path,
        session=Session(messages=_history()),
        mode="prepend",
    )
    inference = Mock(return_value=_result())
    backend.count_generation = Mock(return_value=1200)
    backend.count_generation_async = AsyncMock(return_value=1200)
    replacement = model_backend(route="replacement:model")
    hydrate = owner.hydrate_context

    def compact(*_args, validate_target=None, **_kwargs):
        """Apply the provider's target check before its request leaves Loop."""
        if validate_target is not None:
            validate_target()
        return inference()

    def hydrate_then_switch(items):
        """Replace the live backend while loading the selected prompt."""
        value = hydrate(items)
        is_rebuild = isinstance(items[0], DeveloperInput)
        if is_rebuild == (phase == "rebuild"):
            context.replace_backend(replacement)
        return value

    owner.hydrate_context = Mock(side_effect=hydrate_then_switch)
    owner.hydrate_context_async = AsyncMock(side_effect=hydrate_then_switch)
    backend.compact.side_effect = backend.compact_async.side_effect = compact

    rebuilt = asyncio.run(feature.compact_async()) if asynchronous else feature.compact()

    assert rebuilt is False
    assert inference.call_count == (phase == "rebuild")
    backend.count_generation.assert_not_called()
    backend.count_generation_async.assert_not_awaited()
    assert not owner.session.compactions
    assert "changed during compaction" in interaction.warning.call_args.args[0]


def test_compaction_rejects_an_unsupported_portable_mode(tmp_path):
    """A compactor accepts only the append and prepend modes."""
    feature, *_ = _feature(tmp_path)

    with pytest.raises(ValueError, match="Compaction mode must be 'append' or 'prepend'"):
        feature.mode = "other"

    assert feature.mode == "append"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_portable_summary_without_reported_capacity(tmp_path, asynchronous, empty):
    """Without a reported capacity, a bounded portable summary must still complete."""
    feature, owner, backend, *_ = _feature(tmp_path, session=Session(messages=_history()))
    owner.context_window = None
    method = backend.compact_async if asynchronous else backend.compact
    method.return_value = None if empty else _result()
    if asynchronous:
        outcome = asyncio.run(feature.compact_async())
    else:
        outcome = feature.compact()
    assert outcome is not empty
    assert method.call_args.kwargs["native"] is False
    assert bool(owner.session.compactions) is not empty


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("empty_first_batch", [False, True])
def test_oversized_standalone_input_replans_with_portable_batches(
    tmp_path,
    asynchronous,
    empty_first_batch,
):
    """After a full rejection, retry only the smaller portable requests."""
    feature, owner, backend, *_ = _feature(tmp_path, session=Session(messages=_history()))
    method = backend.compact_async if asynchronous else backend.compact
    rolling = CompactionResult(items=()) if empty_first_batch else _result()
    method.side_effect = [
        BackendCompactionInputLimitError("Summary too large"),
        rolling,
        _result(),
    ]

    outcome = asyncio.run(feature.compact_async()) if asynchronous else feature.compact()

    assert outcome is True
    original, first, second = method.call_args_list
    assert first.kwargs["native"] is second.kwargs["native"] is False
    summary_count = len(rolling.items)
    assert first.args[0] + second.args[0][summary_count:] == original.args[0]
    assert first.args[0] and second.args[0][summary_count:]
    assert second.args[0][:summary_count] == list(rolling.items)
    assert owner.session.checkpoint().context == _result().items


@pytest.mark.parametrize("asynchronous", [False, True])
def test_portable_batch_can_use_more_than_half_the_input_budget(tmp_path, asynchronous):
    """A historical message gets the available input space beside the actual rolling summary."""
    older = Message(role="assistant", content="x" * 54_000)
    newer = Message(role="assistant", content="y" * 48_000)
    history = [
        Message(role="user", content="first request"),
        older,
        Message(role="user", content="another historical request"),
        newer,
        *_history(),
    ]
    feature, owner, backend, *_ = _feature(tmp_path, session=Session(messages=history))
    owner.context_window = None
    method = backend.compact_async if asynchronous else backend.compact
    first = _result()
    method.return_value = first

    outcome = asyncio.run(feature.compact_async()) if asynchronous else feature.compact()

    assert outcome is True
    initial, next_batch = [call.args[0] for call in method.call_args_list]
    assert older in initial and newer not in initial
    assert next_batch[0] == first.items[0] and newer in next_batch
    assert owner.session.checkpoint().context == first.items


@pytest.mark.parametrize("asynchronous", [False, True])
def test_portable_fallback_checks_a_tool_round_that_exceeds_the_local_estimate(
    tmp_path,
    asynchronous,
):
    """A provider can accept an indivisible round that the portable planner estimates too large."""
    output = "stock " * 20_000
    history = [
        Message(role="user", content="First request"),
        ToolCall(name="read_report", call_id="archive", arguments="{}"),
        ToolResult(call_id="archive", output=output),
        *_history(turns=5)[3:],
    ]
    feature, owner, backend, *_ = _feature(tmp_path, session=Session(messages=history))
    owner.begin_run()
    owner.context_window = None
    method = backend.compact_async if asynchronous else backend.compact
    method.return_value = _result()

    compacted = asyncio.run(feature.compact_async()) if asynchronous else feature.compact()

    assert compacted
    method.assert_called_once()
    call, tool_result = method.call_args.args[0]
    assert isinstance(call, ToolCall)
    assert tool_result == ToolResult(call_id=call.call_id, output=output)
    assert method.call_args.kwargs["native"] is False


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("divisible", [False, True])
def test_portable_compaction_splits_only_complete_history_on_measured_overflow(
    tmp_path,
    asynchronous,
    divisible,
):
    """Retry at whole tool-round boundaries and keep history when a round cannot fit."""
    history = [
        Message(role="user", content="first request"),
        ToolCall(name="read_text_file", call_id="archive", arguments='{"path":"archive"}'),
        ToolResult(call_id="archive", output='{"ok":true,"result":"archive text"}'),
    ]
    if divisible:
        history.append(Message(role="assistant", content="Archive recorded"))
    for index in range(4):
        history.append(Message(role="user", content=f"request {index}"))
        history.append(Message(role="assistant", content="Completed."))
    history.append(Message(role="user", content="current request"))
    feature, owner, backend, interaction, *_ = _feature(tmp_path, session=Session(messages=history))
    owner.context_window = None
    method = backend.compact_async if asynchronous else backend.compact
    method.side_effect = [
        BackendCompactionInputLimitError("Summary too large"),
        _result(),
        _result(),
    ]

    outcome = asyncio.run(feature.compact_async()) if asynchronous else feature.compact()

    assert outcome is divisible
    if divisible:
        original, first, second = [call.args[0] for call in method.call_args_list]
        assert first == original[:2]
        assert [type(item) for item in first] == [ToolCall, ToolResult]
        assert second == [*_result().items, *original[2:]]
        assert owner.session.checkpoint().context == _result().items
    else:
        method.assert_called_once()
        interaction.warning.assert_called_once_with("Summary too large")
        assert not owner.session.compactions


@pytest.mark.parametrize("asynchronous", [False, True])
def test_portable_batches_stop_when_the_backend_rejects_a_summary_and_an_indivisible_item(
    tmp_path,
    asynchronous,
):
    """A known oversized combined request leaves the previous window intact."""
    history = [
        Message(role="user", content="first request"),
        Message(role="assistant", content="x" * 51_000),
        Message(role="user", content="another historical request"),
        Message(role="assistant", content="y" * 51_000),
        *_history(),
    ]
    feature, owner, backend, interaction, *_ = _feature(tmp_path, session=Session(messages=history))
    owner.context_window = None
    method = backend.compact_async if asynchronous else backend.compact
    summary = Message(role="user", content="z" * 90000)
    method.side_effect = [
        CompactionResult(items=(summary,)),
        BackendCompactionInputLimitError("Summary too large"),
    ]

    outcome = asyncio.run(feature.compact_async()) if asynchronous else feature.compact()

    assert outcome is False
    assert method.call_count == 2
    assert method.call_args.args[0] == [summary, history[3]]
    interaction.warning.assert_called_once_with("Summary too large")
    assert not owner.session.compactions


@pytest.mark.parametrize("asynchronous", [False, True])
def test_ineligible_native_output_is_replaced_once_with_portable_context(tmp_path, asynchronous):
    """Replay compatibility is checked before estimating or writing a native candidate."""
    feature, owner, backend, *_ = _feature(tmp_path, session=Session(messages=_history()))
    backend.can_replay_checkpoint = Mock(side_effect=[False, True])
    method = backend.compact_async if asynchronous else backend.compact
    method.side_effect = [_result(native=True), _result()]
    if asynchronous:
        assert asyncio.run(feature.compact_async())
    else:
        assert feature.compact()
    assert owner.session.compactions[-1].context == _result().items


@pytest.mark.parametrize("asynchronous", [False, True])
def test_repeated_native_compaction_uses_measured_cost_instead_of_wire_size(tmp_path, asynchronous):
    """Opaque bytes do not disqualify a measured checkpoint from a repeated rebuild."""
    feature, owner, backend, *_ = _feature(tmp_path, session=Session(messages=_history()))
    native = CompactionContextItem(
        data={"type": "compaction", "encrypted_content": "opaque" * 32000},
    )
    backend.compact.return_value = CompactionResult(items=(native,))
    backend.count_generation = Mock(return_value=1000)
    assert feature.compact()
    owner.add_message(Message(role="assistant", content="finish earlier request"))
    owner.add_user_message("another request")
    method = backend.compact_async if asynchronous else backend.compact
    method.return_value = _result()

    if asynchronous:
        assert asyncio.run(feature.compact_async())
    else:
        assert feature.compact()

    assert method.call_args.args[0][0] == native
    assert method.call_args.kwargs.get("native", True)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_rejected_prior_checkpoint_restarts_summarization_from_canonical_history(
    tmp_path,
    asynchronous,
):
    """An opaque continuation error must not silently lose its covered canonical content."""
    feature, owner, backend, *_ = _feature(tmp_path, session=Session(messages=_history()))
    backend.compact.return_value = _result()
    assert feature.compact()
    owner.add_message(Message(role="assistant", content="finish earlier request"))
    owner.add_user_message("another request")
    method = backend.compact_async if asynchronous else backend.compact
    method.side_effect = [None, _result()]
    if asynchronous:
        assert asyncio.run(feature.compact_async())
    else:
        assert feature.compact()
    canonical = method.call_args.args[0]
    assert all(isinstance(item, Message) for item in canonical)
    assert canonical[0].content == "first answer"


def test_async_unfit_or_stale_attempt_never_commits(tmp_path):
    """Headroom and captured instruction checks both precede async persistence."""
    feature, owner, backend, interaction, instructions, agent, context = _feature(
        tmp_path,
        session=Session(messages=_history()),
    )
    backend.compact_async.return_value = _result()
    backend.count_generation_async = AsyncMock(return_value=99999)
    assert not asyncio.run(feature.compact_async())
    assert "context limit" in interaction.warning.call_args.args[0]
    candidate = ModelWindow(
        id="candidate",
        route=backend.route,
        model="default-model",
        layout="inline",
        settings=WindowSettings(agent_name="Assistant"),
        baseline=instructions.prepare(agent),
        tools=(),
    )
    backend.count_generation_async.return_value = 1024
    context.capture_async = AsyncMock(return_value=candidate)
    context.check_rebuild_async = AsyncMock(return_value=False)
    assert not asyncio.run(feature.compact_async())
    assert "changed during compaction" in interaction.warning.call_args.args[0]
    assert not owner.session.compactions


@pytest.mark.parametrize("eligible_before_planning", [False, True])
def test_ineligible_earlier_coverage_is_not_used_to_compact_again(
    tmp_path,
    eligible_before_planning,
):
    """Previously stored provider blocks are optional when the active route cannot replay them."""
    feature, owner, backend, *_ = _feature(tmp_path, session=Session(messages=_history()))
    backend.compact.return_value = _result()
    assert feature.compact()
    owner.add_message(Message(role="assistant", content="finish earlier request"))
    owner.add_user_message("another request")
    backend.can_replay_checkpoint = Mock(
        side_effect=[True, False, True] if eligible_before_planning else [False, True],
    )
    assert feature.compact()
    assert all(isinstance(item, Message) for item in backend.compact.call_args.args[0])
