"""Test turn retention and bounded semantic summary batches."""

import pytest

from loop import Message, Session, ToolCall, ToolResult
from loop.backend import estimate_context
from loop.compaction.planning import CompactionLimitError, RetainedContext, portable_batches


def test_long_active_turn_splits_only_after_a_completed_parallel_round():
    """Keep the active request and whole tool rounds when the earlier round is too large."""
    messages = [
        Message(role="user", content="Opening request"),
        Message(role="assistant", content="Opening answer"),
        Message(role="user", content="Active request"),
        ToolCall(call_id="reused", name="left", arguments="{}"),
        ToolCall(call_id="right", name="right", arguments="{}"),
        ToolResult(call_id="reused", output="x" * 5000),
        ToolResult(call_id="right", output="result for right"),
        ToolCall(call_id="reused", name="continue", arguments="{}"),
        ToolResult(call_id="reused", output="result from the later call"),
    ]
    session = Session(messages=messages)
    retained = RetainedContext.candidates(session, 500)[0]
    assert retained.coverage.opening == (0,)
    assert retained.coverage.tail == (2, 7, 8)
    assert retained.middle == (1, 3, 4, 5, 6)
    assert retained.end == len(messages)
    with pytest.raises(CompactionLimitError, match="active request and its tool round"):
        RetainedContext.candidates(session, 10)


@pytest.mark.parametrize("completed", [False, True])
def test_last_active_tool_round_is_eligible_only_after_all_results_arrive(completed):
    """Keep the request while moving an oversized, fully completed round into the middle."""
    messages = [
        Message(role="user", content="Active request"),
        ToolCall(call_id="left", name="read", arguments="{}"),
        ToolCall(call_id="right", name="read", arguments="{}"),
        ToolResult(call_id="left", output="x" * 5000),
    ]
    if completed:
        messages.append(ToolResult(call_id="right", output="Other result"))
    session = Session(messages=messages)

    if not completed:
        with pytest.raises(CompactionLimitError, match="active request and its tool round"):
            RetainedContext.candidates(session, 500)
        return

    (retained,) = RetainedContext.candidates(session, 500)

    assert retained.coverage.cut == len(messages)
    assert retained.coverage.tail == (0,)
    assert retained.middle == (1, 2, 3, 4)


def test_opening_is_deduplicated_when_it_also_belongs_to_recent_tail():
    """Use canonical indices to retain first-user additions exactly once."""
    session = Session(
        messages=[
            Message(role="user", content="First opening"),
            Message(role="user", content="First addition"),
            Message(role="assistant", content="Settled"),
            Message(role="user", content="Active"),
        ],
    )
    retained = RetainedContext.candidates(session, 1000)[0]
    assert retained.coverage.opening == ()
    assert retained.middle == ()
    assert retained.coverage.tail == (0, 1, 2, 3)


def test_summary_batches_keep_each_parallel_tool_round_whole():
    """Large histories use bounded batches while keeping paired tool results together."""
    beginning = Message(role="user", content="opening")
    group = [
        ToolCall(call_id="a", name="first", arguments="{}"),
        ToolCall(call_id="b", name="second", arguments="{}"),
        ToolResult(call_id="a", output="a result"),
        ToolResult(call_id="b", output="b result"),
    ]
    end = Message(role="assistant", content="result recorded")
    budget = estimate_context(group)
    planned = portable_batches([beginning, *group, end], budget, summary_tokens=lambda: 0)
    assert [batch.items for batch in planned] == [[beginning], group, [end]]
    unfinished = [beginning, *group, end, ToolCall(call_id="last", name="read", arguments="{}")]
    with pytest.raises(CompactionLimitError, match="unresolved tool round"):
        next(iter(portable_batches(unfinished, budget, summary_tokens=lambda: 0)))


def test_summary_batches_offer_an_indivisible_round_despite_a_high_estimate():
    """Leave the final size check to the backend without breaking the tool round apart."""
    group = [
        ToolCall(call_id="a", name="read_report", arguments="{}"),
        ToolResult(call_id="a", output="stock " * 1000),
    ]
    budget = estimate_context(group) - 1
    tail = Message(role="assistant", content="Report read")

    batches = portable_batches([*group, tail], budget, summary_tokens=lambda: 0)

    assert [batch.items for batch in batches] == [group, [tail]]


def test_opening_excess_remains_in_the_middle_when_recent_content_needs_room():
    """An over-budget opening is summarized while the active user request survives."""
    session = Session(
        messages=[
            Message(role="user", content="x" * 5000),
            Message(role="assistant", content="settled"),
            Message(role="user", content="active"),
        ],
    )
    retained = RetainedContext.candidates(session, 100)[0]
    assert retained.coverage.opening == ()
    assert retained.coverage.tail == (2,)
    assert retained.middle == (0, 1)


def test_long_first_turn_pins_consecutive_user_additions_before_remaining_rounds():
    """Opening additions in the active turn are retained exactly once."""
    session = Session(
        messages=[
            Message(role="user", content="first request"),
            Message(role="user", content="clarification"),
            ToolCall(call_id="same", name="first", arguments="{}"),
            ToolCall(call_id="same", name="parallel", arguments="{}"),
            ToolResult(call_id="same", output="x" * 6000),
            ToolResult(call_id="same", output="paired output"),
            ToolCall(call_id="next", name="next", arguments="{}"),
            ToolResult(call_id="next", output="later output"),
        ],
    )
    retained = RetainedContext.candidates(session, 500)[0]
    assert retained.coverage.opening == ()
    assert retained.coverage.tail == (0, 1, 6, 7)
    assert retained.middle == (2, 3, 4, 5)


def test_no_user_turn_is_needed_to_summarize_legacy_assistant_items():
    """Assistant-only legacy history is eligible middle without a synthetic user task."""
    legacy = Session(messages=[Message(role="assistant", content="legacy answer")])
    retained = RetainedContext.candidates(legacy, 200)[0]
    assert retained.middle == (0,)
    assert retained.coverage.tail == ()
    assert list(portable_batches([], 100, summary_tokens=lambda: 0)) == []


def test_recent_turn_boundary_cannot_drop_the_call_for_a_later_result():
    """Cross-turn legacy tool results keep the full paired range on a safe boundary."""
    session = Session(
        messages=[
            Message(role="user", content="first request"),
            ToolCall(call_id="first", name="work", arguments="{}"),
            Message(role="user", content="addition while tool was pending"),
            ToolResult(call_id="first", output="done"),
            Message(role="assistant", content="finished"),
            Message(role="user", content="active"),
        ],
    )
    retained = RetainedContext.candidates(session, 600)[0]
    assert retained.coverage.tail == tuple(range(len(session.messages)))
    assert retained.middle == ()


def test_active_request_retains_a_tool_round_that_crosses_its_boundary():
    """A recently delivered user message can sit inside an active parallel tool round."""
    messages = [
        Message(role="user", content="x" * 5000),
        ToolCall(call_id="same", name="first", arguments="{}"),
        ToolCall(call_id="same", name="parallel", arguments="{}"),
        Message(role="user", content="Addition during tool execution"),
        ToolResult(call_id="same", output="first output"),
        ToolResult(call_id="same", output="second output"),
    ]
    session = Session(messages=messages)

    retained = RetainedContext.candidates(session, 200)[0]

    assert retained.middle == (0,)
    assert retained.coverage.tail == (1, 2, 3, 4, 5)
