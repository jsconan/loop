"""Test turn retention and bounded semantic summary batches."""

import pytest

from loop import Message, Session, ToolCall, ToolResult
from loop.backend import estimate_context
from loop.compaction.planning import (
    CompactionLimitError,
    RetainedContext,
    portable_batches,
    retained_replay_end,
)
from loop.models import ContextReference, Reasoning
from loop.session import CompactionCoverage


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


def test_large_completed_turn_is_summarized_when_the_window_can_still_hold_it():
    """Keep the recent complete turn while moving older bulk output into the summary input."""
    messages = [
        Message(role="user", content="Review the evidence"),
        ToolCall(call_id="evidence", name="read_report", arguments="{}"),
        ToolResult(call_id="evidence", output="Historical observations from the report. " * 3000),
        Message(role="assistant", content="Reviewed the evidence."),
        Message(role="user", content="Check the final result"),
        Message(role="assistant", content="The final result was confirmed."),
    ]
    session = Session(messages=messages)

    retained = RetainedContext.candidates(session, estimate_context(messages) + 10_000)[0]

    assert retained.coverage.opening == (0,)
    assert retained.coverage.tail == (4, 5)
    assert retained.middle == (1, 2, 3)


def test_large_active_turn_keeps_its_newest_completed_and_unfinished_rounds():
    """Move older round output to the summary while preserving the newest result verbatim."""
    messages = [
        Message(role="user", content="Investigate the active problem"),
        ToolCall(call_id="earlier", name="read_report", arguments="{}"),
        ToolResult(call_id="earlier", output="Earlier report observations. " * 4000),
        ToolCall(call_id="latest", name="read_report", arguments="{}"),
        ToolResult(call_id="latest", output="Newest report observations. " * 4000),
        ToolCall(call_id="pending", name="read_report", arguments="{}"),
    ]
    session = Session(messages=messages)

    retained = RetainedContext.candidates(session, estimate_context(messages) + 10_000)[0]

    assert retained.coverage.tail == (0, 3, 4, 5)
    assert retained.middle == (1, 2)


def test_active_replay_keeps_newly_completed_rounds_after_empty_coverage():
    """Start at the prior cutoff without losing fresh evidence or the pending call."""
    session = Session(
        messages=[
            Message(role="user", content="Active request"),
            ToolCall(call_id="earlier", name="lookup", arguments="{}"),
            ToolResult(call_id="earlier", output="Superseded"),
            ToolCall(call_id="latest", name="lookup", arguments="{}"),
            ToolResult(call_id="latest", output="Current result"),
            ToolCall(call_id="pending", name="lookup", arguments="{}"),
        ],
    )
    discarded = CompactionCoverage(cut=3, opening=(), tail=(0,))

    retained = RetainedContext.candidates(session, 1000, discarded_coverage=discarded)[0]

    assert retained.coverage.cut == 3
    assert retained.coverage.tail == (0, 3, 4, 5)
    assert retained.middle == (1, 2)


def test_discarded_coverage_cannot_split_a_tool_round():
    """Reject invalid coverage instead of replaying a tool result without its call."""
    session = Session(
        messages=[
            ToolCall(call_id="completed", name="lookup", arguments="{}"),
            ToolResult(call_id="completed", output="Previous result"),
        ],
    )
    discarded = CompactionCoverage(cut=1, opening=(), tail=(1,))

    with pytest.raises(CompactionLimitError, match="crosses an unfinished tool round"):
        RetainedContext.candidates(session, None, discarded_coverage=discarded)


def test_minimal_replay_keeps_the_active_request_and_the_unfinished_parallel_round():
    """Measure the mandatory tail without including earlier complete rounds or optional opening."""
    session = Session(
        messages=[
            Message(role="user", content="Opening request"),
            Message(role="assistant", content="Opening reply"),
            Message(role="user", content="Active request"),
            ToolCall(call_id="earlier", name="lookup", arguments="{}"),
            ToolResult(call_id="earlier", output="Earlier result"),
            ToolCall(call_id="pending-a", name="lookup", arguments="{}"),
            ToolCall(call_id="pending-b", name="lookup", arguments="{}"),
            ToolResult(call_id="pending-a", output="First result of the parallel round"),
        ],
    )

    (retained,) = RetainedContext.candidates(session, None)

    assert retained.coverage.opening == ()
    assert retained.coverage.tail == (2, 5, 6, 7)
    assert retained.middle == (0, 1, 3, 4)


@pytest.mark.parametrize("budget", [1000, None])
def test_replay_preserves_an_unfinished_round_without_a_user_message(budget):
    """Keep the unfinished round intact even in history without a user request to pin."""
    session = Session(
        messages=[
            Message(role="assistant", content="Earlier reply"),
            ToolCall(call_id="pending-a", name="lookup", arguments="{}"),
            ToolCall(call_id="pending-b", name="lookup", arguments="{}"),
            ToolResult(call_id="pending-a", output="First result of the parallel round"),
        ],
    )

    (retained,) = RetainedContext.candidates(session, budget)

    assert retained.coverage.tail == (1, 2, 3)
    assert retained.middle == (0,)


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


def test_summary_batch_cannot_slice_without_portable_evidence():
    """Keep a rejected history unit failed when the backend exposes no evidence for it."""
    history = [Message(role="assistant", content="Saved history")]
    batches = portable_batches(
        history,
        100,
        summary_tokens=lambda: 0,
        split_full=True,
        slice_oversized=True,
    )
    batch = next(iter(batches))

    assert batch.rejected
    assert not batch.slice(iter(()), 100)
    assert list(batches) == []


@pytest.mark.parametrize(
    "protected_item",
    [
        Message(
            role="user",
            content="Follow-up",
            context=(
                ContextReference(
                    kind="file",
                    path="records.txt",
                    content="Private",
                    size_bytes=7,
                    included_bytes=7,
                    truncated=False,
                ),
            ),
        ),
        Reasoning(content="", encrypted_content="provider state"),
    ],
)
def test_retained_replay_ends_before_a_round_that_crosses_protected_data(protected_item):
    """Keep earlier complete turns without sending protected data or a partial tool round."""
    items = [
        Message(role="user", content="Earlier request"),
        Message(role="assistant", content="Earlier reply"),
        ToolCall(call_id="left", name="read", arguments="{}"),
        ToolCall(call_id="right", name="read", arguments="{}"),
        ToolResult(call_id="left", output="First result"),
        protected_item,
        ToolResult(call_id="right", output="Second result"),
    ]

    end = retained_replay_end(items, 1)

    assert end == 2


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
