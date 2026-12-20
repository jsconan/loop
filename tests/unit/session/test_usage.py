"""Verify usage accounting across saved and incomplete session histories."""

from datetime import UTC, datetime, timedelta

import pytest

from loop import (
    Agent,
    AgentRunStopReason,
    InstructionsManager,
    Message,
    ModelCallMetrics,
    Reasoning,
    Response,
    ResponseMetadata,
    ResponseMetrics,
    RunMetrics,
    Session,
    ToolCall,
    ToolExecutionMetrics,
    Usage,
)
from loop.models import (
    PrefillBaseline,
    ReasoningConfiguration,
    RequestedGenerationSettings,
    RunTiming,
)
from loop.session import ModelWindow, WindowSettings
from loop.session.models import (
    ModelRequestCompletedEvent,
    RunCompletedEvent,
    RunSegmentCompletedEvent,
    RunStartedEvent,
    ToolExecutionCompletedEvent,
)
from loop.session.usage import PrefillCalibration, summarize_usage

_WHEN = datetime(2026, 8, 20, tzinfo=UTC)


def _prefill_window():
    """Build a pinned input window for receipt calibration."""
    return ModelWindow(
        id="primary",
        route="provider:primary",
        model="fixture",
        layout="inline",
        settings=WindowSettings(agent_name="Loop"),
        baseline=InstructionsManager().prepare(Agent("Loop")),
        tools=(),
    )


def _prefill_call(fresh, cached, ttft):
    """Supply measured first-token time and server cache usage."""
    return ModelCallMetrics(
        model="fixture",
        requested_settings=RequestedGenerationSettings(),
        duration_seconds=1,
        time_to_first_chunk_seconds=ttft,
        usage=Usage(input_tokens=fresh + cached, cached_tokens=cached),
    )


def test_prefill_calibration_selects_the_shortest_recent_controls_and_keeps_pairs():
    """Reuse a measured latency and token count from the same observation."""
    calibration = PrefillCalibration()
    session = Session(windows=[_prefill_window()])
    session.events.extend(
        ModelRequestCompletedEvent(
            id=f"control-{index}",
            created_at=_WHEN,
            metrics=_prefill_call(fresh, 25, ttft),
        )
        for index, (fresh, ttft) in enumerate([(0, 0.09), (7, 0.1), (12, 0.08), (118, 0.7)])
    )
    calibration.retain(calibration.prepare(session, 0))
    target = ModelRequestCompletedEvent(
        id="target",
        created_at=_WHEN,
        metrics=_prefill_call(107, 25, 0.3),
    )
    session.events.append(target)

    calibration.prepare(session, 4)

    assert target.metrics.prefill_baseline == PrefillBaseline(
        tokens=0,
        seconds=0.09,
        spread_seconds=0.1 - 0.08,
    )
    assert target.metrics.prefill_timing.rate == pytest.approx(107 / 0.21)
    assert all(event.metrics.prefill_baseline is None for event in session.events[:-1])


@pytest.mark.parametrize(
    ("cached", "change", "matched"),
    [
        (0, "session", True),
        (25, "session", False),
        (25, "window", False),
        (0, "route", False),
        (25, "depth", False),
        (0, "model", False),
        (0, "settings", False),
        (0, "reasoning", False),
        (0, "expired", False),
        (0, "future", False),
        (0, "larger", False),
    ],
)
def test_prefill_calibration_only_reuses_comparable_controls(cached, change, matched):
    """Do not reuse latency from a different deployment, warm prefix, or sampling regime."""
    calibration = PrefillCalibration()
    window = _prefill_window()
    session = Session(windows=[window])
    session.events.extend(
        ModelRequestCompletedEvent(
            id=f"control-{index}",
            created_at=_WHEN,
            metrics=_prefill_call(5, cached, ttft),
        )
        for index, ttft in enumerate((0.038, 0.042))
    )
    calibration.retain(calibration.prepare(session, 0))
    when = _WHEN
    call = _prefill_call(105, cached, 0.138)
    if change == "session":
        session = Session(windows=[window])
    elif change == "window":
        session.windows.append(window.model_copy(update={"id": "replacement"}))
    elif change == "route":
        session.windows.append(window.model_copy(update={"route": "provider:secondary"}))
    elif change == "depth":
        call.usage = Usage(input_tokens=120, cached_tokens=20)
    elif change == "model":
        call.model = "other"
    elif change == "settings":
        call.requested_settings = RequestedGenerationSettings(temperature=1)
    elif change == "reasoning":
        call.submitted_reasoning = ReasoningConfiguration("low")
    elif change == "expired":
        when += timedelta(minutes=6)
    elif change == "future":
        when -= timedelta(seconds=1)
    elif change == "larger":
        call.usage = Usage(input_tokens=4, cached_tokens=0)
    start = len(session.events)
    session.events.append(ModelRequestCompletedEvent(id="target", created_at=when, metrics=call))

    calibration.prepare(session, start)

    assert (call.prefill_baseline is not None) is matched
    assert call.prefill_timing.rate == pytest.approx(
        1000 if matched else call.usage.uncached_input_tokens / 0.138,
    )


def test_prefill_calibration_discards_missing_or_impossible_observations():
    """Require usable TTFT, cache counts, settings, and deployment identity."""
    calibration = PrefillCalibration()
    window = _prefill_window()
    call = _prefill_call(5, 0, 0.03)
    session = Session(windows=[window])
    session.events.extend(
        ModelRequestCompletedEvent(
            id=f"control-{index}",
            created_at=_WHEN,
            metrics=call.model_copy(update=update),
        )
        for index, update in enumerate(
            (
                {"model": None},
                {"requested_settings": None},
                {"usage": Usage(input_tokens=10)},
                {"usage": Usage(input_tokens=5, cached_tokens=10)},
                {"time_to_first_chunk_seconds": None},
                {"time_to_first_chunk_seconds": 1.5},
            ),
        )
    )

    assert calibration.prepare(session, 0) == []
    assert calibration.prepare(Session(events=session.events), 0) == []
    assert (
        calibration.prepare(
            Session(windows=[window.model_copy(update={"route": ""})], events=session.events),
            0,
        )
        == []
    )


def test_summary_counts_duplicate_samples_by_occurrence_and_uses_settled_timings_once():
    """Include unrepresented legacy calls and keep open-run measurements and timing."""
    earlier = ModelCallMetrics(duration_seconds=1, usage=Usage(output_tokens=9))
    newest = ModelCallMetrics(duration_seconds=1, usage=Usage(input_tokens=20, output_tokens=5))
    timing = RunTiming(
        model=1,
        tools=0.25,
        compaction=0,
        sizing=0,
        retry_wait=0,
        overhead=0.5,
        user_wait=30,
    )
    run = RunMetrics(
        active_duration_seconds=3.5,
        model_duration_seconds=2,
        tool_duration_seconds=0.5,
        message_count=0,
        item_count=0,
        turn_count=3,
        model_calls=(earlier, earlier),
        tools=(ToolExecutionMetrics(name="read", duration_seconds=0.5, succeeded=True),),
        timing=RunTiming.total((timing, timing)),
    )
    session = Session(
        events=[
            RunStartedEvent(id="start-1", created_at=_WHEN, run_id="run-1", started_at=_WHEN),
            ModelRequestCompletedEvent(
                id="request-1",
                created_at=_WHEN,
                run_id="run-1",
                metrics=earlier,
            ),
            RunSegmentCompletedEvent(id="before", created_at=_WHEN, run_id="run-1", timing=timing),
            RunCompletedEvent(
                id="end",
                created_at=_WHEN,
                started_at=_WHEN,
                run_id="run-1",
                stop_reason=AgentRunStopReason.COMPLETED,
                metrics=run,
            ),
            RunStartedEvent(id="start-2", created_at=_WHEN, run_id="run-2", started_at=_WHEN),
            ModelRequestCompletedEvent(
                id="request-2",
                created_at=_WHEN,
                run_id="run-2",
                metrics=newest,
            ),
            ToolExecutionCompletedEvent(
                id="tool",
                created_at=_WHEN,
                call_id="tool-call",
                succeeded=False,
                duration_seconds=0,
            ),
            RunSegmentCompletedEvent(id="after", created_at=_WHEN, run_id="run-2", timing=timing),
        ],
    )
    legacy = Session(
        events=[
            RunCompletedEvent(
                id="legacy",
                created_at=_WHEN,
                started_at=_WHEN,
                stop_reason=AgentRunStopReason.COMPLETED,
                metrics=RunMetrics(
                    active_duration_seconds=1,
                    model_duration_seconds=1,
                    tool_duration_seconds=0,
                    message_count=0,
                    item_count=0,
                    usage=Usage(input_tokens=10, output_tokens=5),
                ),
            ),
            RunCompletedEvent(
                id="legacy-unmetered",
                created_at=_WHEN,
                started_at=_WHEN,
                stop_reason=AgentRunStopReason.COMPLETED,
                metrics=RunMetrics(
                    active_duration_seconds=2,
                    model_duration_seconds=2,
                    tool_duration_seconds=0,
                    message_count=0,
                    item_count=0,
                    usage=Usage(input_tokens=3),
                ),
            ),
        ],
    )

    report = summarize_usage((session, legacy))

    assert (report.sessions, report.runs, report.turns, report.tool_calls) == (2, 3, 4, 2)
    assert report.usage == Usage(input_tokens=33, output_tokens=28, total_tokens=40)
    assert report.model_calls == (earlier, earlier, newest)
    assert (report.legacy_output_tokens, report.legacy_model_seconds) == (5, 1)
    assert report.active_seconds == 8.25
    expected = RunTiming.total((timing, timing, timing))
    assert report.timing == expected.model_copy(update={"model": expected.model + 3})


def test_summary_recovers_historical_responses_and_counts_each_provider_id_once():
    """Include older metadata alongside new receipts with identical usage in different requests."""
    usage = Usage(input_tokens=90, output_tokens=12, cached_tokens=80)
    session = Session()

    def add(response_id, metrics=None):
        """Record all provider items from one response with shared usage."""
        metadata = ResponseMetadata(response_id=response_id, usage=usage)
        session.add_message(
            Response(
                answer="Done.",
                reasoning="Reasoning.",
                usage=usage,
                items=(
                    Reasoning(content="Reasoning.", metadata=metadata),
                    Message(role="assistant", content="Done.", metadata=metadata),
                    ToolCall(call_id=response_id, name="read", arguments="{}", metadata=metadata),
                ),
                metrics=metrics,
            ),
        )

    add("historical")
    session.add_message(
        Message(role="user", content="Next.", metadata=ResponseMetadata(usage=usage)),
    )
    session.events.append(
        RunStartedEvent(id="start", created_at=_WHEN, run_id="run", started_at=_WHEN),
    )
    add("measured", ResponseMetrics(duration_seconds=1))
    add("new-untimed")
    session.add_message(
        Message(role="assistant", content="Unidentified.", metadata=ResponseMetadata(usage=usage)),
    )
    session.add_message(
        Message(
            role="assistant",
            content="Unmetered.",
            metadata=ResponseMetadata(response_id="unmetered", usage=Usage()),
        ),
    )
    session.events.append(
        RunCompletedEvent(
            id="end",
            created_at=_WHEN,
            started_at=_WHEN,
            run_id="run",
            stop_reason=AgentRunStopReason.COMPLETED,
            metrics=RunMetrics(
                active_duration_seconds=1,
                model_duration_seconds=1,
                tool_duration_seconds=0,
                message_count=0,
                item_count=len(session.messages),
                turn_count=3,
                model_calls=session.active_run_model_metrics(),
            ),
        ),
    )

    report = summarize_usage((session, Session()))

    assert (report.sessions, report.sessions_with_usage, report.turns) == (2, 1, 4)
    assert report.usage == Usage(
        input_tokens=270,
        output_tokens=36,
        cached_tokens=240,
        total_tokens=306,
    )
    assert len(report.model_calls) == 1


@pytest.mark.parametrize(
    "historical",
    [
        Usage(input_tokens=50, cached_tokens=40),
        Usage(output_tokens=9, total_tokens=59, cached_tokens=40),
    ],
)
def test_summary_recovers_partial_counts_from_the_same_historical_response(historical):
    """Complete an input count from the saved total and retain a matched request's timing."""
    session = Session()
    session.add_message(
        Response(
            answer="Done.",
            reasoning="",
            metrics=ResponseMetrics(duration_seconds=1, time_to_first_chunk_seconds=0.25),
            usage=Usage(output_tokens=9),
            items=(
                Message(
                    role="assistant",
                    content="Done.",
                    metadata=ResponseMetadata(
                        response_id="same",
                        usage=historical,
                    ),
                ),
            ),
        ),
    )

    summary = summarize_usage((session,))

    assert summary.turns == 1
    assert summary.usage == Usage(
        input_tokens=50,
        output_tokens=9,
        total_tokens=59,
        cached_tokens=40,
    )
    assert summary.model_calls[0].duration_seconds == 1


@pytest.mark.parametrize("item_count", [0, 1])
@pytest.mark.parametrize(("turn_count", "known_turns"), [(2, 2), (None, 1)])
def test_summary_uses_run_totals_when_some_calls_have_no_receipts(
    item_count,
    turn_count,
    known_turns,
):
    """Keep the wider run total and avoid counting an unpaired transcript response twice."""
    earlier = ModelCallMetrics(duration_seconds=1, usage=Usage(input_tokens=50, output_tokens=9))
    session = Session()
    session.add_message(
        Message(
            role="assistant",
            content="Done.",
            metadata=ResponseMetadata(
                response_id="legacy",
                usage=Usage(input_tokens=50, output_tokens=10),
            ),
        ),
    )
    session.events.append(
        RunCompletedEvent(
            id="end",
            created_at=_WHEN,
            started_at=_WHEN,
            stop_reason=AgentRunStopReason.COMPLETED,
            metrics=RunMetrics(
                active_duration_seconds=2,
                model_duration_seconds=2,
                tool_duration_seconds=0,
                message_count=1,
                item_count=item_count,
                turn_count=turn_count,
                model_calls=(earlier,),
                usage=Usage(input_tokens=140, total_tokens=180),
            ),
        ),
    )

    report = summarize_usage((session,))

    assert report.turns == known_turns
    assert report.usage == Usage(input_tokens=140, output_tokens=40, total_tokens=180)
    assert report.model_calls == (earlier,)


def test_summary_recovers_usage_beyond_a_legacy_run_total_with_no_turn_count():
    """Include identifiable untimed responses alongside the run's timed subset."""
    session = Session()
    timed = Usage(input_tokens=50, output_tokens=9)
    for response_id, usage in (
        ("timed", timed),
        ("untimed", Usage(input_tokens=90, output_tokens=31)),
    ):
        session.add_message(
            Message(
                role="assistant",
                content="Done.",
                metadata=ResponseMetadata(response_id=response_id, usage=usage),
            ),
        )
    session.events.append(
        RunCompletedEvent(
            id="end",
            created_at=_WHEN,
            started_at=_WHEN,
            stop_reason=AgentRunStopReason.COMPLETED,
            metrics=RunMetrics(
                active_duration_seconds=1,
                model_duration_seconds=1,
                tool_duration_seconds=0,
                message_count=2,
                item_count=2,
                model_calls=(ModelCallMetrics(duration_seconds=1, usage=timed),),
                usage=timed,
            ),
        ),
    )

    report = summarize_usage((session,))

    assert report.turns == 2
    assert report.usage == Usage(input_tokens=140, output_tokens=40, total_tokens=180)


def test_summary_omits_overflowing_legacy_durations():
    """Keep usage available when saved durations cannot be summed as finite seconds."""
    timing = RunTiming(
        model=1e308,
        tools=0,
        compaction=0,
        sizing=0,
        retry_wait=0,
        overhead=0,
        user_wait=0,
    )
    run = RunMetrics(
        active_duration_seconds=1e308,
        model_duration_seconds=1e308,
        tool_duration_seconds=0,
        message_count=0,
        item_count=0,
        timing=timing,
        usage=Usage(output_tokens=1),
    )
    event = RunCompletedEvent(
        id="one",
        created_at=_WHEN,
        started_at=_WHEN,
        stop_reason=AgentRunStopReason.COMPLETED,
        metrics=run,
    )
    session = Session(events=[event, event.model_copy(update={"id": "two"})])

    report = summarize_usage((session,))

    assert report.usage == Usage(output_tokens=2)
    assert report.active_seconds is report.timing is None
    assert (report.legacy_output_tokens, report.legacy_model_seconds) == (0, 0)
