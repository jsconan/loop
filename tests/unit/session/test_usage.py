"""Verify automatic prefill calibration from saved request measurements."""

from datetime import UTC, datetime, timedelta

import pytest

from loop import (
    Agent,
    InstructionsManager,
    ModelCallMetrics,
    Session,
    Usage,
)
from loop.models import (
    PrefillBaseline,
    ReasoningConfiguration,
    RequestedGenerationSettings,
)
from loop.session import ModelWindow, WindowSettings
from loop.session.models import (
    ModelRequestCompletedEvent,
)
from loop.session.usage import PrefillCalibration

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
