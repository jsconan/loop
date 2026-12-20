"""Verify exclusive elapsed timing for work and blocking waits."""

from contextvars import copy_context
from types import SimpleNamespace

import pytest

from loop import RunTiming
from loop.telemetry import RunStage, current_run_timing, measure_run, measure_stage


def test_run_timing_attributes_overlapping_work_and_wait_once(monkeypatch):
    """Concurrent and nested scopes account for the critical path without double-counting."""
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr("loop.telemetry.timing.perf_counter", lambda: clock.now)

    with measure_run():
        clock.now = 1.0
        with measure_stage(RunStage.SIZING):
            clock.now = 3.0
        with measure_stage(RunStage.COMPACTION):
            clock.now = 4.0
            with measure_stage(RunStage.MODEL):
                clock.now = 6.0
        with measure_stage(RunStage.MODEL):
            clock.now = 9.0
            with measure_stage(RunStage.PRESENTATION):
                clock.now = 10.0
        with measure_stage(RunStage.TOOLS):
            clock.now = 11.0
            with (
                measure_stage(RunStage.USER_WAIT),
                copy_context().run(measure_stage, RunStage.USER_WAIT),
            ):
                clock.now = 31.0
            clock.now = 33.0
        with measure_stage(RunStage.RETRY_WAIT):
            clock.now = 37.0
        clock.now = 38.0
        timing = current_run_timing()

    assert timing == RunTiming(
        model=3.0,
        tools=3.0,
        compaction=3.0,
        sizing=2.0,
        overhead=3.0,
        retry_wait=4.0,
        user_wait=20.0,
    )


def test_run_timing_includes_input_preparation_at_admission(monkeypatch):
    """Charge work between input admission and runner start to Loop overhead."""
    clock = SimpleNamespace(now=8.0)
    monkeypatch.setattr("loop.telemetry.timing.perf_counter", lambda: clock.now)

    with measure_run(admitted_at=2.0):
        with measure_stage(RunStage.MODEL):
            clock.now = 12.0
        timing = current_run_timing()

    assert timing.overhead == 6.0
    assert timing.model == 4.0


def test_run_timing_unwinds_failed_stages_and_owners(monkeypatch):
    """A failed scope charges the elapsed work and restores the surrounding timing context."""
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr("loop.telemetry.timing.perf_counter", lambda: clock.now)

    with measure_stage(RunStage.USER_WAIT):
        clock.now = 5.0
    with (
        pytest.raises(RuntimeError, match="failed request"),
        measure_run(),
        measure_stage(RunStage.MODEL),
    ):
        clock.now = 8.0
        raise RuntimeError("failed request")

    with pytest.raises(RuntimeError, match="requires an active execution"):
        current_run_timing()
    with measure_run():
        clock.now = 9.0
        timing = current_run_timing()
    assert timing.model == 0.0
    assert timing.overhead == 1.0
