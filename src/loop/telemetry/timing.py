"""Measure the exclusive wall time of an agent run's execution stages."""

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from enum import IntEnum
from threading import Lock
from time import perf_counter

from ..models import RunTiming


class RunStage(IntEnum):
    """Order overlapping stages from general work to the wait that blocks it."""

    OVERHEAD = 0
    SIZING = 1
    MODEL = 2
    TOOLS = 3
    COMPACTION = 4
    PRESENTATION = 5
    RETRY_WAIT = 6
    USER_WAIT = 7


class _RunClock:
    """Accumulate each interval once, including scopes entered by a copied worker context."""

    _lock: Lock
    _last: float
    _counts: dict[RunStage, int]
    _seconds: dict[RunStage, float]

    def __init__(self, admitted_at: float | None) -> None:
        self._lock = Lock()
        self._last = perf_counter()
        self._counts = {stage: int(stage is RunStage.OVERHEAD) for stage in RunStage}
        self._seconds = dict.fromkeys(RunStage, 0.0)
        if admitted_at is not None:
            self._seconds[RunStage.OVERHEAD] = max(0.0, self._last - admitted_at)

    def _advance(self) -> None:
        """Charge elapsed time to the highest-priority active stage."""
        now = perf_counter()
        stage = next(stage for stage in reversed(RunStage) if self._counts[stage])
        self._seconds[stage] += now - self._last
        self._last = now

    def change(self, stage: RunStage, delta: int) -> None:
        """Add or remove one owner of a stage."""
        with self._lock:
            self._advance()
            self._counts[stage] += delta

    def snapshot(self) -> RunTiming:
        """Return elapsed durations through the current completion boundary."""
        with self._lock:
            self._advance()
            seconds = self._seconds
            return RunTiming(
                model=seconds[RunStage.MODEL],
                tools=seconds[RunStage.TOOLS],
                compaction=seconds[RunStage.COMPACTION],
                sizing=seconds[RunStage.SIZING],
                retry_wait=seconds[RunStage.RETRY_WAIT],
                user_wait=seconds[RunStage.USER_WAIT],
                overhead=seconds[RunStage.OVERHEAD] + seconds[RunStage.PRESENTATION],
            )


_CLOCK: ContextVar[_RunClock | None] = ContextVar("loop_run_clock", default=None)


@contextmanager
def measure_run(*, admitted_at: float | None = None) -> Generator[None]:
    """Start an independent monotonic clock for an execution owner.

    Args:
        admitted_at (float | None): Earlier monotonic admission instant when input preparation
            already ran. Omit to measure from the current boundary.

    Yields:
        None: Control with the run's timing context active.
    """
    token = _CLOCK.set(_RunClock(admitted_at))
    try:
        yield
    finally:
        _CLOCK.reset(token)


@contextmanager
def measure_stage(stage: RunStage) -> Generator[None]:
    """Measure a stage when an agent execution owns the current context.

    Args:
        stage (RunStage): Work or wait to attribute to the running agent.

    Yields:
        None: Control while the stage is active.
    """
    clock = _CLOCK.get()
    if clock is None:
        yield
        return
    clock.change(stage, 1)
    try:
        yield
    finally:
        clock.change(stage, -1)


def current_run_timing() -> RunTiming:
    """Capture timing for the owning execution.

    Returns:
        RunTiming: Exclusive elapsed durations for this execution.

    Raises:
        RuntimeError: If called outside an owning execution's timing context.
    """
    clock = _CLOCK.get()
    if clock is None:
        raise RuntimeError("Run timing requires an active execution.")
    return clock.snapshot()
