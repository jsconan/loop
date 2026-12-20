"""Calibrate prefill estimates from saved model requests."""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from heapq import nsmallest

from ..models import (
    PrefillBaseline,
    ReasoningConfiguration,
    RequestedGenerationSettings,
)
from .models import (
    ModelRequestCompletedEvent,
)
from .session import Session

_PREFILL_RECENT_LIMIT = 64
_PREFILL_MAX_AGE = timedelta(minutes=5)
_PREFILL_REFERENCE_LIMIT = 3

type _PrefillCohort = tuple[
    str,
    tuple[str, str],
    RequestedGenerationSettings,
    ReasoningConfiguration | None,
    int,
    tuple[str, str] | None,
]


@dataclass(frozen=True, slots=True)
class _PrefillObservation:
    """Keep the scope, input size, and first-token latency of one local observation."""

    cohort: _PrefillCohort
    observed_at: datetime
    tokens: int
    seconds: float


class PrefillCalibration:
    """Learn a short-lived first-token reference from ordinary completed requests."""

    _recent: deque[_PrefillObservation]

    def __init__(self) -> None:
        self._recent = deque(maxlen=_PREFILL_RECENT_LIMIT)

    def prepare(self, session: Session, start: int) -> list[_PrefillObservation]:
        """Attach references to new request receipts before persistence.

        Args:
            session (Session): Candidate snapshot containing the new request receipts.
            start (int): Position of the first potentially new event.

        Returns:
            list[_PrefillObservation]: New observations to retain only after commit.
        """
        observations = []
        window = session.window
        if window is None or not window.route:
            return observations
        for event in session.events[start:]:
            if not isinstance(event, ModelRequestCompletedEvent):
                continue
            call = event.metrics
            cached = call.usage.cached_tokens
            tokens = call.usage.uncached_input_tokens
            seconds = call.time_to_first_chunk_seconds
            if (
                not call.model
                or call.requested_settings is None
                or cached is None
                or tokens is None
                or not seconds
                or seconds > call.duration_seconds
            ):
                continue
            cohort = (
                window.route,
                (window.model, call.model),
                call.requested_settings,
                call.submitted_reasoning,
                cached,
                (session.id, window.id) if cached else None,
            )
            observations.append(_PrefillObservation(cohort, event.created_at, tokens, seconds))
            if not tokens:
                continue
            controls = nsmallest(
                _PREFILL_REFERENCE_LIMIT,
                (
                    sample
                    for sample in reversed(self._recent)
                    if sample.cohort == cohort
                    and sample.tokens <= tokens
                    and timedelta() <= event.created_at - sample.observed_at <= _PREFILL_MAX_AGE
                ),
                key=lambda sample: sample.tokens,
            )
            if len(controls) >= 2:
                controls.sort(key=lambda sample: sample.seconds)
                # Keep the actual token count paired with the lower median latency.
                reference = controls[(len(controls) - 1) // 2]
                call.prefill_baseline = PrefillBaseline(
                    tokens=reference.tokens,
                    seconds=reference.seconds,
                    spread_seconds=controls[-1].seconds - controls[0].seconds,
                )
        return observations

    def retain(self, observations: Iterable[_PrefillObservation]) -> None:
        """Add committed observations to the rolling reference window.

        Args:
            observations (Iterable[_PrefillObservation]): Samples from a successful session write.
        """
        self._recent.extend(observations)
