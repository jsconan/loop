"""Aggregate usage from session receipts and publish minimized audit measurements."""

from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from heapq import nsmallest
from math import isfinite

from pydantic import ValidationError

from ..models import (
    Message,
    ModelCallMetrics,
    PrefillBaseline,
    Reasoning,
    ReasoningConfiguration,
    RequestedGenerationSettings,
    RunMetrics,
    RunTiming,
    ToolCall,
    Usage,
    UsageSummary,
)
from ..telemetry import get_telemetry, telemetry_audit
from .models import (
    CompactionEvent,
    ConversationItemEvent,
    ModelRequestCompletedEvent,
    RunCompletedEvent,
    RunSegmentCompletedEvent,
    RunStartedEvent,
    ToolExecutionCompletedEvent,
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


def unrecorded_model_calls(
    recorded: list[ModelCallMetrics],
    summarized: tuple[ModelCallMetrics, ...],
) -> list[ModelCallMetrics]:
    """Find older run measurements that lack their own receipt.

    Args:
        recorded (list[ModelCallMetrics]): Requests already recorded in this run.
        summarized (tuple[ModelCallMetrics, ...]): Measurements embedded in the run summary.

    Returns:
        list[ModelCallMetrics]: Unmatched measurements in summary order, preserving multiplicity.
    """
    if not summarized or tuple(recorded) == summarized:
        return []
    counts = Counter(call.model_dump_json() for call in recorded)
    remaining = []
    for call in summarized:
        key = call.model_dump_json()
        if counts[key]:
            counts[key] -= 1
        else:
            remaining.append(call)
    return remaining


def _historical_responses(session: Session) -> deque[tuple[int, Usage]]:
    """Find provider usage once per identifiable response in canonical history."""
    responses: deque[tuple[int, Usage]] = deque()
    seen = set()
    for index, item in enumerate(session.messages):
        if not (
            isinstance(item, (Reasoning, ToolCall))
            or (isinstance(item, Message) and item.role == "assistant")
        ):
            continue
        if (
            (metadata := item.metadata) is not None
            and (response_id := metadata.response_id)
            and response_id not in seen
            and metadata.usage is not None
            and metadata.usage.model_dump()
        ):
            responses.append((index, metadata.usage))
            seen.add(response_id)
    return responses


def _usage_before(history: deque[tuple[int, Usage]], boundary: int) -> list[Usage]:
    """Take historical responses before the next run or settled item boundary."""
    selected = []
    while history and history[0][0] < boundary:
        selected.append(history.popleft()[1])
    return selected


def _scope_usage(
    calls: list[ModelCallMetrics],
    prior: list[Usage],
    run: RunMetrics | None = None,
) -> tuple[Usage, int]:
    """Reconcile historical and timed responses within one run or the gap before it."""
    observed = [call.usage.available_counts() for call in calls]
    saved = [usage.available_counts() for usage in prior]
    if len(observed) == len(saved) and all(
        all(left[field] == right[field] for field in left.keys() & right.keys())
        for left, right in zip(observed, saved, strict=True)
    ):
        # The ordered response boundaries can also fill fields absent from a receipt.
        observed = [
            Usage(**(right | left)).available_counts()
            for left, right in zip(observed, saved, strict=True)
        ]
    elif saved:
        # Exact usage matches are common across representations of the same request.
        # Count occurrences so distinct responses with identical usage remain distinct.
        covered = Counter(frozenset(tokens.items()) for tokens in observed)
        additional = []
        for tokens in saved:
            fingerprint = frozenset(tokens.items())
            if covered[fingerprint]:
                covered[fingerprint] -= 1
            else:
                additional.append(tokens)
        # An unmatched receipt may describe one of the remaining responses.
        # In that case the timed records or the run aggregate supply the counts.
        if not any(covered.values()):
            observed.extend(additional)
    samples = [Usage(**tokens) for tokens in observed]
    reported = Usage.sum_reported(samples, require_all=False)
    if run is not None:
        counts = reported.model_dump()
        aggregate = run.usage.available_counts()
        if run.turn_count is not None and run.turn_count <= len(observed):
            counts |= aggregate | Usage.sum_reported(samples, require_all=True).model_dump()
        else:
            # Either record can cover more work. They describe the same run, so do not sum them.
            counts.update(
                {name: max(value, counts.get(name, 0)) for name, value in aggregate.items()},
            )
        reported = Usage(**counts)
    return reported, len(observed)


def summarize_usage(sessions: Iterable[Session]) -> UsageSummary:
    """Combine settled and pending work from distinct session snapshots.

    Args:
        sessions (Iterable[Session]): Validated session snapshots in the requested scope.

    Returns:
        UsageSummary: Available usage, request samples, and recorded active time.
    """
    session_count = sessions_with_usage = run_count = extra_turns = tool_count = compactions = 0
    legacy_output_tokens = 0
    legacy_model_seconds = 0.0
    historical_model_stage = historical_tool_stage = 0.0
    requests = []
    session_usage = []
    active_times = []
    timings = []
    for session in sessions:
        session_count += 1
        compactions += len(session.compactions)
        history = _historical_responses(session)
        item_boundary = 0
        scopes = []
        recorded = []
        recorded_tools = 0
        segments = []
        for event in session.events:
            if isinstance(event, ConversationItemEvent):
                item_boundary = max(item_boundary, event.item_index + 1)
            elif isinstance(event, RunStartedEvent):
                usage, turns = _scope_usage(recorded, _usage_before(history, item_boundary))
                scopes.append(usage)
                extra_turns += turns - len(recorded)
                recorded.clear()
                recorded_tools = 0
            elif isinstance(event, ModelRequestCompletedEvent):
                requests.append(event.metrics)
                recorded.append(event.metrics)
            elif isinstance(event, ToolExecutionCompletedEvent):
                tool_count += 1
                recorded_tools += 1
            elif isinstance(event, RunSegmentCompletedEvent):
                segments.append(event.timing)
            elif isinstance(event, RunCompletedEvent):
                run_count += 1
                run = event.metrics
                missing = unrecorded_model_calls(recorded, run.model_calls)
                requests.extend(missing)
                calls = [*recorded, *missing]
                # Legacy summaries can omit the item count while retaining visible item events.
                boundary = run.item_count or item_boundary
                item_boundary = max(item_boundary, boundary)
                usage, turns = _scope_usage(calls, _usage_before(history, boundary), run)
                scopes.append(usage)
                extra_turns += max(turns, run.turn_count or 0) - len(calls)
                tool_count += max(0, len(run.tools) - recorded_tools)
                if not calls:
                    output = run.usage.available_counts().get("output_tokens")
                    if output is not None and run.model_duration_seconds > 0:
                        legacy_output_tokens += output
                        legacy_model_seconds += run.model_duration_seconds
                active_times.append(run.active_duration_seconds)
                if run.timing is not None:
                    timings.append(run.timing)
                else:
                    historical_model_stage += run.model_duration_seconds
                    historical_tool_stage += run.tool_duration_seconds
                recorded.clear()
                recorded_tools = 0
                segments.clear()
        timings.extend(segments)
        active_times.extend(segment.active_seconds for segment in segments)
        usage, turns = _scope_usage(recorded, [sample for _, sample in history])
        extra_turns += turns - len(recorded)
        total = Usage.sum_reported([*scopes, usage], require_all=False)
        session_usage.append(total)
        sessions_with_usage += bool(total.model_dump())

    elapsed = sum(active_times)
    if not isfinite(legacy_model_seconds):
        legacy_model_seconds = 0.0
        legacy_output_tokens = 0
    try:
        if historical_model_stage or historical_tool_stage:
            timings.append(
                RunTiming(
                    model=historical_model_stage,
                    tools=historical_tool_stage,
                    compaction=0,
                    sizing=0,
                    retry_wait=0,
                    user_wait=0,
                    overhead=0,
                ),
            )
        timing = RunTiming.total(timings) if timings else None
    except ValidationError:
        # A sum can exceed the finite range even if each stored duration was valid.
        timing = None
    return UsageSummary(
        sessions=session_count,
        sessions_with_usage=sessions_with_usage,
        runs=run_count,
        turns=len(requests) + extra_turns,
        tool_calls=tool_count,
        compactions=compactions,
        usage=Usage.sum_reported(session_usage, require_all=False),
        model_calls=tuple(requests),
        legacy_output_tokens=legacy_output_tokens,
        legacy_model_seconds=legacy_model_seconds,
        active_seconds=elapsed if active_times and isfinite(elapsed) else None,
        timing=timing,
    )


def audit_usage(session: Session, start: int) -> None:
    """Emit numeric audit evidence for newly committed usage events.

    Args:
        session (Session): Snapshot whose event suffix just committed.
        start (int): First potentially new event position.
    """
    if get_telemetry() is None:
        return
    for event in session.events[start:]:
        fields: dict[str, object] = {
            "session_id": session.id,
            "session_event_id": event.id,
            "completed_at": event.created_at.isoformat(),
        }
        if isinstance(event, ModelRequestCompletedEvent):
            call = event.metrics
            fields.update(
                run_id=event.run_id,
                model=call.model,
                duration_seconds=call.duration_seconds,
                time_to_first_chunk_seconds=call.time_to_first_chunk_seconds,
                uncached_input_tokens=call.usage.uncached_input_tokens,
                estimated_output_tokens=call.estimated_output_tokens,
                **call.usage.model_dump(),
            )
            if call.stream_timing is not None:
                fields.update(
                    {
                        f"stream_{key}": value
                        for key, value in call.stream_timing.model_dump().items()
                    },
                )
            if call.prefill_baseline is not None:
                fields.update(
                    {
                        f"prefill_baseline_{key}": value
                        for key, value in call.prefill_baseline.model_dump().items()
                    },
                )
        elif isinstance(event, RunCompletedEvent):
            run = event.metrics
            fields.update(
                run_id=event.run_id,
                stop_reason=event.stop_reason.value,
                model_requests=len(run.model_calls),
                tool_calls=len(run.tools),
                turns=run.turn_count,
                compactions=run.compaction_count,
                active_seconds=run.active_duration_seconds,
                elapsed_seconds=run.elapsed_duration_seconds,
                model_request_seconds=run.model_duration_seconds,
                tool_execution_seconds=run.tool_duration_seconds,
                context_tokens=run.context_tokens,
                context_window=run.context_window,
                message_count=run.message_count,
                item_count=run.item_count,
                **run.usage.model_dump(),
            )
            if run.timing is not None:
                fields.update({f"{name}_seconds": value for name, value in run.timing})
        elif isinstance(event, RunSegmentCompletedEvent):
            fields.update(
                run_id=event.run_id,
                active_seconds=event.timing.active_seconds,
                **{f"{name}_seconds": value for name, value in event.timing},
            )
        elif isinstance(event, ToolExecutionCompletedEvent):
            fields.update(
                run_id=session.active_run_id,
                call_id=event.call_id,
                duration_seconds=event.duration_seconds,
                succeeded=event.succeeded,
            )
        elif isinstance(event, CompactionEvent):
            compaction = session.compactions[event.compaction_index]
            fields.update(
                run_id=session.active_run_id,
                input_tokens_before=compaction.input_tokens_before,
                input_tokens_after=compaction.input_tokens_after,
            )
        else:
            continue
        telemetry_audit(
            f"usage.{event.type}",
            **{name: value for name, value in fields.items() if value is not None},
        )
