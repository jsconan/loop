"""Present response events and format measured model and run statistics."""

from collections.abc import Iterable
from math import isfinite
from statistics import mean

from ..models import (
    AnswerCompleted,
    AnswerDelta,
    ModelCallMetrics,
    ReasoningCompleted,
    ReasoningDelta,
    ResponseEvent,
    RunMetrics,
    RunTiming,
    TokenTiming,
    UsageSummary,
)
from ..utils import format_duration, format_tokens
from .interaction import InteractionOutput


class ResponsePresenter:
    """Present one response without duplicating streamed text on completion.

    Args:
        output (InteractionOutput): Output surface receiving accepted events. The caller owns
            its response context and validates events before presenting them.
    """

    _output: InteractionOutput
    _reasoning_started: bool
    _answer_started: bool

    def __init__(self, output: InteractionOutput) -> None:
        self._output = output
        self._reasoning_started = False
        self._answer_started = False

    def present(self, event: ResponseEvent) -> None:
        """Render one accepted event, leaving terminal metadata and tools undisplayed.

        Args:
            event (ResponseEvent): Validated event in response order.
        """
        if isinstance(event, ReasoningDelta):
            self._output.reasoning_delta(event.text)
            self._reasoning_started = True
        elif isinstance(event, AnswerDelta):
            self._output.answer_delta(event.text)
            self._answer_started = True
        elif isinstance(event, ReasoningCompleted):
            if not self._reasoning_started:
                self._output.reasoning(event.text)
        elif isinstance(event, AnswerCompleted) and not self._answer_started:
            self._output.answer(event.text)


def format_run_metrics(metrics: RunMetrics, *, model_label: str) -> list[str]:
    """Format the same run statistics for terminal and transcript presentation.

    Args:
        metrics (RunMetrics): Aggregate run statistics and context occupancy.
        model_label (str): Display-ready model identifier or an unknown placeholder.

    Returns:
        list[str]: Labelled lines with available token usage and performance measures.
    """
    calls = metrics.model_calls
    context = _format_model_context(
        model_label,
        metrics.context_tokens,
        metrics.context_window,
        calls,
    )
    operations = [(len(metrics.model_calls), "model call")]
    if metrics.turn_count is not None:
        operations = [(metrics.turn_count, "turn"), (len(metrics.tools), "tool call")]
    if metrics.compaction_count is not None:
        operations.append((metrics.compaction_count, "compaction"))
    elapsed = format_duration(metrics.active_duration_seconds)
    time = f"Completion {elapsed} active" if metrics.timing is not None else f"Measured {elapsed}"
    stages = _format_stages(
        metrics.timing,
        model=metrics.model_duration_seconds,
        tools=metrics.tool_duration_seconds,
    )
    counts = metrics.usage.available_counts()
    throughput = _request_throughput(calls)
    if not calls:
        throughput = _format_rate(counts.get("output_tokens"), metrics.model_duration_seconds)
        if throughput is None and metrics.turn_count == 0:
            throughput = "0.0 tok/s"
    return [
        context,
        f"Run: {_format_counts(operations)}",
        *_format_totals(counts, calls, elapsed=time, stages=stages, throughput=throughput),
    ]


def format_usage_summary(
    metrics: UsageSummary,
    *,
    model_label: str | None = None,
    context_tokens: int | None = None,
    context_window: int | None = None,
) -> list[str]:
    """Render the aggregate of the selected session histories.

    Args:
        metrics (UsageSummary): Counts and timing samples within the selected scope.
        model_label (str | None): Display-ready model identifier for a single session. Omit
            to report workspace-wide totals without assigning them a model or context.
        context_tokens (int | None): Last recorded context occupancy for the session.
        context_window (int | None): Context capacity for the session's current model.

    Returns:
        list[str]: Summary lines shared by the usage command and Markdown exports.
    """
    counts = _format_counts(
        (
            (metrics.sessions, "session"),
            (metrics.runs, "completed run"),
            (metrics.turns, "model turn"),
            (metrics.tool_calls, "tool call"),
            (metrics.compactions, "compaction"),
        ),
    )
    calls = metrics.model_calls
    lines = []
    if model_label is not None:
        lines.append(_format_model_context(model_label, context_tokens, context_window, calls))
    lines.append(f"Totals: {counts}")
    if metrics.sessions_with_usage < metrics.sessions:
        lines.append(
            f"Token records: {metrics.sessions_with_usage:,} of {metrics.sessions:,} sessions",
        )
    elapsed = (
        f"Recorded active {format_duration(metrics.active_seconds)}"
        if metrics.active_seconds is not None
        else ""
    )
    throughput = _request_throughput(
        calls,
        legacy_tokens=metrics.legacy_output_tokens,
        legacy_seconds=metrics.legacy_model_seconds,
    )
    usage = metrics.usage
    counts_match = (
        usage.input_tokens is not None
        and usage.output_tokens is not None
        and usage.total_tokens == usage.input_tokens + usage.output_tokens
    )
    return [
        *lines,
        *_format_totals(
            usage.model_dump(),
            calls,
            elapsed=elapsed,
            stages=_format_stages(metrics.timing),
            throughput=throughput,
            token_label="Reported tokens" if counts_match else "Reported tokens (partial)",
        ),
    ]


def format_model_call_metrics(metrics: ModelCallMetrics, *, model_label: str) -> list[str]:
    """Format usage and elapsed time for an individual model request.

    Args:
        metrics (ModelCallMetrics): Provider usage and client-observed timing.
        model_label (str): Display-ready model identifier or an unknown placeholder.

    Returns:
        list[str]: Model, token usage, request timing, and recorded generation settings.
    """
    timing = f"Time: Request {format_duration(metrics.duration_seconds, decimals=3)}"
    if first_output := _first_output(metrics):
        timing += f" · {first_output}"
    if prefill := metrics.measured_prefill:
        timing += f" · Prefill {format_duration(prefill.seconds, decimals=3)}"
    generation = metrics.generation_timing
    if generation is not None and generation.decode is not None:
        timing += f" · Decode {format_duration(generation.decode.seconds, decimals=3)}"
    if metrics.stream_timing is not None:
        stream_duration = format_duration(metrics.stream_timing.seconds, decimals=3)
        timing += f" · Output stream {stream_duration}"
    lines = [
        f"Model: {model_label}",
        f"Tokens: {_format_tokens(metrics.usage.available_counts()) or 'unavailable'}",
        timing,
        _speed_line((metrics,), _request_throughput((metrics,))),
        *_reasoning_labels(metrics),
    ]
    if (settings := metrics.requested_settings) is not None:
        temperature = "default" if settings.temperature is None else str(settings.temperature)
        lines.append(f"Requested temperature: {temperature}")
    return lines


def _format_model_context(
    model_label: str,
    context_tokens: int | None,
    context_window: int | None,
    calls: tuple[ModelCallMetrics, ...],
) -> str:
    """Show the model, last request's reasoning, and measured context occupancy."""
    used = format_tokens(context_tokens) if context_tokens is not None else "?"
    capacity = format_tokens(context_window) if context_window is not None else "?"
    context = f"Model: {model_label}"
    if calls:
        requested, submitted = _reasoning_values(calls[-1])
        if effort := submitted or requested:
            context += f" · Reasoning: {effort}"
            if submitted is not None and requested is not None:
                context += f" (requested {requested})"
    return f"{context} · Context: {used} / {capacity} tokens"


def _format_totals(
    counts: dict[str, int],
    calls: tuple[ModelCallMetrics, ...],
    *,
    elapsed: str,
    stages: str,
    throughput: str | None,
    token_label: str = "Tokens",
) -> list[str]:
    """Keep usage, latency, stages, and rates in a consistent order."""
    lines = []
    if tokens := _format_tokens(counts):
        lines.append(f"{token_label}: {tokens}")
    if timing := _format_run_time(elapsed, calls):
        lines.append(timing)
    if stages:
        lines.append(stages)
    return [*lines, _speed_line(calls, throughput)]


def _format_counts(counts: Iterable[tuple[int, str]]) -> str:
    """Give each count its own matching noun."""
    return " · ".join(f"{count:,} {label}{'' if count == 1 else 's'}" for count, label in counts)


def _format_run_time(elapsed: str, calls: tuple[ModelCallMetrics, ...]) -> str:
    """Show task elapsed time and mean latency over available request samples."""
    times = [elapsed] if elapsed else []
    if calls:
        label = "Average request" if len(calls) > 1 else "Request"
        request_seconds = mean(call.duration_seconds for call in calls)
        times.append(f"{label} {format_duration(request_seconds, decimals=3)}")
    first = [
        call.time_to_first_chunk_seconds
        for call in calls
        if call.time_to_first_chunk_seconds is not None
    ]
    if first:
        label = "Average first token" if len(first) > 1 else "First token"
        times.append(f"{label} {format_duration(mean(first), decimals=3)}")
    return f"Time: {' · '.join(times)}" if times else ""


def _format_stages(timing: RunTiming | None, *, model: float = 0, tools: float = 0) -> str:
    """Format the available stage times, using historical model and tool durations when needed."""
    if timing is None:
        stages = (("model", model), ("tools", tools))
    else:
        stages = (
            ("model", timing.model),
            ("tools", timing.tools),
            ("compaction", timing.compaction),
            ("context sizing", timing.sizing),
            ("retry wait", timing.retry_wait),
            ("Loop overhead", timing.overhead),
            ("user wait (excluded)", timing.user_wait),
        )
    details = " · ".join(
        f"{format_duration(seconds)} {label}" for label, seconds in stages if seconds >= 0.005
    )
    return f"Stages: {details}" if details else ""


def _reasoning_labels(metrics: ModelCallMetrics) -> list[str]:
    """Distinguish a recorded preference from a different submitted setting."""
    requested, submitted = _reasoning_values(metrics)
    labels = []
    if requested is not None:
        labels.append(f"Reasoning: {requested}")
    if submitted is not None:
        labels.append(f"Submitted reasoning: {submitted}")
    return labels


def _reasoning_values(metrics: ModelCallMetrics) -> tuple[str | None, str | None]:
    """Return display-ready requested and distinct submitted efforts when recorded."""
    requested = metrics.requested_settings
    submitted = metrics.submitted_reasoning
    requested_value = (requested.reasoning_effort or "default") if requested is not None else None
    submitted_value = None
    if submitted is not None and (
        requested is None or requested.reasoning_effort != submitted.effort
    ):
        submitted_value = submitted.effort or "default"
    return requested_value, submitted_value


def _format_tokens(counts: dict[str, int]) -> str:
    """Format available provider counts, including counts reported as zero."""
    return " · ".join(
        f"{format_tokens(value)} {label}"
        for label in ("input", "output", "cached", "reasoning", "total")
        if (value := counts.get(f"{label}_tokens")) is not None
    )


def _first_output(metrics: ModelCallMetrics) -> str:
    """Format client-observed first output only when a streamed chunk was seen."""
    seconds = metrics.time_to_first_chunk_seconds
    return f"First token {format_duration(seconds, decimals=3)}" if seconds is not None else ""


def _format_rate(
    tokens: int | None,
    seconds: float,
    *,
    estimated: bool = False,
) -> str | None:
    """Format output per second only when the count and interval support division."""
    if tokens is None or tokens < 0 or seconds <= 0 or not isfinite(seconds):
        return None
    try:
        rate = tokens / seconds
    except OverflowError:
        return None
    if not isfinite(rate):
        return None
    return f"{'~' if estimated else ''}{format_tokens(rate, decimals=1)} tok/s"


def _request_throughput(
    calls: tuple[ModelCallMetrics, ...],
    *,
    legacy_tokens: int = 0,
    legacy_seconds: float = 0.0,
) -> str | None:
    """Sum counts and elapsed time over the same completed requests."""
    tokens = legacy_tokens
    seconds = legacy_seconds
    estimated = False
    for call in calls:
        if call.duration_seconds <= 0:
            continue
        count = call.reported_output_tokens
        if count is None:
            count = call.estimated_output_tokens
            if count is None:
                continue
            estimated = True
        tokens += count
        seconds += call.duration_seconds
    return _format_rate(tokens, seconds, estimated=estimated)


def _speed_line(calls: tuple[ModelCallMetrics, ...], throughput: str | None) -> str:
    """Pool matching measurements and keep engine and client rates distinct."""
    prefill_samples = []
    adjusted_input = []
    raw_input = []
    below_resolution = False
    decode_samples = []
    client_output = []
    for call in calls:
        generation = call.generation_timing
        if (prefill := call.measured_prefill) is not None and prefill.rate is not None:
            prefill_samples.append(prefill)
        elif estimate := call.prefill_timing:
            samples = adjusted_input if call.prefill_baseline is not None else raw_input
            samples.append(estimate)
        elif call.prefill_baseline is not None:
            below_resolution = True
        if generation and generation.decode and generation.decode.rate is not None:
            decode_samples.append(generation.decode)
        elif call.stream_timing is not None:
            client_output.append(call.stream_timing)

    prefill_estimate = _phase_rate(adjusted_input, estimated=True)
    if not prefill_estimate and (raw_rate := _phase_rate(raw_input, estimated=True)):
        prefill_estimate = f"{raw_rate} (TTFT)"
    prefill_rates = (_phase_rate(prefill_samples), prefill_estimate)
    decode_rates = (_phase_rate(decode_samples), _phase_rate(client_output, estimated=True))
    prefill_text = ", ".join(filter(None, prefill_rates))
    if not prefill_text and below_resolution:
        prefill_text = "below resolution"
    if not prefill_text:
        fully_cached = bool(calls) and all(
            (call.usage.cached_tokens or 0) > 0 and call.usage.uncached_input_tokens == 0
            for call in calls
        )
        prefill_text = "fully cached" if fully_cached else "unavailable"
    decode_text = ", ".join(filter(None, decode_rates)) or "unavailable"
    return (
        f"Speed: Prefill: {prefill_text} · Decode: {decode_text} · E2E output {throughput or 'n/a'}"
    )


def _phase_rate(timings: list[TokenTiming], *, estimated: bool = False) -> str:
    """Weight matching samples by phase duration."""
    samples = [(item.seconds, rate) for item in timings if (rate := item.rate) is not None]
    if not samples:
        return ""
    seconds = sum(duration for duration, _ in samples)
    if not isfinite(seconds):
        return ""
    weighted = sum(rate * (duration / seconds) for duration, rate in samples)
    return f"{'~' if estimated else ''}{format_tokens(weighted, decimals=1)} tok/s"
