"""Present response events and format measured model and run statistics."""

from ..models import (
    AnswerCompleted,
    AnswerDelta,
    ModelCallMetrics,
    ReasoningCompleted,
    ReasoningDelta,
    ResponseEvent,
    RunMetrics,
    Usage,
)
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
    used = f"{metrics.context_tokens:,}" if metrics.context_tokens is not None else "?"
    capacity = f"{metrics.context_window:,}" if metrics.context_window is not None else "?"
    context = f"Model: {model_label}"
    if metrics.model_calls:
        requested, submitted = _reasoning_values(metrics.model_calls[-1])
        if effort := submitted or requested:
            context += f" · Reasoning: {effort}"
            if submitted is not None and requested is not None:
                context += f" (requested {requested})"
    context += f" · Context: {used} / {capacity} tokens"
    lines = [
        context,
        (
            f"Run: {len(metrics.model_calls)} model calls · {metrics.message_count} messages · "
            f"{metrics.item_count} items · {metrics.active_duration_seconds:.2f}s active"
        ),
    ]
    if usage := _format_tokens(metrics.usage):
        lines.append(f"Tokens: {usage}")
    performance = (
        f"Performance: {metrics.model_duration_seconds:.2f}s model · "
        f"{metrics.tool_duration_seconds:.2f}s tools"
    )
    performance += _format_output_rate(metrics.usage, metrics.model_duration_seconds)
    lines.append(performance)
    return lines


def format_model_call_metrics(metrics: ModelCallMetrics, *, model_label: str) -> list[str]:
    """Format usage and elapsed time for an individual model request.

    Args:
        metrics (ModelCallMetrics): Provider usage and client-observed timing.
        model_label (str): Display-ready model identifier or an unknown placeholder.

    Returns:
        list[str]: Model, token usage, request timing, and recorded generation settings.
    """
    timing = f"Time: {metrics.duration_seconds:.3f}s total"
    if metrics.time_to_first_chunk_seconds is not None:
        timing += f" · {metrics.time_to_first_chunk_seconds:.3f}s to first output"
    timing += _format_output_rate(metrics.usage, metrics.duration_seconds)
    lines = [
        f"Model: {model_label}",
        f"Tokens: {_format_tokens(metrics.usage) or 'unavailable'}",
        timing,
        *_reasoning_labels(metrics),
    ]
    if (settings := metrics.requested_settings) is not None:
        temperature = "default" if settings.temperature is None else str(settings.temperature)
        lines.append(f"Requested temperature: {temperature}")
    return lines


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


def _format_tokens(usage: Usage) -> str:
    """Format available provider counts, including counts reported as zero."""
    fields = (
        ("input", usage.input_tokens),
        ("output", usage.output_tokens),
        ("cached", usage.cached_tokens),
        ("reasoning", usage.reasoning_tokens),
        ("total", usage.total_tokens),
    )
    return " · ".join(f"{value:,} {label}" for label, value in fields if value is not None)


def _format_output_rate(usage: Usage, seconds: float) -> str:
    """Format throughput over the measured request time when available."""
    if usage.output_tokens is None or seconds <= 0:
        return ""
    return f" · {usage.output_tokens / seconds:.1f} output tokens/s end to end"
