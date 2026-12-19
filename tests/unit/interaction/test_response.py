"""Verify response presentation independently of input, collection, and persistence."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from loop import (
    AnswerCompleted,
    AnswerDelta,
    InteractionOutput,
    ModelCallMetrics,
    ReasoningCompleted,
    ReasoningDelta,
    ResponseCompleted,
    ResponsePresenter,
    RunMetrics,
    ToolCall,
    ToolCallCompleted,
    Usage,
)
from loop.interaction import format_model_call_metrics, format_run_metrics
from loop.models import ReasoningConfiguration, RequestedGenerationSettings


@pytest.mark.parametrize("channel", ["answer", "reasoning"])
def test_presenter_displays_streams_without_repeating_completed_text(channel):
    """Each streamed channel suppresses its own completed text after any delta."""
    output = Mock(spec=InteractionOutput)
    presenter = ResponsePresenter(output)
    delta, completed = (
        (AnswerDelta, AnswerCompleted)
        if channel == "answer"
        else (ReasoningDelta, ReasoningCompleted)
    )

    presenter.present(delta(text=""))
    presenter.present(delta(text="partial"))
    presenter.present(completed(text="complete"))

    assert output.method_calls == [
        getattr(call, f"{channel}_delta")(""),
        getattr(call, f"{channel}_delta")("partial"),
    ]


def test_presenter_keeps_answer_and_reasoning_stream_state_separate():
    """Streaming one channel does not suppress completed text in the other channel."""
    output = Mock(spec=InteractionOutput)
    presenter = ResponsePresenter(output)

    presenter.present(ReasoningDelta(text="thought"))
    presenter.present(AnswerCompleted(text="answer"))

    assert output.method_calls == [call.reasoning_delta("thought"), call.answer("answer")]


def test_presenter_displays_completed_channels_without_deltas():
    """Nonstreamed reasoning and answer retain their original presentation order."""
    output = Mock(spec=InteractionOutput)
    presenter = ResponsePresenter(output)

    presenter.present(ReasoningCompleted(text="thought"))
    presenter.present(AnswerCompleted(text="answer"))

    assert output.method_calls == [call.reasoning("thought"), call.answer("answer")]


def test_presenter_ignores_terminal_metadata_tools_and_extension_events():
    """Response metadata and tool declarations do not cause visible execution or output."""
    output = Mock(spec=InteractionOutput)
    presenter = ResponsePresenter(output)

    for event in (
        ToolCallCompleted(call=ToolCall(call_id="c", name="tool", arguments="{}")),
        ResponseCompleted(answer="terminal", reasoning="terminal"),
        SimpleNamespace(extension=True),
    ):
        presenter.present(event)

    assert output.method_calls == []


def test_presenters_do_not_share_stream_state():
    """A fresh response still renders completed text after another response streamed."""
    output = Mock(spec=InteractionOutput)
    first, second = ResponsePresenter(output), ResponsePresenter(output)

    first.present(AnswerDelta(text="first"))
    second.present(AnswerCompleted(text="second"))

    assert output.method_calls == [call.answer_delta("first"), call.answer("second")]


def test_model_request_stats_preserve_zero_usage_and_avoid_division_by_zero():
    """An explicitly measured zero remains visible even when throughput cannot be calculated."""
    metrics = ModelCallMetrics(
        duration_seconds=0,
        time_to_first_chunk_seconds=0,
        usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0),
    )

    assert format_model_call_metrics(metrics, model_label="model") == [
        "Model: model",
        "Tokens: 0 input · 0 output · 0 total",
        "Time: 0.000s total · 0.000s to first output",
    ]


@pytest.mark.parametrize(
    ("requested", "submitted", "labels"),
    [
        (
            "deep",
            ReasoningConfiguration(None),
            (
                "Reasoning: deep",
                "Submitted reasoning: default",
            ),
        ),
        ("high", ReasoningConfiguration("high"), ("Reasoning: high",)),
        ("high", None, ("Reasoning: high",)),
        (None, ReasoningConfiguration("low"), ("Submitted reasoning: low",)),
    ],
)
def test_effort_reporting_uses_the_completed_request_and_run_context(requested, submitted, labels):
    """Request and run output identify the latest effort and any fallback."""
    earlier = ModelCallMetrics(
        duration_seconds=1,
        requested_settings=RequestedGenerationSettings(reasoning_effort="medium"),
    )
    latest = ModelCallMetrics(
        duration_seconds=1,
        requested_settings=RequestedGenerationSettings(reasoning_effort=requested)
        if requested
        else None,
        submitted_reasoning=submitted,
    )
    run = RunMetrics(
        active_duration_seconds=2,
        model_duration_seconds=2,
        tool_duration_seconds=0,
        message_count=3,
        item_count=3,
        model_calls=(earlier, latest),
    )

    context, *_ = format_run_metrics(run, model_label="model")
    request = format_model_call_metrics(latest, model_label="model")

    expected = (submitted.effort if submitted is not None else requested) or "default"
    if submitted is not None and requested is not None and requested != submitted.effort:
        expected += f" (requested {requested})"
    assert context == f"Model: model · Reasoning: {expected} · Context: ? / ? tokens"
    assert (
        tuple(line for line in request if line.startswith(("Reasoning:", "Submitted reasoning:")))
        == labels
    )
