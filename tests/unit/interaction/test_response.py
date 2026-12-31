"""Verify response presentation independently of input, collection, and persistence."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from loop import (
    AnswerCompleted,
    AnswerDelta,
    GenerationTiming,
    InteractionOutput,
    ModelCallMetrics,
    ReasoningCompleted,
    ReasoningDelta,
    ResponseCompleted,
    ResponsePresenter,
    RunMetrics,
    RunTiming,
    TokenTiming,
    ToolCall,
    ToolCallCompleted,
    Usage,
)
from loop.interaction import format_model_call_metrics, format_run_metrics
from loop.models import PrefillBaseline, ReasoningConfiguration, RequestedGenerationSettings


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
        "Time: Request 0.000s · First token 0.000s",
        "Speed: Prefill: unavailable · Decode: unavailable · E2E output n/a",
    ]


@pytest.mark.parametrize("stage", ["both", "prefill", "decode"])
def test_model_request_separates_measured_provider_speed_from_request_throughput(stage):
    """Phase speeds and end-to-end throughput use their own matching measurement intervals."""
    metrics = ModelCallMetrics(
        duration_seconds=11,
        time_to_first_chunk_seconds=10,
        usage=Usage(output_tokens=100),
        generation_timing=GenerationTiming(
            prefill=TokenTiming(tokens=4500, seconds=9) if stage != "decode" else None,
            decode=TokenTiming(tokens=100, seconds=1) if stage != "prefill" else None,
            prefill_excludes_cache=True,
        ),
    )

    _, _, timing, throughput = format_model_call_metrics(metrics, model_label="model")

    expected = [
        "Prefill: 500.0 tok/s" if stage != "decode" else "Prefill: unavailable",
        "Decode: 100.0 tok/s" if stage != "prefill" else "Decode: unavailable",
    ]
    expected_time = "Time: Request 11.000s · First token 10.000s"
    if stage != "decode":
        expected_time += " · Prefill 9.000s"
    if stage != "prefill":
        expected_time += " · Decode 1.000s"
    assert timing == expected_time
    assert throughput == "Speed: " + " · ".join([*expected, "E2E output 9.1 tok/s"])


@pytest.mark.parametrize(
    ("cached", "input_speed"),
    [
        (0, "~4.8k tok/s (TTFT)"),
        (1195, "~20.0 tok/s (TTFT)"),
        (1200, "fully cached"),
        (1201, "unavailable"),
        (-1, "unavailable"),
        (None, "unavailable"),
    ],
)
def test_model_request_reports_effective_throughput_for_known_uncached_input(cached, input_speed):
    """Distinguish client uncached input throughput from measured prefill."""
    metrics = ModelCallMetrics(
        duration_seconds=2,
        usage=Usage(input_tokens=1200, cached_tokens=cached, output_tokens=80),
        time_to_first_chunk_seconds=0.25,
        stream_timing=TokenTiming(tokens=75, seconds=1.5),
    )

    *_, speed = format_model_call_metrics(metrics, model_label="model")

    assert speed == f"Speed: Prefill: {input_speed} · Decode: ~50.0 tok/s · E2E output 40.0 tok/s"


@pytest.mark.parametrize(
    ("usage", "prefill"),
    [
        (Usage(input_tokens=1200, cached_tokens=1195, total_tokens=1280), "~20.0 tok/s (TTFT)"),
        (Usage(output_tokens=80, cached_tokens=1195, total_tokens=1280), "~20.0 tok/s (TTFT)"),
        (Usage(output_tokens=80, cached_tokens=1200, total_tokens=1280), "fully cached"),
    ],
)
def test_model_request_uses_counts_deducible_from_reported_totals(usage, prefill):
    """Use exact usage arithmetic before estimating counts or discarding a speed sample."""
    metrics = ModelCallMetrics(
        duration_seconds=2,
        time_to_first_chunk_seconds=0.25,
        usage=usage,
        estimated_output_tokens=10,
    )

    _, tokens, _, speed = format_model_call_metrics(metrics, model_label="model")

    assert tokens == "Tokens: 1.2k input · 80 output · 1.2k cached · 1.28k total"
    assert speed == f"Speed: Prefill: {prefill} · Decode: unavailable · E2E output 40.0 tok/s"


def test_run_stats_render_long_intervals_and_keep_exact_metrics():
    """Show readable elapsed time and usage while retaining numeric measurement data."""
    call = ModelCallMetrics(duration_seconds=356, time_to_first_chunk_seconds=60.125)
    metrics = RunMetrics(
        active_duration_seconds=361,
        model_duration_seconds=356,
        tool_duration_seconds=5,
        message_count=2,
        item_count=2,
        model_calls=(call,),
        context_tokens=125000,
        context_window=256000,
    )
    original = metrics.model_dump()

    report = format_run_metrics(metrics, model_label="sample")

    assert report[0] == "Model: sample · Context: 125k / 256k tokens"
    assert "Time: Measured 6min 1s · Request 5min 56s · First token 1min 0.125s" in report
    assert "Stages: 5min 56s model · 5.00s tools" in report
    assert metrics.model_dump() == original


def test_model_request_reports_below_resolution_for_a_near_full_cache_replay():
    """Keep first-token and output measurements when prefill work cannot be separated."""
    metrics = ModelCallMetrics(
        duration_seconds=0.25,
        usage=Usage(input_tokens=1970, cached_tokens=1965, output_tokens=26),
        time_to_first_chunk_seconds=0.04,
        prefill_baseline=PrefillBaseline(tokens=5, seconds=0.038, spread_seconds=0.004),
        stream_timing=TokenTiming(tokens=25, seconds=0.1),
    )

    _, _, time, speed = format_model_call_metrics(metrics, model_label="model")

    assert time == "Time: Request 0.250s · First token 0.040s · Output stream 0.100s"
    assert speed == (
        "Speed: Prefill: below resolution · Decode: ~250.0 tok/s · E2E output 104.0 tok/s"
    )


def test_model_request_excludes_legacy_prefill_with_cache_reuse():
    """Reuse a saved native measurement only when the cache was excluded or known cold."""
    metrics = ModelCallMetrics(
        duration_seconds=2,
        usage=Usage(input_tokens=1024, cached_tokens=1023, output_tokens=80),
        generation_timing=GenerationTiming(prefill=TokenTiming(tokens=1024, seconds=0.01)),
    )

    lines = format_model_call_metrics(metrics, model_label="model")

    assert lines[-2:] == [
        "Time: Request 2.000s",
        "Speed: Prefill: unavailable · Decode: unavailable · E2E output 40.0 tok/s",
    ]


def test_run_stats_weight_client_rates_and_average_observed_latencies():
    """Average TTFT and pool rates over calls with uncached input or streamed output."""
    metrics = RunMetrics(
        active_duration_seconds=8,
        model_duration_seconds=8,
        tool_duration_seconds=0,
        message_count=0,
        item_count=0,
        model_calls=(
            ModelCallMetrics(
                duration_seconds=2,
                usage=Usage(input_tokens=1200, cached_tokens=200, output_tokens=80),
                time_to_first_chunk_seconds=0.25,
                stream_timing=TokenTiming(tokens=75, seconds=1.5),
            ),
            ModelCallMetrics(
                duration_seconds=2,
                usage=Usage(input_tokens=2000, cached_tokens=1975, output_tokens=40),
                time_to_first_chunk_seconds=0.5,
            ),
            ModelCallMetrics(
                duration_seconds=2,
                usage=Usage(input_tokens=2000, cached_tokens=2000, output_tokens=50),
                time_to_first_chunk_seconds=0.75,
            ),
            ModelCallMetrics(
                duration_seconds=2,
                usage=Usage(input_tokens=2000, cached_tokens=0, output_tokens=30),
            ),
        ),
    )

    _, _, time, stages, speed = format_run_metrics(metrics, model_label="model")

    assert time == "Time: Measured 8.00s · Average request 2.000s · Average first token 0.500s"
    assert stages == "Stages: 8.00s model"
    assert speed == (
        "Speed: Prefill: ~1.37k tok/s (TTFT) · Decode: ~50.0 tok/s · E2E output 25.0 tok/s"
    )


def test_run_stats_weight_provider_rates_and_exclude_user_wait():
    """Rates use matching counts and durations, and user wait stays separate from active time."""
    metrics = RunMetrics(
        active_duration_seconds=15,
        model_duration_seconds=10,
        tool_duration_seconds=2,
        message_count=4,
        item_count=7,
        turn_count=3,
        compaction_count=1,
        usage=Usage(output_tokens=100),
        timing=RunTiming(
            model=10,
            tools=2,
            compaction=1,
            sizing=0.25,
            retry_wait=0.25,
            overhead=1.5,
            user_wait=30,
        ),
        model_calls=(
            ModelCallMetrics(
                duration_seconds=2,
                time_to_first_chunk_seconds=0.25,
                generation_timing=GenerationTiming(
                    prefill=TokenTiming(tokens=200, seconds=0.5),
                    decode=TokenTiming(tokens=30, seconds=1),
                    prefill_excludes_cache=True,
                ),
            ),
            ModelCallMetrics(
                duration_seconds=4,
                estimated_output_tokens=50,
                generation_timing=GenerationTiming(
                    prefill=TokenTiming(seconds=1),
                    decode=TokenTiming(seconds=3, reported_rate=50.0),
                    prefill_excludes_cache=True,
                ),
            ),
            ModelCallMetrics(duration_seconds=4),
        ),
    )

    _, run, tokens, timing, stages, speed = format_run_metrics(metrics, model_label="model")

    assert run == "Run: 3 turns · 0 tool calls · 1 compaction"
    assert tokens == "Tokens: 100 output"
    assert timing == "Time: Completion 15.00s active · Average request 3.333s · First token 0.250s"
    assert stages == (
        "Stages: 10.00s model · 2.00s tools · 1.00s compaction · 0.25s context sizing · "
        "0.25s retry wait · 1.50s Loop overhead · 30.00s user wait (excluded)"
    )
    assert speed == "Speed: Prefill: 400.0 tok/s · Decode: 45.0 tok/s · E2E output ~13.3 tok/s"


def test_run_stats_keep_provider_and_client_phase_rates_distinct():
    """Backend changes preserve both kinds of rate without mixing their intervals."""
    run = RunMetrics(
        active_duration_seconds=4,
        model_duration_seconds=4,
        tool_duration_seconds=0,
        message_count=0,
        item_count=0,
        model_calls=(
            ModelCallMetrics(
                duration_seconds=2,
                usage=Usage(input_tokens=500, cached_tokens=0, output_tokens=60),
                time_to_first_chunk_seconds=0.25,
                stream_timing=TokenTiming(tokens=100, seconds=0.5),
                generation_timing=GenerationTiming(
                    prefill=TokenTiming(tokens=400, seconds=0.1),
                    decode=TokenTiming(tokens=60, seconds=1),
                ),
            ),
            ModelCallMetrics(
                duration_seconds=2,
                usage=Usage(input_tokens=100, cached_tokens=0, output_tokens=40),
                time_to_first_chunk_seconds=0.5,
                stream_timing=TokenTiming(tokens=20, seconds=0.5),
            ),
        ),
    )

    *_, speed = format_run_metrics(run, model_label="model")

    assert speed == (
        "Speed: Prefill: 4k tok/s, ~200.0 tok/s (TTFT) · "
        "Decode: 60.0 tok/s, ~40.0 tok/s · E2E output 25.0 tok/s"
    )


def test_run_prefill_pools_adjusted_counts_and_intervals_without_raw_ttft():
    """Weight the adjusted requests by their measured interval and preserve Decode."""
    baseline = PrefillBaseline(tokens=5, seconds=0.04, spread_seconds=0.004)
    calls = tuple(
        ModelCallMetrics(
            duration_seconds=1,
            time_to_first_chunk_seconds=ttft,
            usage=Usage(input_tokens=1200 + tokens, cached_tokens=1200, output_tokens=51),
            stream_timing=TokenTiming(tokens=50, seconds=0.5),
            prefill_baseline=reference,
        )
        for tokens, ttft, reference in (
            (1000, 0.45, None),
            (105, 0.14, baseline),
            (605, 0.34, baseline),
            (5, 0.04, baseline),
        )
    )
    metrics = RunMetrics(
        active_duration_seconds=4,
        model_duration_seconds=4,
        tool_duration_seconds=0,
        message_count=4,
        item_count=4,
        model_calls=calls,
    )

    *_, speed = format_run_metrics(metrics, model_label="model")

    assert speed == ("Speed: Prefill: ~1.75k tok/s · Decode: ~100.0 tok/s · E2E output 51.0 tok/s")


@pytest.mark.parametrize(
    "calls",
    [
        (ModelCallMetrics(duration_seconds=1, usage=Usage(output_tokens=10**400)),),
        (ModelCallMetrics(duration_seconds=5e-324, usage=Usage(output_tokens=1)),),
        (ModelCallMetrics(duration_seconds=1e308, usage=Usage(output_tokens=1)),) * 2,
    ],
)
def test_run_stats_omit_unrepresentable_request_rates(calls):
    """Out-of-range measurements from stored data cannot crash the footer or show infinity."""
    metrics = RunMetrics(
        active_duration_seconds=1,
        model_duration_seconds=1,
        tool_duration_seconds=0,
        message_count=0,
        item_count=0,
        model_calls=calls,
    )

    lines = format_run_metrics(metrics, model_label="model")

    assert "Speed: Prefill: unavailable · Decode: unavailable · E2E output n/a" in lines


def test_run_stats_omit_unrepresentable_phase_rates():
    """Oversized historical measurements do not show zero, infinity, or raise."""
    call = ModelCallMetrics(
        duration_seconds=1,
        usage=Usage(output_tokens=1),
        generation_timing=GenerationTiming(
            prefill=TokenTiming(seconds=1e308, reported_rate=1),
            decode=TokenTiming(tokens=10**400, seconds=1),
            prefill_excludes_cache=True,
        ),
        stream_timing=TokenTiming(tokens=1, seconds=5e-324),
    )
    metrics = RunMetrics(
        active_duration_seconds=2,
        model_duration_seconds=2,
        tool_duration_seconds=0,
        message_count=0,
        item_count=0,
        model_calls=(call, call),
    )

    *_, speed = format_run_metrics(metrics, model_label="model")

    assert speed == "Speed: Prefill: unavailable · Decode: unavailable · E2E output 1.0 tok/s"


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
