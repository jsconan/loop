"""Verify benchmark screen and Markdown report presentation."""

from io import StringIO

import pytest
from markdown_it import MarkdownIt
from prompt_toolkit import PromptSession
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from loop.benchmark.metrics import summarize_assessment, summarize_cases, task_token_counts
from loop.benchmark.render import render_markdown, show_report
from loop.interaction import ConsoleInteraction


@pytest.mark.parametrize("details", [False, True])
@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize(
    ("reported_models", "label"),
    [
        ([], "model unreported"),
        (["selected"], "selected"),
        (["selected-revision"], "selected-revision"),
        (["revision-a", "revision-b"], "multiple models"),
    ],
)
def test_score_and_metrics_fit_a_narrow_terminal(details, available, reported_models, label):
    """Show observed model identity and metrics without a default per-trial matrix."""
    buffer = StringIO()
    estimate = {"tokens_per_second": 25, "estimated": True} if available else None
    measured = {"tokens_per_second": 11.5, "estimated": False} if available else None
    report = {
        "model": "selected",
        "model_identity": {"tested_models": reported_models},
        "score": 2 / 3,
        "passing": 1,
        "total": 2,
        "critical_passing": 1,
        "critical_total": 1,
        "infrastructure_errors": 1,
        "elapsed_seconds": 356,
        "summary": {
            "model_turns": 2,
            "tools_proposed": 1,
            "tools_dispatched": 1,
            "task_averages": {
                "completion_seconds": 1.25,
                "model_turns": 2,
                "tool_calls": 1,
                "input_tokens": 125000 if available else None,
                "output_tokens": 60,
                "non_thinking_output_tokens": 55 if available else None,
                "thinking_tokens": 5 if available else None,
            },
            "input_output_ratio": 125000 / 55 if available else None,
            "throughput": {
                "prefill": estimate,
                "decode": measured,
                "end_to_end_output": measured,
            },
            "cache": {
                "preserved_prefix_fraction": 1 if available else None,
                "prior_prompt_fraction": 30_000 / 30_001 if available else None,
                "total_input_fraction": 0.75 if available else None,
            },
        },
        "trials": [
            {
                "trace": "good",
                "case": {},
                "passed": True,
                "errors": [],
                "actions": [],
            },
            {
                "trace": "bad",
                "case": {},
                "passed": False,
                "errors": ["Evidence was missing"],
                "infrastructure_error": "Service unavailable",
                "actions": [],
            },
        ],
    }
    with create_pipe_input() as pipe:
        session = PromptSession(input=pipe, output=DummyOutput())
        interaction = ConsoleInteraction(
            console=Console(file=buffer, width=62),
            session=session,
            choices_session=session,
        )
        show_report(report, interaction, details=details)
    screen = buffer.getvalue()
    assert f"Benchmark score  66.67%  ·  {label}" in screen
    assert "Requested model selected" not in screen
    assert ("Tested models revision-a, revision-b" in screen) is (label == "multiple models")
    assert "Passed 1/2" in screen and "Critical 1/1" in screen
    assert "Run 5min 56s  ·  2 turns" in screen
    assert "Avg task 1.25s  ·  2.00 turns  ·  1.00 tools" in screen
    assert "Prior prompt cache" in screen and "Total input cache" in screen
    assert (">99.99%" in screen and "75%" in screen) is available
    if available:
        assert "Avg tokens/task 125k in  ·  55 out  ·  5 thinking" in screen
        assert "Input/output ratio 2,272.73  ·  Avg generated/task 60" in screen
        assert "Prefill ~25.0  ·  Decode 11.5  ·  E2E 11.5" in screen
    else:
        assert "Avg tokens/task — in  ·  — out  ·  — thinking" in screen
        assert "Input/output ratio —  ·  Avg generated/task 60" in screen
        assert "Prefill —  ·  Decode —  ·  E2E —" in screen
    assert (
        "FAIL  bad" in screen
        and "Evidence was missing" in screen
        and "Service unavailable" in screen
    ) is details
    assert all(len(line) <= 62 for line in screen.splitlines())


@pytest.mark.parametrize("breakdown", [True, False])
@pytest.mark.parametrize(
    ("reported_models", "label"),
    [
        (["model-revision"], "model-revision"),
        (["revision-a", "revision-b"], "multiple models"),
    ],
)
def test_markdown_groups_repeats_and_shows_observed_case_metrics(breakdown, reported_models, label):
    """Render case outcomes and real metrics while treating dynamic text as literal."""
    prefill = {"tokens_per_second": 60, "source": "client estimate", "seconds": 2}
    action = {
        "errors": [],
        "proposed_calls": 1,
        "dispatched": ["run"],
        "metrics": {
            "model_turns": 2,
            "tool_calls": 1,
            "input_tokens": 800,
            "output_tokens": 60,
            "non_thinking_output_tokens": 45 if breakdown else None,
            "thinking_tokens": 15 if breakdown else None,
            "model_calls": [{"prefill": prefill, "decode": None, "end_to_end_output": None}],
        },
        "prefix_reuse": [
            {
                "estimated_preserved_prefix_bytes": 95,
                "estimated_eligible_prefix_bytes": 100,
                "estimated_cached_prior_input_tokens": 90,
                "reported_prior_input_tokens": 100,
                "reported_cached_input_fraction": 0.75,
                "reported_cached_tokens": 90,
                "reported_input_tokens": 120,
            },
        ],
    }
    passing = {
        "case": {"id": "project-tests", "compact": None},
        "repeat": 1,
        "critical": True,
        "passed": True,
        "errors": [],
        "actions": [action],
        "completion_seconds": 1,
    }
    trials = [
        passing,
        {
            **passing,
            "repeat": 2,
            "passed": False,
            "completion_seconds": 3,
            "actions": [
                {
                    **action,
                    "errors": ["Missing [coverage](https://unsafe.test) | details"],
                    "metrics": {**action["metrics"], "model_turns": 4, "input_tokens": 1_000},
                    "transcript": "large raw response",
                },
            ],
        },
        {
            "case": {"id": "compaction", "compact": "manual"},
            "repeat": 1,
            "critical": False,
            "passed": False,
            "errors": [],
            "actions": [],
            "infrastructure_error": "Request failed",
        },
    ]
    for trial in trials:
        trial["tokens"] = task_token_counts(trial["actions"])
    report = {
        "model": "model<img src=x>\n# injected",
        "endpoint": "https://service.test/v1",
        "started_at": "2026-01-01T00:00:00+00:00",
        "model_identity": {
            "reported_models": ["auxiliary", *reported_models],
            "tested_models": reported_models,
            "deployment_fingerprints": ["revision-1"],
        },
        "streaming": False,
        "reasoning_effort": "low",
        "temperature": 0.625,
        "score": 0.4,
        "repeats": 2,
        "passing": 1,
        "total": 3,
        "critical_passing": 1,
        "critical_total": 2,
        "infrastructure_errors": 1,
        "elapsed_seconds": 5,
        "summary": summarize_assessment(trials),
        "cases": summarize_cases(trials),
        "trials": trials,
        "cache_conditions": "Inherited cache state",
        "artifacts": {"trace": "private transport evidence"},
    }

    document = render_markdown(report)
    html = MarkdownIt().enable("table").render(document)

    assert "## Score 40%" in document and "**Critical passed** 1/2" in document
    assert f"- **Model** {label}\n" in document
    assert "- **Requested model** model&#60;img src=x&#62; # injected\n" in document
    assert ("- **Tested models** revision-a, revision-b\n" in document) is (
        label == "multiple models"
    )
    assert "- **Reported models** auxiliary, " + ", ".join(reported_models) in document
    assert "**Deployment fingerprints** revision-1" in document
    assert "Temperature 0.625" in document
    assert "Reasoning effort low · Streaming off" in document
    counts = "900 / 45 / 15" if breakdown else "900 / — / —"
    ratio = "20.00" if breakdown else "—"
    assert f"| **Overall** | 1/3 | 1 | 2.00s | 3.00 / 1.00 | {counts} | 60 | {ratio} |" in document
    assert (
        f"| project-tests (critical) | 1/2 | 0 | 2.00s | 3.00 / 1.00 | {counts} | 60 | {ratio} |"
        in document
    )
    assert "| project-tests (critical) | ~60.0 / — / — | 95% | 90% | 75% |" in document
    assert "| compaction | 0/1 | 1 | — | — / — | — / — / — | — | — |" in document
    assert "| compaction | — / — / — | — | — | — |" in document
    assert "Prior prompt cache" in document and "Total input cache" in document
    assert "**compaction · repeat 1** Request failed" in document
    assert (
        "project-tests · repeat 2</strong> Missing [coverage](https://unsafe.test) | details"
        in html
    )
    assert "<table>" in html and "<h1>Loop benchmark</h1>" in html
    assert "<img" not in html and "<a " not in html and "<h1>injected" not in html
    assert "large raw response" not in document and "private transport evidence" not in document
