"""Present benchmark results in the terminal and in Markdown reports."""

from ..interaction import Interaction
from ..utils import format_duration, format_tokens, render_terminal_text
from .models import report_model_label

_MARKDOWN_ESCAPES = str.maketrans(
    {character: f"&#{ord(character)};" for character in r"&<>[]\|`*_~"},
)


def _percent(value: float | None) -> str:
    """Distinguish unavailable, partial and complete coverage."""
    if value is None:
        return "—"
    number = f"{100 * value:.2f}"
    if number == "100.00" and value < 1:
        return ">99.99%"
    return number.rstrip("0").rstrip(".") + "%"


def _number(value: float | None) -> str:
    """Display an average or mark an unavailable measurement."""
    return f"{value:,.2f}" if value is not None else "—"


def _duration(value: float | None) -> str:
    """Display a measured duration if available."""
    return format_duration(value) if value is not None else "—"


def _tokens(value: float | None) -> str:
    """Display a measured average token count if available."""
    return format_tokens(value) if value is not None else "—"


def _speed(sample: dict | None) -> str:
    """Mark a pooled rate that includes estimates."""
    if sample is None:
        return "—"
    prefix = "~" if sample["estimated"] else ""
    return f"{prefix}{format_tokens(sample['tokens_per_second'], decimals=1)}"


def _trial_errors(trial: dict) -> list[str]:
    """Collect unmet checks and any infrastructure failure."""
    errors = trial["errors"] + [error for action in trial["actions"] for error in action["errors"]]
    if infrastructure_error := trial.get("infrastructure_error"):
        errors.append(infrastructure_error)
    return errors


def _markdown_text(value: str) -> str:
    """Keep dynamic labels and diagnostics on one line as literal text."""
    return render_terminal_text(" ".join(value.splitlines())).translate(_MARKDOWN_ESCAPES)


def render_markdown(report: dict) -> str:
    """Render a readable benchmark summary with metrics for every case.

    Args:
        report (dict): Completed or incomplete assessment with its observations.

    Returns:
        str: Markdown report with repeated trials grouped by case.
    """
    identity = report.get("model_identity", {})
    tested = identity.get("tested_models", [])
    lines = [
        "# Loop benchmark",
        "",
        f"- **Model** {_markdown_text(report_model_label(report))}",
    ]
    if tested != [report["model"]]:
        lines.append(f"- **Requested model** {_markdown_text(report['model'])}")
    lines += [
        f"- **Endpoint** {_markdown_text(report['endpoint'] or '—')}",
        f"- **Started** {_markdown_text(report['started_at'])}",
    ]
    if "infrastructure_error" in report:
        lines += [
            "",
            "## Assessment incomplete",
            "",
            f"**Error** {_markdown_text(report['infrastructure_error'])}",
        ]
        if diagnostic := report.get("worker_diagnostic"):
            lines += ["", f"**Worker diagnostic** {_markdown_text(diagnostic)}"]
        return "\n".join(lines) + "\n"

    if len(tested) > 1:
        lines.append(f"- **Tested models** {_markdown_text(', '.join(tested))}")
    reported = identity["reported_models"]
    if reported and reported != tested:
        lines.append(f"- **Reported models** {_markdown_text(', '.join(reported))}")
    if fingerprints := identity["deployment_fingerprints"]:
        lines.append(f"- **Deployment fingerprints** {_markdown_text(', '.join(fingerprints))}")
    streaming = "on" if report["streaming"] else "off"
    effort = _markdown_text(report["reasoning_effort"] or "unset")
    lines += [
        (
            f"- **Generation** Temperature {report['temperature']} · "
            f"Reasoning effort {effort} · Streaming {streaming}"
        ),
        "",
        f"## Score {_percent(report['score'])}",
        "",
        (
            f"- **Trials passed** {report['passing']}/{report['total']} · "
            f"**Critical passed** {report['critical_passing']}/{report['critical_total']} · "
            f"**Infrastructure errors** {report['infrastructure_errors']}"
        ),
        (
            f"- **Elapsed** {format_duration(report['elapsed_seconds'])} · "
            f"**Repeats per case** {report['repeats']}"
        ),
    ]

    failures = [
        f"- **{trial['case']['id']} · repeat {trial['repeat']}** {_markdown_text(error)}"
        for trial in report["trials"]
        for error in _trial_errors(trial)
    ]
    results = [
        (
            "**Overall**",
            report["passing"],
            report["total"],
            report["infrastructure_errors"],
            report["summary"],
        ),
        *(
            (
                f"{case['id']} (critical)" if case["critical"] else case["id"],
                case["passing"],
                case["total"],
                case["infrastructure_errors"],
                case["summary"],
            )
            for case in report["cases"]
        ),
    ]
    tasks = [
        (
            "| Case | Passed | Errors | Avg time | Avg turns / tools | "
            "Avg tokens in / out / thinking | Avg generated tokens | In / out ratio |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    performance = [
        (
            "| Case | Prefill / decode / E2E (tok/s) | Prompt prefix | Prior prompt cache |"
            " Total input cache |"
        ),
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for case, passed, total, errors, summary in results:
        average = summary["task_averages"]
        rates = summary["throughput"]
        cache = summary["cache"]
        completion = _duration(average["completion_seconds"])
        tasks.append(
            f"| {case} | {passed}/{total} | {errors} | {completion} | "
            f"{_number(average['model_turns'])} / {_number(average['tool_calls'])} | "
            f"{_tokens(average['input_tokens'])} / "
            f"{_tokens(average['non_thinking_output_tokens'])} / "
            f"{_tokens(average['thinking_tokens'])} | "
            f"{_tokens(average['output_tokens'])} | "
            f"{_number(summary['input_output_ratio'])} |",
        )
        performance.append(
            f"| {case} | {_speed(rates['prefill'])} / {_speed(rates['decode'])} / "
            f"{_speed(rates['end_to_end_output'])} | "
            f"{_percent(cache['preserved_prefix_fraction'])} | "
            f"{_percent(cache['prior_prompt_fraction'])} | "
            f"{_percent(cache['total_input_fraction'])} |",
        )
    lines += [
        "",
        "## Case results",
        "",
        *tasks,
        "",
        (
            "Averages count completed trials with the relevant measurement. Generated is total "
            "model output. The out column and ratio use non-thinking output. The ratio pools "
            "trials with both input and output counts."
        ),
        "",
        "## Throughput and cache",
        "",
        *performance,
        "",
        (
            "Prompt prefix is estimated from bytes. Prior prompt cache is estimated from matching "
            "requests. Total input cache is provider-reported. A tilde marks rates that include "
            "estimates. A dash marks an unavailable measurement."
        ),
        "",
        _markdown_text(report["cache_conditions"]),
    ]
    if failures:
        lines += ["", "## Failures", "", *failures]
    return "\n".join(lines) + "\n"


def show_report(report: dict, interaction: Interaction, *, details: bool = False) -> None:
    """Display one weighted score, global metrics, and optional trial results.

    Args:
        report (dict): Completed assessment with its observations.
        interaction (Interaction): Terminal interaction shared by both entry points.
        details (bool): Include per-trial statuses and their unmet checks.
    """
    summary = report["summary"]
    average = summary["task_averages"]
    rates = summary["throughput"]
    cache = summary["cache"]
    label = render_terminal_text(" ".join(report_model_label(report).splitlines()))
    interaction.info(
        f"Benchmark score  {_percent(report['score'])}  ·  {label}",
    )
    tested = report["model_identity"]["tested_models"]
    if len(tested) > 1:
        models = render_terminal_text(" ".join(", ".join(tested).splitlines()))
        interaction.info(f"Tested models {models}")
    interaction.info(
        f"Passed {report['passing']}/{report['total']}  ·  "
        f"Critical {report['critical_passing']}/{report['critical_total']}  ·  "
        f"Errors {report['infrastructure_errors']}",
    )
    elapsed = format_duration(report["elapsed_seconds"], decimals=1)
    interaction.info(
        f"Run {elapsed}  ·  {summary['model_turns']} turns  ·  "
        f"{summary['tools_proposed']}/{summary['tools_dispatched']} tools (proposed/run)",
    )
    interaction.info(
        f"Avg task {_duration(average['completion_seconds'])}  ·  "
        f"{_number(average['model_turns'])} turns  ·  {_number(average['tool_calls'])} tools",
    )
    interaction.info(
        f"Avg tokens/task {_tokens(average['input_tokens'])} in  ·  "
        f"{_tokens(average['non_thinking_output_tokens'])} out  ·  "
        f"{_tokens(average['thinking_tokens'])} thinking",
    )
    interaction.info(
        f"Input/output ratio {_number(summary['input_output_ratio'])}  ·  "
        f"Avg generated/task {_tokens(average['output_tokens'])}",
    )
    interaction.info(
        f"Speed (tok/s)  Prefill {_speed(rates['prefill'])}  ·  "
        f"Decode {_speed(rates['decode'])}  ·  E2E {_speed(rates['end_to_end_output'])}",
    )
    interaction.info(
        f"Prompt prefix {_percent(cache['preserved_prefix_fraction'])} (byte estimate)",
    )
    interaction.info(f"Prior prompt cache {_percent(cache['prior_prompt_fraction'])} (estimate)")
    interaction.info(f"Total input cache {_percent(cache['total_input_fraction'])} (reported)")
    if details:
        for trial in report["trials"]:
            status = "PASS" if trial["passed"] else "FAIL"
            interaction.info(render_terminal_text(f"{status}  {trial['trace']}"))
            for error in _trial_errors(trial):
                interaction.info(f"  {render_terminal_text(error)}")
