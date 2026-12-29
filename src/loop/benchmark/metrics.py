"""Compare model-facing request prefixes and summarize Loop run metrics."""

from bisect import bisect_left
from collections.abc import Iterable
from math import isfinite
from os.path import commonprefix
from statistics import fmean

from ..backend.trace import GenerationExchange
from ..models import ModelCallMetrics, RunMetrics, TokenTiming

_TOKEN_COUNTS = ("input_tokens", "output_tokens", "thinking_tokens", "non_thinking_output_tokens")


def _timed_rate(sample: TokenTiming | None, source: str) -> dict | None:
    """Keep the original interval and identify the origin of its rate."""
    if sample is None or (rate := sample.rate) is None:
        return None
    return {
        "tokens_per_second": rate,
        "source": source,
        "tokens": sample.tokens,
        "seconds": sample.seconds,
    }


def _rate(call: ModelCallMetrics, kind: str) -> dict | None:
    """Use provider timings when available and label client estimates."""
    timing = call.generation_timing
    sample = call.measured_prefill if kind == "prefill" else timing and timing.decode
    source = "provider measured"
    if sample is None or sample.rate is None:
        sample = call.prefill_timing if kind == "prefill" else call.stream_timing
        source = "client estimate"
    return _timed_rate(sample, source)


def _output_rate(call: ModelCallMetrics) -> dict | None:
    """Pair output tokens with the full observed request time."""
    if call.duration_seconds <= 0:
        return None
    count = call.reported_output_tokens
    if count is None:
        return _timed_rate(
            TokenTiming(tokens=call.estimated_output_tokens, seconds=call.duration_seconds),
            "client estimate",
        )
    return _timed_rate(
        TokenTiming(tokens=count, seconds=call.duration_seconds),
        "reported output over client time",
    )


def _aligned_calls(metrics: RunMetrics | None, count: int) -> tuple[ModelCallMetrics, ...]:
    """Keep usage unavailable when accepted exchanges and model turns cannot be aligned."""
    if metrics is not None and len(metrics.model_calls) == count:
        return metrics.model_calls
    return ()


def prefix_pairs(
    records: tuple[GenerationExchange, ...],
    metrics: RunMetrics | None,
    start: int,
    *,
    previous_action: tuple[RunMetrics | None, int] = (None, 0),
) -> list[dict]:
    """Measure continuations among accepted requests and keep their physical indices.

    Args:
        records (tuple[GenerationExchange, ...]): Observations in provider request order.
        metrics (RunMetrics | None): The current action's completed Loop metrics.
        start (int): Index of the first physical exchange for this action.
        previous_action (tuple[RunMetrics | None, int]): The preceding action's metrics and
            first physical exchange index, when available.

    Returns:
        list[dict]: Prefix and cache measurements for each eligible request pair.
    """
    accepted = [index for index, exchange in enumerate(records) if exchange.succeeded]
    first = bisect_left(accepted, start)
    calls = _aligned_calls(metrics, len(accepted) - first)
    previous_metrics, previous_start = previous_action
    preceding_calls = _aligned_calls(
        previous_metrics,
        first - bisect_left(accepted, previous_start),
    )
    previous_call = preceding_calls[-1] if preceding_calls else None
    if first == 0 and calls:
        previous_call = calls[0]
    pairs = []
    for position in range(max(first, 1), len(accepted)):
        prior_index, index = accepted[position - 1 : position + 1]
        previous_record, record = records[prior_index], records[index]
        tail_boundary = previous_record.prefix_bytes_without_tail
        before, after = previous_record.prompt[:tail_boundary], record.prompt
        preceding_history = (
            previous_record.history if tail_boundary is None else previous_record.history[:-1]
        )
        common = len(commonprefix((before, after)))
        within = prior_index >= start
        past, current = previous_record.active_user, record.active_user
        same_user = (
            within
            and past is not None
            and current is not None
            and previous_record.history[past] == record.history[current]
        )
        replayed = (
            previous_record.route == record.route
            and previous_record.settings == record.settings
            and preceding_history == record.history[: len(preceding_history)]
        )
        call_index = position - first
        call = calls[call_index] if calls else None
        tokens = call.usage.available_counts().get("input_tokens") if call else None
        cached = call.usage.cached_tokens if call else None
        total_fraction = (
            cached / tokens if tokens and cached is not None and 0 <= cached <= tokens else None
        )
        prior_tokens = (
            previous_call.usage.available_counts().get("input_tokens") if previous_call else None
        )
        prior_cached = (
            min(cached, prior_tokens)
            if tail_boundary is None
            and prior_tokens
            and total_fraction is not None
            and before
            and replayed
            else None
        )
        pairs.append(
            {
                "request": index + 1,
                "within_action": within,
                "estimated_preserved_prefix_bytes": common,
                "estimated_eligible_prefix_bytes": len(before),
                "estimated_preserved_prefix_fraction": common / len(before) if before else None,
                "replaceable_tail_excluded": tail_boundary is not None,
                "prior_request_replayed": replayed,
                "history_before_active_user_identical": (
                    previous_record.history[:past] == record.history[:current]
                    if same_user
                    else None
                ),
                "tool_definitions_identical": previous_record.tools == record.tools,
                "instructions_field_identical": previous_record.instructions == record.instructions,
                "reported_input_tokens": tokens,
                "reported_cached_tokens": cached,
                "reported_cached_input_fraction": total_fraction,
                "reported_prior_input_tokens": prior_tokens,
                "estimated_cached_prior_input_tokens": prior_cached,
                "estimated_prior_prompt_cache_fraction": (
                    prior_cached / prior_tokens if prior_cached is not None else None
                ),
            },
        )
        previous_call = call
    return pairs


def summarize_cache(steps: Iterable[dict]) -> tuple[float | None, float | None]:
    """Weight prior-prompt and total-input cache fractions by token counts.

    Args:
        steps (Iterable[dict]): Per-continuation measurements from the assessment.

    Returns:
        tuple[float | None, float | None]: Estimated prior-prompt coverage and reported
            total-input fraction, each available when at least one pair can be measured.
    """
    cached_prior = prior_input = cached_total = total_input = 0
    for step in steps:
        if step["estimated_cached_prior_input_tokens"] is not None:
            cached_prior += step["estimated_cached_prior_input_tokens"]
            prior_input += step["reported_prior_input_tokens"]
        if step["reported_cached_input_fraction"] is not None:
            cached_total += step["reported_cached_tokens"]
            total_input += step["reported_input_tokens"]
    return (
        cached_prior / prior_input if prior_input else None,
        cached_total / total_input if total_input else None,
    )


def _reported_tokens(counts: dict[str, int], output: int | None) -> dict[str, int | None]:
    """Split generated tokens only when the reported reasoning count is usable."""
    thinking = counts.get("reasoning_tokens")
    if thinking is None and output == 0:
        thinking = 0
    elif thinking is not None and output is not None and thinking > output:
        thinking = None
    return {
        "input_tokens": counts.get("input_tokens"),
        "output_tokens": output,
        "thinking_tokens": thinking,
        "non_thinking_output_tokens": output - thinking
        if output is not None and thinking is not None
        else None,
    }


def _sum_counter(records: list[dict], name: str) -> int | None:
    """Sum a counter only when every record reports it."""
    values = [record[name] for record in records]
    return None if None in values else sum(values)


def summarize_model_call(call: ModelCallMetrics) -> dict:
    """Report one model operation with available counts and timing.

    Args:
        call (ModelCallMetrics): Observed model request receipt.

    Returns:
        dict: Token counts, cache usage, and labeled rates for the call.
    """
    counts = call.usage.available_counts()
    return {
        **_reported_tokens(counts, call.reported_output_tokens),
        "estimated_output_tokens": call.estimated_output_tokens,
        "reported_cached_tokens": call.usage.cached_tokens,
        "reported_cached_input_fraction": (
            call.usage.cached_tokens / counts["input_tokens"]
            if counts.get("input_tokens") and call.usage.uncached_input_tokens is not None
            else None
        ),
        "prefill": _rate(call, "prefill"),
        "decode": _rate(call, "decode"),
        "end_to_end_output": _output_rate(call),
    }


def summarize_metrics(metrics: RunMetrics | None) -> dict | None:
    """Report observed Loop metrics and per-call throughput.

    Args:
        metrics (RunMetrics | None): A completed Loop action's metrics.

    Returns:
        dict | None: Counters and timing with estimates labeled, or None without a completed run.
    """
    if metrics is None:
        return None
    calls = [summarize_model_call(call) for call in metrics.model_calls]
    counts = metrics.usage.available_counts()
    tokens = _reported_tokens(counts, counts.get("output_tokens"))
    if calls:
        for name in _TOKEN_COUNTS:
            total = _sum_counter(calls, name)
            # Aggregate receipts can supply missing totals. A split needs each call's count.
            if total is not None or name in ("thinking_tokens", "non_thinking_output_tokens"):
                tokens[name] = total
    return {
        "model_turns": metrics.turn_count,
        "tool_calls": len(metrics.tools),
        **tokens,
        "model_calls": calls,
        "active_seconds": metrics.active_duration_seconds,
        "run_metrics": metrics.model_dump(mode="json"),
    }


def task_token_counts(
    actions: list[dict],
    compaction_calls: Iterable[dict] = (),
) -> dict[str, int | None]:
    """Sum reported token counts across a completed task's actions and compaction.

    Args:
        actions (list[dict]): Recorded actions for the task.
        compaction_calls (Iterable[dict]): Completed compaction call summaries, if any.

    Returns:
        dict[str, int | None]: Input, total generated output, thinking, and non-thinking output
            counts, each unavailable if any operation lacks that count.
    """
    metrics = [*(action["metrics"] for action in actions), *compaction_calls]
    return {name: _sum_counter(metrics, name) for name in _TOKEN_COUNTS}


def _average(values: Iterable[float]) -> float | None:
    """Average available observations, keeping zero distinct from missing data."""
    samples = tuple(values)
    return fmean(samples) if samples else None


def _average_task_metric(trials: list[dict], name: str) -> float | None:
    """Give each task with a complete metric one contribution, across all its actions."""
    totals = []
    for trial in trials:
        total = _sum_counter([action["metrics"] for action in trial["actions"]], name)
        if total is not None:
            totals.append(
                total + (len(trial.get("compaction_calls", ())) if name == "model_turns" else 0),
            )
    return _average(totals)


def _pool_rates(calls: list[dict], phase: str) -> dict | None:
    """Weight available rates by the matching request intervals."""
    samples = [sample for call in calls if (sample := call[phase]) is not None]
    elapsed = sum(sample["seconds"] for sample in samples)
    if not elapsed or not isfinite(elapsed):
        return None
    rate = sum(sample["tokens_per_second"] * (sample["seconds"] / elapsed) for sample in samples)
    return {
        "tokens_per_second": rate,
        "samples": len(samples),
        "estimated": any(sample["source"] == "client estimate" for sample in samples),
    }


def summarize_assessment(trials: list[dict]) -> dict:
    """Compute task averages and pool observed request measurements.

    Args:
        trials (list[dict]): Assessment trials in execution order with their action records.

    Returns:
        dict: Task averages for completed trials and aggregate observed request statistics.
    """
    completed = [trial for trial in trials if "infrastructure_error" not in trial]
    tokens = [trial["tokens"] for trial in completed]
    paired = [
        (counts["input_tokens"], counts["non_thinking_output_tokens"])
        for counts in tokens
        if counts["input_tokens"] is not None and counts["non_thinking_output_tokens"] is not None
    ]
    paired_output = sum(output for _, output in paired)
    actions = [action for trial in trials for action in trial["actions"]]
    measured = [action["metrics"] for action in actions if action["metrics"] is not None]
    compactions = [call for trial in trials for call in trial.get("compaction_calls", ())]
    calls = [call for metrics in measured for call in metrics["model_calls"]] + compactions
    steps = [
        pair
        for trial in trials
        if not trial["case"]["compact"]
        for action in trial["actions"]
        for pair in action["prefix_reuse"]
    ]
    prior, total = summarize_cache(steps)
    preserved = sum(pair["estimated_preserved_prefix_bytes"] for pair in steps)
    eligible = sum(pair["estimated_eligible_prefix_bytes"] for pair in steps)
    return {
        "completed_tasks": len(completed),
        "task_averages": {
            "completion_seconds": _average(trial["completion_seconds"] for trial in completed),
            **{
                name: _average_task_metric(completed, name)
                for name in ("model_turns", "tool_calls")
            },
            **{
                name: _average(count for task in tokens if (count := task[name]) is not None)
                for name in _TOKEN_COUNTS
            },
        },
        "input_output_ratio": sum(input_count for input_count, _ in paired) / paired_output
        if paired_output
        else None,
        "model_turns": len(compactions) + sum(metrics["model_turns"] or 0 for metrics in measured),
        "tools_proposed": sum(action["proposed_calls"] for action in actions),
        "tools_dispatched": sum(len(action["dispatched"]) for action in actions),
        "throughput": {
            phase: _pool_rates(calls, phase) for phase in ("prefill", "decode", "end_to_end_output")
        },
        "cache": {
            "preserved_prefix_fraction": preserved / eligible if eligible else None,
            "prior_prompt_fraction": prior,
            "total_input_fraction": total,
        },
    }


def summarize_cases(trials: list[dict]) -> list[dict]:
    """Group repeated trials and compute comparable metrics for each case.

    Args:
        trials (list[dict]): Assessment trials in execution order.

    Returns:
        list[dict]: Counts and summary metrics per case in first-occurrence order.
    """
    cases: dict[str, list[dict]] = {}
    for trial in trials:
        cases.setdefault(trial["case"]["id"], []).append(trial)
    return [
        {
            "id": case,
            "critical": group[0]["critical"],
            "passing": sum(trial["passed"] for trial in group),
            "total": len(group),
            "infrastructure_errors": sum("infrastructure_error" in trial for trial in group),
            "summary": summarize_assessment(group),
        }
        for case, group in cases.items()
    ]
