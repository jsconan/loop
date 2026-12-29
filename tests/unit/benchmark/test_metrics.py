"""Verify metrics and cache estimates for actual provider request sequences."""

import json

import pytest

from loop.backend.trace import GenerationExchange
from loop.benchmark.metrics import (
    prefix_pairs,
    summarize_assessment,
    summarize_cache,
    summarize_metrics,
    task_token_counts,
)
from loop.models import (
    GenerationTiming,
    ModelCallMetrics,
    RunMetrics,
    TokenTiming,
    ToolExecutionMetrics,
    Usage,
)


def _pairs(records, *args, **kwargs):
    """Use a neutral transport double with independent prompt and request settings."""

    def serialize(value):
        """Render comparable test items."""
        return json.dumps(value).encode()

    exchanges = []
    for record in records:
        request = record["request"]
        body = request.get("input", request.get("messages", []))
        history = [{"role": "user", "content": body}] if isinstance(body, str) else body
        users = [i for i, item in enumerate(history) if item.get("role") == "user"]
        sections = [serialize(request[key]) for key in ("tools", "instructions") if key in request]
        items = tuple(map(serialize, history))
        exchanges.append(
            GenerationExchange(
                route=record.get("route", "fixture"),
                model="fixture",
                succeeded=record.get("status") == 200,
                settings=serialize(
                    (
                        type(body).__name__,
                        {
                            key: value
                            for key, value in request.items()
                            if key not in ("input", "messages")
                        },
                    ),
                ),
                history=items,
                prompt=b"\n".join([*sections, *items]),
                active_user=users[-1] if users else None,
                instructions=serialize(request.get("instructions")),
                tools=serialize(request.get("tools")),
                prefix_bytes_without_tail=(
                    len(b"\n".join([*sections, *items[:-1]]))
                    if record.get("replaceable_tail")
                    else None
                ),
            ),
        )
    return prefix_pairs(tuple(exchanges), *args, **kwargs)


def _metrics(*calls):
    """Create a run with explicit provider usage for the completed turns."""
    return RunMetrics(
        active_duration_seconds=2,
        model_duration_seconds=1,
        tool_duration_seconds=0,
        message_count=3,
        item_count=4,
        turn_count=len(calls),
        model_calls=calls,
        usage=Usage(input_tokens=30, output_tokens=4),
    )


def _call(input_tokens, cached_tokens=None):
    """Create one completed model call with the given input usage."""
    return ModelCallMetrics(
        duration_seconds=1,
        usage=Usage(input_tokens=input_tokens, cached_tokens=cached_tokens),
    )


def test_prefix_pairs_compare_history_and_cache_on_same_and_new_actions():
    """Preservation compares ordered wire data and cache counts without conflating them."""
    user = {"role": "user", "content": "question"}
    previous = {"role": "assistant", "content": "previous task"}
    first = {"input": [previous, user], "tools": [{"name": "read"}], "instructions": "first"}
    second = {**first, "input": [previous, user, {"type": "function_call_output"}]}
    third = {
        **second,
        "input": [*second["input"], {"role": "user", "content": "new"}],
    }
    changed = {**third, "instructions": "changed", "tools": []}
    records = [{"request": request, "status": 200} for request in (first, second, third)]
    previous = _metrics(_call(16), _call(20, 12))
    followup = _metrics(_call(30, 24))

    [pair] = _pairs(records[:2], previous, 0)
    [new_task] = _pairs(records, followup, 2, previous_action=(previous, 0))
    [rewritten] = _pairs(
        [*records[:2], {"request": changed, "status": 200}],
        followup,
        2,
        previous_action=(previous, 0),
    )

    assert pair["history_before_active_user_identical"] is True
    assert pair["prior_request_replayed"] is True
    assert pair["estimated_preserved_prefix_fraction"] == 1
    assert pair["reported_cached_input_fraction"] == 0.6
    assert pair["reported_prior_input_tokens"] == 16
    assert pair["estimated_prior_prompt_cache_fraction"] == 0.75
    assert new_task["history_before_active_user_identical"] is None
    assert new_task["reported_cached_input_fraction"] == 0.8
    assert new_task["reported_prior_input_tokens"] == 20
    assert new_task["estimated_prior_prompt_cache_fraction"] == 1
    assert rewritten["instructions_field_identical"] is False
    assert rewritten["tool_definitions_identical"] is False
    assert 0 < rewritten["estimated_preserved_prefix_fraction"] < 1
    assert rewritten["estimated_prior_prompt_cache_fraction"] is None
    assert rewritten["reported_cached_input_fraction"] == 0.8


def test_prefix_pairs_expose_mutation_and_unknown_usage():
    """Changed earlier history is explicit and absent provider counts stay unavailable."""
    first = {"messages": [{"role": "system", "content": "first"}, {"role": "user"}]}
    later = {"messages": [{"role": "system", "content": "changed"}, {"role": "user"}]}

    [pair] = _pairs([{"request": first, "status": 200}, {"request": later, "status": 200}], None, 0)
    [unknown] = _pairs(
        [{"request": {}, "status": 200}, {"request": {}, "status": 200}],
        _metrics(_call(16), _call(20, 12)),
        0,
    )

    assert pair["history_before_active_user_identical"] is False
    assert pair["reported_cached_input_fraction"] is None
    assert unknown["history_before_active_user_identical"] is None
    assert unknown["estimated_preserved_prefix_fraction"] is None
    assert unknown["estimated_prior_prompt_cache_fraction"] is None


@pytest.mark.parametrize("aligned", [False, True])
def test_prefix_pairs_compare_accepted_exchanges_across_a_failed_attempt(aligned):
    """Keep the physical request number and align usage only to accepted exchanges."""
    history = [{"role": "user", "content": "Start"}]
    records = [
        {"request": {"input": history}, "status": 200},
        {"request": {"input": "Rejected format"}, "status": 502},
        {
            "request": {"input": [*history, {"role": "assistant", "content": "Answer"}]},
            "status": 200,
        },
    ]
    calls = (_call(20), _call(40, 20))
    metrics = _metrics(*(calls if aligned else calls[:1]))

    [pair] = _pairs(records, metrics, 0)

    assert pair["request"] == 3 and pair["prior_request_replayed"]
    assert pair["estimated_preserved_prefix_fraction"] == 1
    assert pair["reported_cached_input_fraction"] == (0.5 if aligned else None)
    assert pair["estimated_prior_prompt_cache_fraction"] == (1 if aligned else None)


@pytest.mark.parametrize(
    ("replaceable", "changed", "replayed"),
    [(True, False, True), (True, True, False), (False, False, False)],
)
def test_prefix_pairs_exclude_only_marked_final_guidance(replaceable, changed, replayed):
    """A replaceable suffix leaves earlier instructions and history subject to exact comparison."""
    guide = {"role": "developer", "content": "Policy"}
    user = {"role": "user", "content": "Question"}
    tail = {"role": "developer", "content": "Request guidance"}
    first = {"messages": [guide, user, tail], "tools": [{"name": "read"}]}
    earlier = {**guide, "content": "New policy"} if changed else guide
    later = {
        **first,
        "messages": [
            earlier,
            user,
            {"role": "tool", "content": "Tool output"},
            {**tail, "content": "New guidance"},
        ],
    }

    [pair] = _pairs(
        [
            {"request": first, "status": 200, "replaceable_tail": replaceable},
            {"request": later, "status": 200},
        ],
        _metrics(_call(20), _call(40, 20)),
        0,
    )

    assert pair["replaceable_tail_excluded"] is replaceable
    assert pair["history_before_active_user_identical"] is not changed
    assert pair["prior_request_replayed"] is replayed
    assert (pair["estimated_preserved_prefix_fraction"] == 1) is replayed
    assert pair["reported_cached_input_fraction"] == 0.5
    assert pair["estimated_prior_prompt_cache_fraction"] is None


@pytest.mark.parametrize("old_input", ["Start", [{"role": "user", "content": "Start"}]])
def test_prior_cache_requires_the_same_history_wire_shape(old_input):
    """Equal projected text does not prove that the backend received an exact replay."""
    history = [{"role": "user", "content": "Start"}]
    later = [*history, {"role": "assistant", "content": "Answer"}]
    records = [
        {"request": {"input": old_input}, "status": 200},
        {"request": {"input": later}, "status": 200},
    ]

    [pair] = _pairs(records, _metrics(_call(20), _call(40, 20)), 0)

    assert pair["history_before_active_user_identical"] is True
    assert pair["estimated_preserved_prefix_fraction"] == 1
    assert pair["reported_cached_input_fraction"] == 0.5
    assert pair["prior_request_replayed"] is isinstance(old_input, list)
    assert pair["estimated_prior_prompt_cache_fraction"] == (
        None if isinstance(old_input, str) else 1
    )


@pytest.mark.parametrize(
    ("route", "controls", "earlier_tokens", "cached", "aligned", "expected"),
    [
        ("chat", {}, 20, 0, True, 0),
        ("responses", {}, 20, 10, True, None),
        ("chat", {"tool_choice": "none"}, 20, 10, True, None),
        ("chat", {}, 20, 10, False, None),
        ("chat", {}, None, 10, True, None),
        ("chat", {}, 0, 10, True, None),
        ("chat", {}, 20, None, True, None),
        ("chat", {}, 20, 41, True, None),
    ],
)
def test_prior_cache_requires_measured_usage_and_a_comparable_prompt(
    route,
    controls,
    earlier_tokens,
    cached,
    aligned,
    expected,
):
    """Keep unknown coverage separate from a measured miss on a comparable route."""
    first = {"messages": [{"role": "user", "content": "Start"}]}
    second = {**controls, "messages": [*first["messages"], {"role": "user", "content": "Continue"}]}
    records = [
        {"route": "chat", "request": first, "status": 200},
        {"route": route, "request": second, "status": 200},
    ]
    if not aligned:
        records.insert(
            0,
            {"route": "responses", "request": {"input": first["messages"]}, "status": 200},
        )
    previous = _metrics(_call(earlier_tokens))
    current = _metrics(_call(40, cached))

    [pair] = _pairs(records, current, len(records) - 1, previous_action=(previous, 0))

    assert pair["estimated_preserved_prefix_fraction"] == 1
    assert pair["estimated_prior_prompt_cache_fraction"] == expected


def test_cache_summary_weights_measured_pairs_and_counts_zero_hits():
    """Weight by each denominator and let total cache include pairs without prior coverage."""
    first = {"input": [{"role": "user", "content": "Start"}]}
    second = {**first, "input": [*first["input"], {"role": "user", "content": "Continue"}]}
    changed = {**second, "instructions": "Updated"}
    records = [{"request": request, "status": 200} for request in (first, second, changed)]
    metrics = _metrics(_call(20), _call(40, 10), _call(60, 30))
    steps = _pairs(records, metrics, 0)
    [miss] = _pairs(records[:2], _metrics(_call(20), _call(40, 0)), 0)
    [unknown] = _pairs(records[:2], _metrics(_call(20), _call(40)), 0)

    prior, total = summarize_cache([*steps, miss, unknown])

    assert prior == 10 / 40
    assert total == 40 / 140
    assert summarize_cache([]) == (None, None)


def test_summarize_metrics_prefer_provider_timings_and_label_estimates():
    """Provider timing, client estimates, and missing usage remain distinct."""
    measured = ModelCallMetrics(
        duration_seconds=2,
        usage=Usage(input_tokens=20, cached_tokens=10, output_tokens=4),
        generation_timing=GenerationTiming(
            prefill=TokenTiming(tokens=10, seconds=0.1),
            decode=TokenTiming(tokens=4, seconds=0.2),
            prefill_excludes_cache=True,
        ),
    )
    estimated = ModelCallMetrics(
        duration_seconds=2,
        usage=Usage(input_tokens=20, output_tokens=5),
        time_to_first_chunk_seconds=0.1,
        stream_timing=TokenTiming(tokens=5, seconds=0.1),
    )
    unavailable = ModelCallMetrics(duration_seconds=2)
    instant = ModelCallMetrics(duration_seconds=0, usage=Usage(output_tokens=0))

    summary = summarize_metrics(_metrics(measured, estimated, unavailable, instant))
    provider, client, missing, untimed = summary["model_calls"]

    assert summary["model_turns"] == 4
    assert summary["input_tokens"] == 30
    assert provider["reported_cached_input_fraction"] == 0.5
    assert provider["prefill"]["source"] == "provider measured"
    assert provider["decode"]["tokens_per_second"] == 20
    assert client["decode"]["source"] == "client estimate"
    assert missing["input_tokens"] is None
    assert missing["prefill"] is None and missing["decode"] is None
    assert missing["end_to_end_output"] is None and untimed["end_to_end_output"] is None
    assert summarize_metrics(None) is None


@pytest.mark.parametrize(
    ("generated", "reasoning", "receipt", "output", "thinking"),
    [
        (12, 4, True, 8, 4),
        (12, 0, True, 12, 0),
        (0, None, True, 0, 0),
        (12, None, True, None, None),
        (12, 13, True, None, None),
        (None, 4, True, None, 4),
        (12, 4, False, 8, 4),
    ],
)
def test_summarize_metrics_keeps_thinking_separate_from_output(
    generated,
    reasoning,
    receipt,
    output,
    thinking,
):
    """Keep the original generated total and use only a supported thinking breakdown."""
    usage = Usage(input_tokens=120, output_tokens=generated, reasoning_tokens=reasoning)
    calls = (ModelCallMetrics(duration_seconds=1, usage=usage),) if receipt else ()
    metrics = _metrics(*calls).model_copy(update={"usage": usage})

    summary = summarize_metrics(metrics)

    for counters in [summary, *summary["model_calls"]]:
        assert counters["input_tokens"] == 120
        assert counters["output_tokens"] == generated
        assert counters["non_thinking_output_tokens"] == output
        assert counters["thinking_tokens"] == thinking


def test_summarize_metrics_infers_token_counts_before_adding_call_receipts():
    """Different reported field combinations still provide complete task counters."""
    usage = (
        Usage(input_tokens=5, output_tokens=9, reasoning_tokens=1),
        Usage(output_tokens=9, total_tokens=19, reasoning_tokens=2),
        Usage(input_tokens=24, total_tokens=36, reasoning_tokens=3),
    )
    calls = [ModelCallMetrics(duration_seconds=1, usage=receipt) for receipt in usage]
    metrics = _metrics(*calls).model_copy(
        update={"usage": Usage.sum_reported(usage, require_all=True)},
    )

    summary = summarize_metrics(metrics)

    assert summary["input_tokens"] == 39
    assert summary["output_tokens"] == 30
    assert summary["thinking_tokens"] == 6
    assert summary["non_thinking_output_tokens"] == 24


def test_assessment_averages_complete_tasks_and_pools_observed_request_rates():
    """Keep task denominators distinct from measured request intervals and cache pairs."""
    measured = ModelCallMetrics(
        duration_seconds=2,
        usage=Usage(input_tokens=20, cached_tokens=10, output_tokens=4, reasoning_tokens=2),
        generation_timing=GenerationTiming(
            prefill=TokenTiming(tokens=10, seconds=1),
            decode=TokenTiming(tokens=4, seconds=0.5),
            prefill_excludes_cache=True,
        ),
    )
    streamed = ModelCallMetrics(
        duration_seconds=4,
        usage=Usage(input_tokens=40, cached_tokens=0, output_tokens=8, reasoning_tokens=0),
        time_to_first_chunk_seconds=2,
        stream_timing=TokenTiming(tokens=8, seconds=2),
    )
    unreported = ModelCallMetrics(duration_seconds=1, estimated_output_tokens=3)
    pair = {
        "estimated_eligible_prefix_bytes": 100,
        "estimated_preserved_prefix_bytes": 75,
        "estimated_cached_prior_input_tokens": 50,
        "reported_prior_input_tokens": 100,
        "reported_cached_tokens": 60,
        "reported_input_tokens": 100,
        "reported_cached_input_fraction": 0.6,
    }

    def action(call, *, dispatch=False, prefix=()):
        """Record one completed generation with matching Loop action statistics."""
        tools = (ToolExecutionMetrics(name="read", duration_seconds=0, succeeded=True),)
        metrics = _metrics(call).model_copy(
            update={"usage": call.usage, "tools": tools if dispatch else ()},
        )
        return {
            "metrics": summarize_metrics(metrics),
            "proposed_calls": 2 if dispatch else 0,
            "dispatched": [{}] if dispatch else [],
            "prefix_reuse": prefix,
        }

    trials = [
        {
            "case": {"compact": None},
            "completion_seconds": 8,
            "actions": [action(measured, prefix=[pair]), action(streamed, dispatch=True)],
        },
        {
            "case": {"compact": "auto"},
            "completion_seconds": 4,
            "actions": [
                action(unreported, prefix=[{**pair, "estimated_preserved_prefix_bytes": 0}]),
            ],
            "passed": False,
        },
        {
            "case": {"compact": None},
            "infrastructure_error": "Worker unavailable",
            "actions": [action(streamed, dispatch=True)],
        },
    ]
    for trial in trials:
        trial["tokens"] = task_token_counts(trial["actions"])

    summary = summarize_assessment(trials)

    assert summary["completed_tasks"] == 2 and summary["model_turns"] == 4
    assert summary["tools_proposed"] == 4 and summary["tools_dispatched"] == 2
    assert summary["task_averages"] == {
        "completion_seconds": 6,
        "model_turns": 1.5,
        "tool_calls": 0.5,
        "input_tokens": 60,
        "output_tokens": 12,
        "non_thinking_output_tokens": 10,
        "thinking_tokens": 2,
    }
    assert summary["input_output_ratio"] == 6
    rates = summary["throughput"]
    assert rates["prefill"] == {"tokens_per_second": 18, "samples": 3, "estimated": True}
    assert rates["decode"]["tokens_per_second"] == pytest.approx(20 / 4.5)
    assert rates["end_to_end_output"] == {
        "tokens_per_second": pytest.approx(23 / 11),
        "samples": 4,
        "estimated": True,
    }
    assert summary["cache"] == {
        "preserved_prefix_fraction": 0.75,
        "prior_prompt_fraction": 0.5,
        "total_input_fraction": 0.6,
    }


@pytest.mark.parametrize(
    ("pairs", "ratio"),
    [
        ([(80, 20), (90, 10), (100, None)], 170 / 30),
        ([(80, 0), (100, None)], None),
    ],
)
def test_assessment_pools_input_and_output_only_from_paired_trials(pairs, ratio):
    """Use matched task totals and leave a zero-denominator ratio unavailable."""
    trials = [
        {
            "case": {"compact": None},
            "completion_seconds": 1,
            "actions": [],
            "tokens": {
                "input_tokens": input_tokens,
                "output_tokens": None if output is None else output + 5,
                "non_thinking_output_tokens": output,
                "thinking_tokens": 5,
            },
        }
        for input_tokens, output in pairs
    ]

    summary = summarize_assessment(trials)

    assert summary["input_output_ratio"] == ratio
    assert summary["task_averages"]["input_tokens"] == sum(value for value, _ in pairs) / len(pairs)


def test_assessment_marks_missing_task_and_request_measurements_unavailable():
    """A suite with no complete observations cannot report zero-valued averages."""
    summary = summarize_assessment([])

    assert summary["completed_tasks"] == 0
    assert summary["input_output_ratio"] is None
    assert all(value is None for value in summary["task_averages"].values())
    assert all(value is None for value in summary["throughput"].values())
    assert all(value is None for value in summary["cache"].values())


def test_assessment_preserves_missing_turn_counts_when_compaction_is_observed():
    """A measured compaction contributes to observed calls without filling in unknown turns."""
    metrics = summarize_metrics(_metrics().model_copy(update={"turn_count": None}))
    actions = [{"metrics": metrics, "proposed_calls": 0, "dispatched": []}]
    compaction = summarize_metrics(_metrics(ModelCallMetrics(duration_seconds=1)))["model_calls"]
    trial = {
        "case": {"compact": "manual"},
        "actions": actions,
        "compaction_calls": compaction,
        "tokens": task_token_counts(actions, compaction),
        "completion_seconds": 1,
    }

    summary = summarize_assessment([trial])

    assert summary["model_turns"] == 1
    assert summary["task_averages"]["model_turns"] is None
