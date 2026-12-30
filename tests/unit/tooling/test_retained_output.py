"""Test request-scoped references to retained output searches."""

import json
from datetime import UTC, datetime

import pytest

from loop.instructions import SKILL_ACTION_DEFERRED
from loop.models import (
    Message,
    Response,
    ToolCall,
    ToolResult,
)
from loop.tooling import (
    bind_retained_searches,
    dispatch_tool_arguments,
    retained_search_evidence,
    retained_search_references,
)
from loop.utils import retained_output_search_call
from loop.utils.content import encode_content_cursor
from loop.utils.trial import TRIAL_INPUTS, TrialInputs

_STDOUT = "0123456789abcdef0123456789abcdef"
_STDERR = "fedcba9876543210fedcba9876543210"


def _result(payload):
    """Build a visible tool result with the given envelope."""
    return ToolResult(call_id="recorded-call", output=json.dumps(payload))


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ("offered", ("preview", ())),
        ("line", ("closing_line", ())),
        ("context", ("closing_context", ())),
        ("middle", ("middle_context", ("stderr",))),
        ("linked_middle", ("middle_context", ("stderr",))),
        ("paired_middle", ("closing_context", ())),
        ("answered", None),
        ("missing", None),
        ("no evidence", None),
    ],
)
def test_search_phase_identifies_active_preview_evidence(state, expected):
    """Recognize available records only while the current request has an unanswered offer."""
    history = []
    if state != "missing":
        payload = (
            {"ok": True, "result": "ordinary result"}
            if state == "no evidence"
            else {"output_search": {"stderr": retained_output_search_call(_STDERR)}}
        )
        if state in {"line", "context"}:
            payload["distinct_closing_line"] = {"text": "allocation halted"}
            if state == "context":
                payload["distinct_closing_line"]["preceding_line"] = "limit exceeded"
        if state in {"middle", "linked_middle", "paired_middle"}:
            payload["stderr"] = {"middle_excerpts": [{"content": "limit exceeded"}]}
        if state in {"linked_middle", "paired_middle"}:
            payload["distinct_closing_line"] = {"stream": "stderr", "text": "allocation halted"}
        if state == "paired_middle":
            payload["distinct_closing_line"]["middle_excerpt"] = "limit exceeded"
        history.append(_result(payload))
    if state == "answered":
        history.append(Message(role="assistant", content="Completed."))
    history.append(Message(role="user", content="Use the record."))

    evidence = retained_search_evidence(history, frozenset())

    assert evidence == expected


def test_references_select_only_the_latest_visible_search_offer():
    """The latest result supplies each stream's exact handle without consulting older offers."""
    first = _result(
        {
            "result": {
                "output_search": {
                    "stdout": retained_output_search_call(_STDERR, reference="stdout"),
                },
                "stdout": {"handle": _STDERR},
            },
        },
    )
    latest = _result(
        {
            "problem": {
                "metadata": {
                    "output_search": {
                        "stdout": retained_output_search_call(_STDOUT, reference="stdout"),
                        "stderr": retained_output_search_call(_STDERR, reference="stderr"),
                    },
                    "stdout": {"handle": _STDOUT},
                    "stderr": {"handle": _STDERR},
                },
            },
        },
    )

    references = retained_search_references([first, latest, Message(role="user", content="Why?")])

    assert references == {
        "stdout": _STDOUT,
        "stderr": _STDERR,
        None: {"stdout": _STDOUT, "stderr": _STDERR},
    }
    assert retained_search_references([latest, _result({"result": "Done"})]) == {}
    assert retained_search_references([Message(role="user", content="Why?")]) == {}
    assert (
        retained_search_references(
            [
                latest,
                Message(role="user", content="Why?"),
                Message(role="user", content="Continue."),
            ],
        )
        == {}
    )


@pytest.mark.parametrize("combined", [True, False])
@pytest.mark.parametrize("has_evidence", [True, False])
def test_query_only_search_offer_expires_after_evidence_or_reply(combined, has_evidence):
    """Keep a named reference after evidence while allowing query-only recovery from an empty lookup."""
    if combined:
        _, payload, _, _ = _recorded_lookup("stdout")
        if has_evidence:
            payload["result"]["output_search"]["arguments"]["handle"] = "result"
    else:
        payload = {
            "result": {
                "new_query": retained_output_search_call(
                    _STDOUT,
                    reference="result",
                    default=not has_evidence,
                ),
                "handle": _STDOUT,
            },
        }
    result = _result(payload)
    target = {"stdout": _STDOUT, "stderr": _STDERR} if combined else _STDOUT
    producer = ToolCall(
        call_id=result.call_id,
        name="search_retained_output",
        arguments=json.dumps({"query": "stopped", "handle": target}),
    )
    reply = Message(role="assistant", content="It did not complete.")
    request = Message(role="user", content="Continue.")

    active = retained_search_references([producer, result])
    answered = retained_search_references([producer, result, reply, request])
    unattributed = retained_search_references([result, reply, request])

    expected = {None: target} if combined else {None: target, "result": target}
    assert active == ({"result": target} if has_evidence else expected)
    assert answered == {"result": target}
    assert unattributed == {}
    followup = producer.model_copy(update={"arguments": '{"handle":"result","query":"detail"}'})
    response = Response(answer="", reasoning="", tool_calls=(followup,), items=(followup,))
    bound = bind_retained_searches(response, answered)
    assert json.loads(dispatch_tool_arguments(bound.tool_calls[0])) == {
        "handle": target,
        "query": "detail",
    }


def test_combined_search_binds_both_visible_artifacts():
    """One query binds to the two exact handles from the same result before dispatch."""
    targets = {"stdout": _STDOUT, "stderr": _STDERR}
    result = _result(
        {
            "result": {
                "output_search": retained_output_search_call(("stderr", "stdout")),
                "stdout": {"handle": _STDOUT},
                "stderr": {"handle": _STDERR},
            },
        },
    )
    call = ToolCall(
        call_id="search",
        name="search_retained_output",
        arguments='{"query":"stopped"}',
    )
    response = Response(answer="", reasoning="", tool_calls=(call,), items=(call,))

    references = retained_search_references([result])
    bound = bind_retained_searches(response, references)

    assert references == {None: targets}
    assert bound.tool_calls[0].arguments == call.arguments
    assert json.loads(dispatch_tool_arguments(bound.tool_calls[0])) == {
        "query": "stopped",
        "handle": targets,
    }
    assert bound.items == bound.tool_calls


@pytest.mark.parametrize("arguments", ["not JSON", "{}"])
def test_combined_result_selector_requires_the_recorded_search_targets(arguments):
    """Only a lookup over the same streams can supply their named continuation."""
    _, payload, _, _ = _recorded_lookup("stdout")
    payload["result"]["output_search"]["arguments"]["handle"] = "result"
    result = _result(payload)
    call = ToolCall(call_id=result.call_id, name="search_retained_output", arguments=arguments)

    assert retained_search_references([result]) == {}
    assert retained_search_references([call, result]) == {}


@pytest.mark.parametrize(
    "patch",
    [
        {"output_search": {"streams": ["stdout", "stdout"]}},
        {"output_search": {"streams": ["stdout", "stderr"], "arguments": {"handle": _STDOUT}}},
        {"stderr": {"handle": "<redacted:token>"}},
    ],
)
def test_combined_search_refuses_ambiguous_offers_or_unavailable_metadata(patch):
    """An invalid offer or target never binds a partial or guessed combination."""
    result = _result(
        {
            "result": {
                "output_search": retained_output_search_call(("stdout", "stderr")),
                "stdout": {"handle": _STDOUT},
                "stderr": {"handle": _STDERR},
                **patch,
            },
        },
    )

    assert retained_search_references([result]) == {}
    producer = ToolCall(call_id=result.call_id, name="search_retained_output", arguments="{}")
    reply = Message(role="assistant", content="Search complete.")
    assert retained_search_references([producer, result, reply]) == {}


def _recorded_lookup(lead):
    """Make an initial two-stream preview and its bound outcome lookup."""
    targets = {"stdout": _STDOUT, "stderr": _STDERR}
    peer = next(stream for stream in targets if stream != lead)
    offer = retained_output_search_call(("stderr", "stdout"))
    preview = {
        "ok": False,
        "problem": {
            "code": "process.nonzero_exit",
            "metadata": {
                **{
                    stream: {
                        "handle": handle,
                        "content": f"{stream} prefix",
                        "tail": {"content": f"{stream} closing report"},
                        "captured_bytes": 100,
                        "capture_complete": True,
                    }
                    for stream, handle in targets.items()
                },
                "exit_code": 19,
                "output_search": offer,
                "displayed_stream_ends": {lead: {"suggested_query": "Import stopped."}},
            },
        },
    }
    search = {
        "ok": True,
        "result": {
            lead: {
                "handle": targets[lead],
                "matches": [{"text": "Import stopped."}],
                "truncated": False,
            },
            peer: {"handle": targets[peer], "matches": [], "truncated": False},
            "output_search": offer,
        },
    }
    return preview, search, {"handle": targets, "query": "Import stopped."}, peer


@pytest.mark.parametrize("tail", ["loaded", "deferred", "answered", "new user"])
def test_query_only_offer_survives_skill_preparation_within_the_same_request(tail):
    """Keep the original artifacts through activation and stop at a later request or reply."""
    preview, _, arguments, _ = _recorded_lookup("stdout")
    activation = ToolCall(call_id="load", name="load_review", arguments='{"name":"review"}')
    loaded = _result(
        {
            "ok": True,
            "result": {"name": "review", "status": "activated", "instructions_in_context": True},
        },
    ).model_copy(update={"call_id": activation.call_id})
    history = [_result(preview), Message(role="user", content="Explain the outcome."), activation]
    if tail == "deferred":
        history.append(Message(role="assistant", content="I’ll load the review procedure."))
        history.append(
            ToolResult(
                call_id="unstarted",
                output=json.dumps({"ok": False, "problem": {"code": SKILL_ACTION_DEFERRED}}),
            ),
        )
    history.append(loaded)
    if tail == "answered":
        history.append(Message(role="assistant", content="The preceding request is complete."))
    if tail == "new user":
        history.append(Message(role="user", content="Start a different task."))

    references = retained_search_references(history, skill_tools=frozenset({activation.name}))

    assert references == ({None: arguments["handle"]} if tail in {"loaded", "deferred"} else {})


@pytest.mark.parametrize(
    ("name", "output"),
    [
        (None, '{"ok":true,"result":{"status":"activated","instructions_in_context":true}}'),
        ("ordinary", '{"ok":true,"result":{"status":"activated","instructions_in_context":true}}'),
        ("load_review", '{"ok":false,"problem":{"code":"tool.denied"}}'),
        ("load_review", '{"ok":true,"result":[]}'),
        ("load_review", '{"ok":true,"result":{"status":"deactivated"}}'),
        ("load_review", '{"ok":true,"result":{"status":"activated"}}'),
        ("load_review", "malformed"),
    ],
)
def test_only_confirmed_activation_can_preserve_a_retained_search(name, output):
    """A different tool or a missing, failed, or malformed receipt cannot revive an offer."""
    preview, _, _, _ = _recorded_lookup("stdout")
    history = [_result(preview), Message(role="user", content="Explain the outcome.")]
    if name is not None:
        history.append(ToolCall(call_id="activity", name=name, arguments='{"name":"review"}'))
    history.append(ToolResult(call_id="activity", output=output))

    assert retained_search_references(history, skill_tools=frozenset({"load_review"})) == {}


@pytest.mark.parametrize("problem", [None, {"code": "tool.denied"}])
def test_successful_activation_does_not_skip_an_earlier_tool_failure(problem):
    """An actual task failure remains the latest result after instruction loading."""
    preview, _, _, _ = _recorded_lookup("stdout")
    history = [
        _result(preview),
        Message(role="user", content="Explain the outcome."),
        ToolResult(call_id="failed", output=json.dumps({"ok": False, "problem": problem})),
        ToolCall(call_id="load", name="load_review", arguments='{"name":"review"}'),
        ToolResult(
            call_id="load",
            output='{"ok":true,"result":{"status":"activated","instructions_in_context":true}}',
        ),
    ]

    assert retained_search_references(history, skill_tools=frozenset({"load_review"})) == {}


def test_search_result_can_offer_a_reference_for_another_query():
    """An offered new query binds to its own retained artifact."""
    result = _result(
        {
            "result": {
                "new_query": retained_output_search_call(_STDERR, reference="result", default=True),
                "handle": _STDERR,
            },
        },
    )

    assert retained_search_references([result]) == {None: _STDERR, "result": _STDERR}


@pytest.mark.parametrize("stored", [False, True])
def test_default_reference_requires_a_single_offer(stored):
    """Query-only and stored null-selector offers both require an unambiguous default."""
    stderr = retained_output_search_call(_STDERR, reference="stderr", default=True)
    if stored:
        stderr.update(artifact_handle=_STDERR, arguments={"handle": None, "query": None})
    stdout = retained_output_search_call(_STDOUT, reference="stdout", default=True)
    single = _result(
        {"result": {"output_search": {"stderr": stderr}, "stderr": {"handle": _STDERR}}},
    )
    multiple = _result(
        {
            "result": {
                "output_search": {"stderr": stderr, "stdout": stdout},
                "stderr": {"handle": _STDERR},
                "stdout": {"handle": _STDOUT},
            },
        },
    )

    assert retained_search_references([single]) == {None: _STDERR, "stderr": _STDERR}
    assert retained_search_references([multiple]) == {}


@pytest.mark.parametrize(
    ("patch", "preview"),
    [
        ({"name": "another_tool"}, {"handle": _STDERR}),
        ({"arguments": None}, {"handle": _STDERR}),
        ({"arguments": {}}, {"handle": _STDERR}),
        ({"arguments": {"handle": "stdout"}}, {"handle": _STDERR}),
        ({"artifact_handle": _STDOUT}, {"handle": _STDERR}),
        ({"artifact_handle": _STDERR}, None),
        ({}, {}),
        ({}, {"handle": "<redacted:token>"}),
    ],
)
def test_references_require_an_explicit_offer_and_a_visible_canonical_handle(patch, preview):
    """Malformed and redacted offers cannot bind an artifact."""
    offer = {**retained_output_search_call(_STDERR, reference="stderr"), **patch}
    result = _result({"result": {"output_search": {"stderr": offer}, "stderr": preview}})

    assert retained_search_references([result]) == {}


def test_ambiguous_result_json_does_not_offer_references():
    """A result with duplicate fields cannot authorize a reference."""
    result = ToolResult(call_id="recorded-call", output='{"result": {}, "result": {}}')

    assert retained_search_references([result]) == {}


@pytest.mark.parametrize("target", [{}, {"handle": None}, {"handle": "stderr"}])
def test_binding_records_dispatch_target_without_rewriting_model_arguments(target):
    """Recovery keeps the exact authorized target without changing the model's proposal."""
    search = ToolCall(
        call_id="search-call",
        id="tool-item",
        name="search_retained_output",
        arguments=json.dumps({**target, "query": "a reason"}),
    )
    answer = Message(role="assistant", content="I will check the output.")
    response = Response(
        answer=answer.content,
        reasoning="",
        tool_calls=(search,),
        items=(answer, search),
    )

    bound = bind_retained_searches(response, {None: _STDERR, "stderr": _STDERR})

    resolved = bound.tool_calls[0]
    assert bound.items == (answer, resolved)
    assert resolved.call_id == search.call_id and resolved.id == search.id
    assert json.loads(dispatch_tool_arguments(resolved)) == {"handle": _STDERR, "query": "a reason"}
    assert resolved.arguments == search.arguments
    restored = ToolCall.model_validate_json(resolved.model_dump_json())
    assert restored.arguments == search.arguments
    assert dispatch_tool_arguments(restored) == dispatch_tool_arguments(resolved)


@pytest.mark.parametrize(
    ("name", "arguments", "references"),
    [
        ("other_tool", '{"handle":"stderr"}', {"stderr": _STDERR}),
        ("search_retained_output", '{"handle":"stderr"}', {}),
        ("search_retained_output", '{"handle":"stdout"}', {"stderr": _STDERR}),
        ("search_retained_output", '{"handle":null}', {"stderr": _STDERR}),
        ("search_retained_output", json.dumps({"handle": _STDOUT}), {None: _STDERR}),
        ("search_retained_output", '{"handle":43}', {None: _STDERR}),
        (
            "search_retained_output",
            '{"handle":"stderr","handle":"stdout"}',
            {"stderr": _STDERR},
        ),
        ("search_retained_output", "[]", {"stderr": _STDERR}),
    ],
)
def test_binding_never_replaces_invalid_or_explicit_inputs(name, arguments, references):
    """Only an unambiguous offered reference can be replaced by its bound handle."""
    call = ToolCall(call_id="search-call", name=name, arguments=arguments)
    response = Response(answer="", reasoning="", tool_calls=(call,), items=(call,))

    assert bind_retained_searches(response, references) is response


def test_search_phase_retires_matched_evidence_before_an_independent_request():
    """Recognize search matches and retire their phase once the reply is finished."""
    result = _result(
        {
            "output_search": {"stderr": retained_output_search_call(_STDERR)},
            "stderr": {"matches": [{"text": "recorded outcome"}]},
        },
    )
    call = ToolCall(
        call_id=result.call_id,
        name="search_retained_output",
        arguments='{"query":"outcome"}',
    )
    history = [Message(role="user", content="Why did it stop?"), call, result]

    active = retained_search_evidence(history, frozenset())
    completed = retained_search_evidence(
        [
            *history,
            Message(role="assistant", content="An explanation."),
            Message(role="user", content="Read another report."),
        ],
        frozenset(),
    )

    assert active == ("matches", ("stderr",))
    assert completed is None


def test_dispatch_target_cannot_change_another_tool_or_repair_ambiguous_arguments():
    """Private search bindings supply a handle only for an unambiguous search proposal."""
    ordinary = ToolCall(
        call_id="read",
        name="read_text_file",
        arguments='{"path":"notes.txt"}',
        retained_output_target=_STDERR,
    )
    malformed = ToolCall(
        call_id="search",
        name="search_retained_output",
        arguments='{"query":"one","query":"two"}',
        retained_output_target=_STDOUT,
    )

    assert dispatch_tool_arguments(ordinary) == ordinary.arguments
    assert dispatch_tool_arguments(malformed) == malformed.arguments


def test_dispatch_resolves_only_issued_trial_references_and_keeps_raw_proposals():
    """A projected cursor identifies local bytes without rewriting model text or bad JSON."""
    trial = TrialInputs("case", datetime(2026, 12, 31, tzinfo=UTC))
    cursor = encode_content_cursor(_STDOUT, 40, backward=True)
    page = {"handle": _STDOUT, "next_cursor": cursor}
    trial.project(page)
    label = page["handle"]
    arguments = {"cursor": page["next_cursor"], "handle": None, "query": label}
    call = ToolCall(call_id="call", name="read_cached_content", arguments=json.dumps(arguments))
    ambiguous = call.model_copy(
        update={"arguments": f'{{"handle":"{label}","handle":"{_STDERR}"}}'},
    )
    unknown = call.model_copy(update={"arguments": '{"handle":"expired"}'})
    other_tool = call.model_copy(update={"name": "other"})

    with TRIAL_INPUTS.set(trial):
        resolved = dispatch_tool_arguments(call)
        refused = dispatch_tool_arguments(ambiguous)
        unchanged = dispatch_tool_arguments(unknown)
        unrelated = dispatch_tool_arguments(other_tool)

    assert json.loads(resolved) == {**arguments, "cursor": cursor}
    assert refused == ambiguous.arguments
    assert unchanged == unknown.arguments
    assert unrelated == other_tool.arguments
    assert dispatch_tool_arguments(call) == call.arguments == json.dumps(arguments)


def test_trial_job_inventory_and_poll_offer_reuse_both_stream_bindings():
    """Inspection and a running job expose the same labels and resume each private stream."""
    trial = TrialInputs("case", datetime(2026, 12, 31, tzinfo=UTC))
    job = {"handle": "b" * 32, "output_handles": {"stdout": _STDOUT, "stderr": _STDERR}}
    arguments = {
        "handle": job["handle"],
        "wait_seconds": None,
        "stdout_cursor": encode_content_cursor(_STDOUT, 40),
        "stderr_cursor": encode_content_cursor(_STDERR, 0),
    }
    receipt = {
        **job,
        "stdout": {"next_cursor": arguments["stdout_cursor"]},
        "stderr": {"next_cursor": arguments["stderr_cursor"]},
        "next_tool_call": {"name": "poll_command_job", "arguments": arguments},
    }

    inventory = json.loads(trial.output(json.dumps({"result": {"jobs": [job]}})))
    projected = json.loads(trial.output(json.dumps({"result": receipt})))["result"]
    offer = projected["next_tool_call"]
    call = ToolCall(call_id="call", name=offer["name"], arguments=json.dumps(offer["arguments"]))

    with TRIAL_INPUTS.set(trial):
        resolved = dispatch_tool_arguments(call)

    assert inventory["result"]["jobs"] == [{key: projected[key] for key in job}]
    assert projected["handle"] != job["handle"]
    assert offer["arguments"]["handle"] == projected["handle"]
    for stream in ("stdout", "stderr"):
        cursor = offer["arguments"][f"{stream}_cursor"]
        assert cursor == projected[stream]["next_cursor"]
        assert cursor != arguments[f"{stream}_cursor"]
    assert json.loads(resolved) == arguments
