"""Verify reversible assessment references without changing evidence or local identities."""

import json
from datetime import UTC, datetime

import pytest

from loop.utils.content import cached_content_continuation, encode_content_cursor
from loop.utils.trial import TrialInputs

_START = datetime(2026, 12, 31, tzinfo=UTC)
_FIRST = "a" * 32
_SECOND = "b" * 32


def test_repeated_receipts_preserve_streams_offsets_and_private_bindings():
    """Each trial gives identical instructions for different, independently retained streams."""
    projections = []
    for handle, other in ((_FIRST, _SECOND), (_SECOND, _FIRST)):
        inputs = TrialInputs("case", _START)
        stream = {
            "content": "unchanged",
            **cached_content_continuation(handle, 42),
            "tail": cached_content_continuation(handle, 100, backward=True),
        }
        receipt = {
            "ok": False,
            "problem": {
                "instance": f"err_{handle}",
                "metadata": {
                    "exit_code": 23,
                    "stdout": stream,
                    "stderr": {"handle": other},
                    "scratch": {"output_path": f"$TMPDIR/output-{other}"},
                },
            },
        }

        projected = inputs.output(json.dumps(receipt))
        projections.append(projected)
        problem = json.loads(projected)["problem"]
        result = problem["metadata"]
        label = result["stdout"]["handle"]
        path = result["scratch"]["output_path"]

        assert inputs.output(json.dumps(receipt)) == projected
        assert handle not in projected and other not in projected
        assert inputs.resolve(problem["instance"]) == problem["instance"]
        assert inputs.resolve(label) == handle
        assert inputs.resolve(result["stderr"]["handle"]) == other
        assert result["exit_code"] == 23
        assert result["stdout"] == {
            "content": "unchanged",
            **cached_content_continuation(label, 42),
            "tail": cached_content_continuation(label, 100, backward=True),
        }
        assert inputs.resolve(result["stdout"]["next_cursor"]) == stream["next_cursor"]
        assert (
            inputs.resolve(result["stdout"]["tail"]["next_cursor"]) == stream["tail"]["next_cursor"]
        )
        assert inputs.resolve_path(path) == f"$TMPDIR/output-{other}"
        assert inputs.resolve_path(path + "/../test") == f"$TMPDIR/output-{other}/../test"
        assert inputs.resolve_path(path + "x") == path + "x"
        assert inputs.resolve_path("notes.txt") == "notes.txt"
    assert projections[0] == projections[1]


def test_trial_output_paths_round_trip_only_known_virtual_directories():
    """Keep the original file spelling for authorization and reproject its read receipt."""
    trial = TrialInputs("case", _START)
    original = f"$TMPDIR/output-{_FIRST}"
    receipt = {"result": {"scratch": {"output_path": original}}}
    trial.project(receipt)
    label = receipt["result"]["scratch"]["output_path"]
    path = original + "/log"
    result = {"read_versions": {path: "version"}, "result": {"path": path, "content": path}}

    projected = json.loads(trial.output(json.dumps(result)))

    assert projected["result"] == {"path": label + "/log", "content": path}
    assert projected["read_versions"] == {label + "/log": "version"}
    assert trial.resolve_path(projected["result"]["path"]) == path


def test_projection_keeps_read_receipts_and_follow_up_arguments_bound():
    """Search offers, read versions and stream lists use the same local reference."""
    inputs = TrialInputs("a", _START)
    result = {
        "handle": _FIRST,
        "new_query": {"arguments": {"handle": _FIRST, "query": _FIRST}},
        "output_handles": {"stdout": _FIRST, "stderr": None},
        "content": json.dumps({"handle": _FIRST}),
        "matches": [{"text": _FIRST}],
        "jobs": [_FIRST, None],
        "filename": {"handle": _FIRST},
        "next_cursor": "invalid",
    }
    receipt = {"result": result, "read_versions": {_FIRST: None, "file": "version"}}

    projected = json.loads(inputs.output(json.dumps(receipt)))
    label = projected["result"]["handle"]

    assert label != _FIRST
    assert projected == {
        "result": {
            **result,
            "handle": label,
            "new_query": {"arguments": {"handle": label, "query": _FIRST}},
            "output_handles": {"stdout": label, "stderr": None},
        },
        "read_versions": {label: None, "file": "version"},
    }


def test_trials_never_resolve_another_cases_handles_or_unissued_cursors():
    """A stable label and its byte boundary only resolve inside the issuing trial."""
    first = TrialInputs("a", _START)
    second = TrialInputs("b", _START)
    data = {"handle": _FIRST, "next_cursor": encode_content_cursor(_FIRST, 3)}

    left, right = data.copy(), data.copy()
    first.project(left)
    second.project(right)

    assert left != right
    assert second.resolve(left["handle"]) == left["handle"]
    assert second.resolve(left["next_cursor"]) == left["next_cursor"]
    unissued = encode_content_cursor(left["handle"], 4)
    assert first.resolve(unissued) == unissued


@pytest.mark.parametrize(
    "original",
    [
        "raw text",
        '["handle"]',
        '{"handle":"a","handle":"b"}',
        '{ "ok" : true, "result" : {"handle":"stdout", "content":"é"} }',
    ],
)
def test_projection_keeps_ambiguous_and_unrelated_outputs_verbatim(original):
    """Preserve existing error handling and text when no metadata needs projection."""
    assert TrialInputs("case", _START).output(original) == original
