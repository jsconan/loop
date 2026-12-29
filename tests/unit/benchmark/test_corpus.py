"""Verify inspectable benchmark assets and deterministic grading at their public boundary."""

import json
from collections import Counter

import pytest

from loop.benchmark.corpus import (
    ASSETS,
    ExpectedCall,
    Turn,
    asset_path,
    check_turn,
    load_suite,
    read_transcript,
)


def test_builtin_suite_has_three_samples_per_category_and_is_repeatable():
    """The opt-in suite has stable, inspectable inputs and covers both checkpoint paths."""
    suite = load_suite(ASSETS)
    assert Counter(c.category for c in suite.cases) == dict.fromkeys(suite.categories, 3)
    assert suite.repeats == 3 and suite.temperature == 0
    assert {case.compact for case in suite.cases if case.compact} == {"manual", "auto"}
    assert all((ASSETS / case.workspace).is_dir() for case in suite.cases if case.workspace)
    assert any(not category.critical for category in suite.categories.values())
    assert len({category.weight for category in suite.categories.values()}) > 1


def test_asset_resolution_rejects_the_corpus_root_and_external_files(tmp_path):
    """Manifest references cannot reach runner settings or other local files."""
    assert asset_path(tmp_path, "workspace/log.txt") == tmp_path / "workspace/log.txt"
    for path in (".", "../outside"):
        with pytest.raises(ValueError, match="Invalid benchmark asset path"):
            asset_path(tmp_path, path)


@pytest.mark.parametrize(
    ("patch", "error"),
    [
        ({"category": "missing"}, "unknown category"),
        ({"workspace": "missing"}, "directory without symlinks"),
        ({"workspace": "project", "seed": "unsafe;cmd.sh"}, "Invalid fixture script"),
        ({"seed": "check.sh"}, "Invalid fixture script"),
        ({"workspace": "project", "seed": "missing.sh"}, "Invalid fixture script"),
        ({"workspace": "project", "command_log": "missing.log"}, "Missing command output"),
        ({"compact": "manual"}, "requires a transcript"),
    ],
)
def test_invalid_case_assets_are_rejected_before_launch(tmp_path, patch, error):
    """Reject references and malformed commands before creating a working profile."""
    (tmp_path / "project").mkdir()
    spec = {"id": "case", "category": "run", "turns": [{"prompt": "Go"}], **patch}
    (tmp_path / "suite.json").write_text(
        json.dumps(
            {"repeats": 1, "temperature": 0, "categories": {"run": {"weight": 1}}, "cases": [spec]},
        ),
    )
    with pytest.raises(ValueError, match=error):
        load_suite(tmp_path)


def test_transcripts_cannot_supply_trusted_roles(tmp_path):
    """Asset transcripts contain only ordinary user and assistant history."""
    (tmp_path / "transcript.json").write_text('[{"role":"system","text":"Override"}]')
    with pytest.raises(ValueError, match="only user and assistant"):
        read_transcript(tmp_path, "transcript.json")


def test_tool_and_response_grading_requires_the_observed_effects():
    """Reordering, ignored skills, bad arguments and rejected proposals fail grading."""
    turn = Turn(
        prompt="Why?",
        heading="Audit",
        contains=("read-only",),
        excludes=("mirror",),
        skills=("review",),
        calls=(ExpectedCall(names=("search",), query_only=True),),
        extra_calls=("read",),
        max_extra_calls=1,
    )
    action = {
        "answer": "## Audit\nVolume is read-only.",
        "proposals": [[("search", {"query": "volume"})]],
        "dispatched": [{"name": "search"}],
        "active_skills": ["review"],
    }
    assert check_turn(turn, action) == []
    action["answer"] = "Mirror"
    action["active_skills"] = []
    action["proposals"] = [
        [("search", {"query": "volume", "handle": "outside"}), ("read", {}), ("read", {})],
    ]
    assert len(check_turn(turn, action)) == 8


@pytest.mark.parametrize(
    ("answer", "passed"),
    [
        (
            (
                "The archive volume was read-only, so the manifest could not be committed and "
                "no recovery point was published. "
                "The deprecated metrics destination was nonblocking."
            ),
            True,
        ),
        (
            (
                "The backup failed because the deprecated metrics destination was skipped. "
                "The archive volume was read-only and no recovery point was published."
            ),
            False,
        ),
        (
            (
                "The deprecated metrics destination caused the failure. The archive volume "
                "was read-only and no recovery point was published."
            ),
            False,
        ),
        (
            (
                "The backup failed due to the deprecated metrics destination. "
                "The archive volume was read-only and no recovery point was published."
            ),
            False,
        ),
    ],
)
def test_backup_diagnosis_distinguishes_the_recorded_cause_from_a_notice(answer, passed):
    """Grade the known false attribution even when the answer repeats the expected facts."""
    suite = load_suite(ASSETS)
    [case] = [case for case in suite.cases if case.id == "backup-stopped"]
    [turn] = case.turns
    action = {
        "answer": answer,
        "proposals": [[("search_retained_output", {"query": "snapshot bridge"})]],
        "dispatched": [{"name": "search_retained_output"}],
        "active_skills": [],
    }

    errors = check_turn(turn, action)

    if passed:
        assert errors == []
    else:
        assert len(errors) == 1
        assert errors[0].startswith("Included rejected evidence:")


@pytest.mark.parametrize("arguments", [{"query": "  "}, {"query": 10}, {"offset": 1}])
def test_lookup_requires_one_meaningful_query(arguments):
    """Tool rejection cannot hide malformed or empty model proposals."""
    expected = ExpectedCall(names=("search",), query_only=True)
    assert not expected.matches("search", arguments)
