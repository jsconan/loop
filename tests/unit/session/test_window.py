"""Test immutable model-window data."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from loop import constants
from loop.instructions import InstructionSection, PreparedInstructions
from loop.session import CompactionCoverage, InstructionRevision, ModelWindow, WindowSettings
from loop.utils import sha256_digest


def _snapshot(text, sections=()):
    """Build a small canonical instruction snapshot with valid provenance."""
    return PreparedInstructions(
        content=text,
        generation=0,
        working_directory=None,
        active_skills=(),
        sections=sections,
        digest=sha256_digest(text),
    )


def test_window_rejects_transient_or_inconsistent_baselines():
    """Only durable canonical instruction snapshots become model baselines."""
    original = _snapshot("rules")
    fields = {
        "id": "window",
        "route": "route",
        "model": "model",
        "layout": "leading",
        "settings": WindowSettings(agent_name="Loop"),
        "tools": (),
    }
    for baseline in (replace(original, suffix="temporary"), replace(original, digest="wrong")):
        with pytest.raises(ValidationError, match="Invalid model-window instruction baseline"):
            ModelWindow(**fields, baseline=baseline)
    window = ModelWindow(**fields, baseline=original)
    assert window.leading_instructions() == "rules"


def test_rebuilt_window_guides_tool_use_and_completion():
    """Prefer actual tool results over pre-result claims on either instruction layout."""
    window = ModelWindow(
        id="window",
        route="route",
        model="model",
        layout="leading",
        settings=WindowSettings(agent_name="Loop"),
        baseline=_snapshot("rules"),
        tools=(),
    )
    inline = window.model_copy(update={"layout": "inline"})

    leading = window.leading_instructions(rebuilt=True)
    baseline = inline.baseline_item(rebuilt=True).content

    current_task = "Answer the most recent user message."
    continued_turn = (
        "A tool call for that message and its matching result are part of the same turn."
    )
    historical_guidance = "Use older messages and the checkpoint as historical evidence."
    tool_guidance = "call the registered tool and wait for its result"
    result_guidance = "A recorded tool result completes its matching call for the current request"
    for instructions in (leading, baseline):
        assert current_task in instructions
        assert continued_turn in instructions
        assert historical_guidance in instructions
        assert tool_guidance in instructions
        assert result_guidance in instructions
        assert "takes precedence over checkpoint plans" in instructions
        assert "Assistant text emitted alongside the call was generated before its result" in (
            instructions
        )
        assert "Report only what the recorded result establishes" in instructions
        assert "Continue an earlier task only when the current request calls for it" in instructions
        assert "Include only information needed for the answer" in instructions
        assert "including the direction of any correction" in instructions
        assert "Describe resolved issues as history" in instructions
        assert "Recommend only actions the user asks for or that active work still needs" in (
            instructions
        )
        assert "A present-state claim needs evidence about that same state from this request" in (
            instructions
        )
        assert "Mark a requested check unverified when current evidence is absent" in instructions
        assert "status and checks only when they answer a part of the current request" in (
            instructions
        )
    for instructions in (window.leading_instructions(), inline.baseline_item().content):
        assert continued_turn not in instructions
        assert historical_guidance not in instructions
        assert tool_guidance not in instructions
        assert result_guidance not in instructions


@pytest.mark.parametrize(
    "field",
    ["command_default_initial_wait_seconds", "command_default_poll_wait_seconds"],
)
def test_window_explicit_waits_must_fit_its_advertised_limit(field):
    """A pinned command wait must fit within the advertised cap."""
    with pytest.raises(
        ValidationError,
        match=rf"tools\.{field}=2 cannot exceed tools\.command_max_wait_seconds=1\.",
    ):
        WindowSettings(agent_name="Loop", command_max_wait_seconds=1, **{field: 2})


@pytest.mark.parametrize(
    ("cap", "initial_wait", "poll_wait"),
    [
        (0.0, 0.0, 0.0),
        (45.0, constants.DEFAULT_COMMAND_INITIAL_WAIT_SECONDS, 45.0),
        (
            constants.DEFAULT_COMMAND_MAX_WAIT_SECONDS,
            constants.DEFAULT_COMMAND_INITIAL_WAIT_SECONDS,
            constants.DEFAULT_COMMAND_POLL_WAIT_SECONDS,
        ),
    ],
)
def test_saved_window_settings_resolve_omitted_waits_within_the_cap(cap, initial_wait, poll_wait):
    """Omitted waits use the built-in durations within the pinned cap."""
    settings = WindowSettings.model_validate(
        {"agent_name": "Loop", "command_max_wait_seconds": cap},
    )

    assert settings.command_default_initial_wait_seconds == initial_wait
    assert settings.command_default_poll_wait_seconds == poll_wait


def test_saved_window_settings_load_without_the_obsolete_timezone_pin():
    """Load earlier window settings without restoring their former clock preference."""
    saved_settings = {"agent_name": "Loop", "timezone": "UTC"}

    settings = WindowSettings.model_validate(saved_settings)

    assert settings == WindowSettings(agent_name="Loop")
    assert "timezone" not in settings.model_dump()
    assert saved_settings["timezone"] == "UTC"


def test_revision_detects_reordering_without_replacing_identical_sections():
    """Precedence changes identify the new order without resending unchanged bodies."""
    first = InstructionSection("agents", "first", "/project/AGENTS.md")
    second = InstructionSection("agents", "second", "/project/nested/AGENTS.md")
    original = _snapshot("first\n\nsecond", (first, second))
    reordered = _snapshot("second\n\nfirst", (second, first))
    revision = InstructionRevision.compare(original, reordered)
    assert revision is not None
    assert '"replace": []' in revision.content
    assert f'"order": ["{second.identity}", "{first.identity}"]' in revision.content
    assert "/project" not in revision.content


@pytest.mark.parametrize(
    "opening, cut, tail, end",
    [
        ((1, 0), 2, (2, 3), 4),
        ((0,), 2, (3, 2), 4),
        ((0,), 2, (0, 2, 3), 4),
        ((0,), 2, (2, 3, 4), 4),
        ((2,), 2, (3,), 4),
        ((0,), 2, (3,), 4),
        ((), 5, (), 4),
    ],
)
def test_retained_indices_are_unique_ordered_and_within_frontier(opening, cut, tail, end):
    """Reject invalid retained references before durable or visible replay."""
    coverage = CompactionCoverage(opening=opening, cut=cut, tail=tail)
    with pytest.raises(ValueError, match="Invalid retained compaction ranges"):
        coverage.validate_frontier(end)
