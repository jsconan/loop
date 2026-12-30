"""Verify optional interaction scopes for existing synchronous adapters."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from loop import Interaction
from loop.interaction import (
    AsyncInteractionInput,
    ConsoleInteraction,
    prompt_with_context,
    prompt_with_context_async,
)
from loop.telemetry import RunStage, current_run_timing, measure_run, measure_stage


def test_default_activity_is_optional_for_nonterminal_surfaces():
    """Custom output adapters can omit transient activity presentation."""
    assert Interaction.start_activity(Mock(spec=Interaction), tool_name="worker") is None


def test_choice_or_message_preserves_choice_only_input_on_other_adapters():
    """An adapter without a mixed editor still receives the original approval choices."""
    adapter = Mock(spec=AsyncInteractionInput, prompt_async=AsyncMock(return_value="deny"))
    choices = {"deny": "Deny", "approve": "Allow once"}
    index = {"deny": "N", "approve": "Y"}

    answer = asyncio.run(
        AsyncInteractionInput.prompt_choice_or_message_async(
            adapter,
            "Proceed?",
            choices=choices,
            index=index,
            default="deny",
            initial="An unsent correction",
        ),
    )

    assert answer == "deny"
    adapter.prompt_async.assert_awaited_once_with(
        "Proceed?",
        choices=choices,
        index=index,
        default="deny",
        exit_commands=None,
    )


def test_default_conversation_context_uses_the_supplied_surface():
    """An adapter without a presentation lifecycle can host a conversation directly."""
    interaction = Mock()
    show = Mock()

    async def conversation():
        """Run the supplied output operation through the default interaction lifecycle."""
        async with Interaction.conversation_context_async(interaction):
            show()
            await Interaction.flush_output_async(interaction)

    asyncio.run(conversation())

    show.assert_called_once_with()
    assert interaction.mock_calls == []


def test_unspecified_interaction_does_not_claim_fresh_host_approval():
    """Existing input adapters fail closed until they opt into fresh host decisions."""
    assert Interaction.supports_fresh_host_approval.fget(Mock()) is False
    headless = Mock(supports_fresh_host_approval=False)

    assert Interaction.confirm_host(headless, "Apply maintenance?") is False
    assert asyncio.run(Interaction.confirm_host_async(headless, "Apply maintenance?")) is False

    headless.confirm.assert_not_called()
    headless.confirm_async.assert_not_called()


def test_default_terminal_context_preserves_synchronous_execution_and_errors():
    """Legacy adapters require no terminal handoff and do not suppress operation failures."""
    operation = Mock()
    with Interaction.terminal_context(Mock()):
        operation()
    operation.assert_called_once_with()
    with pytest.raises(ValueError, match="operation failed"), Interaction.terminal_context(Mock()):
        raise ValueError("operation failed")


@pytest.mark.parametrize("stage", ["before", "during", "current"])
def test_direct_scoped_prompt_only_returns_a_current_answer(stage):
    """The simple interaction adapter cannot approve for an expired owner."""
    interaction = Mock(spec=Interaction)
    interaction.prompt.return_value = "allow"
    expired = Mock(side_effect=[True] if stage == "before" else [False, stage == "during"])

    answer = prompt_with_context(
        interaction,
        "Allow?",
        intro="Review scope",
        choices={"allow": "Allow", "deny": "Deny"},
        index={"allow": "Y", "deny": "N"},
        expired=expired,
    )

    assert answer == ("allow" if stage == "current" else False)
    assert interaction.prompt.call_count == (stage != "before")


@pytest.mark.parametrize("asynchronous", [False, True])
def test_direct_scoped_prompt_excludes_user_wait_from_active_time(monkeypatch, asynchronous):
    """Direct input adapters attribute the approval wait separately from tool work."""
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr("loop.telemetry.timing.perf_counter", lambda: clock.now)
    interaction = Mock(spec=ConsoleInteraction)
    options = {"intro": "Review scope", "choices": {"allow": "Allow"}, "index": {"allow": "Y"}}

    def wait_for_approval(*args, **kwargs):
        """Return the allowed choice after an observed user wait."""
        clock.now += 20.0
        return "allow"

    interaction.prompt.side_effect = wait_for_approval
    interaction.prompt_async.side_effect = wait_for_approval
    with measure_run():
        with measure_stage(RunStage.TOOLS):
            clock.now += 1.0
            if asynchronous:
                answer = asyncio.run(
                    prompt_with_context_async(interaction, "Allow?", operation="test", **options),
                )
            else:
                answer = prompt_with_context(interaction, "Allow?", **options)
            clock.now += 2.0
        timing = current_run_timing()

    assert answer == "allow"
    assert timing.user_wait == 20.0
    assert timing.tools == timing.active_seconds == 3.0


def test_async_scoped_prompt_relays_its_default_and_recorded_question():
    """The scoped owner receives the empty-input policy and the question to record."""
    interaction = SimpleNamespace(
        prompt_async=AsyncMock(),
        confirm_async=AsyncMock(),
        prompt_while_async=AsyncMock(return_value="cancel"),
    )
    answer = asyncio.run(
        prompt_with_context_async(
            interaction,
            "Replace?",
            intro="Review the destination",
            choices={"cancel": "No", "replace": "Yes"},
            index={"cancel": "N", "replace": "Y"},
            default="cancel",
            recorded_question="Replace the selected output?",
            operation="test write",
        ),
    )

    assert answer == "cancel"
    interaction.prompt_while_async.assert_awaited_once_with(
        "Replace?",
        intro="Review the destination",
        choices={"cancel": "No", "replace": "Yes"},
        index={"cancel": "N", "replace": "Y"},
        default="cancel",
        recorded_question="Replace the selected output?",
        offer_message=False,
    )
    interaction.prompt_async.assert_not_awaited()


@pytest.mark.parametrize("choice", [None, "exit", "unknown", []])
def test_recovery_prompt_requires_explicit_supported_choice(choice):
    """Exit and invalid input halt rather than implicitly selecting a recovery action."""
    from unittest.mock import AsyncMock

    from loop.interaction import ConsoleInteraction, prompt_recovery_async
    from loop.utils import ShutdownRequested

    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt_async = AsyncMock(return_value=choice)
    with pytest.raises(ShutdownRequested):
        asyncio.run(
            prompt_recovery_async(
                interaction,
                "Recover?",
                operation="recovery",
            ),
        )


def test_recovery_prompt_returns_selected_action():
    """A listed recovery action is returned without implying any side effect."""
    from unittest.mock import AsyncMock

    from loop.interaction import ConsoleInteraction, prompt_recovery_async

    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt_async = AsyncMock(return_value="retry")
    assert (
        asyncio.run(
            prompt_recovery_async(
                interaction,
                "Recover?",
                operation="recovery",
            ),
        )
        == "retry"
    )


@pytest.mark.parametrize("choice", ["retry", "exit", "unknown", None, []])
def test_synchronous_recovery_requires_an_explicit_supported_choice(choice):
    """Synchronous recovery accepts only a selected non-exit action."""
    from loop.interaction import prompt_recovery
    from loop.utils import ShutdownRequested

    interaction = Mock(spec=Interaction)
    interaction.prompt.return_value = choice
    if choice == "retry":
        assert (
            prompt_recovery(
                interaction,
                "Recover?",
            )
            == "retry"
        )
    else:
        with pytest.raises(ShutdownRequested):
            prompt_recovery(
                interaction,
                "Recover?",
            )


def test_recovery_prompt_builds_only_requested_actions():
    """The common choices and shortcuts include only explicitly available actions."""
    from loop.interaction import prompt_recovery

    interaction = Mock(spec=Interaction)
    interaction.prompt.return_value = "reset"
    assert (
        prompt_recovery(
            interaction,
            "Recover?",
            continue_label="Safe bypass",
            reset_label="Archive",
        )
        == "reset"
    )
    interaction.prompt.assert_called_once_with(
        "Recover?",
        exit_commands=(),
        choices={
            "retry": "Reload after fixing the problem",
            "continue": "Safe bypass",
            "reset": "Archive",
            "exit": "Halt",
        },
        index={"retry": "R", "continue": "C", "reset": "T", "exit": "Q"},
    )


def test_recovery_prompt_rejects_unavailable_action():
    """An input adapter cannot select an action the owner did not offer."""
    from loop.interaction import prompt_recovery
    from loop.utils import ShutdownRequested

    interaction = Mock(spec=Interaction)
    interaction.prompt.return_value = "reset"
    with pytest.raises(ShutdownRequested):
        prompt_recovery(interaction, "Recover?")
