"""Tests for terminal-backed user interaction."""

import asyncio
import json
import os
import sys
import termios
from contextlib import asynccontextmanager, nullcontext
from copy import deepcopy
from functools import partial
from io import StringIO
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.completion import CompleteEvent, DummyCompleter
from prompt_toolkit.data_structures import Size
from prompt_toolkit.document import Document
from prompt_toolkit.history import DummyHistory, InMemoryHistory
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.input.vt100 import Vt100Input
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.key_binding.key_processor import KeyPress
from prompt_toolkit.keys import Keys
from prompt_toolkit.output import DummyOutput, Output
from prompt_toolkit.output.plain_text import PlainTextOutput
from rich.cells import cell_len
from rich.console import Console
from rich.markdown import Markdown
from rich.prompt import Confirm
from rich.text import Text

from loop import (
    CommandManager,
    ModelCallMetrics,
    Problem,
    RunMetrics,
    ToolResultPresentation,
    ToolResultPresentationSpec,
    constants,
)
from loop.interaction import AsyncInteractionInput, ConsoleInteraction, EditDraft
from loop.interaction import console as console_module
from loop.models import SteeringMessage, Usage
from loop.utils import ChoiceLabel
from tests.scheduling import deliver_callbacks


def test_console_interaction_does_not_claim_worker_calls_are_routed():
    """A directly used console interaction remains owner-affine by default."""
    assert ConsoleInteraction().worker_calls_routed is False


def test_default_message_editor_uses_the_completers_own_limits(monkeypatch):
    """Full catalogs reach the message editor while a supplied editor keeps its configuration."""
    editor, choices, supplied = Mock(), Mock(), Mock()
    editor.default_buffer.max_number_of_completions = 10_000
    choices.default_buffer.max_number_of_completions = 10_000
    supplied.default_buffer.max_number_of_completions = 250
    monkeypatch.setattr(console_module, "PromptSession", Mock(side_effect=[editor, choices]))

    ConsoleInteraction()
    ConsoleInteraction(session=supplied, choices_session=choices)

    assert editor.default_buffer.max_number_of_completions == sys.maxsize
    assert choices.default_buffer.max_number_of_completions == 10_000
    assert supplied.default_buffer.max_number_of_completions == 250


def test_terminal_activity_tracks_concurrent_work_and_respects_terminal_reservations():
    """Hold activity output while the terminal is reserved and show other work afterward."""
    owner = get_ident()

    def is_terminal():
        """Require terminal capability checks to stay with the owner."""
        assert get_ident() == owner
        return True

    output = Mock(spec=Output)
    output.stdout = Mock(isatty=is_terminal)
    output.get_size.return_value = Size(rows=24, columns=100)
    editor = Mock()
    editor.app.output = output
    editor.prompt_async = AsyncMock(return_value="yes")
    interaction = ConsoleInteraction(session=editor, choices_session=Mock())

    async def conversation():
        """Render worker activity while no editor is running, then hand the terminal off."""
        with create_app_session(output=output):
            async with interaction.conversation_context_async():
                release_model = interaction.start_activity()
                await interaction.flush_output_async()
                output.write.assert_called_once_with("Waiting for model")

                release_tool = await asyncio.to_thread(
                    interaction.start_activity,
                    tool_name="worker\n\x1b[2J",
                )
                await interaction.flush_output_async()
                output.write.assert_called_with("Running worker␊␛[2J (+1 active)")
                await asyncio.to_thread(release_model, 1.5, None)
                await interaction.flush_output_async()
                output.write_raw.assert_called_once_with("Model finished in 1.50s\n")
                output.write.assert_called_with("Running worker␊␛[2J")

                output.write.reset_mock()
                output.enable_autowrap.reset_mock()
                with interaction.terminal_context():
                    release_reserved = interaction.start_activity(tool_name="reserved")
                    await asyncio.to_thread(release_reserved, 0.25, "failed")
                    await interaction.flush_output_async()
                    output.enable_autowrap.assert_not_called()
                    sys.stdout.write("Setup review\n")
                    assert await interaction.prompt_async("Proceed?") == "yes"
                    await interaction.flush_output_async()
                    output.write.assert_not_called()
                    assert output.write_raw.call_args_list == [
                        call("Model finished in 1.50s\n"),
                        call("Setup review\n"),
                    ]
                output.get_size.return_value = Size(rows=24, columns=9)
                await interaction.flush_output_async()
                output.write.assert_called_once_with("Working")
                output.erase_end_of_line.reset_mock()
                output.write.reset_mock()
            release_tool(2.0, None)
            await deliver_callbacks()

    asyncio.run(conversation())

    output.erase_end_of_line.assert_called_once()
    output.write.assert_not_called()
    assert output.write_raw.call_args_list == [
        call("Model finished in 1.50s\n"),
        call("Setup review\n"),
        call("reserved failed after 0.25s\n"),
    ]
    assert interaction.start_activity() is None


def test_terminal_handoff_holds_a_completion_already_queued_for_rendering(monkeypatch):
    """Keep a queued completion off the terminal until the outer reservation releases it."""
    output = Mock(spec=Output, stdout=StringIO())
    editor = Mock()
    editor.app.output = output
    interaction = ConsoleInteraction(session=editor, choices_session=Mock())
    waiting, render = asyncio.Event(), asyncio.Event()

    @asynccontextmanager
    async def wait_for_terminal():
        """Keep the queued completion pending until the terminal is reserved."""
        waiting.set()
        await render.wait()
        yield

    monkeypatch.setattr(console_module, "in_terminal", wait_for_terminal)

    async def conversation():
        """Resume the queued render while nested reservations still own the terminal."""
        with create_app_session(output=output):
            async with interaction.conversation_context_async():
                interaction.start_activity(tool_name="worker")(0.5, None)
                await waiting.wait()
                with interaction.terminal_context():
                    with interaction.terminal_context():
                        render.set()
                        await interaction.flush_output_async()
                    await interaction.flush_output_async()
                    output.write_raw.assert_not_called()
                    output.enable_autowrap.assert_not_called()

    asyncio.run(conversation())

    output.write_raw.assert_called_once_with("worker finished in 0.50s\n")


def test_activity_invalidates_the_chat_editor_without_entering_the_submitted_prompt():
    """Remove the live label from the editor and print the completion above it."""
    output = Mock(spec=Output)
    output.stdout = Mock(isatty=Mock(return_value=True))
    output.get_size.return_value = Size(rows=24, columns=80)
    editor = Mock()
    editor.app.is_done = False
    editor.app.output = output
    interaction = ConsoleInteraction(session=editor, choices_session=Mock())

    async def read(message, **_kwargs):
        """Observe the dynamic leading line before and after the editor completes."""
        assert message() == "\nYou: "
        release = interaction.start_activity()
        await interaction.flush_output_async()
        editor.app.invalidate.assert_called_once_with()
        assert message() == [("fg:ansicyan", "Waiting for model"), ("", "\nYou: ")]
        release(2.25, "interrupted")
        await interaction.flush_output_async()
        assert message() == "\nYou: "
        editor.app.is_done = True
        assert message() == "\nYou: "
        return "message"

    editor.prompt_async = AsyncMock(side_effect=read)

    async def conversation():
        """Host the ordinary prompt under the active terminal owner."""
        with create_app_session(output=output):
            async with interaction.conversation_context_async():
                return await interaction.prompt_async()

    assert asyncio.run(conversation()) == "message"
    output.write.assert_not_called()
    output.write_raw.assert_called_once_with("Model interrupted after 2.25s\n")


@pytest.mark.parametrize("flush_partial", [False, True])
def test_completion_is_printed_on_its_own_line_even_without_a_live_frame(flush_partial):
    """Preserve one safe completion per operation, including at the conversation boundary."""
    output = Mock(spec=Output)
    output.stdout = Mock(isatty=Mock(return_value=True))
    output.get_size.return_value = Size(rows=24, columns=1)
    editor = Mock()
    editor.app.output = output
    interaction = ConsoleInteraction(session=editor, choices_session=Mock())

    async def conversation():
        """Post a completion during ordinary output just before releasing the terminal."""
        with create_app_session(output=output):
            async with interaction.conversation_context_async():
                complete = interaction.start_activity(tool_name="quick")
                sys.stdout.write("Partial output")
                if flush_partial:
                    await interaction.flush_output_async()
                complete(0.01, "failed\n\x1b[2J")
                complete(9.99, None)

    asyncio.run(conversation())
    output.write.assert_not_called()
    assert "".join(args[0] for args, _ in output.write_raw.call_args_list) == (
        "Partial output\nquick failed␊␛[2J after 0.01s\n"
    )


def test_late_activity_from_a_previous_conversation_cannot_reach_the_next_editor():
    """Keep delayed work with the terminal owner that admitted it."""
    output = Mock(spec=Output)
    output.stdout = Mock(isatty=Mock(return_value=True))
    output.get_size.return_value = Size(rows=24, columns=100)
    editor = Mock()
    editor.app.output = output
    interaction = ConsoleInteraction(session=editor, choices_session=Mock())
    allow_late_start = asyncio.Event()

    async def delayed_activity():
        """Report activity after the terminal has moved to the next conversation."""
        await allow_late_start.wait()
        return interaction.start_activity(tool_name="previous")

    async def conversations():
        """Reuse the console while work from its first owner is outstanding."""
        with create_app_session(output=output):
            async with interaction.conversation_context_async():
                previous = asyncio.create_task(delayed_activity())
            async with interaction.conversation_context_async():
                allow_late_start.set()
                late = await previous
                release = interaction.start_activity(tool_name="current")
                await interaction.flush_output_async()
                assert output.write.call_args_list == [call("Running current")]
                assert late is None
                release(0.5, None)

    asyncio.run(conversations())
    output.write_raw.assert_called_once_with("current finished in 0.50s\n")


@pytest.mark.parametrize("stream_kind", ["absent", "redirected", "closed", "plain"])
def test_conversation_prints_only_completion_without_cursor_control(stream_kind):
    """Keep transient labels out of plain output while preserving completion status."""
    output = Mock(spec=PlainTextOutput if stream_kind == "plain" else Output)
    stream = None if stream_kind == "absent" else StringIO()
    if stream_kind == "closed":
        stream.close()
    elif stream_kind == "plain":
        stream.isatty = lambda: True
    output.stdout = stream
    editor = Mock()
    editor.app.output = output
    interaction = ConsoleInteraction(session=editor, choices_session=Mock())

    async def conversation():
        """Attempt to start an indicator inside a redirected conversation."""
        with create_app_session(output=output):
            async with interaction.conversation_context_async():
                assert sys.stdout.isatty() is (stream_kind == "plain")
                complete = interaction.start_activity(tool_name="worker")
                await interaction.flush_output_async()
                output.write_raw.assert_not_called()
                complete(3.0, None)

    asyncio.run(conversation())

    output.write.assert_not_called()
    output.cursor_backward.assert_not_called()
    output.write_raw.assert_called_once_with("worker finished in 3.00s\n")


def test_activity_uses_the_editor_terminal_between_prompts_when_stdout_is_redirected():
    """Draw active work on the available terminal and persist completion in stdout."""
    output = Mock(spec=PlainTextOutput, stdout=StringIO())
    terminal = Mock(spec=Output)
    terminal.stdout = Mock(isatty=Mock(return_value=True))
    terminal.get_size.return_value = Size(rows=24, columns=100)
    editor = Mock()
    editor.app.output = terminal
    interaction = ConsoleInteraction(session=editor, choices_session=Mock())

    async def conversation():
        """Run work between editor sessions with a separate durable output stream."""
        with create_app_session(output=output):
            async with interaction.conversation_context_async():
                complete = interaction.start_activity(tool_name="worker")
                await interaction.flush_output_async()
                terminal.write.assert_called_once_with("Running worker")
                output.write_raw.assert_not_called()
                complete(3.0, None)

    asyncio.run(conversation())

    terminal.erase_end_of_line.assert_called_once_with()
    terminal.write_raw.assert_not_called()
    output.write_raw.assert_called_once_with("worker finished in 3.00s\n")


@pytest.mark.parametrize("when", ["draw", "erase"])
def test_activity_terminal_failure_preserves_redirected_completion(caplog, when):
    """Keep the transcript writable if cursor output fails during active work."""
    transcript = StringIO()
    terminal = Mock(spec=Output)
    terminal.stdout = Mock(isatty=Mock(return_value=True))
    terminal.get_size.return_value = Size(rows=24, columns=100)
    editor = Mock()
    editor.app.output = terminal
    interaction = ConsoleInteraction(session=editor, choices_session=Mock())
    if when == "draw":
        terminal.flush.side_effect = ValueError("private terminal detail")

    async def conversation():
        """Settle a tool after its optional terminal can no longer display activity."""
        with create_app_session(output=PlainTextOutput(transcript)):
            async with interaction.conversation_context_async():
                complete = interaction.start_activity(tool_name="worker")
                await interaction.flush_output_async()
                if when == "erase":
                    terminal.flush.side_effect = OSError("private terminal detail")
                complete(0.5, None)
                await interaction.flush_output_async()
                interaction.start_activity(tool_name="followup")(1.0, "failed")

    asyncio.run(conversation())

    assert transcript.getvalue() == "worker finished in 0.50s\nfollowup failed after 1.00s\n"
    assert [record.__dict__["error.type"] for record in caplog.records] == [
        "interaction.activity_terminal_unavailable",
    ]
    assert "private terminal detail" not in caplog.text


@pytest.fixture
def secret_editor(monkeypatch):
    """Observe the private prompt session separately from both caller-owned editors."""
    editor = Mock()

    def create(**options):
        """Keep the supplied input and history while checking the output boundary."""
        assert isinstance(options["output"], DummyOutput)
        assert isinstance(options["history"], DummyHistory)
        editor.history = editor.default_buffer.history = options["history"]
        editor.input = options["input"]
        editor.input.raw_mode = Mock(return_value=nullcontext())
        return editor

    monkeypatch.setattr(console_module, "PromptSession", create)
    return editor


@pytest.mark.parametrize("tty", [False, True])
@pytest.mark.parametrize("secret", [False, True])
def test_conversation_publishes_worker_and_console_output_before_reading_input(
    tty,
    secret,
    secret_editor,
    monkeypatch,
):
    """Drain output before a review and keep completions off screen during masked input."""
    rendered = StringIO()
    output = Mock(spec=Output)
    output.stdout = Mock(isatty=Mock(return_value=True)) if tty else None
    output.encoding.return_value = "utf-8"
    output.fileno.return_value = 42
    output.write_raw.side_effect = rendered.write
    session = Mock()
    console = Console(width=100, force_terminal=False)
    interaction = ConsoleInteraction(console=console, session=session, choices_session=session)
    stdout, stderr = sys.stdout, sys.stderr

    async def read(message, **_options):
        """Accept only after the terminal already contains the full review."""
        assert message == ("Proceed? " if secret else "Proceed? [(N) Deny, (Y) Allow] ")
        choices = "(N) Deny\n(Y) Allow\n" if secret else ""
        review_output = f"Worker output\n\n[TOOL CALL]: example()\nReview context\n{choices}"
        assert rendered.getvalue() == review_output
        complete = interaction.start_activity(tool_name="other")
        complete(0.5, None)
        if secret:
            await deliver_callbacks()
            assert rendered.getvalue() == review_output
        else:
            await interaction.flush_output_async()
            assert rendered.getvalue() == review_output + "other finished in 0.50s\n"
        return "n"

    async def conversation():
        """Present a scoped review while worker and console output share the terminal."""
        rendering, release = asyncio.Event(), asyncio.Event()

        @asynccontextmanager
        async def hold_terminal():
            """Model an editor that has yet to yield the terminal for pending output."""
            rendering.set()
            await release.wait()
            yield

        monkeypatch.setattr(console_module, "in_terminal", hold_terminal)
        reader = secret_editor if secret else session
        reader.prompt_async = AsyncMock(side_effect=read)
        with create_app_session(output=output):
            async with interaction.conversation_context_async():
                assert sys.stdout.fileno() == 42
                assert sys.stdout.isatty() is tty
                assert sys.stdout.encoding == "utf-8"
                assert sys.stdout.errors == "strict"
                await asyncio.to_thread(sys.stderr.write, "Worker ")
                await deliver_callbacks()
                assert not rendering.is_set()
                await asyncio.to_thread(print, "output", file=sys.stderr, flush=True)
                await rendering.wait()
                interaction.tool_call("example", "{}")
                with interaction.prompt_context("Review context"):
                    review = asyncio.create_task(
                        interaction.prompt_async(
                            "Proceed?",
                            choices={"deny": "Deny", "allow": "Allow"},
                            index={"deny": "N", "allow": "Y"},
                            secret=secret,
                        ),
                    )
                    try:
                        await deliver_callbacks()
                        await deliver_callbacks()
                        reader.prompt_async.assert_not_awaited()
                    finally:
                        release.set()
                        result = await review
                assert result == "deny"
                sys.stdout.write("Finishing")
                raise LookupError("conversation failed")

    with pytest.raises(LookupError, match="conversation failed"):
        asyncio.run(conversation())

    assert rendered.getvalue().endswith("other finished in 0.50s\nFinishing")
    assert (sys.stdout, sys.stderr) == (stdout, stderr)


@pytest.mark.parametrize(
    ("body_fails", "render_fails"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_conversation_exit_settles_its_terminal_output_before_propagating_cancellation(
    monkeypatch,
    body_fails,
    render_fails,
):
    """Cancellation waits for terminal cleanup and preserves the first failure."""
    rendered = StringIO()
    output = Mock(spec=Output)
    output.write_raw.side_effect = rendered.write
    if render_fails:
        output.flush.side_effect = BrokenPipeError("terminal closed")
    interaction = ConsoleInteraction()

    async def scenario():
        """Cancel the conversation while its exit is waiting for output."""
        rendering, closing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

        @asynccontextmanager
        async def hold_terminal():
            """Keep the queued terminal render busy until the scenario releases it."""
            rendering.set()
            await release.wait()
            yield

        async def conversation():
            """Queue output then leave the conversation while it is still pending."""
            async with interaction.conversation_context_async():
                print("Finishing", flush=True)
                await rendering.wait()
                closing.set()
                if body_fails:
                    raise LookupError("conversation failed")

        monkeypatch.setattr(console_module, "in_terminal", hold_terminal)
        with create_app_session(output=output):
            task = asyncio.create_task(conversation())
            try:
                await closing.wait()
                task.cancel()
                await deliver_callbacks()
                assert not task.done()
                task.cancel()
                await deliver_callbacks()
                assert not task.done()
            finally:
                release.set()
                expected = LookupError if body_fails else asyncio.CancelledError
                with pytest.raises(expected) as caught:
                    await task

        assert rendered.getvalue() == "Finishing\n"
        expected_notes = (
            ["Terminal output also failed with BrokenPipeError."] if render_fails else []
        )
        assert getattr(caught.value, "__notes__", []) == expected_notes

    asyncio.run(scenario())


@pytest.mark.parametrize("stage", ["body", "render", "exit"])
def test_conversation_exit_reports_terminal_failures_without_replacing_the_primary(stage):
    """Terminal cleanup preserves a primary failure and reports each output error once."""
    output = Mock(spec=Output)
    output.flush.side_effect = BrokenPipeError("terminal closed")
    interaction = ConsoleInteraction()

    async def conversation():
        """Raise the conversation error with terminal output queued for cleanup."""
        with create_app_session(output=output):
            async with interaction.conversation_context_async():
                print("Finishing", flush=True)
                if stage == "body":
                    raise LookupError("conversation failed")
                if stage == "render":
                    await interaction.flush_output_async()

    failure = (
        (LookupError, "conversation failed")
        if stage == "body"
        else (
            BrokenPipeError,
            "terminal closed",
        )
    )
    with pytest.raises(failure[0], match=failure[1]) as caught:
        asyncio.run(conversation())

    expected_notes = (
        ["Terminal output also failed with BrokenPipeError."] if stage == "body" else []
    )
    assert getattr(caught.value, "__notes__", []) == expected_notes


def test_replacing_input_history_updates_only_the_primary_prompt_session():
    """The primary buffer receives the replacement and choice history stays independent."""
    session, choices = Mock(), Mock()
    choice_history = choices.history = choices.default_buffer.history = object()
    interaction = ConsoleInteraction(session=session, choices_session=choices)

    interaction.replace_input_history(("Older prompt", "Newer prompt"))

    assert session.default_buffer.history is session.history
    assert list(session.history.load_history_strings()) == ["Newer prompt", "Older prompt"]
    assert choices.history is choices.default_buffer.history is choice_history


async def submit_history_entry(interaction, session, text=None, *, previous=0, **kwargs):
    """Expose the native prompt's selected entry and accepted text to the console adapter."""
    buffer = session.default_buffer

    async def submit(*_args, **_kwargs):
        """Emulate history loading and a validated submission at the native boundary."""
        entries = [entry async for entry in buffer.history.load()]
        buffer.working_index = len(entries) - previous
        buffer.text = entries[previous - 1] if text is None else text
        if buffer.history.get_strings()[-1:] != [buffer.text]:
            buffer.history.append_string(buffer.text)
        return buffer.text

    session.prompt_async = AsyncMock(side_effect=submit)
    return await interaction.prompt_async(**kwargs)


def test_restored_history_distinguishes_literal_messages_from_identical_commands(monkeypatch):
    """A command and a literal copy retain their separate behavior in the history."""
    session = Mock()
    session.history = session.default_buffer.history = InMemoryHistory()
    monkeypatch.setattr(console_module, "PromptSession", Mock(side_effect=[session, Mock()]))
    interaction = ConsoleInteraction()
    interaction.replace_input_history(("/help",), is_user_command=CommandManager().is_user_command)
    submit = partial(submit_history_entry, interaction, session)

    async def scenario():
        """Edit a literal command and then enter identical text in a fresh draft."""
        message = await submit("/help details", previous=1)
        assert type(message) is SteeringMessage
        assert message == "/help details"
        assert type(interaction.current_input()) is SteeringMessage

        assert type(await submit("/help details")) is str
        assert type(await submit(previous=1)) is str
        assert type(await submit(previous=2)) is SteeringMessage
        assert type(await submit("/quit", previous=1)) is str

    asyncio.run(scenario())


@pytest.mark.parametrize("editing", [False, True])
def test_managed_history_preserves_a_literal_quit_word_when_resuming_its_draft(
    monkeypatch,
    editing,
):
    """A suspended literal draft can reopen without enabling its exit shortcut."""
    session = Mock()
    session.history = session.default_buffer.history = InMemoryHistory()
    monkeypatch.setattr(console_module, "PromptSession", Mock(side_effect=[session, Mock()]))
    interaction = ConsoleInteraction()
    interaction.replace_input_history(("q",))

    async def scenario():
        """Carry a literal draft through a new editor and still accept a typed exit."""
        literal = await submit_history_entry(interaction, session, previous=1)
        assert type(literal) is SteeringMessage
        assert literal == "q"
        initial = EditDraft(literal) if editing else literal
        reopened = await submit_history_entry(interaction, session, "Q", initial=initial)
        assert type(reopened) is SteeringMessage
        assert reopened == "Q"
        assert await submit_history_entry(interaction, session, "q") is False

    asyncio.run(scenario())


def test_restored_history_keeps_commands_local_and_forwards_messages():
    """The supplied history records new messages and live commands stay in the editor."""
    session = Mock()
    history = InMemoryHistory(["Old entry", "/help"])
    session.history = session.default_buffer.history = history
    interaction = ConsoleInteraction(session=session)
    interaction.replace_input_history((), is_user_command=CommandManager().is_user_command)
    submit = partial(submit_history_entry, interaction, session)

    async def scenario():
        """Open an editor and verify that commands survive only within its conversation."""
        assert await submit("/help") == "/help"
        assert [entry async for entry in session.history.load()] == ["/help"]
        interaction.replace_input_history(("Saved entry",))
        assert [entry async for entry in session.history.load()] == ["Saved entry"]
        assert await submit("New message") == "New message"
        assert await submit("  /help") == "/help"
        assert await submit(previous=1) == "/help"

        interaction.replace_input_history(())
        assert [entry async for entry in session.history.load()] == []
        assert await submit("/help") == "/help"

    asyncio.run(scenario())

    assert list(history.load_history_strings()) == ["New message", "/help", "Old entry"]


@pytest.mark.parametrize(
    ("text", "options", "result", "recorded"),
    [
        ("  CANCEL  ", {"exit_commands": ("Cancel",)}, False, []),
        ("q", {"exit_commands": None}, "q", ["q"]),
        ("/tmp/report.md", {"message": "Export path"}, "/tmp/report.md", ["/tmp/report.md"]),
    ],
)
def test_restored_history_respects_the_current_prompts_command_syntax(
    text,
    options,
    result,
    recorded,
):
    """Record responses according to the current prompt's exit terms and purpose."""
    history = InMemoryHistory()
    session = Mock()
    session.history = session.default_buffer.history = history
    interaction = ConsoleInteraction(session=session)
    interaction.replace_input_history((), is_user_command=CommandManager().is_user_command)

    assert asyncio.run(submit_history_entry(interaction, session, text, **options)) == result
    assert list(history.load_history_strings()) == recorded


@pytest.mark.parametrize("entries", [[], ["Existing input"], ["Filtered input"]])
def test_restored_history_does_not_keep_entries_declined_by_the_backend(entries):
    """A caller's filter controls whether typed input can be recalled after restoration."""
    session = Mock()
    history = InMemoryHistory(entries)
    history.append_string = Mock()
    session.history = session.default_buffer.history = history
    interaction = ConsoleInteraction(session=session)
    interaction.replace_input_history(("Saved text",))

    async def scenario():
        """Accept a draft while the caller's history backend declines to store it."""
        assert [entry async for entry in history.load()] == entries[::-1]
        assert (
            await submit_history_entry(interaction, session, "Filtered input") == "Filtered input"
        )
        assert await submit_history_entry(interaction, session, previous=1) == "Saved text"

    asyncio.run(scenario())

    history.append_string.assert_called_once_with("Filtered input")
    assert history.get_strings() == entries


def test_restoring_history_respects_a_supplied_history_opt_out():
    """History can stay disabled while a literal pending draft is edited."""
    session = Mock()
    history = DummyHistory()
    session.history = session.default_buffer.history = history
    interaction = ConsoleInteraction(session=session)

    interaction.replace_input_history(("Saved text",))

    async def scenario():
        """Keep literal input distinct from exit terms even with no recall entries."""
        assert [entry async for entry in session.history.load()] == []
        value = await submit_history_entry(interaction, session, "q", initial=SteeringMessage("q"))
        assert isinstance(value, SteeringMessage)
        assert session.history.get_strings() == []

    asyncio.run(scenario())
    assert history.get_strings() == []


@pytest.mark.parametrize("is_terminal", [False, True])
def test_console_fresh_host_approval_requires_terminal_input(monkeypatch, is_terminal):
    """Console host approval requires the choice session's input to be a terminal."""
    choices = Mock()
    choices.input.fileno.return_value = 123
    check = Mock(return_value=is_terminal)
    monkeypatch.setattr(os, "isatty", check)
    assert (
        ConsoleInteraction(session=Mock(), choices_session=choices).supports_fresh_host_approval
        is is_terminal
    )
    check.assert_called_once_with(123)


@pytest.mark.parametrize("error", [AttributeError, OSError, TypeError, ValueError])
def test_console_fresh_host_approval_rejects_unavailable_input(error):
    """An unavailable or non-file input cannot qualify as an interactive terminal."""
    choices = Mock()
    choices.input.fileno.side_effect = error("unavailable")
    assert not ConsoleInteraction(
        session=Mock(),
        choices_session=choices,
    ).supports_fresh_host_approval


def test_primary_editor_text_can_be_read_and_replaced():
    """The async editor adapter exposes its live primary prompt buffer."""
    session = Mock()
    session.default_buffer.text = "unfinished draft"
    interaction = ConsoleInteraction(session=session)

    assert interaction.current_input() == "unfinished draft"

    interaction.set_current_input("")

    assert session.default_buffer.text == ""


def trimmed_rendered_lines(output: str) -> list[str]:
    """Return terminal lines without renderer-added right padding."""
    return [line.rstrip() for line in output.splitlines()]


def test_prompt_reads_a_trimmed_message_with_a_custom_prompt():
    """Input forwards its prompt message and strips the terminal response."""
    session = Mock()
    session.prompt.return_value = "  answer  \n"

    assert ConsoleInteraction(session=session).prompt(message="Question:") == "answer"
    session.prompt.assert_called_once()
    assert session.prompt.call_args.args == ("Question: ",)


def test_prompt_forwards_an_explicit_completer_to_the_prompt_session():
    """Terminal input forwards the caller's capability manager unchanged."""
    session = Mock()
    session.prompt.return_value = "answer"
    completer = DummyCompleter()

    ConsoleInteraction(session=session).prompt(completer=completer)

    assert session.prompt.call_args.kwargs["completer"] is completer
    assert session.prompt.call_args.kwargs["complete_in_thread"] is True


def test_prompt_masks_sensitive_input(secret_editor):
    """Sensitive prompts use a silent editor without touching native history."""
    session = Mock()
    history = InMemoryHistory(["Previous input"])
    session.history = session.default_buffer.history = history

    def read_secret(*_args, **_kwargs):
        """Observe the prompt's history policy while it reads sensitive input."""
        assert isinstance(secret_editor.default_buffer.history, DummyHistory)
        assert session.history is session.default_buffer.history is history
        return "secret"

    secret_editor.prompt.side_effect = read_secret
    interaction = ConsoleInteraction(session=session, choices_session=session)
    assert interaction.prompt("API key:", secret=True) == "secret"
    assert secret_editor.input is session.input
    assert secret_editor.prompt.call_args.kwargs["is_password"] is True
    assert session.history is session.default_buffer.history is history
    session.prompt.assert_not_called()
    secret_editor.default_buffer.reset.assert_called_once_with()
    assert session.output.write.call_args_list == [call("API key: "), call("\r\n")]


@pytest.mark.parametrize("echo", [False, True])
def test_secret_prompt_requires_disabled_terminal_echo(monkeypatch, secret_editor, echo):
    """Refuse an echoing TTY before displaying the question or consuming any secret."""
    session = Mock()
    stream = Mock(encoding="utf-8")
    stream.fileno.return_value = 42
    session.input = Vt100Input(stream)
    interaction = ConsoleInteraction(session=session, choices_session=session)
    monkeypatch.setattr(os, "isatty", lambda fd: fd == 42)
    monkeypatch.setattr(termios, "tcflush", Mock())
    monkeypatch.setattr(termios, "tcgetattr", lambda fd: [0, 0, 0, termios.ECHO if echo else 0])
    if echo:
        with pytest.raises(termios.error, match="Cannot disable terminal echo"):
            interaction.prompt("Key:", secret=True)
        session.output.write.assert_not_called()
        secret_editor.prompt.assert_not_called()
    else:
        secret_editor.prompt.side_effect = KeyboardInterrupt
        assert interaction.prompt("Key:", secret=True) is False
        secret_editor.default_buffer.reset.assert_called_once_with()
    assert secret_editor.input is not session.input
    assert secret_editor.input.stdin is stream
    assert termios.tcflush.call_args_list == [call(42, termios.TCIFLUSH)] * 2


def test_secret_prompt_preserves_the_pipe_input_contract(secret_editor):
    """Programmatic pipe input keeps its typeahead and raw-mode behavior."""
    with create_pipe_input() as pipe:
        session = Mock(input=pipe)
        secret_editor.prompt.return_value = "secret"
        assert (
            ConsoleInteraction(session=session, choices_session=session).prompt("Key:", secret=True)
            == "secret"
        )
        assert secret_editor.input is pipe


@pytest.mark.parametrize(
    "mode",
    ["compact", "shorter", "narrow", "too_narrow", "full", "redirected", "dumb"],
)
def test_prompt_displays_shortcuts_or_full_choices(capsys, monkeypatch, mode):
    """Keep labels visible when full choices are requested or cursor control is unavailable."""
    session = Mock()
    session.prompt.return_value = "2"
    monkeypatch.setenv("TERM", "dumb" if mode == "dumb" else "xterm-256color")
    if mode == "redirected":
        session.app.output = PlainTextOutput(StringIO())
    options = {"compact_choices": False} if mode == "full" else {}
    width = {"shorter": 47, "narrow": 32, "too_narrow": 20}.get(mode, 80)

    result = ConsoleInteraction(
        console=Console(width=width),
        choices_session=session,
        **options,
    ).prompt(
        "Select a choice:",
        choices={"first": "First choice", "second": "Second choice"},
    )

    assert result == "second"
    message = session.prompt.call_args.args[0]
    output = capsys.readouterr().out.splitlines()
    if mode == "compact":
        assert message == "Select a choice: [(1) First choice, (2) Second choice] "
        assert output == []
    elif mode == "shorter":
        assert message == "Select a choice: [1 First…, 2 Second…] "
        assert output == []
        completions = session.prompt.call_args.kwargs["completer"].get_completions(
            Document("Second"),
            CompleteEvent(),
        )
        assert [item.display_text for item in completions] == ["(2) Second choice"]
    elif mode == "narrow":
        assert message == "Select a choice: [1, 2] "
        assert output == []
    else:
        assert message == "Select a choice: "
        assert output == ["(1) First choice", "(2) Second choice"]
    assert "complete_while_typing" not in session.prompt.call_args.kwargs


@pytest.mark.parametrize("compact", [False, True])
def test_choice_abbreviations_only_change_the_question_line(capsys, compact):
    """Keep full approval labels for selection and autocomplete even when compact labels fit."""
    session = Mock()
    session.prompt_async = AsyncMock(return_value="Session")
    choices = deepcopy(
        {
            "deny": "Deny",
            "once": ChoiceLabel("Allow once", "Once"),
            "session": ChoiceLabel("Allow for this session", "Session"),
            "workspace": ChoiceLabel("Allow in this workspace", "Workspace"),
            "user": ChoiceLabel("Allow for this user", "User"),
            "details": ChoiceLabel("Show full scope", "Full"),
        },
    )
    interaction = ConsoleInteraction(
        choices_session=session,
        compact_choices=compact,
        console=Console(width=80),
    )

    result = asyncio.run(
        interaction.prompt_choice_or_message_async(
            "Allow this command?",
            choices=choices,
            index=("N", "Y", "S", "W", "U", "F"),
        ),
    )

    assert isinstance(result, SteeringMessage)
    assert result == "Session"
    message = session.prompt_async.call_args.args[0]
    full_rows = capsys.readouterr().out
    if compact:
        assert (
            message
            == "Allow this command? [N Deny, Y Once, S Session, W Workspace, U User, F Full] "
        )
        assert not full_rows
    else:
        assert message == "Allow this command? "
        assert "(S) Allow for this session\n" in full_rows
    completer = session.prompt_async.call_args.kwargs["completer"]
    (completion,) = completer.get_completions(Document("session"), CompleteEvent())
    assert completion.display_text == "(S) Allow for this session"


@pytest.mark.parametrize("compact", [False, True])
def test_prompt_displays_large_numbered_choice_catalogs(capsys, compact):
    """Use a bounded range for compact numbered catalogs and columns in full mode."""
    session = Mock()
    session.prompt.return_value = "10"
    choices = [f"Choice {index}" for index in range(1, constants.COLUMNS_THRESHOLD + 2)]

    interaction = ConsoleInteraction(
        console=Console(width=80),
        choices_session=session,
        compact_choices=compact,
    )
    assert interaction.prompt(
        choices=choices,
    ) == ("Choice 10")

    output = capsys.readouterr().out
    if compact:
        assert session.prompt.call_args.args[0] == "\nYou: [1–10] "
        assert output == ""
    else:
        assert "(1) Choice 1" in output
    assert len(output.splitlines()) < len(choices)


@pytest.mark.parametrize("with_choices", [False, True])
def test_prompt_displays_its_introduction_before_requesting_input(with_choices):
    """A described prompt publishes literal context and reuses the visible choice labels."""
    session = Mock()
    session.prompt.return_value = "y" if with_choices else "message"
    history = InMemoryHistory()
    session.history = session.default_buffer.history = history
    output = StringIO()
    interaction = ConsoleInteraction(
        console=Console(file=output, width=80, force_terminal=False),
        session=Mock(),
        choices_session=session,
    )
    labels = {"allow": "Allow", "deny": "Deny\x07 [red]:warning:[/red]"} if with_choices else None
    expected_denial = "(N) Deny␇ [red]:warning:[/red]"

    def answer(message, **options):
        """Check the prelude is already visible when the editor starts."""
        summary = f" [(Y) Allow, {expected_denial}]" if with_choices else ""
        assert message == f"Continue␇?{summary} "
        assert output.getvalue() == "Review␇ :warning: context\n"
        if with_choices:
            (denial,) = options["completer"].get_completions(
                Document("De"),
                CompleteEvent(completion_requested=True),
            )
            assert denial.display_text == expected_denial
        else:
            assert isinstance(session.default_buffer.history, DummyHistory)
        return "y" if with_choices else "message"

    session.prompt.side_effect = answer
    with interaction.prompt_context("Review\x07 :warning: context"):
        result = interaction.prompt(
            "Continue\x07?",
            choices=labels,
            index={"allow": "Y", "deny": "N"} if with_choices else None,
        )
    assert result == ("allow" if with_choices else "message")
    assert session.default_buffer.history is history


def test_prompt_confirms_a_single_choice_without_opening_an_input_session(monkeypatch, capsys):
    """A described singleton shows its literal label before asking for confirmation."""
    session = Mock()
    confirm = Mock(return_value=True)
    monkeypatch.setattr(ConsoleInteraction, "confirm", confirm)

    interaction = ConsoleInteraction(choices_session=session)
    with interaction.prompt_context("Selection context"):
        assert interaction.prompt(choices={"model-id": "Model :warning:\x07"}) == "model-id"
    confirm.assert_called_once_with("Use 'Model :warning:\x07'?", default=False)
    session.prompt.assert_not_called()
    assert (
        capsys.readouterr().out
        == "Selection context\n\nOnly one choice available: Model :warning:␇\n"
    )


def test_prompt_returns_false_when_its_single_choice_is_declined(monkeypatch):
    """Declining a singleton catalog has the same outcome as leaving a choice prompt."""
    monkeypatch.setattr(ConsoleInteraction, "confirm", Mock(return_value=False))

    assert ConsoleInteraction().prompt(choices=["Only choice"]) is False


def test_prompt_returns_a_choice_value_entered_without_its_number():
    """Case-insensitive typed labels return their mapped values."""
    session = Mock()
    session.prompt.return_value = "SECOND CHOICE"

    assert (
        ConsoleInteraction(choices_session=session).prompt(
            choices={"first": "First choice", "second": "Second choice"},
        )
        == "second"
    )


def test_prompt_uses_explicit_indexes_instead_of_automatic_numbers(capsys):
    """Custom indexes are displayed and selected without accepting automatic numbers."""
    session = Mock()
    session.prompt.side_effect = ["2", "D", "approve"]

    assert (
        ConsoleInteraction(console=Console(width=80), choices_session=session).prompt(
            choices={"approve": "Approve", "deny": "Deny"},
            index={"approve": "a", "deny": "d"},
        )
        == "deny"
    )

    output = capsys.readouterr().out
    assert session.prompt.call_args.args[0] == "\nYou: [(a) Approve, (d) Deny] "
    assert "Warning: Select one of the listed choices by index or value." in output
    assert session.prompt.call_count == 2


def test_prompt_accepts_a_direct_label_with_explicit_indexes():
    """Custom indexes retain case-insensitive direct matching of displayed labels."""
    session = Mock()
    session.prompt.return_value = "approve"

    assert (
        ConsoleInteraction(choices_session=session).prompt(
            choices={"approve": "Approve", "deny": "Deny"},
            index={"approve": "a", "deny": "d"},
        )
        == "approve"
    )


def test_prompt_autocompletes_display_labels():
    """Choice completion searches label fragments and displays the associated index."""
    session = Mock()
    session.prompt.return_value = "First choice"

    ConsoleInteraction(choices_session=session).prompt(choices=["First choice", "Second choice"])

    completer = session.prompt.call_args.kwargs["completer"]
    completions = list(completer.get_completions(Document("ECOND"), CompleteEvent()))

    assert [(item.text, item.start_position, item.display_text) for item in completions] == [
        ("Second choice", -5, "(2) Second choice"),
    ]


def test_prompt_reprompts_until_a_choice_is_selected(capsys):
    """Choice prompts reject values outside the displayed catalog."""
    session = Mock()
    session.prompt.side_effect = ["0", "unknown", "first"]

    assert (
        ConsoleInteraction(choices_session=session).prompt(choices=["first", "second"]) == "first"
    )
    assert capsys.readouterr().out.endswith(
        "Warning: Select one of the listed choices by index or value.\n",
    )
    assert session.prompt.call_count == 3


@pytest.mark.parametrize(
    ("choices", "message"),
    [
        ([], "choices cannot be empty."),
        ([""], "choice names cannot be empty."),
        (["same", "SAME"], "choice names must be unique ignoring case."),
        (["1"], "choice names cannot conflict with selection indexes."),
    ],
)
def test_prompt_rejects_ambiguous_choices(choices, message):
    """Choice prompts reject catalog shapes that cannot be selected unambiguously."""
    with pytest.raises(ValueError, match=message):
        ConsoleInteraction().prompt(choices=choices)


@pytest.mark.parametrize(
    ("index", "message"),
    [
        ({"first": "a"}, "must map"),
        ({"first": "a", "second": "A"}, "unique ignoring case"),
        ({"first": "a", "second": "q"}, "exit commands"),
        ({"first": "a", "second": " second "}, "without surrounding whitespace"),
        ({"first": "a", "second": 2}, "non-empty strings"),
    ],
)
def test_prompt_rejects_invalid_explicit_indexes(index, message):
    """Explicit indexes must cover choices uniquely and remain typeable."""
    with pytest.raises(ValueError, match=message):
        ConsoleInteraction().prompt(choices=["first", "second"], index=index)


def test_prompt_accepts_an_iterable_of_explicit_indexes():
    """Index iterables select choices in their corresponding catalog order."""
    session = Mock()
    session.prompt.return_value = "B"

    assert (
        ConsoleInteraction(choices_session=session).prompt(
            choices=["first", "second"],
            index=["a", "b"],
        )
        == "second"
    )


@pytest.mark.parametrize("custom_bindings", [False, True])
def test_prompt_highlights_exact_indexes_only_in_its_active_editor(custom_bindings):
    """The full menu preserves the shortcut and scopes keyboard navigation to the choice editor."""
    session = Mock()
    original_bindings = KeyBindings() if custom_bindings else None
    session.key_bindings = original_bindings
    buffer = session.default_buffer = Buffer()
    session.app.current_buffer = buffer
    session.app.is_done = False
    event = session.app.before_render

    def enter_index(*_args, completer, **_options):
        """Navigate the menu from a case-insensitive index with the caret inside the text."""
        (highlight,) = event.add_handler.call_args.args
        (up,) = session.key_bindings.get_bindings_for_keys((Keys.Up,))
        (down,) = session.key_bindings.get_bindings_for_keys((Keys.Down,))
        (tab,) = session.key_bindings.get_bindings_for_keys((Keys.Tab,))
        buffer.document = Document("allow")
        highlight(session.app)
        assert buffer.complete_state is None
        assert not down.filter()

        buffer.document = Document(" Y ", cursor_position=1)
        assert list(completer.get_completions(buffer.document, CompleteEvent())) == []
        highlight(SimpleNamespace(is_done=True, current_buffer=buffer))
        session.app.current_buffer = Buffer()
        highlight(session.app)
        assert buffer.complete_state is None
        assert not down.filter()
        session.app.current_buffer = buffer

        highlight(session.app)
        menu = buffer.complete_state
        assert [row.display_text for row in menu.completions] == ["(N) Deny", "(Y) Allow once"]
        assert menu.complete_index == 1
        assert buffer.text == " Y "
        assert buffer.cursor_position == 1

        assert down.filter()
        down.handler(SimpleNamespace(arg=1, key_sequence=[KeyPress(Keys.Down)]))
        assert tab.filter()
        tab.handler(SimpleNamespace())
        highlight(session.app)
        assert menu.complete_index == 0
        assert buffer.text == "N"

        assert up.filter()
        up.handler(SimpleNamespace(arg=1, key_sequence=[KeyPress(Keys.Up)]))
        assert menu.complete_index == 1
        assert buffer.text == " Y "

        buffer.document = Document("y")
        highlight(session.app)
        assert buffer.complete_state.complete_index == 1
        return buffer.text

    session.prompt.side_effect = enter_index
    assert (
        ConsoleInteraction(choices_session=session).prompt(
            choices={"deny": "Deny", "approve": "Allow once"},
            index=("N", "Y"),
        )
        == "approve"
    )
    assert event.remove_handler.call_args_list == list(reversed(event.add_handler.call_args_list))
    assert session.key_bindings is original_bindings


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(("reply", "expected"), [("yes", "only"), ("n", False), ("", False)])
def test_secret_single_choice_uses_silent_confirmation(
    secret_editor,
    asynchronous,
    reply,
    expected,
):
    """The one-choice shortcut must not fall back to an echoing confirmation reader."""
    session = Mock()
    interaction = ConsoleInteraction(session=session, choices_session=session)
    interaction.confirm = Mock(side_effect=AssertionError("Unmasked prompt"))
    interaction.confirm_async = AsyncMock(side_effect=AssertionError("Unmasked prompt"))
    if asynchronous:
        secret_editor.prompt_async = AsyncMock(side_effect=["invalid", reply])
        answer = asyncio.run(interaction.prompt_async(choices=["only"], secret=True))
    else:
        secret_editor.prompt.side_effect = ["invalid", reply]
        answer = interaction.prompt(choices=["only"], secret=True)
    assert answer == expected
    writes = [call("Use 'only'? [y/n] (n): "), call("\r\n")]
    assert session.output.write.call_args_list == writes * 2


def test_prompt_masks_choice_input_without_showing_its_selection(secret_editor):
    """Masked choice prompts accept their indexes and keep the selection out of the menu."""
    session = Mock()
    secret_editor.prompt.return_value = "y"

    assert (
        ConsoleInteraction(session=session, choices_session=session).prompt(
            choices={"deny": "Deny", "approve": "Allow once"},
            index=("n", "y"),
            secret=True,
        )
        == "approve"
    )
    options = secret_editor.prompt.call_args.kwargs
    assert options["is_password"] is True
    assert list(options["completer"].get_completions(Document("allow"), CompleteEvent())) == []
    session.app.before_render.add_handler.assert_not_called()


def test_prompt_fits_completion_space_to_the_visible_input_rows():
    """Resize the editor and erase its cancelled frame without changing the saved layout."""
    session = Mock()
    session.reserve_space_for_menu = 8
    session.app.erase_when_done = False
    session.app.output.get_size.side_effect = [
        SimpleNamespace(rows=6),
        SimpleNamespace(rows=1),
        SimpleNamespace(rows=30),
    ]
    observed = []

    def read(*_args, **_kwargs):
        """Redraw one question at each terminal height."""
        (layout,) = session.app.before_render.add_handler.call_args.args
        for future in (
            None,
            Mock(cancelled=Mock(return_value=False)),
            Mock(cancelled=Mock(return_value=True)),
        ):
            session.app.future = future
            layout(session.app)
            observed.append((session.reserve_space_for_menu, session.app.erase_when_done))
        return "response"

    session.prompt.side_effect = read

    assert ConsoleInteraction(session=session).prompt("Review\nProceed?") == "response"
    assert observed == [(5, False), (0, False), (8, True)]
    assert session.reserve_space_for_menu == 8
    assert session.app.erase_when_done is False


def test_prompt_rejects_an_explicit_index_without_choices():
    """Explicit indexes only make sense when a choice catalog is supplied."""
    with pytest.raises(ValueError, match="requires choices"):
        ConsoleInteraction().prompt(index={})


def test_prompt_rejects_a_label_that_conflicts_with_an_explicit_index():
    """Explicit selection indexes cannot be mistaken for displayed choice labels."""
    with pytest.raises(ValueError, match="selection indexes"):
        ConsoleInteraction().prompt(
            choices={"first": "A", "second": "Second"},
            index={"first": "a", "second": "d"},
        )


def test_prompt_rejects_a_custom_completer_when_it_manages_choices():
    """Choice prompts own completion so accepted input stays constrained to the catalog."""
    with pytest.raises(ValueError, match="choices cannot be combined"):
        ConsoleInteraction().prompt(choices=["first"], completer=DummyCompleter())


def test_columns_displays_unumbered_mapping_labels_without_exposing_keys(capsys):
    """Column display keeps mapping keys separate from their user-facing labels."""
    ConsoleInteraction(console=Console(width=80)).columns(
        {"internal-one": "First", "internal-two": "Second"},
    )

    output = capsys.readouterr().out
    assert "First" in output
    assert "Second" in output
    assert "internal-one" not in output


def test_list_displays_numbered_mapping_labels_without_exposing_keys(capsys):
    """List display keeps mapping keys separate from their numbered user-facing labels."""
    ConsoleInteraction(console=Console(width=80)).list(
        {"internal-one": "First", "internal-two": "Second"},
        marker="numbered",
    )

    assert capsys.readouterr().out.splitlines() == ["1. First", "2. Second"]


def test_list_displays_arbitrary_values_with_bullet_markers(capsys):
    """Bullet lists accept tool-shaped scalar values without choice validation."""
    ConsoleInteraction().list(["first", 2, True, None, "first"], marker="bullet")

    assert capsys.readouterr().out.splitlines() == [
        "• first",
        "• 2",
        "• True",
        "• None",
        "• first",
    ]


def test_list_rejects_an_unknown_marker():
    """List rendering rejects marker styles outside its public contract."""
    with pytest.raises(ValueError, match="marker must be plain, numbered, or bullet"):
        ConsoleInteraction().list(["first"], marker="unknown")  # type: ignore[arg-type]


def test_prompt_reprompts_for_blank_input(capsys):
    """Input warns and prompts again until the terminal provides a message."""
    session = Mock()
    session.prompt.side_effect = ["   ", "answer"]

    assert ConsoleInteraction(session=session).prompt() == "answer"
    assert capsys.readouterr().out == "Warning: Please enter a message!\n"
    assert session.prompt.call_count == 2


def test_prompt_returns_its_empty_input_default():
    """An empty input returns the caller-provided default without a retry."""
    session = Mock()
    session.prompt.return_value = "   "

    assert ConsoleInteraction(session=session).prompt(default="default") == "default"
    session.prompt.assert_called_once()


def test_prompt_returns_false_for_its_default_exit_command():
    """Input treats the default exit command as an exit request."""
    session = Mock()
    session.prompt.return_value = " Q "

    assert ConsoleInteraction(session=session).prompt() is False


@pytest.mark.parametrize(
    ("command", "exit_commands"),
    [
        (" QuIt ", ("EXIT", "QUIT")),
        ("EXIT", "exit"),
    ],
)
def test_prompt_returns_false_for_configured_exit_commands(command, exit_commands):
    """Configured strings and iterables match commands without case or surrounding whitespace."""
    session = Mock()
    session.prompt.return_value = command

    assert ConsoleInteraction(session=session).prompt(exit_commands=exit_commands) is False


@pytest.mark.parametrize("exit_commands", [None, "", ()])
def test_prompt_accepts_messages_when_exit_commands_are_disabled(exit_commands):
    """Absent or empty exit commands leave otherwise valid input available to callers."""
    session = Mock()
    session.prompt.return_value = "q"

    assert ConsoleInteraction(session=session).prompt(exit_commands=exit_commands) == "q"


@pytest.mark.parametrize("error", [KeyboardInterrupt, EOFError])
def test_prompt_returns_false_when_the_prompt_is_interrupted(error):
    """Input treats terminal interruption and end-of-file as exit requests."""
    session = Mock()
    session.prompt.side_effect = error

    assert ConsoleInteraction(session=session).prompt() is False


def test_prompt_async_forwards_native_async_input_options(secret_editor):
    """Async secret input keeps the caller’s completer away from the entered value."""
    session = Mock()
    secret_editor.prompt_async = AsyncMock(return_value="  answer  \n")
    completer = DummyCompleter()

    assert (
        asyncio.run(
            ConsoleInteraction(session=session, choices_session=session).prompt_async(
                "Question:",
                completer=completer,
                secret=True,
            ),
        )
        == "answer"
    )
    private = secret_editor.prompt_async.await_args.kwargs["completer"]
    assert isinstance(private, DummyCompleter) and private is not completer
    secret_editor.prompt_async.assert_awaited_once_with(
        "Question: ",
        completer=private,
        complete_in_thread=True,
        is_password=True,
        default="",
    )
    secret_editor.prompt.assert_not_called()
    session.prompt_async.assert_not_called()


def test_prompt_async_restores_initial_editor_text():
    """Restored draft text is passed to the native prompt as its initial buffer."""
    session = Mock()
    session.prompt_async = AsyncMock(return_value="unfinished draft")

    result = asyncio.run(
        ConsoleInteraction(session=session).prompt_async(
            "Question:",
            default="fallback",
            initial="unfinished draft",
        ),
    )

    assert result == "unfinished draft"
    session.prompt_async.assert_awaited_once_with(
        "Question: ",
        completer=None,
        complete_in_thread=True,
        is_password=False,
        default="unfinished draft",
    )


def test_choice_or_message_preserves_literal_input_after_a_draft_is_restored():
    """An internal choice value typed as text stays literal and out of choice history."""
    session = Mock()
    history = InMemoryHistory()
    session.history = session.default_buffer.history = history
    correction = "  approve  "

    async def read(_message, *, default, **_options):
        """Observe the restored draft in an editor with history disabled."""
        assert default == "Previous draft"
        assert isinstance(session.default_buffer.history, DummyHistory)
        return correction

    session.prompt_async = AsyncMock(side_effect=read)

    answer = asyncio.run(
        ConsoleInteraction(choices_session=session).prompt_choice_or_message_async(
            "Proceed?",
            choices={"deny": "Deny", "approve": "Allow once"},
            index=("N", "Y"),
            initial="Previous draft",
        ),
    )

    assert isinstance(answer, SteeringMessage)
    assert answer == correction
    assert session.default_buffer.history is history
    assert list(history.load_history_strings()) == []


@pytest.mark.parametrize(("error", "expected"), [(KeyboardInterrupt, ""), (EOFError, False)])
def test_edit_draft_handles_terminal_cancellation_without_exiting(error, expected):
    """Ctrl+C cancels the edit locally and end-of-file remains an exit request."""
    session = Mock()
    session.prompt_async = AsyncMock(side_effect=error)
    interaction = ConsoleInteraction(session=session)

    assert asyncio.run(interaction.prompt_async(initial=EditDraft("draft"))) == expected


def test_async_input_adapter_can_omit_editor_text_support():
    """Async input adapters without editable buffers report no current text by default."""
    assert AsyncInteractionInput.current_input(object()) is None


@pytest.mark.parametrize(
    ("answers", "options", "expected", "warnings"),
    [
        (["  ", "answer"], {}, "answer", ["Please enter a message!"]),
        ([""], {"default": False}, False, []),
        ([""], {"default": "default"}, "default", []),
        ([" Q "], {}, False, []),
        ([" EXIT "], {"exit_commands": "exit"}, False, []),
        ([" QUIT "], {"exit_commands": ("EXIT", "QUIT")}, False, []),
        (["q"], {"exit_commands": None}, "q", []),
        (["answer"], {"message": ""}, "answer", []),
        (["2"], {"choices": {"first": "First", "second": "Second"}}, "second", []),
        (["SECOND"], {"choices": {"first": "First", "second": "Second"}}, "second", []),
        (["B"], {"choices": ["first", "second"], "index": ["a", "b"]}, "second", []),
        (
            ["unknown", "first"],
            {"choices": ["first", "second"]},
            "first",
            ["Select one of the listed choices by index or value."],
        ),
    ],
)
def test_prompt_async_preserves_input_interpretation(
    answers,
    options,
    expected,
    warnings,
    monkeypatch,
):
    """Async reads retain choice constraints, retry warnings, defaults, and exit handling."""
    session = Mock()
    session.prompt_async = AsyncMock(side_effect=answers)
    warning = Mock()
    monkeypatch.setattr(ConsoleInteraction, "warning", warning)
    interaction = ConsoleInteraction(session=session, choices_session=session)

    assert asyncio.run(interaction.prompt_async(**options)) == expected
    assert session.prompt_async.await_count == len(answers)
    assert warning.call_args_list == [call(message) for message in warnings]
    session.prompt.assert_not_called()


@pytest.mark.parametrize("approved", [True, False])
def test_prompt_async_confirms_a_single_choice_asynchronously(approved, monkeypatch):
    """Singleton catalogs await explicit confirmation without opening a blocking prompt."""
    confirmation = AsyncMock(return_value=approved)
    monkeypatch.setattr(ConsoleInteraction, "confirm_async", confirmation)
    session = Mock()
    session.prompt_async = AsyncMock()
    interaction = ConsoleInteraction(choices_session=session)

    result = asyncio.run(interaction.prompt_async(choices={"id": "Only choice"}))

    assert result == ("id" if approved else False)
    confirmation.assert_awaited_once_with("Use 'Only choice'?", default=False)
    session.prompt_async.assert_not_awaited()
    session.prompt.assert_not_called()


@pytest.mark.parametrize("error", [KeyboardInterrupt, EOFError])
def test_prompt_async_returns_false_for_terminal_interruption(error):
    """Terminal interruption and end-of-file preserve the existing exit sentinel."""
    session = Mock()
    session.prompt_async = AsyncMock(side_effect=error)

    assert asyncio.run(ConsoleInteraction(session=session).prompt_async()) is False
    session.prompt.assert_not_called()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"index": {}}, "index requires choices"),
        ({"choices": []}, "choices cannot be empty"),
        ({"choices": ["first", "second"], "index": ["a", "q"]}, "exit commands"),
        ({"choices": ["only"], "completer": DummyCompleter()}, "choices cannot be combined"),
    ],
)
def test_prompt_async_rejects_invalid_choices_before_reading(options, message):
    """Async input uses the same unambiguous choice validation as synchronous input."""
    session = Mock()
    session.prompt_async = AsyncMock()

    with pytest.raises(ValueError, match=message):
        asyncio.run(
            ConsoleInteraction(session=session, choices_session=session).prompt_async(**options),
        )

    session.prompt_async.assert_not_awaited()
    session.prompt.assert_not_called()


def test_prompt_async_allows_output_and_can_be_cancelled_while_waiting(capsys):
    """Waiting for async input leaves output usable and propagates task cancellation."""
    session = Mock()
    interaction = ConsoleInteraction(session=session, markdown=False)

    async def scenario():
        """Suspend terminal input deterministically before cancellation."""
        waiting = asyncio.Event()

        async def read(*_args, **_kwargs):
            """Wait for cancellation at the native async input boundary."""
            waiting.set()
            await asyncio.Event().wait()

        session.prompt_async = AsyncMock(side_effect=read)
        task = asyncio.create_task(interaction.prompt_async())
        try:
            await waiting.wait()
            interaction.answer("Still working")
            assert not task.done()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    assert "Still working" in capsys.readouterr().out
    session.prompt.assert_not_called()


def test_user_message_has_a_console_presentation(capsys):
    """Completed user messages retain the interactive prompt label."""
    ConsoleInteraction().user("complete")

    assert capsys.readouterr().out == "\nYou: complete\n"


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("reasoning", ["", "Thinking...", "", "complete"]),
        ("answer", ["", "Answer:", "complete"]),
    ],
)
def test_model_output_has_a_console_presentation(capsys, method, expected):
    """The console renders completed model output beneath its section heading."""
    getattr(ConsoleInteraction(markdown=True), method)("**complete**")

    output = capsys.readouterr().out
    assert trimmed_rendered_lines(output) == expected
    assert "**" not in output


def test_answer_renders_common_llm_markdown_constructs(capsys):
    """Answers render headings, lists, links, tables, and fenced code as terminal content."""
    ConsoleInteraction(console=Console(width=100), markdown=True).answer(
        "# Heading\n\n- item\n\n[link](https://my-host.local)\n\n"
        "| Name | Value |\n| --- | --- |\n| alpha | one |\n\n"
        "```python\nprint('ok')\n```",
    )

    output = capsys.readouterr().out
    for content in ("Heading", "item", "link", "alpha", "one", "print", "ok"):
        assert content in output
    for markdown_marker in ("# Heading", "- item", "```", "| --- |"):
        assert markdown_marker not in output


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("reasoning_delta", "\nThinking...\n\npartial"),
        ("answer_delta", "\nAnswer:\npartial"),
    ],
)
def test_model_output_formats_stream_starts(capsys, method, expected):
    """A model-output stream renders its final Markdown beneath one heading."""
    interaction = ConsoleInteraction(markdown=True)
    with interaction.response_context():
        getattr(interaction, method)("**par")
        getattr(interaction, method)("tial**")

    output = capsys.readouterr().out
    assert trimmed_rendered_lines(output) == trimmed_rendered_lines(expected)
    assert "**" not in output


def test_model_output_streams_plain_text_immediately_by_default():
    """The default response presentation does not buffer deltas for Markdown parsing."""
    console = Mock()
    interaction = ConsoleInteraction(console=console, markdown=False)

    with interaction.response_context():
        interaction.answer_delta("first")
        assert console.print.call_args_list[-1].kwargs["end"] == ""
        interaction.answer_delta(" second")

    assert [call.args[0] for call in console.print.call_args_list if call.args][-2:] == [
        "first",
        " second",
    ]


def test_reasoning_streams_plain_text_when_markdown_is_disabled():
    """Disabled Markdown rendering writes reasoning deltas immediately with dim styling."""
    console = Mock()
    interaction = ConsoleInteraction(console=console, markdown=False)

    with interaction.response_context():
        interaction.reasoning_delta("thought")

    delta_call = next(call for call in console.print.call_args_list if call.args == ("thought",))
    assert delta_call.kwargs == {"end": "", "style": "dim", "markup": False}


@pytest.mark.parametrize("method", ["reasoning_delta", "answer_delta"])
def test_model_output_continues_streams_without_repeating_headings(capsys, method):
    """Continued deltas append to the active Markdown document without another heading."""
    interaction = ConsoleInteraction(markdown=True)
    with interaction.response_context():
        getattr(interaction, method)("first ")
        getattr(interaction, method)("second")

    output = capsys.readouterr().out
    assert "first second" in output
    heading = "Thinking..." if method == "reasoning_delta" else "Answer:"
    assert output.count(heading) == 1


def test_streaming_switches_from_reasoning_to_answer_markdown(capsys):
    """Changing model-output sections commits reasoning before starting the answer."""
    interaction = ConsoleInteraction(markdown=True)

    with interaction.response_context():
        interaction.reasoning_delta("*thought*")
        interaction.answer_delta("`result`")

    output = capsys.readouterr().out
    assert output.index("thought") < output.index("Answer:") < output.index("result")
    assert "*thought*" not in output
    assert "`result`" not in output


def test_streaming_appends_stable_blocks_without_rewriting_pending_output():
    """Streaming prints each stable block once and buffers only the final block."""
    console = Mock()
    interaction = ConsoleInteraction(console=console, markdown=True)

    with interaction.response_context():
        interaction.answer_delta("First paragraph.\n\n# Sec")
        assert len(console.print.call_args_list) == 1
        interaction.answer_delta("ond\n")
        assert len(console.print.call_args_list) == 2

    rendered = [call.args[0] for call in console.print.call_args_list if call.args]
    assert [item.markup for item in rendered if isinstance(item, Markdown)] == [
        "First paragraph.\n\n",
        "# Second\n",
    ]


def test_streaming_waits_for_setext_heading_lookahead():
    """A line remains pending until its following line rules out Setext reinterpretation."""
    console = Mock()
    interaction = ConsoleInteraction(console=console, markdown=True)

    with interaction.response_context():
        interaction.answer_delta("Heading\n")
        assert len(console.print.call_args_list) == 1
        interaction.answer_delta("---\nFollowing\n")
        assert console.print.call_args_list[1].args[0].markup == "Heading\n---\n"


def test_empty_stream_delta_writes_only_its_section_heading(capsys):
    """An empty streamed event creates its section without fabricating Markdown output."""
    interaction = ConsoleInteraction()

    with interaction.response_context():
        interaction.answer_delta("")

    assert trimmed_rendered_lines(capsys.readouterr().out) == ["", "Answer:"]


def test_streaming_keeps_fenced_code_together_until_a_following_block():
    """Fenced code is committed as one block only after its structural successor arrives."""
    console = Mock()
    interaction = ConsoleInteraction(console=console, markdown=True)

    with interaction.response_context():
        interaction.answer_delta("```python\nprint('ok')\n")
        assert len(console.print.call_args_list) == 1
        interaction.answer_delta("```\nAfter\n")
        assert console.print.call_args_list[1].args[0].markup == ("```python\nprint('ok')\n```\n")


def test_streaming_flushes_an_unclosed_fence_at_end_of_response():
    """End-of-response finalizes an unclosed fenced block without losing its source."""
    console = Mock()
    interaction = ConsoleInteraction(console=console, markdown=True)

    with interaction.response_context():
        interaction.answer_delta("```python\nprint('ok')")

    assert console.print.call_args_list[1].args[0].markup == "```python\nprint('ok')"


@pytest.mark.parametrize(
    "first_block",
    [
        "| Name | Value |\n| --- | --- |\n| alpha | one |\n\n",
        "- first\n  - nested\n- second\n\n",
    ],
)
def test_streaming_commits_complete_markdown_containers(first_block):
    """Tables and nested lists remain intact when their following block establishes a boundary."""
    console = Mock()
    interaction = ConsoleInteraction(console=console, markdown=True)

    with interaction.response_context():
        interaction.answer_delta(f"{first_block}After\n")

    markdown = [
        call.args[0].markup
        for call in console.print.call_args_list
        if call.args and isinstance(call.args[0], Markdown)
    ]
    assert markdown == [first_block, "After\n"]


@pytest.mark.parametrize(
    ("method", "message", "expected"),
    [
        ("error", "failed", "Error: failed\n"),
        ("warning", "careful", "Warning: careful\n"),
        ("info", "working", "working\n"),
    ],
)
def test_classified_messages_have_console_presentations(capsys, method, message, expected):
    """Classified messages retain recognizable terminal presentations."""
    getattr(ConsoleInteraction(), method)(message)

    assert capsys.readouterr().out == expected


def test_report_renders_a_problem_with_its_reference_and_retry_guidance(capsys):
    """Problem reports consistently present safe detail and an occurrence reference."""
    ConsoleInteraction().report(
        Problem(
            code="example.failed",
            title="Example failed",
            detail="Try again later.",
            retryable=True,
            instance="err_test",
        ),
    )

    output = capsys.readouterr().out
    assert "Example failed" in output
    assert "Try again later." in output
    assert "Reference: err_test" in output
    assert "can be retried" in output


@pytest.mark.parametrize("via_tool_result", [False, True])
def test_problem_display_escapes_terminal_controls_without_changing_problem(via_tool_result):
    """Problem fields remain readable while terminal control sequences cannot execute."""
    output = StringIO()
    interaction = ConsoleInteraction(
        console=Console(file=output, force_terminal=True, color_system=None, width=120),
        session=Mock(),
        choices_session=Mock(),
    )
    problem = Problem(
        code="fixture.failed",
        title="Untrusted [bold]title\x1b[31m",
        detail="First line\nUntrusted path\x1b[2J\x9bend",
        instance="ref\x1b[H",
    )
    if via_tool_result:
        interaction.tool_result(json.dumps({"ok": False, "problem": problem.model_dump()}))
    else:
        interaction.report(problem)

    rendered = output.getvalue()
    assert "\x1b" not in rendered and "\x9b" not in rendered
    assert "␛[31m" in rendered and "␛[2J" in rendered and "␛[H" in rendered
    assert "First line" in rendered and "Untrusted path" in rendered
    assert "[bold]title" in rendered
    assert problem.detail == "First line\nUntrusted path\x1b[2J\x9bend"


def test_info_supports_a_blank_separator(capsys):
    """Neutral information can emit a blank line between streamed sections."""
    ConsoleInteraction().info()

    assert capsys.readouterr().out == "\n"


@pytest.mark.parametrize(("markdown", "expected"), [(True, "Heading"), (False, "**Heading**")])
def test_info_renders_explicit_markdown_using_the_terminal_setting(markdown, expected):
    """Status Markdown follows the console preference and plain text stays literal."""
    output = StringIO()
    interaction = ConsoleInteraction(console=Console(file=output), markdown=markdown)

    interaction.info(Markdown("**Heading**"))
    interaction.info("**Literal**")

    assert [line.rstrip() for line in output.getvalue().splitlines()] == [expected, "**Literal**"]


def test_table_preserves_partial_title_style_and_titled_object_catalog():
    """Tables preserve styled title spans, prefix, ordered attributes, and values."""
    output = StringIO()
    console = Console(file=output, force_terminal=True, color_system="standard", width=200)
    title = Text("Application directories for ")
    title.append("project", style="bold")
    title.append(":")
    items = [
        SimpleNamespace(name="alpha", description="first", count=1),
        SimpleNamespace(name="beta", description="second", count=2),
    ]

    ConsoleInteraction(console=console).table(
        items,
        title=title,
        prefix="/",
        columns=("name", "count"),
    )

    rendered = output.getvalue()
    assert "Application directories for \x1b[1mproject\x1b[0m:" in rendered
    assert "/alpha" in rendered
    assert "1" in rendered
    assert "/beta" in rendered
    assert "2" in rendered
    assert "first" not in rendered


def test_table_preserves_styled_cells_with_a_prefix():
    """Prefixing a styled first cell preserves its spans and reusable original value."""
    output = StringIO()
    console = Console(file=output, force_terminal=True, color_system="standard", width=80)
    cell = Text("styled", style="bold red")

    ConsoleInteraction(console=console).table([{"name": cell}], prefix="/", columns=("name",))

    assert "\x1b[1;31mstyled\x1b[0m" in output.getvalue()
    assert "/styled" in Text.from_ansi(output.getvalue()).plain
    assert cell.plain == "styled"


def test_table_handles_missing_attributes_empty_columns_and_row_limits(capsys):
    """Tables tolerate absent values and columns while honoring a row limit."""
    interaction = ConsoleInteraction(console=Console(width=200))

    interaction.table(
        [SimpleNamespace(name="first"), SimpleNamespace(name="second")],
        max_rows=1,
    )
    interaction.table([SimpleNamespace(name="hidden")], columns=())

    output = capsys.readouterr().out
    assert "first" in output
    assert "second" not in output
    assert "hidden" not in output


def test_table_displays_mapping_rows_with_the_standard_table_style(capsys):
    """Tables use the same headed layout for mapping rows as tool results."""
    ConsoleInteraction(console=Console(width=200)).table(
        [{"name": "alpha", "enabled": True}],
        columns=("name", "enabled"),
    )

    output = capsys.readouterr().out
    assert "name" in output
    assert "enabled" in output
    assert "alpha" in output
    assert "True" in output


def test_table_constrains_output_width(capsys):
    """Tables cap rows at an explicit width."""
    item = SimpleNamespace(name="item", description="x" * 100)
    interaction = ConsoleInteraction(console=Console(width=200))

    interaction.table([item], max_width=20)
    assert all(len(line) <= 20 for line in capsys.readouterr().out.splitlines())


@pytest.mark.parametrize(("width", "full_name"), [(80, False), (192, True)])
def test_table_can_fit_long_names_on_one_line_within_the_console_width(capsys, width, full_name):
    """Single-line rows preserve the ID and clip names only when the terminal is too narrow."""
    identifier = "01b12345-90ab-7abc-8def-0123456789ab"
    name = (
        "Notes about a long session with wide characters 東京 and a final implementation decision"
    )
    interaction = ConsoleInteraction(console=Console(width=width))

    interaction.table(
        [
            {
                "id": identifier,
                "name": name,
                "updated_at": "2026-11-28 22:15:12.765432+00:00",
                "message_count": 27,
            },
        ],
        columns=("id", "name", "updated_at", "message_count"),
        no_wrap_columns=("id",),
        wrap=False,
        max_width=None,
    )

    lines = capsys.readouterr().out.splitlines()
    rows = [line for line in lines if line.startswith("│")]
    assert len(rows) == 1
    assert all(cell_len(line) <= width for line in lines)
    shown_id, shown_name, shown_date, count = (cell.strip() for cell in rows[0].split("│")[1:-1])
    assert shown_id == identifier
    assert count == "27"
    if full_name:
        assert shown_name == name
        assert shown_date == "2026-11-28 22:15:12.765432+00:00"
        assert cell_len(rows[0]) > 120
    else:
        assert shown_name.endswith("…")
        assert name.startswith(shown_name[:-1])


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        ({"max_width": 0}, "max_width must be positive."),
        ({"max_rows": -1}, "max_rows cannot be negative."),
    ],
)
def test_table_rejects_invalid_limits(limits, message):
    """Tables reject invalid width and row constraints."""
    with pytest.raises(ValueError, match=message):
        ConsoleInteraction().table([], **limits)


def test_tool_call_displays_its_name_and_arguments(capsys):
    """Tool calls display their arguments without expanding terminal formatting."""
    ConsoleInteraction().tool_call("search", '{"query":"[red]:fire:"}')

    assert capsys.readouterr().out == '\n[TOOL CALL]: search(query="[red]:fire:")\n'


@pytest.mark.parametrize(
    "arguments",
    ['{"\\u001b[2J": 1}', "invalid\x1b[2J\nforged", '{"name":"\u009b"}'],
)
def test_tool_call_neutralizes_terminal_controls(arguments, capsys):
    """Untrusted tool names and argument representations cannot control the terminal."""
    ConsoleInteraction().tool_call("tool\x1b[2J\nforged", arguments)

    output = capsys.readouterr().out
    assert "\x1b" not in output
    assert "\u009b" not in output
    assert output.count("\n") == 2
    assert "tool␛[2J␊forged" in output


def test_tool_call_truncates_each_long_argument_value_in_the_middle(capsys):
    """Tool calls retain the beginning and end of long argument values."""
    ConsoleInteraction().tool_call("write", '{"content":"0123456789abcdefghijklmnop"}')

    assert capsys.readouterr().out == '\n[TOOL CALL]: write(content="0123456789…hijklmnop")\n'


def tool_output(value):
    """Serialize a successful application tool result envelope."""
    return json.dumps({"ok": True, "result": value})


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ("plain text", "plain text\n"),
        ("Unicode: ☃", "Unicode: ☃\n"),
    ],
)
def test_tool_result_displays_text_without_transport_quoting(capsys, result, expected):
    """Tool results preserve plain text and unwrap JSON-encoded strings."""
    ConsoleInteraction().tool_result(tool_output(result))

    assert capsys.readouterr().out == expected


@pytest.mark.parametrize(
    ("result", "expected_parts"),
    [
        ('{"name":"loop","items":[1,true,null]}', ('"name": "loop"', '"items": [', "true")),
        ('[{"id":1},{"id":2}]', ("[", '"id": 1', '"id": 2')),
        ("42", ("42",)),
        ("null", ("null",)),
    ],
)
def test_tool_result_pretty_prints_structured_json(capsys, result, expected_parts):
    """Structured and primitive JSON results receive readable JSON presentation."""
    ConsoleInteraction().tool_result(tool_output(json.loads(result)), ToolResultPresentationSpec())

    output = capsys.readouterr().out
    assert all(part in output for part in expected_parts)


def test_tool_result_renders_problem_envelopes_without_raw_metadata(capsys):
    """Serialized tool problems use one panel and hide machine-oriented metadata."""
    result = json.dumps(
        {
            "ok": False,
            "problem": {
                "code": "tool.invalid_arguments",
                "title": "Invalid input",
                "detail": "The supplied value is invalid.",
                "severity": "error",
                "retryable": False,
                "operation": "example",
                "instance": "err_test",
                "metadata": {"fields": [{"field": "x"}]},
            },
        },
    )

    ConsoleInteraction().tool_result(result, ToolResultPresentationSpec())

    output = capsys.readouterr().out
    assert "Invalid input" in output
    assert "The supplied value is invalid." in output
    assert "Reference: err_test" in output
    assert '"fields"' not in output


def test_tool_result_rejects_values_without_an_envelope():
    """Raw values cannot bypass the application tool result contract."""
    with pytest.raises(TypeError, match="result envelope"):
        ConsoleInteraction().tool_result('{"message":"Unavailable."}')


def test_tool_result_displays_local_file_content_with_source_and_line_numbers(capsys):
    """Local bounded content shows its path, byte range, and source line numbers."""
    result = json.dumps(
        {
            "path": "src/example.py",
            "content": "first\nsecond\n",
            "size_bytes": 950505472,
            "start_byte": 10,
            "end_byte": 23,
            "included_bytes": 13,
            "truncated": True,
            "truncation_reason": "lines",
            "start_line": 3,
            "end_line": 4,
            "next_start_line": 5,
        },
    )

    ConsoleInteraction().tool_result(
        tool_output(json.loads(result)),
        ToolResultPresentationSpec(kind=ToolResultPresentation.TEXT),
    )

    output = capsys.readouterr().out
    assert "src/example.py · bytes 10–23 · total 950.51 MB · truncated (lines)" in output
    assert "3 first" in output
    assert "4 second" in output


@pytest.mark.parametrize(("size", "total"), [(12, "12 bytes"), (None, "None")])
def test_tool_result_displays_cached_content_with_source_and_handle(capsys, size, total):
    """Cached content keeps its origin, handle, and body even without a numeric total."""
    result = json.dumps(
        {
            "handle": "content-123",
            "source": "https://my-host.local/article.txt",
            "content": "article body",
            "size_bytes": size,
            "start_byte": 0,
            "end_byte": 12,
            "included_bytes": 12,
            "truncated": False,
        },
    )

    ConsoleInteraction().tool_result(
        tool_output(json.loads(result)),
        ToolResultPresentationSpec(kind=ToolResultPresentation.TEXT),
    )

    output = capsys.readouterr().out
    assert f"https://my-host.local/article.txt · bytes 0–12 · total {total} · handle" in output
    assert "content-123" in output
    assert "article body" in output


def test_tool_result_displays_folder_entries_as_a_hierarchical_tree(capsys):
    """Folder listings group recursive paths beneath inferred parent folders."""
    result = json.dumps(
        [
            {"path": "README.md", "type": "file"},
            {"path": "src/loop/main.py", "type": "file"},
            {"path": "src/loop/tools", "type": "folder"},
        ],
    )

    ConsoleInteraction().tool_result(
        tool_output(json.loads(result)),
        ToolResultPresentationSpec(kind=ToolResultPresentation.TREE),
    )

    output = capsys.readouterr().out
    assert output == (
        ".\n├── README.md\n└── src\n    └── loop\n        ├── main.py\n        └── tools\n"
    )


def test_tool_result_displays_an_empty_folder_as_a_tree(capsys):
    """An empty list from list_folder remains identifiable as an empty folder tree."""
    ConsoleInteraction().tool_result(
        tool_output([]),
        ToolResultPresentationSpec(kind=ToolResultPresentation.TREE),
    )

    assert capsys.readouterr().out == ".\n"


@pytest.mark.parametrize(
    ("presentation", "result"),
    [
        (ToolResultPresentation.TREE, '[{"path":"missing-type"}]'),
        (ToolResultPresentation.TEXT, "[]"),
        (
            ToolResultPresentation.TEXT,
            '{"path":"file.txt","content":"incomplete"}',
        ),
        (
            ToolResultPresentation.TEXT,
            '{"source":"https://my-host.local","content":"incomplete"}',
        ),
    ],
)
def test_tool_result_falls_back_for_malformed_well_known_formats(capsys, presentation, result):
    """Malformed recognized-tool results retain the generic JSON presentation."""
    ConsoleInteraction().tool_result(
        tool_output(json.loads(result)),
        ToolResultPresentationSpec(kind=presentation),
    )

    assert capsys.readouterr().out.strip()


def test_tool_result_renders_nested_tables_with_declared_columns_and_title(capsys):
    """Table presentations select nested rows and use declared headings."""
    ConsoleInteraction().tool_result(
        tool_output({"skills": [{"name": "coding", "activated": True}]}),
        ToolResultPresentationSpec(
            kind=ToolResultPresentation.TABLE,
            value_path=("skills",),
            columns=("name", "activated"),
            title="Skills:",
        ),
    )

    output = capsys.readouterr().out
    assert "Skills:" in output
    assert "name" in output
    assert "coding" in output
    assert "True" in output


def test_tool_result_renders_scalar_lists_as_bullet_lists(capsys):
    """List presentations delegate scalar values to the shared bullet-list renderer."""
    ConsoleInteraction().tool_result(
        tool_output(["first", 2, True, None]),
        ToolResultPresentationSpec(kind=ToolResultPresentation.LIST),
    )

    assert capsys.readouterr().out == "• first\n• 2\n• True\n• None\n"


def test_json_writes_a_structured_value(capsys):
    """The public JSON renderer formats arbitrary JSON-compatible data."""
    ConsoleInteraction().json({"ready": True})

    assert '"ready": true' in capsys.readouterr().out


def test_tree_writes_typed_path_entries(capsys):
    """The public tree renderer presents nested typed paths hierarchically."""
    ConsoleInteraction().tree(
        [
            {"path": "src/main.py", "type": "file"},
            {"path": "src/tools", "type": "folder"},
        ],
    )

    assert capsys.readouterr().out == ".\n└── src\n    ├── main.py\n    └── tools\n"


def test_content_writes_only_highlighted_text_without_metadata(capsys):
    """The public content renderer omits source metadata and line numbers by default."""
    ConsoleInteraction().content("ready = True", identifier="example.py")

    output = capsys.readouterr().out
    assert "ready = True" in output
    assert "bytes" not in output


def test_tool_result_pretty_prints_explicit_nested_json(capsys):
    """JSON presentations can select and render a nested value."""
    ConsoleInteraction().tool_result(
        tool_output({"result": {"ready": True}}),
        ToolResultPresentationSpec(
            kind=ToolResultPresentation.JSON,
            value_path=("result",),
        ),
    )

    output = capsys.readouterr().out
    assert '"ready": true' in output
    assert '"result"' not in output


@pytest.mark.parametrize("result", ['{"other":true}', "42"])
def test_tool_result_falls_back_to_the_root_for_an_invalid_value_path(capsys, result):
    """Missing or non-mapping presentation paths preserve the complete result."""
    ConsoleInteraction().tool_result(
        tool_output(json.loads(result)),
        ToolResultPresentationSpec(
            kind=ToolResultPresentation.JSON,
            value_path=("missing",),
        ),
    )

    assert capsys.readouterr().out.strip()


def test_tool_result_table_without_columns_falls_back_to_json(capsys):
    """A table lacking column declarations remains visible as structured JSON."""
    ConsoleInteraction().tool_result(
        tool_output([{"name": "loop"}]),
        ToolResultPresentationSpec(kind=ToolResultPresentation.TABLE),
    )

    assert '"name": "loop"' in capsys.readouterr().out


@pytest.mark.parametrize("recorded_calls", [False, True])
def test_run_metrics_have_a_complete_console_presentation(capsys, recorded_calls):
    """Run statistics show a derivable total and throughput from matching counts and durations."""
    usage = Usage(input_tokens=100, output_tokens=20, cached_tokens=40, reasoning_tokens=5)
    metrics = RunMetrics(
        active_duration_seconds=2.5,
        model_duration_seconds=2,
        tool_duration_seconds=0.5,
        model_calls=(
            (ModelCallMetrics(model="served-model", duration_seconds=2, usage=usage),)
            if recorded_calls
            else ()
        ),
        message_count=2,
        item_count=4,
        usage=usage,
        model="served-model",
        context_tokens=18_432,
        context_window=262_144,
    )

    ConsoleInteraction().run_metrics(metrics)

    request = " · Request 2.000s" if recorded_calls else ""
    assert capsys.readouterr().out == (
        "Model: served-model · Context: 18.43k / 262.14k tokens\n"
        f"Run: {'1 model call' if recorded_calls else '0 model calls'}\n"
        "Tokens: 100 input · 20 output · 40 cached · 5 reasoning · 120 total\n"
        f"Time: Measured 2.50s{request}\n"
        "Stages: 2.00s model · 0.50s tools\n"
        "Speed: Prefill: unavailable · Decode: unavailable · E2E output 10.0 tok/s\n"
    )


@pytest.mark.parametrize(
    ("turn_count", "rate"),
    [
        (None, "n/a"),
        (0, "0.0 tok/s"),
    ],
)
def test_run_metrics_reports_missing_history_or_no_completed_output(capsys, turn_count, rate):
    """A cancelled run with no completed calls has zero throughput; missing history stays unknown."""
    metrics = RunMetrics(
        active_duration_seconds=0,
        model_duration_seconds=0,
        tool_duration_seconds=0,
        message_count=0,
        item_count=0,
        turn_count=turn_count,
        context_window=100,
    )

    ConsoleInteraction().run_metrics(metrics)

    run = "0 model calls" if turn_count is None else "0 turns · 0 tool calls"
    assert capsys.readouterr().out == (
        f"Model: ? · Context: ? / 100 tokens\nRun: {run}\n"
        f"Time: Measured 0.00s\nSpeed: Prefill: unavailable · Decode: unavailable · E2E output {rate}\n"
    )


def test_permission_replay_uses_the_stored_prompt_or_a_fallback(capsys):
    """Permission replay preserves exact prompts and handles absent historical text."""
    interaction = ConsoleInteraction()
    interaction.permission("Proceed?", "allow")
    interaction.permission("Permission requested.", "allow")

    assert capsys.readouterr().out == "Proceed? [allow]\nPermission requested. [allow]\n"


def test_debug_formats_raw_values(capsys):
    """The console owns type labeling and pretty-printing of diagnostic values."""
    ConsoleInteraction().debug({"details": [1, 2]})

    output = capsys.readouterr().out
    assert "[DEBUG EVENT]: <class 'dict'>" in output
    assert "{'details': [1, 2]}" in output


def test_output_styles_prioritize_answers_over_diagnostics():
    """Model Markdown preserves answer hierarchy while diagnostics remain dimmed."""
    console = Mock()
    interaction = ConsoleInteraction(console=console, markdown=True)

    interaction.answer("result")
    interaction.reasoning("thought")
    interaction.tool_call("search", "{}")
    interaction.debug({"detail": True})

    calls = console.print.call_args_list
    assert calls[0].kwargs.get("style") == "bold bright_green"
    assert isinstance(calls[1].args[0], Markdown)
    assert calls[2].kwargs.get("style") == "dim cyan"
    assert isinstance(calls[3].args[0], Markdown)
    assert [item.kwargs.get("style") for item in calls[4:]] == [
        "dim magenta",
        "dim blue",
        "dim",
    ]


def test_response_scope_terminates_streamed_output(capsys):
    """A response scope terminates streamed output before subsequent presentation."""
    interaction = ConsoleInteraction()
    with interaction.response_context():
        interaction.answer_delta("partial")
    interaction.conversation_ended()

    assert trimmed_rendered_lines(capsys.readouterr().out) == [
        "",
        "Answer:",
        "partial",
        "",
        "Conversation ended.",
    ]


def test_response_scope_does_not_extend_complete_output(capsys):
    """A response scope adds no separator when output already terminates itself."""
    interaction = ConsoleInteraction()
    with interaction.response_context():
        interaction.answer("complete")

    assert trimmed_rendered_lines(capsys.readouterr().out) == ["", "Answer:", "complete"]


def test_response_scope_terminates_streamed_output_after_an_error(capsys):
    """A response scope terminates streamed output when presentation fails."""
    interaction = ConsoleInteraction()

    with pytest.raises(RuntimeError, match="failed"), interaction.response_context():
        interaction.answer_delta("partial")
        raise RuntimeError("failed")

    assert trimmed_rendered_lines(capsys.readouterr().out) == ["", "Answer:", "partial"]


@pytest.mark.parametrize("default", [False, True])
def test_confirm_displays_its_question_literally_and_uses_the_configured_default(default):
    """Synchronous confirmation renders the exact destination and uses its default."""
    console = Mock(spec=Console)
    console.input.return_value = ""
    interaction = ConsoleInteraction(console=console)

    assert interaction.confirm("Replace [red]:warning:.txt\x07?", default=default) is default
    (prompt,) = console.input.call_args.args
    assert prompt.plain == f"Replace [red]:warning:.txt␇? [y/n] ({'y' if default else 'n'}): "


def test_confirm_discards_terminal_input_before_asking_its_question(monkeypatch):
    """Confirmation discards queued terminal input before delegating to Rich."""
    events = []
    console = Mock()
    ask = Mock(side_effect=lambda *args, **kwargs: events.append("ask") or True)
    monkeypatch.setattr(Confirm, "ask", ask)
    stdin = Mock()
    stdin.isatty.return_value = True
    stdin.fileno.return_value = 42
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(
        termios,
        "tcflush",
        lambda descriptor, queue: events.append(("flush", descriptor, queue)),
    )

    assert ConsoleInteraction(console=console).confirm("Continue?") is True
    assert events == [("flush", 42, termios.TCIFLUSH), "ask"]


def test_confirm_does_not_flush_redirected_input(monkeypatch):
    """Confirmation preserves input when standard input is not an interactive terminal."""
    console = Mock()
    console.input.return_value = "n"
    stdin = Mock()
    stdin.isatty.return_value = False
    monkeypatch.setattr(sys, "stdin", stdin)
    flush = Mock()
    monkeypatch.setattr(termios, "tcflush", flush)

    assert ConsoleInteraction(console=console).confirm("Continue?") is False
    flush.assert_not_called()


def test_confirm_reads_input_when_the_terminal_cannot_be_flushed(monkeypatch):
    """Confirmation remains usable when its terminal does not support queue flushing."""
    console = Mock(spec=Console)
    console.input.return_value = "y"
    stdin = Mock()
    stdin.isatty.return_value = True
    stdin.fileno.return_value = 42
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(termios, "tcflush", Mock(side_effect=OSError("unsupported")))

    assert ConsoleInteraction(console=console).confirm("Continue?") is True
    console.input.assert_called_once()


@pytest.mark.parametrize(
    ("answer", "default", "expected"),
    [
        ("Y", False, True),
        ("yes", False, True),
        ("N", True, False),
        ("no", True, False),
        ("", False, False),
        ("", True, True),
    ],
)
def test_confirm_async_requires_an_explicit_choice_or_its_default(answer, default, expected):
    """Async confirmation matches Rich's prompt while keeping completion and default behavior."""
    session = Mock()
    session.prompt_async = AsyncMock(return_value=answer)
    console = Mock()

    assert (
        asyncio.run(
            ConsoleInteraction(console=console, choices_session=session).confirm_async(
                "Continue?",
                default=default,
            ),
        )
        is expected
    )
    session.prompt_async.assert_awaited_once()
    assert session.prompt_async.call_args.args == (
        f"Continue? [y/n] ({'y' if default else 'n'}): ",
    )
    completer = session.prompt_async.call_args.kwargs["completer"]
    assert [
        completion.text for completion in completer.get_completions(Document("y"), CompleteEvent())
    ] == ["yes"]
    assert [
        completion.text for completion in completer.get_completions(Document("n"), CompleteEvent())
    ] == ["no"]
    session.prompt.assert_not_called()
    console.print.assert_not_called()


def test_confirm_async_reprompts_with_rich_validation_after_an_invalid_answer():
    """Async confirmation preserves Rich's validation message and retries the same prompt."""
    session = Mock()
    session.prompt_async = AsyncMock(side_effect=["maybe", "yes"])
    console = Mock()

    assert (
        asyncio.run(
            ConsoleInteraction(console=console, choices_session=session).confirm_async("Continue?"),
        )
        is True
    )

    assert session.prompt_async.await_count == 2
    assert all(
        prompt_call.args == ("Continue? [y/n] (n): ",)
        for prompt_call in session.prompt_async.await_args_list
    )
    console.print.assert_called_once_with(Confirm.validate_error_message, markup=True)


def test_confirm_async_publishes_literal_context_before_opening_the_input():
    """Confirmation context is visible before a separate, editable question."""
    events = []
    session = Mock()
    interaction = ConsoleInteraction(choices_session=session)
    interaction.info = Mock(side_effect=lambda message: events.append(message))
    interaction.flush_output_async = AsyncMock(side_effect=lambda: events.append("render"))

    async def read(message, **_kwargs):
        """Record the question once its preceding text has been published."""
        events.append(message)
        return "no"

    session.prompt_async = AsyncMock(side_effect=read)

    assert not asyncio.run(
        interaction.confirm_async("Review\x1b context\nReplace [red]:fire:.txt?"),
    )
    assert events == ["Review␛ context", "render", "Replace [red]:fire:.txt? [y/n] (n): "]


@pytest.mark.parametrize("error", [KeyboardInterrupt, EOFError])
def test_confirm_async_declines_when_terminal_input_is_interrupted(error):
    """An interrupted async approval never grants permission, even with a true default."""
    session = Mock()
    session.prompt_async = AsyncMock(side_effect=error)

    assert (
        asyncio.run(
            ConsoleInteraction(choices_session=session).confirm_async("Continue?", default=True),
        )
        is False
    )


@pytest.mark.parametrize("terminal", [False, True])
def test_confirm_async_flushes_typeahead_before_reading_a_fresh_decision(monkeypatch, terminal):
    """Async approval finishes rendering, discards pending input, then opens the question."""
    events = []
    session = Mock()
    session.input.fileno.return_value = 42
    session.input.flush_keys.side_effect = lambda: events.append("parser")
    monkeypatch.setattr(console_module, "clear_typeahead", lambda _: events.append("typeahead"))
    monkeypatch.setattr(os, "isatty", lambda fd: terminal and fd == 42)
    monkeypatch.setattr(termios, "tcflush", lambda fd, queue: events.append(("flush", fd, queue)))

    async def read(*_args, **_kwargs):
        """Record the approval read after the terminal queue has been flushed."""
        events.append("read")
        return "yes"

    session.prompt_async = AsyncMock(side_effect=read)
    interaction = ConsoleInteraction(choices_session=session)
    interaction.flush_output_async = AsyncMock(side_effect=lambda: events.append("render"))

    assert asyncio.run(interaction.confirm_async("Continue?")) is True
    tty_flush = [("flush", 42, termios.TCIFLUSH)] if terminal else []
    boundary = ["typeahead", "parser", *tty_flush]
    assert events == ["render", *boundary, "read", *boundary]
    session.prompt.assert_not_called()


def test_confirm_async_cannot_open_an_editor_when_terminal_input_flush_fails(monkeypatch):
    """A terminal failure cannot turn previously buffered keys into an approval."""
    session = Mock()
    session.input.fileno.return_value = 42
    session.prompt_async = AsyncMock(return_value="yes")
    monkeypatch.setattr(os, "isatty", lambda fd: fd == 42)
    monkeypatch.setattr(termios, "tcflush", Mock(side_effect=termios.error("input flush failed")))

    with pytest.raises(termios.error, match="input flush failed"):
        asyncio.run(ConsoleInteraction(choices_session=session).confirm_async("Continue?"))

    session.prompt_async.assert_not_awaited()
