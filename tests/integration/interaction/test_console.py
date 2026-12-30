"""Exercise native prompt-toolkit async input with owned terminal devices and captured output."""

import asyncio
import os
import termios
from contextlib import aclosing
from io import StringIO
from unittest.mock import Mock

import pytest
from prompt_toolkit import PromptSession
from prompt_toolkit.application import create_app_session
from prompt_toolkit.data_structures import Size
from prompt_toolkit.history import DummyHistory, FileHistory
from prompt_toolkit.input import create_input, create_pipe_input
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.output.plain_text import PlainTextOutput
from prompt_toolkit.output.vt100 import Vt100_Output
from rich.console import Console

from loop import (
    AnswerDelta,
    ConsoleInteraction,
    PermissionManager,
    Response,
    ResponseCompleted,
    SessionManager,
)
from loop.execution.sandbox import SandboxRequest
from tests.scheduling import deliver_callbacks

pytestmark = pytest.mark.integration


async def submit_prompt(prompt, pipe, interaction, keys, **kwargs):
    """Send native keystrokes after the input session has started."""
    started = asyncio.Event()
    prompt.app.pre_run_callables.append(started.set)
    pending = asyncio.create_task(interaction.prompt_async(**kwargs))
    try:
        async with asyncio.timeout(5):
            await started.wait()
            pipe.send_text(keys)
            return await pending
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.parametrize("term", ["dumb", "unknown", "xterm-256color"])
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("cancel", [False, True])
def test_secret_input_never_reaches_terminal_output(monkeypatch, term, asynchronous, cancel):
    """Exercise the default editor, including the limited terminal's per-key echo path."""
    monkeypatch.setenv("TERM", term)
    transcript = StringIO()
    with (
        create_pipe_input() as pipe,
        create_app_session(input=pipe, output=PlainTextOutput(transcript)),
    ):
        interaction = ConsoleInteraction()
        pipe.send_text("private-value" + ("\x03" if cancel else "\r"))
        if asynchronous:
            answer = asyncio.run(interaction.prompt_async("Credential:", secret=True))
        else:
            answer = interaction.prompt("Credential:", secret=True)

        assert answer == (False if cancel else "private-value")
        assert transcript.getvalue() == "Credential: \r\n"
        assert interaction.current_input() == ""


def test_masked_native_prompt_cannot_read_or_write_chat_history(tmp_path):
    """A masked input cannot access chat history or send leftover keys to chat."""
    history_path = tmp_path / "prompts"
    history = FileHistory(history_path)
    history.append_string("Existing command")
    with create_pipe_input() as pipe:
        prompt = PromptSession(input=pipe, output=DummyOutput(), history=history)
        choices = PromptSession(input=pipe, output=DummyOutput())
        interaction = ConsoleInteraction(session=prompt, choices_session=choices)
        recognize = Mock(return_value=False)
        interaction.replace_input_history(("Saved chat text",), is_user_command=recognize)

        async def scenario():
            """Use the same input stream for secret and ordinary submissions."""
            pipe.send_text("\x1b[Afixture-secret\nunused-secret\n")
            async with asyncio.timeout(5):
                assert await interaction.prompt_async(secret=True) == "fixture-secret"
            recognize.assert_not_called()
            assert interaction.current_input() == ""
            assert await submit_prompt(prompt, pipe, interaction, "\x1b[A\n") == "Saved chat text"

        asyncio.run(scenario())

    assert list(history.load_history_strings()) == ["Existing command"]


@pytest.mark.parametrize("finish", [b"\r", b"\x03", b""])
@pytest.mark.parametrize("partial", [b"\x1b[200~discard", b"\xc3"])
def test_partial_secret_input_cannot_reach_the_next_terminal_editor(finish, partial):
    """An unfinished paste or character cannot affect chat or a secret retry."""
    master, slave = os.openpty()
    try:
        with os.fdopen(slave, "r", closefd=False) as stream:
            terminal_input = create_input(stdin=stream)
            output = DummyOutput()
            prompt = PromptSession(input=terminal_input, output=output)
            interaction = ConsoleInteraction(session=prompt, choices_session=prompt)
            attempts = 0

            def answer_question(text):
                """Send input only after the terminal's secret invitation."""
                nonlocal attempts
                if text == "Key: ":
                    attempts += 1
                    if attempts == 1:
                        first = b"private" + finish if finish else b"\r"
                        os.write(master, first + partial)
                    else:
                        os.write(master, b"\x1b[200~valid\x1b[201~\r")

            output.write = answer_question

            async def scenario():
                """Reuse the device after completion, cancellation or rejection."""
                async with asyncio.timeout(5):
                    answer = await interaction.prompt_async("Key:", secret=True)
                    if not finish:
                        assert answer == "valid"
                        assert attempts == 2
                    else:
                        assert answer == ("private" if finish == b"\r" else False)
                        prompt.app.pre_run_callables.append(
                            lambda: os.write(master, b"\x1b[200~public\x1b[201~\r"),
                        )
                        assert await interaction.prompt_async("Next:") == "public"

            asyncio.run(scenario())
    finally:
        os.close(slave)
        os.close(master)


@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("term", ["dumb", "unknown", "xterm-256color"])
def test_masked_native_prompt_defers_output_that_would_restore_terminal_echo(
    monkeypatch,
    cancel,
    term,
):
    """Keep the terminal in masked mode until input ends, then print queued output."""
    monkeypatch.setenv("TERM", term)
    master, slave = os.openpty()
    try:
        with os.fdopen(slave, "r", closefd=False) as stream:
            terminal_input = create_input(stdin=stream)
            transcript = StringIO()
            output = Vt100_Output(transcript, lambda: Size(rows=8, columns=80), enable_cpr=False)
            prompt = PromptSession(input=terminal_input, output=output)
            interaction = ConsoleInteraction(session=prompt, choices_session=prompt)
            observed_echo = []
            original_write = output.write_raw
            initial_echo = bool(termios.tcgetattr(slave)[3] & termios.ECHO)
            started = asyncio.Event()
            write_question = output.write

            def observe_question(text):
                """Require echo suppression before the first invitation to type."""
                assert not (termios.tcgetattr(slave)[3] & termios.ECHO)
                write_question(text)
                started.set()

            output.write = observe_question

            def observe_write(text):
                """Observe the native echo setting when the background notice is written."""
                if "Background notice" in text:
                    observed_echo.append(bool(termios.tcgetattr(slave)[3] & termios.ECHO))
                original_write(text)

            output.write_raw = observe_write

            async def scenario():
                """Queue output from a worker while the masked terminal is accepting input."""
                with create_app_session(input=terminal_input, output=output):
                    async with interaction.conversation_context_async():
                        pending = asyncio.create_task(
                            interaction.prompt_async("Masked input", secret=True),
                        )
                        try:
                            async with asyncio.timeout(5):
                                await started.wait()
                                assert "Masked input" in transcript.getvalue()
                                assert not (termios.tcgetattr(slave)[3] & termios.ECHO)
                                await asyncio.to_thread(print, "Background notice", flush=True)
                                await deliver_callbacks()
                                assert observed_echo == []
                                if cancel:
                                    pending.cancel()
                                    with pytest.raises(asyncio.CancelledError):
                                        await pending
                                else:
                                    os.write(master, b"\x04")
                                    assert await pending is False
                                await interaction.flush_output_async()
                                assert observed_echo == [initial_echo]
                        finally:
                            if not pending.done():
                                pending.cancel()
                                await asyncio.gather(pending, return_exceptions=True)

            asyncio.run(scenario())
    finally:
        os.close(slave)
        os.close(master)


def test_native_restoration_scopes_recall_with_a_supplied_file_history(tmp_path):
    """The active editor clears older entries while the caller's history file keeps recording."""
    history = FileHistory(tmp_path / "prompts")
    history.append_string("Older command")
    history.append_string("Shared prompt")
    with create_pipe_input() as pipe:
        prompt = PromptSession(input=pipe, output=DummyOutput(), history=history)
        choices = PromptSession(input=pipe, output=DummyOutput())
        interaction = ConsoleInteraction(session=prompt, choices_session=choices)

        async def scenario():
            """Reset to conversation history and record only the subsequent submissions."""
            assert await submit_prompt(prompt, pipe, interaction, "\x1b[A\n") == "Shared prompt"
            interaction.replace_input_history((), is_user_command=lambda text: text.startswith(":"))
            assert await submit_prompt(prompt, pipe, interaction, "\x1b[A\n", default="") == ""
            assert await submit_prompt(prompt, pipe, interaction, ":help\n") == ":help"
            assert await submit_prompt(prompt, pipe, interaction, "\x1b[A\n") == ":help"
            assert (
                await submit_prompt(prompt, pipe, interaction, ":answer\n", message="Output name")
                == ":answer"
            )

            interaction.replace_input_history(("Latest saved prompt",))
            assert await submit_prompt(prompt, pipe, interaction, "\x1b[A" * 4 + "\n") == (
                "Latest saved prompt"
            )
            assert await submit_prompt(prompt, pipe, interaction, "New input\n") == "New input"
            assert await submit_prompt(prompt, pipe, interaction, "\x1b[A\n") == "New input"

            interaction.replace_input_history(())
            assert await submit_prompt(prompt, pipe, interaction, "\x1b[A\n", default="") == ""

        asyncio.run(scenario())

    assert list(history.load_history_strings()) == [
        "New input",
        ":answer",
        "Shared prompt",
        "Older command",
    ]


def test_native_restoration_respects_disabled_history():
    """A caller that disables history retains its opt-out when opening a saved conversation."""
    with create_pipe_input() as pipe:
        prompt = PromptSession(input=pipe, output=DummyOutput(), history=DummyHistory())
        choices = PromptSession(input=pipe, output=DummyOutput())
        interaction = ConsoleInteraction(session=prompt, choices_session=choices)
        interaction.replace_input_history(("Saved chat text",))

        async def scenario():
            """Submit new text and check that neither entry can be recalled."""
            assert await submit_prompt(prompt, pipe, interaction, "\x1b[Anew text\n") == "new text"
            assert await submit_prompt(prompt, pipe, interaction, "\x1b[A\n", default="") == ""

        asyncio.run(scenario())


@pytest.mark.parametrize(
    ("choices", "indexes", "labels", "edits", "selected"),
    [
        (
            {"deny": "Deny", "approve": "Allow once"},
            ("N", "Y"),
            ("(N) Deny", "(Y) Allow once"),
            [
                ("y", "y", 1),
                ("\x1b[A", "N", 0),
                ("\t", "N", 0),
                ("\x1b[B", "y", 1),
                ("\x1b[B", "N", 0),
            ],
            "deny",
        ),
        (
            [f"Model {number}" for number in range(1, 11)],
            None,
            tuple(f"({number}) Model {number}" for number in range(1, 11)),
            [
                ("1", "1", 0),
                ("0", "10", 9),
                ("\x7f", "1", 0),
                ("\x1b[A", "10", 9),
            ],
            "Model 10",
        ),
    ],
)
def test_native_choice_keeps_the_full_menu_when_an_index_matches(
    choices,
    indexes,
    labels,
    edits,
    selected,
):
    """Exact indexes focus their rows, and arrows can select another row before Enter."""
    with create_pipe_input() as pipe:
        prompt = PromptSession(input=pipe, output=DummyOutput())
        interaction = ConsoleInteraction(session=prompt, choices_session=prompt)

        async def scenario():
            """Observe the live completion menu before confirming the selection."""
            renders = asyncio.Queue()

            def capture_menu(app):
                """Capture the input and highlighted row when the menu has choices."""
                buffer = app.current_buffer
                state = buffer.complete_state
                if state and state.completions:
                    labels = tuple(item.display_text for item in state.completions)
                    renders.put_nowait((buffer.text, labels, state.complete_index))

            prompt.app.after_render.add_handler(capture_menu)
            task = asyncio.create_task(interaction.prompt_async(choices=choices, index=indexes))
            try:
                async with asyncio.timeout(5):
                    for keys, typed, position in edits:
                        while not renders.empty():
                            renders.get_nowait()
                        pipe.send_text(keys)
                        assert await renders.get() == (typed, labels, position)
                        assert not task.done()
                    pipe.send_text("\n")
                    assert await task == selected
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        asyncio.run(scenario())


def test_native_choice_accepts_an_arrow_without_waiting_for_a_redraw():
    """A shortcut, an arrow, and Enter can arrive together and select the alternate choice."""
    with create_pipe_input() as pipe:
        prompt = PromptSession(input=pipe, output=DummyOutput())
        interaction = ConsoleInteraction(session=prompt, choices_session=prompt)

        assert (
            asyncio.run(
                submit_prompt(
                    prompt,
                    pipe,
                    interaction,
                    "y\x1b[A\n",
                    choices={"deny": "Deny", "approve": "Allow once"},
                    index=("N", "Y"),
                ),
            )
            == "deny"
        )


@pytest.mark.parametrize(
    ("keys", "answer"),
    [("y\n", "approve"), ("ALLOW ONCE\n", "approve"), ("  \n", "deny"), ("\x03", False)],
)
def test_native_mixed_prompt_preserves_choices_defaults_and_cancellation(keys, answer):
    """Keep exact approvals and safe exits available in the editor that accepts messages."""

    async def scenario():
        """Wait for the approval editor to own native input before replying."""
        with create_pipe_input() as pipe:
            prompt = PromptSession(input=pipe, output=DummyOutput())
            interaction = ConsoleInteraction(choices_session=prompt)
            started = asyncio.Event()
            prompt.app.pre_run_callables.append(started.set)
            async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
                pending = tasks.create_task(
                    interaction.prompt_choice_or_message_async(
                        "Allow this command?",
                        choices={"deny": "Deny", "approve": "Allow once"},
                        index=("N", "Y"),
                        default="deny",
                    ),
                )
                await started.wait()
                pipe.send_text(keys)
            return pending.result()

    assert asyncio.run(scenario()) == answer


@pytest.mark.parametrize("compact", [False, True])
def test_native_scoped_choice_menu_keeps_review_labels_literal(compact):
    """Tab exposes complete literal labels from a compact review before the user types."""
    transcript = StringIO()
    output = Vt100_Output(transcript, lambda: Size(rows=8, columns=80), enable_cpr=False)
    renders = []

    async def scenario():
        """Open the index menu and select its alternate choice with the keyboard."""
        with create_pipe_input() as pipe:
            prompt = PromptSession(input=pipe, output=output)
            interaction = ConsoleInteraction(
                console=Console(file=transcript, width=80),
                session=prompt,
                choices_session=prompt,
                compact_choices=compact,
            )

            def browse(app):
                """Capture the initial review and the visible menu before selecting."""
                if app.is_done:
                    return
                if not renders:
                    renders.append(transcript.getvalue())
                    pipe.send_text("\t" if compact else "y")
                elif len(renders) == 1 and app.current_buffer.complete_state is not None:
                    renders.append(transcript.getvalue())
                    pipe.send_text("\x03" if compact else "\x1b[A\n")

            prompt.app.after_render += browse
            with interaction.prompt_context("Review scope"):
                async with asyncio.timeout(5):
                    return await interaction.prompt_async(
                        "Proceed?",
                        choices={"deny": "Deny\x07 [red]:warning:[/red]", "allow": "Allow"},
                        index={"deny": "N", "allow": "Y"},
                    )

    assert asyncio.run(scenario()) == (False if compact else "deny")
    initial, menu = renders
    label = "(N) Deny␇ [red]:warning:[/red]"
    assert label in initial
    assert (f"Proceed? [{label}, (Y) Allow]" in initial) is compact
    assert label in menu[len(initial) :]


def test_sandbox_prompt_displays_details_only_when_requested(tmp_path):
    """Actual choice input can show and hide full scope before denying the command."""
    output = StringIO()
    with create_pipe_input() as pipe:
        prompt = PromptSession(input=pipe, output=DummyOutput())
        interaction = ConsoleInteraction(
            session=prompt,
            choices_session=prompt,
            console=Console(file=output, width=200),
            markdown=False,
            compact_choices=False,
        )
        manager = PermissionManager(tmp_path, interaction=interaction)
        request = SandboxRequest.create(
            source="printf x > output",
            cwd=tmp_path,
            workspace=tmp_path,
            read_roots=(),
            write_roots=(tmp_path,),
            network=False,
            environment={"PATH": "/usr/bin:/bin"},
            policy_version="test",
            deadline=130.0,
            workspace_id="test",
        )
        replies = iter(("F\n", "R\n", "N\n"))
        submitted = False

        def answer(app):
            """Respond separately to each visible scope view."""
            nonlocal submitted
            if app.is_done:
                submitted = False
            elif not submitted:
                submitted = True
                pipe.send_text(next(replies))

        prompt.app.after_render += answer

        async def scenario():
            """Toggle details twice, then deny through the same prompt session."""
            return await asyncio.wait_for(
                manager.authorize_sandboxed_command_async(request, tool_id="run_command"),
                5,
            )

        assert not asyncio.run(scenario())

    rendered = output.getvalue()
    assert "Show full scope" in rendered
    assert "Show reduced scope" in rendered
    assert "Full scope:" in rendered
    assert "working_directory" in rendered
    assert rendered.count("Command:") == 3
    assert rendered.count("Reason:") == 3


def test_host_approval_capability_uses_the_actual_input_descriptor():
    """An owned pseudo-terminal qualifies, while a prompt-toolkit pipe does not."""
    master, slave = os.openpty()
    try:
        with os.fdopen(slave, "r", closefd=False) as stream:
            terminal_input = create_input(stdin=stream)
            prompt = PromptSession(input=terminal_input, output=DummyOutput())
            interaction = ConsoleInteraction(session=prompt, choices_session=prompt)
            assert interaction.supports_fresh_host_approval
        with create_pipe_input() as pipe:
            prompt = PromptSession(input=pipe, output=DummyOutput())
            interaction = ConsoleInteraction(session=prompt, choices_session=prompt)
            assert not interaction.supports_fresh_host_approval
    finally:
        os.close(slave)
        os.close(master)


def test_async_response_presentation_keeps_native_input_available():
    """A real editable prompt stays active while a separate response stream is rendered."""
    output = StringIO()
    with create_pipe_input() as pipe:
        prompt = PromptSession(input=pipe, output=DummyOutput())
        interaction = ConsoleInteraction(
            session=prompt,
            choices_session=prompt,
            console=Console(file=output),
            markdown=False,
        )
        manager = SessionManager(interaction=interaction)

        async def scenario():
            """Wait for native prompt startup before rendering and submitting input."""
            started = asyncio.Event()
            prompt.app.pre_run_callables.append(started.set)
            input_task = asyncio.create_task(interaction.prompt_async())
            try:
                await started.wait()

                async def events():
                    """Supply a complete response independently of the input source."""
                    yield AnswerDelta(text="Working")
                    yield ResponseCompleted(answer="Working")

                async with aclosing(events()) as stream:
                    response = await manager.response_async(stream)
                assert not input_task.done()
                pipe.send_text("  next request  \n")
                return response, await input_task
            finally:
                input_task.cancel()
                await asyncio.gather(input_task, return_exceptions=True)

        response, message = asyncio.run(scenario())

    assert response == Response(answer="Working", reasoning="")
    assert message == "next request"
    assert output.getvalue() == "\nAnswer:\nWorking\n"
    assert manager.messages == []


@pytest.mark.parametrize("secret", [False, True])
def test_cancelled_native_async_prompt_releases_input_for_the_next_prompt(secret):
    """Cancellation erases the unsubmitted editor and restores the caller's history."""
    transcript = StringIO()
    output = Vt100_Output(transcript, lambda: Size(rows=8, columns=80), enable_cpr=False)
    with create_pipe_input() as pipe:
        prompt = PromptSession(input=pipe, output=output)
        original_history = prompt.history
        interaction = ConsoleInteraction(session=prompt, choices_session=prompt)

        async def scenario():
            """Cancel at native startup, then reuse the owned input session."""
            task = asyncio.create_task(
                interaction.prompt_async("Unsubmitted question?", secret=secret),
            )
            try:
                async with asyncio.timeout(5):
                    while "Unsubmitted question?" not in transcript.getvalue():
                        await deliver_callbacks()
                boundary = len(transcript.getvalue())
                assert "Unsubmitted question?" in transcript.getvalue()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            assert "Unsubmitted question?" not in transcript.getvalue()[boundary:]
            assert prompt.history is prompt.default_buffer.history is original_history
            pipe.send_text("next\n")
            return await interaction.prompt_async()

        assert asyncio.run(scenario()) == "next"


def test_native_confirmation_shows_multiline_context_before_small_pane_input():
    """A short pane still presents the complete context and a visible confirmation question."""
    transcript = StringIO()
    output = Vt100_Output(transcript, lambda: Size(rows=3, columns=48), enable_cpr=False)
    context = "Reason one\nReason two\nReason three\nReason four"
    question = "Proceed?"

    async def scenario():
        """Capture the first confirmation render before sending a denial."""
        first_render = []
        with create_pipe_input() as pipe:
            session = PromptSession(input=pipe, output=output)
            interaction = ConsoleInteraction(
                console=Console(file=transcript, width=48),
                session=session,
                choices_session=session,
            )

            def answer(app):
                """Send a denial when the native editor starts reading."""
                if not app.is_done and not first_render:
                    first_render.append(transcript.getvalue())
                    pipe.send_text("n\n")

            session.app.after_render += answer
            async with asyncio.timeout(5):
                assert not await interaction.confirm_async(f"{context}\n{question}")

        (rendered,) = first_render
        assert "Window too small" not in rendered
        assert all(line in rendered for line in context.splitlines())
        assert question in rendered
        assert rendered.index("Reason four") < rendered.index(question)

    asyncio.run(scenario())
