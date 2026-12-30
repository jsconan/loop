"""Exercise mailbox execution with native prompt input and captured response output."""

import asyncio
import json
import os
import re
from datetime import datetime
from io import StringIO
from threading import Event, get_ident
from unittest.mock import AsyncMock, Mock, patch

import pytest
from prompt_toolkit import PromptSession
from prompt_toolkit.application import create_app_session
from prompt_toolkit.completion import CompleteEvent, DummyCompleter
from prompt_toolkit.data_structures import Size
from prompt_toolkit.document import Document
from prompt_toolkit.history import FileHistory
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.output.plain_text import PlainTextOutput
from prompt_toolkit.output.vt100 import Vt100_Output
from rich.console import Console

from loop import (
    AgentRunStopReason,
    AnswerCompleted,
    AnswerDelta,
    CommandContext,
    CommandManager,
    ConsoleInteraction,
    Loop,
    Message,
    ModelInfo,
    PermissionManager,
    Response,
    ResponseCompleted,
    RunMetrics,
    Session,
    SessionController,
    SessionManager,
    SQLiteSessionStore,
    ToolCall,
    ToolCallCompleted,
    ToolRegistry,
    ToolResult,
    delete_path,
)
from loop.configuration import ConfigurationCommands, ConfigurationManager
from loop.conversation import ConversationCommands
from loop.conversation.interaction import ApprovalInteraction
from loop.interaction import prompt_with_context
from loop.models import ReasoningConfiguration
from loop.session import LocalSessionNameGenerator
from loop.tooling import ToolContext
from loop.workspace import Workspace
from tests.backend_doubles import model_backend

pytestmark = pytest.mark.integration


def save_completed_turn(sessions, prompt, answer, *, input_id=None):
    """Persist a settled user turn and its assistant reply in the session under test."""
    sessions.add_user_message(prompt, input_id=input_id)
    run = sessions.begin_run()
    sessions.add_messages([Message(role="assistant", content=answer)])
    sessions.record_run(
        AgentRunStopReason.COMPLETED,
        run.started_at,
        RunMetrics(
            active_duration_seconds=0,
            model_duration_seconds=0,
            tool_duration_seconds=0,
            item_count=len(sessions.messages),
            message_count=len(sessions.messages),
        ),
    )


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="Requires POSIX FIFO support")
@pytest.mark.parametrize("async_mode", [False, True])
def test_recovery_error_safely_renders_untrusted_fifo_name(tmp_path, async_mode):
    """A failed retry displays a literal filename without executing terminal controls."""
    target = tmp_path / "owned_\x1b[2J_marker"
    os.mkfifo(target)
    output = StringIO()
    source = ConsoleInteraction(
        console=Console(file=output, force_terminal=True, color_system=None, width=120),
        session=Mock(),
        choices_session=Mock(),
    )
    source.confirm = Mock(return_value=True)
    source.confirm_async = AsyncMock(return_value=True)
    backend = model_backend(default_model="fixture")
    sessions = SessionManager()
    sessions.add_user_message("Synthetic delete request")
    sessions.begin_run()
    call = ToolCall(
        call_id="owned",
        name="delete_path",
        arguments=json.dumps({"path": str(target)}),
    )
    sessions.add_response(Response(answer="", reasoning="", tool_calls=(call,), items=(call,)))
    sessions.record_tool_execution_started(call.call_id)
    restored = SessionManager(session=Session.deserialize(sessions.session.serialize()))
    permissions = PermissionManager(tmp_path, interaction=source)
    registry = ToolRegistry([delete_path])
    loop = Loop.create_default(
        backend,
        interaction=source,
        permission_manager=permissions,
        tool_registry=registry,
        session_manager=restored,
        working_directory=tmp_path,
        session_name_generator=LocalSessionNameGenerator(),
    )
    try:
        if async_mode:
            result = asyncio.run(loop.agent_runner.recover_session_async(confirmed=True))
        else:
            result = loop.agent_runner.recover_session(confirmed=True)
        rendered = output.getvalue()
        assert result.pending and result.result.stop_reason == "recovery_required"
        assert restored.recovery_pending and not any(
            isinstance(item, ToolResult) for item in restored.messages
        )
        assert "\x1b[2J" not in rendered and "␛[2J" in rendered
        assert target.exists()
        backend.get_response.assert_not_called()
    finally:
        registry.close()
        permissions.close()


def test_async_loop_commands_can_reserve_the_native_terminal(tmp_path):
    """An idle synchronous command hands off the terminal while its async loop awaits it."""
    output = StringIO()
    with create_pipe_input() as pipe:
        prompt = PromptSession(input=pipe, output=DummyOutput())
        source = ConsoleInteraction(session=prompt, console=Console(file=output), markdown=False)
        controller = SessionController(source)
        permissions = PermissionManager(tmp_path)
        interaction = ApprovalInteraction(controller.interaction, permissions)
        loop = Loop.create_default(
            model_backend(default_model="fixture", get_context_window=lambda _model: None),
            interaction=interaction,
            permission_manager=permissions,
            run_control=controller.control,
            working_directory=tmp_path,
            session_name_generator=LocalSessionNameGenerator(),
        )
        controller.bind_command_manager(loop.command_manager)

        def terminal_probe(context: CommandContext) -> None:
            """Reserve and release terminal input without privileged or external operations."""
            with context.interaction.terminal_context():
                context.interaction.info("terminal reserved")
            context.interaction.info("terminal released")

        loop.command_manager.register(terminal_probe)

        async def scenario():
            """Dispatch through the actual async loop and stop after terminal ownership returns."""
            completed = asyncio.Event()
            original_info = source.info

            def info(message=""):
                """Render output and observe the terminal's release on its UI owner."""
                original_info(message)
                if message == "terminal released":
                    completed.set()

            source.info = info
            task = asyncio.create_task(
                controller.run_async(
                    lambda receive: loop.run_async(input_source=receive),
                    route_idle_commands=True,
                ),
            )
            ready = asyncio.create_task(completed.wait())
            try:
                pipe.send_text("/terminal_probe\n")
                done, _ = await asyncio.wait(
                    {task, ready},
                    timeout=5,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if task in done:
                    await task
                assert completed.is_set(), "Terminal command did not finish"
                pipe.send_text("/exit\n")
                await asyncio.wait_for(task, timeout=5)
            finally:
                controller.stop()
                ready.cancel()
                await asyncio.gather(task, ready, return_exceptions=True)

        asyncio.run(scenario())

    assert "terminal reserved" in output.getvalue()
    assert "terminal released" in output.getvalue()


@pytest.mark.parametrize(
    ("open_at_startup", "bind_sessions"),
    [(False, True), (True, True), (True, False)],
)
@pytest.mark.parametrize(("use_file_history", "prefix"), [(False, "/"), (True, "/"), (True, ":")])
def test_async_loop_scopes_prompt_history_to_the_active_conversation(
    tmp_path,
    open_at_startup,
    bind_sessions,
    use_file_history,
    prefix,
):
    """Commands are recallable only while the conversation that accepted them is active."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="fixture-workspace")
    oldest = "Review the first change.\n  Include café fixtures."
    follow_up = "Check the follow-up."
    rendered = StringIO()

    def save_conversation(*prompts):
        """Persist a completed conversation with an assistant reply after each prompt."""
        saved = SessionManager(session_store=store)
        saved.rename_session(prompts[0].splitlines()[0])
        for text in prompts:
            save_completed_turn(saved, text, "Done.")
        return saved.session.id

    first = save_conversation(oldest, follow_up)
    second = save_conversation("A separate conversation.")
    saved_payloads = {
        session_id: store.load(session_id).serialize() for session_id in (first, second)
    }
    history = FileHistory(tmp_path / "prompt-history") if use_file_history else None
    if history is not None:
        history.append_string(f"{prefix}help")

    with create_pipe_input() as pipe:
        opened, drafts = asyncio.Queue(), asyncio.Queue()
        bindings = KeyBindings()

        @bindings.add("f2")
        def capture_draft(event):
            """Observe the draft after native key handling without submitting it."""
            drafts.put_nowait(event.current_buffer.text)

        def observe_prompt(_app):
            """Signal that the native editor is opening a fresh prompt."""
            opened.put_nowait(None)

        prompt = PromptSession(
            input=pipe,
            output=DummyOutput(),
            key_bindings=bindings,
            history=history,
        )
        prompt.app.on_reset += observe_prompt
        choices = PromptSession(input=pipe, output=DummyOutput())
        terminal = Console(file=rendered)
        if history is None:
            with patch("loop.interaction.console.PromptSession", side_effect=[prompt, choices]):
                source = ConsoleInteraction(console=terminal)
        else:
            source = ConsoleInteraction(console=terminal, session=prompt, choices_session=choices)
        history_updates = Mock(wraps=source.replace_input_history)
        source.replace_input_history = history_updates
        controller = SessionController(source)
        sessions = SessionManager(interaction=controller.interaction, session_store=store)
        registry = ToolRegistry()
        backend = model_backend()
        loop = Loop.create_default(
            backend,
            interaction=controller.interaction,
            session=first if open_at_startup else None,
            session_manager=sessions,
            tool_registry=registry,
            run_control=controller.control,
            working_directory=tmp_path,
            command_marker=prefix,
        )
        if bind_sessions:
            controller.bind_session_manager(sessions)
        controller.bind_command_manager(loop.command_manager)

        async def scenario():
            """Open, reload, and replace conversations while navigating the real editor."""

            async def command(text):
                """Submit a command and wait for its next editor to open."""
                pipe.send_text(f"{prefix + text if text else ''}\n")
                await opened.get()

            async def recall(keys, expected):
                """Send terminal navigation keys followed by a draft observation."""
                pipe.send_text(keys + "\x1bOQ")
                assert await drafts.get() == expected

            task = asyncio.create_task(
                controller.run_async(
                    lambda receive: loop.run_async(input_source=receive),
                    route_idle_commands=True,
                ),
            )
            up, down = "\x1b[A", "\x1b[B"
            try:
                async with asyncio.timeout(5):
                    await opened.get()
                    history_updates.assert_called_once_with(
                        (oldest, follow_up) if open_at_startup else (),
                        is_user_command=loop.command_manager.is_user_command,
                    )
                    if not open_at_startup:
                        await recall(up, "")
                        await command(f"resume {first}")
                    await recall(up, follow_up)
                    await recall(up, oldest)
                    await recall(down, follow_up)
                    await recall(down, "")

                    await command("help")
                    await recall(up, f"{prefix}help")
                    await command("")

                    await command(f"resume {first}")
                    await recall(up * 4, oldest)
                    await recall(down * 3, "")

                    await command("help")
                    await command(f"sessions resume {second}")
                    await recall(up * 3, "A separate conversation.")
                    await recall(down, "")

                    await command("help")
                    await command("new")
                    await recall(up, "")
                    await command("help")
                    await recall(up, f"{prefix}help")
                    await recall(down, "")
                    pipe.send_text(f"{prefix}exit\n")
                    await asyncio.shield(task)
            finally:
                controller.stop()
                await asyncio.gather(task, return_exceptions=True)

        try:
            asyncio.run(scenario())
        finally:
            registry.close()

    backend.get_response_async.assert_not_called()
    assert rendered.getvalue().count("Available commands:") == 5
    assert {item.id: store.load(item.id).serialize() for item in store.list()} == saved_payloads
    assert loop.session.messages == []
    if history is not None:
        assert list(history.load_history_strings()) == [f"{prefix}help"]


@pytest.mark.parametrize(
    ("marker", "saved", "edit"),
    [("/", "/help", ""), ("/", "/help", " with details"), (":", ":help", ""), ("/", "q", "")],
)
def test_native_history_submits_saved_literal_messages_without_dispatch(
    tmp_path,
    marker,
    saved,
    edit,
):
    """Recalled literal messages reach both the model and the supplied history."""
    rendered = StringIO()
    history = FileHistory(tmp_path / "prompt-history")
    with create_pipe_input() as pipe:
        opened = asyncio.Queue()
        completed = asyncio.Event()
        prompt = PromptSession(input=pipe, output=DummyOutput(), history=history)

        def observe_prompt(_app):
            """Signal that the native editor is opening a new input request."""
            opened.put_nowait(None)

        prompt.app.on_reset += observe_prompt
        source = ConsoleInteraction(
            session=prompt,
            choices_session=PromptSession(input=pipe, output=DummyOutput()),
            console=Console(file=rendered),
        )
        original_metrics = source.run_metrics

        def observe_response(metrics):
            """Signal model completion after the recalled input reaches the conversation."""
            original_metrics(metrics)
            if metrics.message_count == 4:
                completed.set()

        source.run_metrics = observe_response
        controller = SessionController(source)
        sessions = SessionManager(interaction=controller.interaction)
        queued = sessions.queue_input(saved, priority=1, bypass_commands=True)
        sessions.mark_input_delivered(queued.input_id)
        sessions.rename_session("Literal input")
        save_completed_turn(sessions, saved, "Prior reply", input_id=queued.input_id)
        session_id = sessions.session.id
        sessions.new_session()

        async def respond(**_kwargs):
            """Provide one local response without a network or tool call."""
            reply = Message(role="assistant", content="New reply")
            yield ResponseCompleted(answer=reply.content, items=(reply,))

        registry = ToolRegistry()
        loop = Loop.create_default(
            model_backend(get_response_async=respond),
            interaction=controller.interaction,
            session_manager=sessions,
            tool_registry=registry,
            run_control=controller.control,
            working_directory=tmp_path,
            command_marker=marker,
        )
        controller.bind_session_manager(sessions)
        controller.bind_command_manager(loop.command_manager)

        async def scenario():
            """Submit history navigation and manually typed commands through real input."""
            task = asyncio.create_task(
                controller.run_async(
                    lambda receive: loop.run_async(input_source=receive),
                    route_idle_commands=True,
                ),
            )
            try:
                async with asyncio.timeout(5):
                    await opened.get()
                    pipe.send_text(f"{marker}resume {session_id}\n")
                    await opened.get()
                    pipe.send_text(f"{marker}help\n")
                    await opened.get()
                    pipe.send_text(f"\x1b[A\x1b[A{edit}\n")
                    await completed.wait()
                    await opened.get()
                    pipe.send_text(f"{marker}help\n")
                    await opened.get()
                    pipe.send_text("q\n")
                    await asyncio.shield(task)
            finally:
                controller.stop()
                await asyncio.gather(task, return_exceptions=True)

        try:
            asyncio.run(scenario())
        finally:
            registry.close()

    assert [item.content for item in loop.messages if isinstance(item, Message)] == [
        saved,
        "Prior reply",
        saved + edit,
        "New reply",
    ]
    assert rendered.getvalue().count("Available commands:") == 2
    assert list(history.load_history_strings()) == [saved + edit]


def test_async_loop_dispatches_model_commands_without_blocking_the_ui(tmp_path):
    """Model catalog commands use the bounded worker and mailbox in the async application."""
    output = StringIO()
    backend_threads = []
    with create_pipe_input() as pipe:
        prompt = PromptSession(input=pipe, output=DummyOutput())
        source = ConsoleInteraction(session=prompt, console=Console(file=output), markdown=False)
        controller = SessionController(source)
        table_rendered = asyncio.Event()
        model_selected = asyncio.Event()
        original_table = source.table
        original_info = source.info

        def get_models():
            """Return a local model fixture for synchronous callers."""
            backend_threads.append(get_ident())
            return [ModelInfo(id="fixture")]

        async def get_models_async():
            """Record the owner thread and return a local asynchronous catalog fixture."""
            backend_threads.append(get_ident())
            return [ModelInfo(id="fixture")]

        async def get_context_window_async(_model):
            """Return local async context metadata for the selected fixture."""

        def observed_table(*args, **kwargs):
            """Render the catalog and signal that the mailbox command completed."""
            original_table(*args, **kwargs)
            table_rendered.set()

        def observed_info(message=""):
            """Render selection status and signal when model selection completes."""
            original_info(message)
            if message == "Using model: fixture":
                model_selected.set()

        source.table = observed_table
        source.info = observed_info
        loop = Loop.create_default(
            model_backend(
                default_model="fixture",
                get_context_window=lambda _model: None,
                get_models=get_models,
                get_context_window_async=get_context_window_async,
                get_models_async=get_models_async,
            ),
            interaction=controller.interaction,
            run_control=controller.control,
            working_directory=tmp_path,
            session_name_generator=LocalSessionNameGenerator(),
        )
        controller.bind_command_manager(loop.command_manager)

        async def scenario():
            """Run the normal async controller and submit the model catalog command."""
            owner_thread = get_ident()
            task = asyncio.create_task(
                controller.run_async(
                    lambda receive: loop.run_async(input_source=receive),
                    route_idle_commands=True,
                ),
            )
            try:
                pipe.send_text("/models\n")
                await asyncio.wait_for(table_rendered.wait(), timeout=5)
                pipe.send_text("/model fixture\n")
                await asyncio.wait_for(model_selected.wait(), timeout=5)
                pipe.send_text("/exit\n")
                await asyncio.wait_for(task, timeout=5)
                return owner_thread
            finally:
                controller.stop()
                await asyncio.gather(task, return_exceptions=True)

        owner_thread = asyncio.run(scenario())

    assert len(backend_threads) == 1
    assert backend_threads == [owner_thread]
    assert "fixture" in output.getvalue()
    assert "Using model: fixture" in output.getvalue()


@pytest.mark.parametrize(
    "output_mode",
    ["terminal", "editor_redirected", "stdout_redirected", "editor_plain"],
)
def test_native_terminal_shows_model_and_tool_activity_at_live_boundaries(tmp_path, output_mode):
    """Clear live activity after execution and keep each completion in terminal output."""
    transcript = StringIO()
    transcript.isatty = lambda: True
    terminal = Vt100_Output(
        transcript,
        lambda: Size(rows=30, columns=100),
        term="xterm-256color",
        enable_cpr=False,
    )
    redirected = StringIO()
    if output_mode == "editor_plain":
        redirected.isatty = lambda: True
    plain = PlainTextOutput(redirected)
    editor_supports_activity = output_mode in {"terminal", "stdout_redirected"}
    requests = []

    async def scenario():
        """Hold the model and tool at independent gates while observing real terminal output."""
        model_entered, release_model, tool_entered, release_tool, completed = (
            asyncio.Event() for _ in range(5)
        )

        async def hold_tool() -> str:
            """Keep the registered tool active until the user can see it."""
            tool_entered.set()
            await release_tool.wait()
            return "tool data"

        async def get_response(**kwargs):
            """Block before the first event, then produce one tool call and a final answer."""
            requests.append(kwargs["input"])
            if len(requests) == 1:
                model_entered.set()
                await release_model.wait()
                call = ToolCall(call_id="call", name="hold_tool", arguments="{}")
                yield ToolCallCompleted(call=call)
                yield ResponseCompleted(items=(call,))
            else:
                yield AnswerDelta(text="fixture answer")
                yield ResponseCompleted(answer="fixture answer")

        with (
            create_pipe_input() as pipe,
            create_app_session(
                input=pipe,
                output=plain if output_mode == "stdout_redirected" else terminal,
            ),
        ):
            editor = PromptSession(output=terminal if editor_supports_activity else plain)
            source = ConsoleInteraction(
                session=editor,
                console=Console(width=100, color_system=None),
                markdown=False,
            )
            original_metrics = source.run_metrics

            def run_metrics(value):
                """Signal that presentation reached the completed run footer."""
                original_metrics(value)
                completed.set()

            source.run_metrics = run_metrics

            async def current_frame():
                """Read the next actual prompt-toolkit screen after queued output settles."""
                await source.flush_output_async()
                redrawn = asyncio.Event()

                def rendered(_app):
                    """Signal completion of the requested redraw."""
                    redrawn.set()

                editor.app.after_render += rendered
                try:
                    editor.app.invalidate()
                    await redrawn.wait()
                    screen = editor.app.renderer.last_rendered_screen
                    return "\n".join(
                        "".join(cell.char for _, cell in sorted(row.items()))
                        for _, row in sorted(screen.data_buffer.items())
                    )
                finally:
                    editor.app.after_render -= rendered

            controller = SessionController(source)
            loop = Loop.create_default(
                model_backend(default_model="fixture", get_response_async=get_response),
                interaction=controller.interaction,
                run_control=controller.control,
                tool_registry=ToolRegistry([hold_tool]),
                working_directory=tmp_path,
                session_name_generator=LocalSessionNameGenerator(),
            )
            controller.bind_command_manager(loop.command_manager)
            task = asyncio.create_task(
                controller.run_async(lambda receive: loop.run_async(input_source=receive)),
            )
            try:
                async with asyncio.timeout(5):
                    pipe.send_text("please use the tool\n")
                    await model_entered.wait()
                    waiting_for_model = await current_frame()
                    release_model.set()
                    await tool_entered.wait()
                    waiting_for_tool = await current_frame()
                    release_tool.set()
                    await completed.wait()
                    idle = await current_frame()
                    pipe.send_text("/exit\n")
                    await task
            finally:
                controller.stop()
                await asyncio.gather(task, return_exceptions=True)
        return waiting_for_model, waiting_for_tool, idle

    waiting_for_model, waiting_for_tool, idle = asyncio.run(scenario())

    assert ("Waiting for model" in waiting_for_model) is editor_supports_activity
    assert ("Running hold_tool" in waiting_for_tool) is editor_supports_activity
    assert "Waiting for model" not in waiting_for_tool
    assert "Waiting for model" not in idle
    assert "Running hold_tool" not in idle
    assert "Waiting for model" not in redirected.getvalue()
    assert "Running hold_tool" not in redirected.getvalue()
    output = redirected.getvalue() if output_mode == "stdout_redirected" else transcript.getvalue()
    assert output.count("Model finished in ") == 2
    assert output.count("hold_tool finished in ") == 1
    assert "Model request started." not in output
    assert "Model request finished." not in output
    assert "Tool hold_tool starting." not in output
    assert "Tool hold_tool finished." not in output
    assert output.count("fixture answer") == 1
    assert len(requests) == 2


def test_async_model_check_can_select_a_fallback_without_stopping_the_loop(tmp_path):
    """A model-check fallback prompt completes through the async command mailbox."""
    output = StringIO()
    with create_pipe_input() as pipe:
        prompt = PromptSession(input=pipe, output=DummyOutput())
        source = ConsoleInteraction(session=prompt, console=Console(file=output), markdown=False)
        controller = SessionController(source)
        prompt_opened = asyncio.Event()
        model_selected = asyncio.Event()
        original_prompt_async = source.prompt_async
        original_info = source.info

        async def observed_prompt_async(*args, **kwargs):
            """Choose a replacement after model recovery asks the async UI."""
            if args and args[0] == "Select a replacement model:":
                prompt_opened.set()
                return "replacement"
            return await original_prompt_async(*args, **kwargs)

        def observed_info(message=""):
            """Render command output and observe successful fallback selection."""
            original_info(message)
            if message == "Using model: replacement":
                model_selected.set()

        async def get_models_async():
            """Return the local async catalog used by model-check recovery."""
            return [ModelInfo(id="replacement"), ModelInfo(id="other")]

        async def get_context_window_async(_model):
            """Return local async context metadata for the selected replacement."""
            return 4096

        source.prompt_async = observed_prompt_async
        source.info = observed_info
        loop = Loop.create_default(
            model_backend(
                default_model=None,
                get_context_window=lambda _model: 4096,
                get_models=lambda: [ModelInfo(id="replacement"), ModelInfo(id="other")],
                get_context_window_async=get_context_window_async,
                get_models_async=get_models_async,
            ),
            interaction=controller.interaction,
            run_control=controller.control,
            working_directory=tmp_path,
            session_name_generator=LocalSessionNameGenerator(),
        )
        controller.bind_command_manager(loop.command_manager)

        async def scenario():
            """Run model recovery through the production controller and stop cleanly."""
            task = asyncio.create_task(
                controller.run_async(
                    lambda receive: loop.run_async(input_source=receive),
                    route_idle_commands=True,
                ),
            )
            try:
                pipe.send_text("/check\n")
                await asyncio.wait_for(prompt_opened.wait(), timeout=5)
                await asyncio.wait_for(model_selected.wait(), timeout=5)
                pipe.send_text("/exit\n")
                await asyncio.wait_for(task, timeout=5)
            finally:
                controller.stop()
                await asyncio.gather(task, return_exceptions=True)

        asyncio.run(scenario())

    assert "Using model: replacement" in output.getvalue()
    assert loop.model == "replacement"


@pytest.mark.parametrize(
    "mode",
    ["queue", "interrupt", "steer", "default-queue", "default-steer", "recall-steer"],
)
def test_native_input_queues_and_controls_active_model_execution(tmp_path, mode):
    """A real editor queues durable input and controls execution while its model is active."""
    output = StringIO()
    release = Event()
    requests = []
    with create_pipe_input() as pipe:
        prompt = PromptSession(input=pipe, output=DummyOutput())
        source = ConsoleInteraction(session=prompt, console=Console(file=output), markdown=False)
        controller = SessionController(
            source,
            input_mode="steer" if mode in {"default-steer", "recall-steer"} else "queue",
        )

        async def scenario():
            """Submit queued input before releasing the first model operation."""
            working, queued, completed, interrupted, recalled = (asyncio.Event() for _ in range(5))
            original_info, original_metrics = source.info, source.run_metrics
            metrics = []

            def info(text=""):
                """Capture real output and expose deterministic user-visible boundaries."""
                original_info(text)
                if text == "model waiting":
                    working.set()
                elif text.startswith(("Queued input", "Steering accepted")):
                    queued.set()
                elif text.startswith("Interrupt requested"):
                    interrupted.set()
                elif text == "Pending message moved to the editor.":
                    recalled.set()

            def run_metrics(value):
                """Observe the second durable run completion before requesting shutdown."""
                original_metrics(value)
                metrics.append(value)
                if len(metrics) == (1 if mode == "recall-steer" else 3 if mode == "steer" else 2):
                    completed.set()

            def get_response(**kwargs):
                """Simulate model I/O without any remote service or real network."""
                requests.append(kwargs["input"])
                if len(requests) == 1:
                    controller.interaction.info("model waiting")
                    release.wait()
                answer = f"answer {len(requests)}"
                return [
                    AnswerCompleted(text=answer),
                    ResponseCompleted(
                        answer=answer,
                        items=(Message(role="assistant", content=answer),),
                    ),
                ]

            source.info, source.run_metrics = info, run_metrics
            backend = model_backend(
                default_model="local",
                get_context_window=lambda _model: None,
                prepare_context=list,
                get_response=get_response,
            )
            sessions = SessionManager(interaction=controller.interaction)
            loop = Loop.create_default(
                backend,
                interaction=controller.interaction,
                run_control=controller.control,
                session_manager=sessions,
                working_directory=tmp_path,
                session_name_generator=LocalSessionNameGenerator(),
            )
            controller.bind_session_manager(sessions)
            task = asyncio.create_task(
                controller._run_sync_callback_async(lambda receive: loop.run(input_source=receive)),
            )
            try:
                pipe.send_text("first\n")
                await working.wait()
                pipe.send_text(
                    "second\n"
                    if mode in {"default-queue", "default-steer", "recall-steer"}
                    else "/queue second\n",
                )
                await asyncio.wait_for(queued.wait(), timeout=5)
                assert len(requests) == 1
                if mode in {"interrupt", "steer"}:
                    pipe.send_text("/steer correction\n" if mode == "steer" else "/interrupt\n")
                    await interrupted.wait()
                if mode == "recall-steer":
                    pipe.send_text("/recall\n")
                    await recalled.wait()
                release.set()
                await completed.wait()
                if mode == "recall-steer":
                    controller.stop()
                else:
                    pipe.send_text("/exit\n")
                await task
                return loop
            finally:
                release.set()
                controller.stop()
                await asyncio.gather(task, return_exceptions=True)

        loop = asyncio.run(scenario())

    if mode == "recall-steer":
        expected = ["first", "answer 1"]
        assert [
            event.stop_reason for event in loop.session.events if event.type == "run_completed"
        ] == ["completed"]
    elif mode in {"queue", "default-queue", "default-steer"}:
        expected = ["first", "answer 1", "second", "answer 2"]
    elif mode == "interrupt":
        expected = ["first", "second", "answer 2"]
    else:
        expected = ["first", "correction", "answer 2", "second", "answer 3"]
    assert [item.content for item in loop.messages] == expected
    assert loop.session.recovery_state() is None
    assert loop.session.pending_inputs == ()
    assert "Queued input" in output.getvalue() or "Steering accepted" in output.getvalue()
    assert ("answer 1" if mode == "recall-steer" else "answer 2") in output.getvalue()
    assert controller.running is False


@pytest.mark.parametrize(
    ("command", "phase"),
    [
        ("/recall", "streaming"),
        ("/recall", "completed"),
        ("/edit", "streaming"),
        ("/edit", "completed"),
        ("/edit", "finishes-during-edit"),
        ("/edit", "cancelled"),
    ],
)
def test_native_edit_and_recall_open_the_draft_at_the_right_boundary(tmp_path, command, phase):
    """Recall rewinds immediately, and edit waits for Enter or cancels without interrupting."""
    workspace_id = "fixture-workspace"
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id=workspace_id)
    sessions = SessionManager(session_store=store, workspace_id=workspace_id)
    sessions.rename_session("Recall fixture")
    save_completed_turn(sessions, "earlier prompt", "earlier answer")
    session_id = sessions.session.id
    output = StringIO()
    requests = []
    streaming = phase != "completed"

    async def scenario(pipe):
        """Submit both commands through the native editor and observe the next model request."""
        first_response, stream_closed, draft_opened, replacement = (
            asyncio.Event() for _ in range(4)
        )
        finish_stream, original_completed = asyncio.Event(), asyncio.Event()
        drafts = asyncio.Queue()
        bindings = KeyBindings()

        @bindings.add("f2")
        def capture_draft(event):
            """Capture the real editor's text without changing or submitting it."""
            drafts.put_nowait(event.current_buffer.text)

        prompt = PromptSession(input=pipe, output=DummyOutput(), key_bindings=bindings)
        source = ConsoleInteraction(session=prompt, console=Console(file=output), markdown=False)
        controller = SessionController(source)
        controller.bind_session_manager(sessions)
        original_info, original_metrics = source.info, source.run_metrics

        def info(text=""):
            """Observe when the command finishes opening the editor."""
            original_info(text)
            if text.startswith(("Message recalled", "Editing the message")):
                draft_opened.set()

        def run_metrics(metrics):
            """Distinguish the completed first response from the replacement."""
            original_metrics(metrics)
            if sessions.session.user_message_texts[-1] == "replacement prompt":
                replacement.set()
            else:
                original_completed.set()
                if not streaming:
                    first_response.set()

        async def respond(**kwargs):
            """Hold generation open until it finishes naturally or is interrupted."""
            requests.append([item.content for item in kwargs["input"] if isinstance(item, Message)])
            if len(requests) == 1:
                answer = "discarded answer"
                if streaming:
                    try:
                        yield AnswerDelta(text="discarded partial response")
                        first_response.set()
                        await finish_stream.wait()
                    finally:
                        stream_closed.set()
            else:
                answer = "replacement answer"
            yield AnswerCompleted(text=answer)
            yield ResponseCompleted(
                answer=answer,
                items=(Message(role="assistant", content=answer),),
            )

        source.info, source.run_metrics = info, run_metrics
        backend = model_backend(get_response_async=respond)
        registry = ToolRegistry()
        loop = Loop.create_default(
            backend,
            interaction=controller.interaction,
            run_control=controller.control,
            session_manager=sessions,
            working_directory=tmp_path,
            tool_registry=registry,
            session_name_generator=LocalSessionNameGenerator(),
        )
        loop.register_command_provider(ConversationCommands(controller))
        controller.bind_command_manager(loop.command_manager)
        task = asyncio.create_task(
            controller.run_async(
                lambda receive: loop.run_async(input_source=receive),
                route_idle_commands=True,
            ),
        )
        try:
            async with asyncio.timeout(5):
                pipe.send_text("discarded prompt\n")
                await first_response.wait()
                pipe.send_text(f"{command}\n")
                await draft_opened.wait()
                restored = store.load(session_id)
                if command == "/recall":
                    assert stream_closed.is_set() is streaming
                    assert restored.user_message_texts == ("earlier prompt",)
                    assert restored.recovery_state() is None and restored.pending_inputs == ()
                else:
                    assert not stream_closed.is_set()
                    assert restored.user_message_texts == ("earlier prompt", "discarded prompt")
                pipe.send_text("\x1bOQ")
                assert await drafts.get() == "discarded prompt"
                if phase == "cancelled":
                    pipe.send_text("\x03\x1bOQ")
                    assert await drafts.get() == ""
                    assert not stream_closed.is_set()
                if phase in {"finishes-during-edit", "cancelled"}:
                    finish_stream.set()
                    await original_completed.wait()
                if phase != "cancelled":
                    pipe.send_text("\x15replacement prompt\n")
                    await replacement.wait()
                pipe.send_text("/exit\n")
                await task
        finally:
            finish_stream.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)
            registry.close()
            loop.command_manager.close()

    with create_pipe_input() as pipe:
        asyncio.run(scenario(pipe))

    expected = [["earlier prompt", "earlier answer", "discarded prompt"]]
    if phase != "cancelled":
        expected.append(["earlier prompt", "earlier answer", "replacement prompt"])
    assert requests == expected
    final = store.load(session_id)
    tail = (
        ["discarded prompt", "discarded answer"]
        if phase == "cancelled"
        else ["replacement prompt", "replacement answer"]
    )
    assert [item.content for item in final.messages] == ["earlier prompt", "earlier answer", *tail]
    assert final.recovery_state() is None and final.pending_inputs == ()


@pytest.mark.parametrize("phase", ["cancel", "save", "save-after-later-message"])
def test_native_edit_draft_keeps_the_selected_message_as_work_advances(tmp_path, phase):
    """The native draft survives delivery, final output, and a subsequent user's message."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="fixture-workspace")
    sessions = SessionManager(session_store=store, workspace_id="fixture-workspace")
    sessions.rename_session("Queued edit fixture")
    session_id = sessions.session.id
    requests = []
    save_edit = phase != "cancel"
    later_message = phase == "save-after-later-message"

    async def scenario(pipe):
        """Keep the native editor open while its target and later work can advance."""
        first_started, finish_first, target_started, finish_target, target_closed, queued = (
            asyncio.Event() for _ in range(6)
        )
        later_started, later_closed = asyncio.Event(), asyncio.Event()
        completed = asyncio.Queue()
        drafts = asyncio.Queue()
        bindings = KeyBindings()

        @bindings.add("f2")
        def capture_draft(event):
            """Observe the current draft without changing the buffer."""
            drafts.put_nowait(event.current_buffer.text)

        prompt = PromptSession(input=pipe, output=DummyOutput(), key_bindings=bindings)
        source = ConsoleInteraction(
            session=prompt,
            console=Console(file=StringIO()),
            markdown=False,
        )
        controller = SessionController(source)
        controller.bind_session_manager(sessions)
        original_info, original_metrics = source.info, source.run_metrics

        def info(text=""):
            """Expose when the requested message has entered the durable queue."""
            original_info(text)
            if text.startswith("Queued input"):
                queued.set()

        def run_metrics(metrics):
            """Report the latest user input when an owner finishes its run."""
            original_metrics(metrics)
            completed.put_nowait(sessions.session.user_message_texts[-1])

        async def respond(**kwargs):
            """Expose each live generation before it can finish or be interrupted."""
            history = [item.content for item in kwargs["input"] if isinstance(item, Message)]
            requests.append(history)
            user_text = history[-1]
            if user_text == "first prompt":
                yield AnswerDelta(text="first partial")
                first_started.set()
                await finish_first.wait()
            elif user_text == "queued prompt":
                try:
                    yield AnswerDelta(text="queued partial")
                    target_started.set()
                    await finish_target.wait()
                finally:
                    target_closed.set()
            elif user_text == "later prompt":
                try:
                    yield AnswerDelta(text="later partial")
                    later_started.set()
                    await asyncio.Future()
                finally:
                    later_closed.set()
            answer = f"answer to {user_text}"
            yield AnswerCompleted(text=answer)
            yield ResponseCompleted(
                answer=answer,
                items=(Message(role="assistant", content=answer),),
            )

        source.info, source.run_metrics = info, run_metrics
        registry = ToolRegistry()
        loop = Loop.create_default(
            model_backend(get_response_async=respond),
            interaction=controller.interaction,
            run_control=controller.control,
            session_manager=sessions,
            working_directory=tmp_path,
            tool_registry=registry,
            session_name_generator=LocalSessionNameGenerator(),
        )
        loop.register_command_provider(ConversationCommands(controller))
        controller.bind_command_manager(loop.command_manager)
        task = asyncio.create_task(
            controller.run_async(
                lambda receive: loop.run_async(input_source=receive),
                route_idle_commands=True,
            ),
        )
        try:
            async with asyncio.timeout(5):
                pipe.send_text("first prompt\n")
                await first_started.wait()
                pipe.send_text("/queue queued prompt\n")
                await queued.wait()
                pipe.send_text("/edit\n\x1bOQ")
                assert await drafts.get() == "queued prompt"
                pipe.send_text("\x15edited prompt\x1bOQ")
                assert await drafts.get() == "edited prompt"
                assert [item.content for item in store.load(session_id).pending_inputs] == [
                    "queued prompt",
                ]
                finish_first.set()
                assert await completed.get() == "first prompt"
                await target_started.wait()
                assert store.load(session_id).user_message_texts == (
                    "first prompt",
                    "queued prompt",
                )
                pipe.send_text("\x1bOQ")
                assert await drafts.get() == "edited prompt"
                assert not target_closed.is_set()

                if later_message:
                    assert await controller.queue_async("later prompt", source)
                    finish_target.set()
                    assert await completed.get() == "queued prompt"
                    await later_started.wait()
                    assert store.load(session_id).user_message_texts == (
                        "first prompt",
                        "queued prompt",
                        "later prompt",
                    )
                    pipe.send_text("\x1bOQ")
                    assert await drafts.get() == "edited prompt"
                    assert not later_closed.is_set()

                if save_edit:
                    pipe.send_text("\n")
                    while await completed.get() != "edited prompt":
                        pass
                else:
                    pipe.send_text("\x03\x1bOQ")
                    assert await drafts.get() == ""
                    assert not target_closed.is_set()
                    finish_target.set()
                    assert await completed.get() == "queued prompt"
                assert target_closed.is_set()
                if later_message:
                    assert later_closed.is_set()
                pipe.send_text("/exit\n")
                await task
        finally:
            finish_first.set()
            finish_target.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)
            registry.close()
            loop.command_manager.close()

    with create_pipe_input() as pipe:
        asyncio.run(scenario(pipe))

    earlier = ["first prompt", "answer to first prompt"]
    expected_requests = [["first prompt"], [*earlier, "queued prompt"]]
    if later_message:
        expected_requests.append(
            [*earlier, "queued prompt", "answer to queued prompt", "later prompt"],
        )
    final_text = "edited prompt" if save_edit else "queued prompt"
    if save_edit:
        expected_requests.append([*earlier, final_text])
    assert requests == expected_requests
    final = store.load(session_id)
    assert [item.content for item in final.messages] == [
        *earlier,
        final_text,
        f"answer to {final_text}",
    ]
    assert final.pending_inputs == () and final.recovery_state() is None


@pytest.mark.parametrize("from_history", [False, True])
def test_native_recalled_message_can_be_replaced_by_export_command(tmp_path, from_history):
    """Export the session and its provenance through the native editor after recalling a draft."""
    output = StringIO()
    release = Event()
    requests = []
    destination = tmp_path / "recalled-export.md"
    workspace = Workspace(tmp_path, tmp_path, "work-id", "Native export", "user", 1, 1)
    with create_pipe_input() as pipe:
        prompt = PromptSession(input=pipe, output=DummyOutput())
        source = ConsoleInteraction(session=prompt, console=Console(file=output), markdown=False)
        controller = SessionController(source)
        permissions = PermissionManager(tmp_path)
        interaction = ApprovalInteraction(controller.interaction, permissions)

        async def scenario():
            """Recall queued text, replace it in the real editor, and export the session."""
            working, queued, recalled, completed, exported = (asyncio.Event() for _ in range(5))
            original_info, original_metrics = source.info, source.run_metrics

            def info(text=""):
                """Observe the real controller and export messages."""
                original_info(text)
                if text == "model waiting":
                    working.set()
                elif text.startswith("Queued input"):
                    queued.set()
                elif text == "Pending message moved to the editor.":
                    recalled.set()
                elif text.startswith("Exported session"):
                    exported.set()

            def metrics(value):
                """Expose completion of the original model run."""
                original_metrics(value)
                completed.set()

            def get_response(**kwargs):
                """Hold one synthetic model response while the draft is recalled."""
                requests.append(kwargs["input"])
                controller.interaction.info("model waiting")
                release.wait()
                return [
                    AnswerCompleted(text="done"),
                    ResponseCompleted(
                        answer="done",
                        items=(Message(role="assistant", content="done"),),
                        submitted_reasoning=ReasoningConfiguration(None),
                    ),
                ]

            source.info, source.run_metrics = info, metrics
            backend = model_backend(
                default_model="local",
                get_context_window=lambda _model: None,
                prepare_context=list,
                get_response=get_response,
            )
            store = SQLiteSessionStore(
                tmp_path / "store" / "sessions.db",
                workspace_id=workspace.id,
            )
            sessions = SessionManager(
                interaction=interaction,
                session_store=store,
                workspace_id=workspace.id,
            )
            loop = Loop.create_default(
                backend,
                interaction=interaction,
                permission_manager=permissions,
                run_control=controller.control,
                session_manager=sessions,
                working_directory=tmp_path,
                session_name_generator=LocalSessionNameGenerator(),
                export_workspace=lambda: workspace,
                reasoning_effort="medium",
            )
            controller.bind_session_manager(sessions)
            loop.register_command_provider(ConversationCommands(controller))
            controller.bind_command_manager(loop.command_manager)
            task = asyncio.create_task(
                controller._run_sync_callback_async(lambda receive: loop.run(input_source=receive)),
            )
            try:
                if from_history:
                    earlier = tmp_path / "earlier-export.md"
                    pipe.send_text(f"/export destination={earlier}\n")
                    await asyncio.wait_for(exported.wait(), timeout=5)
                    exported.clear()
                pipe.send_text("first\n")
                await asyncio.wait_for(working.wait(), timeout=5)
                pipe.send_text("/queue /export literal\n" if from_history else "wrong message\n")
                await asyncio.wait_for(queued.wait(), timeout=5)
                pipe.send_text("/recall\n")
                await asyncio.wait_for(recalled.wait(), timeout=5)
                release.set()
                await asyncio.wait_for(completed.wait(), timeout=5)
                navigation = "\x1b[A" * 4 if from_history else ""
                pipe.send_text(f"{navigation}\x01\x0b/export destination={destination}\n")
                try:
                    await asyncio.wait_for(exported.wait(), timeout=5)
                except TimeoutError:
                    pytest.fail(f"Export did not finish. Output: {output.getvalue()}")
                pipe.send_text("/exit\n")
                await asyncio.wait_for(task, timeout=5)
                return loop
            finally:
                release.set()
                controller.stop()
                await asyncio.gather(task, return_exceptions=True)

        loop = asyncio.run(scenario())

    assert len(requests) == 1
    assert destination.is_file()
    transcript = destination.read_text(encoding="utf-8")
    assert "first" in transcript
    assert "- Workspace: `Native export`" in transcript
    assert f"- Workspace path: `{workspace.root}`" in transcript
    assert f"- Created at: {loop.session.created_at.isoformat()}" in transcript
    timestamps = {
        label: datetime.fromisoformat(value)
        for label, value in re.findall(
            r"^- (Last updated at|Exported at): (.+)$",
            transcript,
            re.MULTILINE,
        )
    }
    assert loop.session.created_at <= timestamps["Last updated at"] <= timestamps["Exported at"]
    assert timestamps["Last updated at"] <= loop.session.updated_at
    assert "- Reasoning: medium" in transcript
    assert "- Submitted reasoning: default" in transcript
    assert "Model: local · Reasoning: default (requested medium) · Context:" in output.getvalue()
    assert [message.content for message in loop.messages] == ["first", "done"]


def test_idle_config_command_opens_its_choice_prompt_immediately(tmp_path):
    """The config scope picker opens immediately and applies its selected scope."""
    output = StringIO()
    history = FileHistory(tmp_path / "prompt-history")
    history.append_string("Earlier message")
    configuration = ConfigurationManager(tmp_path / "config.toml")
    configuration.load()
    with create_pipe_input() as pipe:
        session = PromptSession(input=pipe, output=DummyOutput(), history=history)
        choices_session = PromptSession(input=pipe, output=DummyOutput())
        source = ConsoleInteraction(
            session=session,
            choices_session=choices_session,
            console=Console(file=output),
        )
        controller = SessionController(source)
        interaction = ApprovalInteraction(controller.interaction, PermissionManager(tmp_path))
        choice_open = asyncio.Event()
        selection_reported = asyncio.Event()
        original_prompt_async = choices_session.prompt_async

        async def observed_prompt_async(*args, **kwargs):
            """Signal when the configuration question opens in the native choices editor."""
            if args and str(args[0]).strip() == "Choose configuration scope:":
                choice_open.set()
            return await original_prompt_async(*args, **kwargs)

        choices_session.prompt_async = observed_prompt_async

        provider = ConfigurationCommands(configuration, lambda _path, _settings: "applied now")
        manager = CommandManager(providers=(provider,), interaction=interaction)
        controller.bind_command_manager(manager)
        original_info = source.info

        def info(message=""):
            """Render output and observe completion of the command selection."""
            original_info(message)
            if message.startswith("Updated app.max_agent_turns"):
                selection_reported.set()

        source.info = info

        def conversation(receive):
            """Dispatch idle commands on the conversation owner."""
            while (value := receive(DummyCompleter())) is not False:
                manager.handle_user_command(value)

        async def scenario():
            """Select a choice directly after the command opens its prompt."""
            task = asyncio.create_task(
                controller._run_sync_callback_async(conversation, route_idle_commands=True),
            )
            try:
                pipe.send_text("/config set app.max_agent_turns 100\n")
                await choice_open.wait()
                pipe.send_text("s\n")
                await selection_reported.wait()
                controller.stop()
                await task
            finally:
                controller.stop()
                await asyncio.gather(task, return_exceptions=True)

        asyncio.run(scenario())

    assert configuration.effective.app.max_agent_turns == 100
    assert configuration.source_for("app.max_agent_turns") == "session"
    assert "Input requested:" not in output.getvalue()
    assert "Save for current user" in output.getvalue()
    assert "This session only" in output.getvalue()
    assert list(history.load_history_strings()) == ["Earlier message"]


def test_active_config_command_opens_its_choice_prompt_immediately(tmp_path):
    """An active config command selects its scope in the native choices editor."""
    output = StringIO()
    release = Event()
    configuration = ConfigurationManager(tmp_path / "config.toml")
    configuration.load()
    with create_pipe_input() as pipe:
        session = PromptSession(input=pipe, output=DummyOutput())
        choices_session = PromptSession(input=pipe, output=DummyOutput())
        source = ConsoleInteraction(
            session=session,
            choices_session=choices_session,
            console=Console(file=output),
        )
        controller = SessionController(source)
        interaction = ApprovalInteraction(controller.interaction, PermissionManager(tmp_path))
        choice_open = asyncio.Event()
        selection_reported = asyncio.Event()
        working = asyncio.Event()
        original_prompt_async = choices_session.prompt_async

        async def observed_prompt_async(*args, **kwargs):
            """Signal when the active command's native scope selector opens."""
            if args and str(args[0]).strip() == "Choose configuration scope:":
                choice_open.set()
            return await original_prompt_async(*args, **kwargs)

        choices_session.prompt_async = observed_prompt_async

        provider = ConfigurationCommands(configuration, lambda _path, _settings: "applied now")
        manager = CommandManager(providers=(provider,), interaction=interaction)
        controller.bind_command_manager(manager)
        original_info = source.info

        def info(message=""):
            """Render output and observe agent activity and command completion."""
            original_info(message)
            if message == "agent working":
                working.set()
            elif message.startswith("Updated app.max_agent_turns"):
                selection_reported.set()

        source.info = info

        def conversation(receive):
            """Keep the conversation in an active run while configuration is changed."""
            assert receive(DummyCompleter()) == "start"
            with controller.control.execution():
                controller.interaction.info("agent working")
                release.wait()
            receive(DummyCompleter())

        async def scenario():
            """Select a scope while the active agent keeps running."""
            task = asyncio.create_task(controller._run_sync_callback_async(conversation))
            try:
                pipe.send_text("start\n")
                await working.wait()
                pipe.send_text("/config set app.max_agent_turns 100\n")
                await choice_open.wait()
                pipe.send_text("s\n")
                await selection_reported.wait()
                release.set()
                controller.stop()
                await task
            finally:
                release.set()
                controller.stop()
                await asyncio.gather(task, return_exceptions=True)

        asyncio.run(scenario())

    assert configuration.effective.app.max_agent_turns == 100
    assert configuration.source_for("app.max_agent_turns") == "session"
    assert "Input requested:" not in output.getvalue()
    assert "Save for current user" in output.getvalue()
    assert "This session only" in output.getvalue()


def test_pending_approval_uses_native_confirmation_ui_and_preserves_the_draft():
    """A confirmation uses its native choices UI and restores the unsent chat draft."""
    output = StringIO()
    with create_pipe_input() as pipe:
        prompt = PromptSession(input=pipe, output=DummyOutput())
        choices = PromptSession(input=pipe, output=DummyOutput())
        source = ConsoleInteraction(
            session=prompt,
            choices_session=choices,
            console=Console(file=output),
        )
        controller = SessionController(source)
        messages, approvals = [], []
        decision_open = asyncio.Event()

        async def scenario():
            """Answer the editor approval prompt, then submit the restored chat draft."""
            processed = asyncio.Event()
            ready, drafted, restored = asyncio.Event(), asyncio.Event(), asyncio.Event()
            ask = Event()
            original_info = source.info

            def info(text=""):
                """Render output and observe the agent's question setup."""
                original_info(text)
                if text == "processed":
                    processed.set()
                elif text == "ready for request":
                    ready.set()

            def observe_draft(_app):
                """Observe the unsent draft when the normal editor paints it."""
                if prompt.default_buffer.text == "unfinished draft":
                    (restored if decision_open.is_set() else drafted).set()

            prompt.app.after_render += observe_draft
            source.info = info
            original_prompt_async = choices.prompt_async

            async def observed_prompt_async(*args, **kwargs):
                """Signal when the approval question opens in the native confirmation editor."""
                if args and str(args[0]).startswith("Write? [y/n]"):
                    decision_open.set()
                return await original_prompt_async(*args, **kwargs)

            choices.prompt_async = observed_prompt_async

            def conversation(receive):
                """Separate queued conversation text from an explicit fresh approval."""
                while (message := receive(DummyCompleter())) is not False:
                    messages.append(message)
                    if message == "start":
                        controller.interaction.info("ready for request")
                        ask.wait()
                        approvals.append(controller.interaction.confirm("Write?", default=False))
                    else:
                        controller.interaction.info("processed")

            task = asyncio.create_task(controller._run_sync_callback_async(conversation))
            try:
                pipe.send_text("start\n")
                await asyncio.wait_for(ready.wait(), timeout=5)
                pipe.send_text("unfinished draft")
                await asyncio.wait_for(drafted.wait(), timeout=5)
                ask.set()
                await asyncio.wait_for(decision_open.wait(), timeout=5)
                completer = choices.default_buffer.completer
                assert [
                    completion.text
                    for completion in completer.get_completions(Document("y"), CompleteEvent())
                ] == ["yes"]
                assert [
                    completion.text
                    for completion in completer.get_completions(Document("n"), CompleteEvent())
                ] == ["no"]
                assert "Input requested:" not in output.getvalue()
                assert "Press Enter or use /respond" not in output.getvalue()
                assert approvals == []
                assert prompt.default_buffer.text == ""
                pipe.send_text("n\nbuffered review text\n")
                await asyncio.wait_for(restored.wait(), timeout=5)
                pipe.send_text("\n")
                await asyncio.wait_for(processed.wait(), timeout=5)
                pipe.send_text("/exit\n")
                await task
            finally:
                ask.set()
                controller.stop()
                await asyncio.gather(task, return_exceptions=True)

        asyncio.run(scenario())

    assert messages == ["start", "unfinished draft"]
    assert approvals == [False]


@pytest.mark.parametrize(("reply", "decision"), [("y", "allow"), ("n", "deny")])
@pytest.mark.parametrize("rows", [6, 30])
def test_scoped_approval_renders_a_complete_menu_before_restoring_chat(reply, decision, rows):
    """Display intent, scope, and shortcuts before the editor accepts a quick reply."""
    transcript = StringIO()
    output = Vt100_Output(
        transcript,
        lambda: Size(rows=rows, columns=100),
        term="xterm-256color",
        enable_cpr=False,
    )
    intro = "Command requests access to https://packages.example."
    question = "Allow this origin?"
    tool_call = "[TOOL CALL]: run_command("

    def review_scope(context: ToolContext, full: bool) -> str:
        """Ask for a choice through the interaction relayed to the tool worker."""
        assert context.interaction is not None
        answer = prompt_with_context(
            context.interaction,
            question,
            choices={
                "deny": "Deny",
                "allow": "Allow once",
                "details": "Show reduced scope" if full else "Show full scope",
            },
            index={"deny": "N", "allow": "Y", "details": "R" if full else "F"},
            expired=lambda: False,
            intro=intro + ("\nOrigin approval is required." if full else ""),
        )
        assert isinstance(answer, str)
        return answer

    async def scenario():
        """Switch the scope view and decide while a draft is suspended."""
        drafted, restored = asyncio.Event(), asyncio.Event()
        answers, first_renders = [], []
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
            editor = PromptSession(output=output)
            choices = PromptSession(output=output)
            source = ConsoleInteraction(
                session=editor,
                choices_session=choices,
                console=Console(width=100, color_system=None),
            )
            controller = SessionController(source)
            interaction = ApprovalInteraction(controller.interaction, Mock(spec=PermissionManager))
            registry = ToolRegistry((review_scope,), interaction=interaction)
            submitted = False

            def observe_draft(app):
                """Signal a live draft render before or after the two review views."""
                if not app.is_done and editor.default_buffer.text == "unfinished draft":
                    (restored if len(first_renders) == 2 else drafted).set()

            def answer_review(app):
                """Respond as soon as the approval editor renders."""
                nonlocal submitted
                if not app.is_done and not submitted:
                    first_renders.append(transcript.getvalue())
                    submitted = True
                    pipe.send_text((reply if answers else "f") + "\n")

            editor.app.after_render += observe_draft
            choices.app.after_render += answer_review

            async def conversation(receive):
                """Run both views during one turn and accept the restored message."""
                nonlocal submitted
                async with asyncio.timeout(5):
                    assert await receive(DummyCompleter()) == "start"
                    pipe.send_text("unfinished draft")
                    await drafted.wait()
                    interaction.tool_call("run_command", '{"command": "printf ok"}')
                    for full in (False, True):
                        output = await registry.call_async(
                            "review_scope",
                            json.dumps({"full": full}),
                        )
                        result = json.loads(output)
                        assert result["ok"], result.get("problem")
                        answers.append(result["result"])
                        submitted = False
                    await restored.wait()
                    pipe.send_text("\n")
                    assert await receive(DummyCompleter()) == "unfinished draft"

            try:
                pipe.send_text("start\n")
                await controller.run_async(conversation)
            finally:
                registry.close()

        assert answers == ["details", decision]
        assert len(first_renders) == 2
        for first_render, details in zip(
            first_renders,
            ("(F) Show full scope", "(R) Show reduced scope"),
            strict=True,
        ):
            rendered = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", first_render).replace("\r", "")
            intent, scope, prompt = (
                rendered.find(tool_call),
                rendered.rfind(intro),
                rendered.rfind(question),
            )
            assert 0 <= intent < scope < prompt
            assert "You:" not in rendered[scope:prompt]
            assert "Tab to browse" not in rendered
            assert rendered[prompt:].startswith(f"{question} [(N) Deny, (Y) Allow once, {details}]")

    asyncio.run(scenario())


@pytest.mark.parametrize("correction", ["Please use the existing file.", " /exit  ", "m", "allow"])
def test_scoped_tool_worker_can_send_a_message_from_an_approval(tmp_path, caplog, correction):
    """Submit steering once from the same editor that owns the approval."""
    decisions = []
    received = []

    def review_scope(context: ToolContext) -> str:
        """Request approval from a synchronous callback running on a worker."""
        answer = prompt_with_context(
            context.interaction,
            "Proceed?",
            choices={"deny": "Deny", "allow": "Allow once"},
            index={"deny": "N", "allow": "Y"},
            default="deny",
            expired=lambda: False,
            intro="Review proposed change",
            offer_message=True,
        )
        decisions.append(answer)
        return str(answer)

    async def scenario():
        """Use native editors to redirect a worker review without leaking pasted keys."""
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
            choices = PromptSession()
            source = ConsoleInteraction(console=Console(file=StringIO()), choices_session=choices)
            controller = SessionController(source)
            permissions = PermissionManager(tmp_path)
            interaction = ApprovalInteraction(controller.interaction, permissions)
            registry = ToolRegistry(
                (review_scope,),
                interaction=interaction,
                permission_manager=permissions,
            )
            opened = []

            def answer(app):
                """Paste the correction with unused typeahead when the review opens."""
                if app.is_done or choices.message in opened:
                    return
                opened.append(choices.message)
                if choices.message == "Proceed? ":
                    assert not choices.default_buffer.text
                    pipe.send_text(correction + "\ny\n")

            choices.app.after_render += answer

            async def conversation(receive):
                """Finish only after the interrupted tool leaves input ownership."""
                with controller.control.execution(async_owner=True):
                    with pytest.raises(asyncio.CancelledError):
                        await registry.call_async("review_scope", "{}")
                    assert controller.control.interrupted
                received.append(await receive(DummyCompleter()))

            try:
                async with asyncio.timeout(5):
                    await controller.run_async(conversation)
            finally:
                registry.close()
                permissions.close()
            assert opened == ["Proceed? "]
            assert list(choices.history.load_history_strings()) == []

    asyncio.run(scenario())

    assert decisions == []
    assert received == [correction]
    assert not any(
        getattr(record, "error.type", None) == "tool.callback_failed" for record in caplog.records
    )


def test_scoped_approval_reads_a_fresh_choice_after_showing_details():
    """A pasted selection from the first review cannot answer the next view."""

    async def scenario():
        """Switch views with a pasted choice, then deny on the second visible question."""
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
            choices = PromptSession()
            source = ConsoleInteraction(console=Console(file=StringIO()), choices_session=choices)
            controller = SessionController(source)
            decisions = []
            questions = []

            def answer(app):
                """Supply one answer when each new review becomes visible."""
                if not app.is_done and len(questions) == len(decisions):
                    questions.append(choices.message)
                    pipe.send_text("n\n" if decisions else "f\ny\n")

            choices.app.after_render += answer

            async def conversation(_receive):
                """Request two reviews without admitting an ordinary editor between them."""
                for scope in ("Reduced scope", "Full scope"):
                    decisions.append(
                        await controller.interaction.prompt_while_async(
                            f"Review {scope}?",
                            intro=scope,
                            choices={"details": "Details", "allow": "Allow", "deny": "Deny"},
                            index={"details": "F", "allow": "Y", "deny": "N"},
                        ),
                    )

            async with asyncio.timeout(5):
                await controller.run_async(conversation)

        assert decisions == ["details", "deny"]
        assert questions == ["Review Reduced scope? ", "Review Full scope? "]

    asyncio.run(scenario())
