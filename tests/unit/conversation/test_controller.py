"""Verify responsive mailbox admission and serialized conversation ownership."""

import asyncio
import inspect
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, suppress
from functools import partial
from queue import Empty
from threading import Event, Thread, get_ident
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from prompt_toolkit.completion import CompleteEvent, DummyCompleter, WordCompleter
from prompt_toolkit.document import Document

from loop import (
    AgentRunStopReason,
    CommandCapability,
    CommandCompletion,
    CommandContext,
    CommandManager,
    CommandRegistration,
    CompletionManager,
    CompletionValue,
    ConsoleInteraction,
    Interaction,
    MemorySessionStore,
    PermissionManager,
    ProblemException,
    RunInterrupted,
    RunMetrics,
    SessionController,
    SessionExecutionConflictError,
    SessionManager,
)
from loop.conversation import ConversationCommands, ConversationRecoveryCommands
from loop.conversation import controller as controller_module
from loop.conversation.interaction import ApprovalInteraction, MailboxInteraction
from loop.conversation.mailbox import InputMailbox
from loop.conversation.models import (
    EVENT_CONFIRM,
    EVENT_PROMPT,
    EVENT_TERMINAL,
    AdmittedConversationInput,
    InputAdmission,
    InputAdmissionKind,
    InteractionCall,
    MessageRecallOutcome,
    PendingInputPriorityOutcome,
    ResponseOutcome,
    SteeringOutcome,
)
from loop.interaction import EditDraft
from loop.models import SteeringMessage
from loop.tooling import ToolContext, ToolRegistry, tool
from tests.scheduling import deliver_callbacks


@pytest.fixture
def ui():
    """Provide async input and output doubles."""
    source = MagicMock(spec=ConsoleInteraction)
    source.response_context.side_effect = nullcontext
    source.terminal_context.side_effect = nullcontext
    source.prompt_context.side_effect = lambda _intro: nullcontext()
    return source


def read_inputs(ui, inputs):
    """Read normal UI messages from a deterministic async mailbox."""

    async def read(*_args, **_kwargs):
        """Wait for an explicitly supplied user input."""
        return await inputs.get()

    ui.prompt_async.side_effect = read


def test_mailbox_routes_async_input_through_a_bound_sync_owner(ui):
    """Bound synchronous controllers relay async prompts through their UI owner."""
    interaction = MailboxInteraction(ui)
    events = []

    def dispatch(event):
        """Return the deterministic response supplied by the controller owner."""
        events.append(event)
        return "answer"

    assert interaction.worker_calls_routed is False
    interaction.bind(dispatch)

    assert interaction.worker_calls_routed is True
    assert asyncio.run(interaction.prompt_async("Question:")) == "answer"
    assert len(events) == 1
    assert events[0].kind == EVENT_PROMPT
    assert events[0].args == ("Question:",)

    interaction.bind(None)
    assert interaction.worker_calls_routed is False


def test_controller_requires_async_input():
    """Legacy synchronous adapters remain outside the responsive controller."""
    with pytest.raises(TypeError, match="asynchronous input"):
        SessionController(MagicMock(spec=Interaction))


def test_controller_validates_and_exposes_the_active_input_mode(ui):
    """Controller mode values are restricted to the two documented active-run routes."""
    controller = SessionController(ui)

    assert controller.input_mode == "queue"
    controller.input_mode = "steer"
    assert controller.input_mode == "steer"
    with pytest.raises(ValueError, match="queue.*steer"):
        controller.input_mode = "replace"
    with pytest.raises(ValueError, match="queue.*steer"):
        SessionController(ui, input_mode="replace")


def test_controller_pause_parks_the_active_run_without_cancelling_it(ui):
    """A pause request parks the same owner until the user continues it."""
    controller = SessionController(ui)
    assert controller.request_pause() is False
    started = asyncio.Event()
    checkpoint = asyncio.Event()
    resumed = asyncio.Event()

    async def owner():
        """Hold an async run at its next safe checkpoint."""
        with controller.control.execution(async_owner=True):
            started.set()
            await checkpoint.wait()
            await controller.control.checkpoint_async()
            resumed.set()

    async def scenario():
        """Pause the run, verify it remains alive, then continue the same task."""
        task = asyncio.create_task(owner())
        await started.wait()
        assert controller.request_pause() is True
        checkpoint.set()
        await deliver_callbacks()
        assert not task.done()
        assert controller.control.cancellation_event.is_set() is False
        assert controller.control.continue_run() is True
        await task

    asyncio.run(scenario())

    assert resumed.is_set()
    assert controller.control.stopped is False


@pytest.mark.parametrize("request_completed", [False, True])
def test_controller_pause_preserves_pending_questions_and_direct_input(ui, request_completed):
    """Pause preserves pending UI work instead of revoking or cancelling it."""
    controller = SessionController(ui)
    request = InteractionCall(ui.prompt, ("Question?",), {})
    replacement = InteractionCall(ui.prompt, ("Replacement?",), {})
    if request_completed:
        request.result.set_result("already answered")
    else:
        request.result.add_done_callback(
            lambda _result: setattr(controller, "_pending", replacement),
        )
    controller._pending = request
    controller._loop = Mock()

    async def scenario():
        """Pause active execution while a separate answer is waiting."""
        answer_input = asyncio.get_running_loop().create_future()
        controller._answer_input = answer_input
        with controller.control.execution():
            assert controller.request_pause() is True
        return answer_input

    answer_input = asyncio.run(scenario())

    if request_completed:
        assert controller._pending is request
        assert request.result.result() == "already answered"
    else:
        assert controller._pending is request
        assert request.result.done() is False
    assert not answer_input.cancelled()


def test_cold_stop_rejects_when_the_run_is_idle(ui):
    """A cold stop is rejected when there is no active run to settle."""
    controller = SessionController(ui)

    assert controller.request_stop_run() is False


def test_cold_stop_preserves_the_owner_and_durable_pending_inputs(ui):
    """A cold stop leaves the controller alive and the durable mailbox intact."""
    manager = SessionManager(session_store=MemorySessionStore())
    manager.add_user_message("active request")
    manager.begin_run()
    manager.queue_input("waiting", priority=1)
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    with controller.control.execution():
        assert controller.request_stop_run() is True

    assert controller.control.stopped is False
    assert controller.control.cancellation_event.is_set() is False
    assert manager.continuable is True
    assert [item.content for item in manager.session.pending_inputs] == ["waiting"]


def test_sync_admission_wakes_an_async_recall_waiter(ui, monkeypatch):
    """A synchronous mailbox writer notifies an asynchronous mutation waiting for its lock."""
    admitted, active = asyncio.Event(), asyncio.Event()
    release = Event()
    finish = asyncio.Event()
    owner_loop = None

    class HeldMailbox(InputMailbox):
        """Hold admission while the controller owns its mailbox mutation lock."""

        def try_put(self, admission):
            """Expose the owned write before allowing the admission to finish."""
            owner_loop.call_soon_threadsafe(admitted.set)
            assert release.wait(timeout=5), "test synchronization was not released"
            return super().try_put(admission)

    monkeypatch.setattr(controller_module, "InputMailbox", HeldMailbox)
    controller = SessionController(ui)

    async def conversation(receive):
        """Keep execution active while concurrent public queue operations settle."""
        with controller.control.execution(async_owner=True):
            active.set()
            await finish.wait()

    async def scenario():
        """Recall an input while a synchronous writer still owns the mailbox lock."""
        nonlocal owner_loop
        owner_loop = asyncio.get_running_loop()
        owner = asyncio.create_task(controller.run_async(conversation))
        await active.wait()
        writer = asyncio.create_task(asyncio.to_thread(controller.queue, "recall me", ui))
        recall = None
        try:
            await admitted.wait()
            recall = asyncio.create_task(controller.recall_latest_async())
            await deliver_callbacks()
            assert not recall.done()
            release.set()
            assert await writer
            assert await asyncio.wait_for(recall, timeout=1) is MessageRecallOutcome.RECALLED
        finally:
            release.set()
            finish.set()
            await asyncio.gather(
                owner,
                writer,
                *([recall] if recall else []),
                return_exceptions=True,
            )

    asyncio.run(scenario())


def test_async_mailbox_lock_waits_without_blocking_the_event_loop(ui):
    """Async mailbox access waits for a synchronous owner and resumes when it releases."""
    controller = SessionController(ui)
    controller._mailbox_lock.acquire()

    async def scenario():
        """Hold an async acquisition until the existing lock owner releases it."""
        waiting = asyncio.create_task(controller._acquire_mailbox_lock_async())
        await deliver_callbacks()
        assert waiting.done() is False
        controller._release_mailbox_lock()
        await waiting
        controller._release_mailbox_lock()

    asyncio.run(scenario())


def test_async_mailbox_lock_retries_after_a_release_race(ui):
    """A lock released just before the wait is registered is acquired on the retry."""
    controller = SessionController(ui)
    lock = Mock()
    lock.acquire.side_effect = [False, True]
    controller._mailbox_lock = lock

    asyncio.run(controller._acquire_mailbox_lock_async())
    controller._release_mailbox_lock()

    lock.release.assert_called_once_with()


def test_mailbox_lock_release_is_safe_before_async_waiters_exist(ui):
    """Synchronous mailbox use does not require an async availability event."""
    controller = SessionController(ui)
    controller._mailbox_lock.acquire()

    controller._release_mailbox_lock()

    assert controller._mailbox_available is None


def test_controller_exposes_setup_interaction_and_a_single_execution_lifecycle(ui):
    """Setup uses the original UI and a settled controller cannot be started twice."""
    controller = SessionController(ui)
    assert controller.running is False
    assert controller.control.stopped is False
    controller.interaction.info("setup")
    ui.info.assert_called_once_with("setup")
    recognize = Mock(return_value=False)
    controller.interaction.replace_input_history(("Draft",), is_user_command=recognize)
    ui.replace_input_history.assert_called_once_with(("Draft",), is_user_command=recognize)

    controller.run(lambda _receive: None)

    assert controller.running is False
    controller.interaction.info("settled")
    with pytest.raises(RuntimeError, match="Bind the command manager before running"):
        controller.bind_command_manager(CommandManager())
    with pytest.raises(RuntimeError, match="only run once"):
        controller.run(lambda _receive: None)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("bind_sessions", [False, True])
def test_standalone_controller_sets_up_history_before_ordinary_input(
    ui,
    asynchronous,
    bind_sessions,
):
    """A standalone run prepares its own history and reports its end after direct setup."""
    controller = SessionController(ui)
    controller.interaction.replace_input_history(("Setup history",))
    controller.interaction.conversation_ended()
    ui.replace_input_history.reset_mock()
    ui.conversation_ended.reset_mock()
    commands = CommandManager(interaction=controller.interaction)
    controller.bind_command_manager(commands)
    if bind_sessions:
        sessions = SessionManager(session_store=MemorySessionStore())
        sessions.add_user_message("Saved question")
        controller.bind_session_manager(sessions)

    async def prompt(**_kwargs):
        """Check the editor at its first ordinary prompt and signal exit."""
        ui.replace_input_history.assert_called_once_with(
            ("Saved question",) if bind_sessions else (),
            is_user_command=commands.is_user_command,
        )
        return False

    def conversation(receive):
        """Read directly from the synchronous mailbox."""
        assert receive(DummyCompleter()) is False

    async def conversation_async(receive):
        """Read directly from the asynchronous mailbox."""
        assert await receive(DummyCompleter()) is False

    ui.prompt_async.side_effect = prompt
    if asynchronous:
        asyncio.run(controller.run_async(conversation_async))
    else:
        controller.run(conversation)

    ui.prompt_async.assert_awaited_once()
    ui.conversation_ended.assert_called_once_with()


def test_sync_controller_run_routes_callback_prompts_through_the_async_ui(ui):
    """A synchronous caller keeps prompt ownership on the controller's async UI loop."""
    controller = SessionController(ui)
    ui.prompt_async = AsyncMock(return_value="answer")
    answers = []

    controller.run(lambda _receive: answers.append(controller.interaction.prompt("Question?")))

    assert answers == ["answer"]
    ui.prompt_async.assert_awaited_once_with(
        "Question?",
        completer=None,
        choices=None,
        index=None,
        default=None,
        secret=False,
    )


def test_async_controller_routes_a_scoped_prompt_from_a_tool_worker(ui, tmp_path):
    """A tool-worker review reaches the native async prompt through the owner relay."""
    controller = SessionController(ui)
    manager = PermissionManager(tmp_path)
    interaction = ApprovalInteraction(controller.interaction, manager)
    ui.prompt_async.return_value = "allow"

    @tool
    def request_origin(context: ToolContext) -> str:
        """Return the answer to an origin review for a running command."""
        return context.interaction.prompt_while(
            "Allow this origin?",
            choices={"allow": "Allow"},
            index={"allow": "Y"},
            expired=lambda: False,
            intro="Command requests access to https://packages.example.",
            offer_message=True,
        )

    registry = ToolRegistry((request_origin,), interaction=interaction, permission_manager=manager)
    results = []

    async def conversation(_receive):
        """Run the tool without leaving async conversation ownership."""
        results.append(await registry.call_async("request_origin", "{}"))

    try:
        asyncio.run(controller.run_async(conversation))
    finally:
        registry.close()

    assert [json.loads(result) for result in results] == [{"ok": True, "result": "allow"}]
    ui.prompt_async.assert_awaited_once_with(
        "Allow this origin?",
        choices={"allow": "Allow"},
        index={"allow": "Y"},
        exit_commands=None,
    )
    ui.prompt_context.assert_called_once_with(
        "Command requests access to https://packages.example.",
    )


@pytest.mark.parametrize("mode", ["sync", "async", "interrupt_rejected"])
def test_permission_review_admits_a_literal_message_before_interrupting(ui, mode):
    """Durably admit steering and release the review without granting permission."""
    controller = SessionController(ui)
    if mode == "interrupt_rejected":
        controller.request_interrupt = Mock(return_value=False)
    manager = SessionManager(session_store=MemorySessionStore())
    controller.bind_session_manager(manager)
    correction = "/exit is an example, please leave the file alone."
    delivered = []

    async def prompt(question=None, **_options):
        """Let the controller suspend ordinary conversation input during the review."""
        if question is None:
            await asyncio.Future()
        pytest.fail(f"Unexpected ordinary prompt: {question}")

    ui.prompt_async.side_effect = prompt
    ui.prompt_choice_or_message_async.return_value = SteeringMessage(correction)

    async def conversation(receive):
        """Leave the permission unpublished and receive the priority input."""
        async_owner = mode == "async"
        with controller.control.execution(async_owner=async_owner):
            assert await controller.queue_async("ordinary follow-up", ui)
            review = controller.interaction.prompt_while_async(
                "Proceed?",
                intro="Review proposed change",
                choices={"deny": "Deny", "allow": "Allow"},
                index={"deny": "N", "allow": "Y"},
                offer_message=True,
            )
            if mode == "interrupt_rejected":
                assert await review is False
            else:
                with pytest.raises(asyncio.CancelledError if async_owner else RunInterrupted):
                    await review
            assert controller.control.interrupted is (mode != "interrupt_rejected")
        delivered.append(await receive(DummyCompleter()))

    async def scenario():
        """Run the real controller without leaving a blocked editor on failure."""
        async with asyncio.timeout(5):
            await controller.run_async(conversation)

    asyncio.run(scenario())

    (admission,) = delivered
    assert isinstance(admission, AdmittedConversationInput)
    assert admission.message == correction
    assert admission.bypass_commands
    events = manager.session.events
    (queued,) = (
        event for event in events if event.type == "input_queued" and event.content == correction
    )
    (settled,) = (event for event in events if event.type == "interaction_settled")
    assert events.index(queued) < events.index(settled)
    assert settled.outcome == ("answered" if mode == "interrupt_rejected" else "revoked")
    assert settled.selection is None
    assert manager.session.pending_interactions == ()
    ui.prompt_choice_or_message_async.assert_awaited_once_with(
        "Proceed?",
        choices={"deny": "Deny", "allow": "Allow"},
        index={"deny": "N", "allow": "Y"},
        default=None,
        initial=None,
    )


def test_permission_review_restores_the_message_draft_after_backpressure(ui):
    """Keep the same approval choices and unsent text when the steering queue is full."""
    controller = SessionController(ui)
    correction = SteeringMessage("Please use the existing file.")
    drafts = []

    async def prompt(question, **options):
        """Submit steering once and deny the same review after the failed admission."""
        assert question == "Proceed?"
        assert options["index"] == {"deny": "N", "allow": "Y"}
        drafts.append(options["initial"])
        return correction if len(drafts) == 1 else "deny"

    ui.prompt_choice_or_message_async.side_effect = prompt

    async def conversation(_receive):
        """Keep all waiting inputs and explicitly settle the same active permission."""
        with controller.control.execution(async_owner=True):
            for number in range(16):
                assert await controller.queue_async(f"Input {number}", ui)
            assert (
                await controller.interaction.prompt_while_async(
                    "Proceed?",
                    intro="Review proposed change",
                    choices={"deny": "Deny", "allow": "Allow"},
                    index={"deny": "N", "allow": "Y"},
                    offer_message=True,
                )
                == "deny"
            )
            assert not controller.control.interrupted
            assert controller.status_snapshot().queued_inputs == 16

    asyncio.run(controller.run_async(conversation))

    assert drafts == [None, correction]
    assert any("queue is full" in call.args[0] for call in ui.warning.call_args_list)


@pytest.mark.parametrize("answer", ["allow", SteeringMessage("Do something else.")])
def test_permission_review_expiry_retires_its_message_editor(ui, answer):
    """A bounded review cannot deliver a choice or message after its owner expires."""
    controller = SessionController(ui)
    expired = False

    async def prompt(question, **_options):
        """Retire the request as the selection or proposed text is submitted."""
        nonlocal expired
        assert question == "Proceed?"
        expired = True
        return answer

    ui.prompt_choice_or_message_async.side_effect = prompt

    async def conversation(_receive):
        """Keep execution active while the review loses its bounded owner."""
        with controller.control.execution(async_owner=True):
            assert (
                await controller.interaction.prompt_while_async(
                    "Proceed?",
                    intro="Review proposed change",
                    choices={"deny": "Deny", "allow": "Allow"},
                    index={"deny": "N", "allow": "Y"},
                    expired=lambda: expired,
                    offer_message=True,
                )
                is False
            )
            assert controller.status_snapshot().queued_inputs == 0
            assert not controller.control.interrupted

    asyncio.run(controller.run_async(conversation))

    ui.prompt_choice_or_message_async.assert_awaited_once()


@pytest.mark.parametrize("stage", ["before", "during", "expired_with_answer", "answered"])
@pytest.mark.parametrize("async_owner", [False, True])
def test_owned_question_retires_when_its_operation_ends(ui, stage, async_owner):
    """Approval wrappers preserve the whole owned prompt and retire it on expiry."""
    controller = SessionController(ui)
    manager = SessionManager(session_store=MemorySessionStore())
    controller.bind_session_manager(manager)
    interaction = ApprovalInteraction(controller.interaction, Mock(spec=PermissionManager))
    expires = Mock(return_value=False)
    if stage == "before":
        expires.side_effect = [False, True, True]
    answers = []
    options = {
        "choices": {"y": "Allow"},
        "index": {"y": "y"},
        "expired": expires,
        "intro": "Review context",
        "recorded_question": "Allow access to https://packages.example?",
    }

    async def prompt(message, **_kwargs):
        """Retire the owner while its first prompt is awaiting a response."""
        if message == "Scoped question?":
            ui.prompt_context.assert_called_once_with("Review context")
            if stage == "answered":
                return "answer"
            expires.return_value = True
            if stage == "expired_with_answer":
                return "answer"
            await asyncio.Future()
        return "next answer"

    ui.prompt_async.side_effect = prompt

    def conversation(_receive):
        """Use ordinary input again as soon as the expired request lets it proceed."""
        answers.append(interaction.prompt_while("Scoped question?", **options))
        answers.append(controller.interaction.prompt("Next question?"))

    async def conversation_async(_receive):
        """Take another input after the asynchronous scoped request settles."""
        answers.append(await interaction.prompt_while_async("Scoped question?", **options))
        answers.append(await controller.interaction.prompt_async("Next question?"))

    if async_owner:
        asyncio.run(controller.run_async(conversation_async))
    else:
        controller.run(conversation)
    assert answers == ["answer" if stage == "answered" else False, "next answer"]
    assert ui.prompt_async.await_count == (1 if stage == "before" else 2)
    questions = [
        event.question
        for event in manager.session.events
        if event.type == "interaction_requested" and event.question is not None
    ]
    assert questions == ([] if stage == "before" else [options["recorded_question"]])


def test_expired_queued_prompt_keeps_the_ordinary_editor_open(ui):
    """An expired approval leaves the current draft and its editor in place."""
    controller = SessionController(ui)
    ui.current_input.return_value = "unfinished draft"

    async def scenario():
        """Expire a scoped request when it reaches the UI during ordinary input."""
        opened = asyncio.Event()
        inputs = asyncio.Queue()
        inputs.put_nowait("start")
        admission = iter((False,))

        async def edit(**_kwargs):
            """Read the first submission, then signal that a draft is open."""
            if inputs.empty():
                opened.set()
            return await inputs.get()

        async def conversation(receive):
            """Wait for the draft, retire a queued request, and keep accepting input."""
            assert await receive(DummyCompleter()) == "start"
            await opened.wait()
            assert (
                await controller.interaction.prompt_while_async(
                    "Allow this origin?",
                    choices={"allow": "Allow"},
                    index={"allow": "Y"},
                    expired=lambda: next(admission, True),
                    intro="Review context",
                )
                is False
            )
            inputs.put_nowait("continued")
            assert await receive(DummyCompleter()) == "continued"

        ui.prompt_async.side_effect = edit
        async with asyncio.timeout(5):
            await controller.run_async(conversation)

    asyncio.run(scenario())
    ui.set_current_input.assert_not_called()
    ui.prompt_context.assert_not_called()


@pytest.mark.parametrize("stage", ["queued", "open"])
def test_failed_expiry_check_settles_the_approval_before_shutdown(ui, stage):
    """A failed review ownership check reaches the waiting caller before shutdown finishes."""
    controller = SessionController(ui)

    async def scenario():
        """Fail the expiry check before terminal ownership or during the review."""
        inputs = asyncio.Queue()
        inputs.put_nowait("start")
        editor_open, review_open, review_closed = (asyncio.Event() for _ in range(3))
        owner_failed = asyncio.Event()
        failure = LookupError("review owner unavailable")
        requested = False

        def expired():
            """Accept submission, then fail while the UI checks the review owner."""
            nonlocal requested
            if requested and (stage == "queued" or review_open.is_set()):
                raise failure
            requested = True
            return False

        async def edit(message=None, **_kwargs):
            """Hold the approval editor open until the failed request releases it."""
            if message == "Allow this origin?":
                review_open.set()
                try:
                    await asyncio.Future()
                finally:
                    review_closed.set()
            if inputs.empty():
                editor_open.set()
            return await inputs.get()

        async def conversation(receive):
            """Observe the original error while waiting for the approval."""
            assert await receive(DummyCompleter()) == "start"
            await editor_open.wait()
            async with asyncio.timeout(5):
                with pytest.raises(LookupError) as caught:
                    await controller.interaction.prompt_while_async(
                        "Allow this origin?",
                        choices={"allow": "Allow"},
                        index={"allow": "Y"},
                        expired=expired,
                        intro="Review context",
                    )
                assert caught.value is failure
                owner_failed.set()

        ui.prompt_async.side_effect = edit
        with pytest.raises(LookupError) as caught:
            await controller.run_async(conversation)
        assert caught.value is failure
        assert owner_failed.is_set()
        assert review_open.is_set() == (stage == "open")
        assert review_closed.is_set() == (stage == "open")

    asyncio.run(scenario())


def test_sync_controller_run_rejects_an_active_event_loop_without_claiming_controller(ui):
    """The synchronous entry point does not nest a loop or consume the lifecycle on failure."""
    controller = SessionController(ui)
    assert not inspect.iscoroutinefunction(controller.run)
    assert inspect.iscoroutinefunction(controller.run_async)

    async def invoke():
        """Attempt synchronous execution from an async owner."""
        with pytest.raises(RuntimeError, match="await SessionController.run_async"):
            controller.run(lambda _receive: None)

    asyncio.run(invoke())

    assert controller.running is False
    assert controller._used is False


def test_controller_restores_and_records_durable_input_delivery(ui):
    """A restored mailbox item reaches its owner with its stable session identity."""
    manager = SessionManager(session_store=MemorySessionStore())
    accepted = manager.queue_input("restored message", priority=1, bypass_commands=True)
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    received = []

    def conversation(receive) -> None:
        """Read one previously accepted durable input."""
        received.append(receive(DummyCompleter()))

    async def run_controller() -> None:
        """Run the controller until the restored owner operation settles."""
        read_inputs(ui, asyncio.Queue())
        await controller._run_sync_callback_async(conversation)

    asyncio.run(run_controller())

    assert received == [
        AdmittedConversationInput(
            input_id=accepted.input_id,
            session_id=manager.session.id,
            message="restored message",
            bypass_commands=True,
        ),
    ]
    assert manager.session.pending_inputs[0].input_id == accepted.input_id
    assert manager.session.events[-1].type == "input_delivered"

    manager.add_user_message(received[0].message, input_id=received[0].input_id)
    assert manager.session.pending_inputs == ()


@pytest.mark.parametrize("synchronous", [False, True])
def test_controller_delivers_new_input_while_older_input_waits_for_recovery(ui, synchronous):
    """A newly submitted message reaches the stopped owner ahead of parked follow-ups."""
    manager = SessionManager(session_store=MemorySessionStore())
    manager.add_user_message("interrupted request")
    manager.begin_run()
    accepted = manager.queue_input("follow-up", priority=1)
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    received = []

    def conversation(receive):
        """Receive the message that implicitly authorizes recovery."""
        received.append(receive(DummyCompleter()))

    async def conversation_async(receive):
        """Receive the same admission through the native asynchronous owner."""
        received.append(await receive(DummyCompleter()))

    async def scenario():
        """Submit new text while the previous run remains recoverable."""
        inputs = asyncio.Queue()
        inputs.put_nowait("new message")
        read_inputs(ui, inputs)
        if synchronous:
            await controller._run_sync_callback_async(conversation)
        else:
            await controller.run_async(conversation_async)

    asyncio.run(scenario())

    assert len(received) == 1
    assert received[0].message == "new message"
    assert received[0].session_id == manager.session.id
    assert [event.content for event in manager.session.pending_inputs] == [
        "new message",
        "follow-up",
    ]
    delivered = [
        event.input_id for event in manager.session.events if event.type == "input_delivered"
    ]
    assert delivered == [received[0].input_id]
    assert accepted.input_id not in delivered
    ui.warning.assert_not_called()


def test_controller_persists_confirmation_decision_after_owner_settlement(ui):
    """Record the displayed confirmation and chosen answer after the UI settles."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    ui.confirm_async = AsyncMock(return_value=True)
    answers = []

    def conversation(_receive) -> None:
        """Ask the UI one confirmation through the owner mailbox."""
        answers.append(controller.interaction.confirm("Approve this request?", default=False))

    async def run_controller() -> None:
        """Settle the correlated prompt through the controller UI loop."""
        read_inputs(ui, asyncio.Queue())
        await controller._run_sync_callback_async(conversation)

    asyncio.run(run_controller())

    assert answers == [True]
    assert manager.session.pending_interactions == ()
    requested, settled = manager.session.events
    assert requested.type == "interaction_requested"
    assert requested.question == "Approve this request?"
    assert settled.type == "interaction_settled"
    assert settled.outcome == "answered"
    assert settled.selection == "Yes"
    assert "Approve this request?" in manager.session.serialize()
    assert "Yes" in manager.session.serialize()


@pytest.mark.parametrize(
    ("choices", "secret", "answer", "expected_question", "expected_selection"),
    [
        ({"allow": "Allow once", "deny": "Deny"}, False, "allow", "Choose?", "(Y) Allow once"),
        ({"allow": "Allow once", "deny": "Deny"}, False, "deny", "Choose?", "(N) Deny"),
        ({}, False, "unknown", "Choose?", None),
        (None, False, "free text secret", None, None),
        ({"allow": "Allow once"}, True, "masked secret", None, None),
    ],
)
def test_controller_records_only_nonsecret_finite_choices(
    ui,
    choices,
    secret,
    answer,
    expected_question,
    expected_selection,
):
    """Record finite decisions while omitting secret and free-text prompt content."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    ui.prompt_async = AsyncMock(return_value=answer)

    def conversation(_receive) -> None:
        """Ask one routed question using the supplied sensitivity and choices."""
        controller.interaction.prompt(
            "Choose?",
            choices=choices,
            index={"allow": "Y", "deny": "N"} if choices and len(choices) == 2 else None,
            secret=secret,
        )

    async def run_controller() -> None:
        """Settle the prompt through the controller UI loop."""
        await controller._run_sync_callback_async(conversation)

    asyncio.run(run_controller())

    requested, settled = manager.session.events
    assert requested.question == expected_question
    assert settled.selection == expected_selection
    serialized = manager.session.serialize()
    assert "free text secret" not in serialized
    assert "masked secret" not in serialized


@pytest.mark.parametrize("answer", [False, True])
def test_idle_confirmation_keeps_session_ownership_until_settlement(ui, answer):
    """Live idle confirmations exclude recovery and session switching until their answer settles."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    answers = []

    async def confirm(*_args, **_kwargs):
        """Challenge recovery while the idle command is waiting for its actual answer."""
        snapshot = store.load(manager.session.id).serialize()
        with pytest.raises(SessionExecutionConflictError):
            SessionManager(session=manager.session.id, session_store=store)
        with pytest.raises(SessionExecutionConflictError):
            manager.new_session()
        assert store.load(manager.session.id).serialize() == snapshot
        return answer

    async def conversation(_receive):
        """Ask a blocking question from session-selection admission, as idle commands do."""
        with manager.execution(allow_session_selection=True):
            answers.append(await controller.interaction.confirm_async("Replace export?"))
            manager.new_session()

    ui.confirm_async.side_effect = confirm
    previous = manager.session
    read_inputs(ui, asyncio.Queue())
    asyncio.run(controller.run_async(conversation))

    assert answers == [answer]
    persisted = store.load(previous.id)
    assert persisted.pending_interactions == ()
    assert persisted.events[-1].outcome == "answered"
    assert manager.session is not previous


def test_controller_does_not_present_interaction_when_request_commit_fails(ui):
    """A failed lifecycle write blocks the prompt and returns the storage failure to its owner."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    ui.confirm_async = AsyncMock(return_value=True)

    def conversation(_receive) -> None:
        """Request a confirmation that must first be durably registered."""
        controller.interaction.confirm("Approve this request?", default=False)

    async def run_controller() -> None:
        """Attempt the interaction while the store rejects its lifecycle record."""
        read_inputs(ui, asyncio.Queue())
        with (
            patch.object(store, "save", side_effect=OSError("store unavailable")),
            pytest.raises(OSError, match="store unavailable"),
        ):
            await controller._run_sync_callback_async(conversation)

    asyncio.run(run_controller())

    ui.confirm_async.assert_not_awaited()
    assert manager.session.pending_interactions == ()


def test_controller_does_not_acknowledge_input_when_admission_commit_fails(ui):
    """The UI reports no queue admission when durable input persistence fails."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    received = []

    def conversation(receive) -> None:
        """Wait for the input whose admission cannot be persisted."""
        received.append(receive(DummyCompleter()))

    async def run_controller() -> None:
        """Fail the durable queue write and settle the owner."""
        inputs = asyncio.Queue()
        inputs.put_nowait("unpersisted input")
        read_inputs(ui, inputs)
        with (
            patch.object(store, "save", side_effect=OSError("store unavailable")),
            pytest.raises(OSError, match="store unavailable"),
        ):
            await controller._run_sync_callback_async(conversation)

    asyncio.run(run_controller())

    assert received == [False]
    assert manager.session.pending_inputs == ()
    assert manager.messages == []
    assert not any("Queued input" in str(call.args) for call in ui.info.call_args_list)


def test_durable_sync_queue_and_steer_persist_before_admission(ui):
    """Synchronous control APIs queue durable text while execution is active."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(manager)

    with controller.control.execution():
        assert controller.queue("follow up", ui) is True
        assert controller.steer("correction", ui) is SteeringOutcome.INTERRUPTED

    assert {event.content for event in manager.session.pending_inputs} == {
        "follow up",
        "correction",
    }
    assert {item.input_id for item in controller._inbox.snapshot()} == {
        event.input_id for event in manager.session.pending_inputs
    }
    assert all(event.bypass_commands for event in manager.session.pending_inputs)


def test_sync_steer_interrupt_rejection_preserves_the_durable_input(ui):
    """An admitted correction remains durable if the active run declines interruption."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    controller.request_interrupt = Mock(return_value=False)

    with controller.control.execution():
        assert controller.steer("correction", ui) is SteeringOutcome.INTERRUPT_REJECTED

    assert [event.content for event in manager.session.pending_inputs] == ["correction"]
    assert controller._inbox.size() == 1


def test_sync_steer_without_durable_storage_preserves_legacy_outcomes(ui):
    """Standalone steering retains its bounded queue and interruption outcomes."""
    controller = SessionController(ui)
    controller.request_interrupt = Mock(return_value=True)

    with controller.control.execution():
        assert controller.steer("correction", ui) is SteeringOutcome.INTERRUPTED

    controller = SessionController(ui)
    for sequence in range(controller._inbox.capacity):
        controller._inbox.try_put(InputAdmission(1, sequence, InputAdmissionKind.MESSAGE, "queued"))
    with controller.control.execution():
        assert controller.steer("overflow", ui) is SteeringOutcome.QUEUE_FULL


def test_async_steer_and_queue_return_inactive_without_admitting_input(ui):
    """Async control APIs preserve their inactive outcomes without creating durable records."""
    controller = SessionController(ui)

    async def scenario():
        """Request both controls before an execution scope has started."""
        assert await controller.steer_async("correction", ui) is SteeringOutcome.RUN_INACTIVE
        assert await controller.queue_async("follow up", ui) is False

    asyncio.run(scenario())
    assert controller.status_snapshot().queued_inputs == 0


def test_async_steer_reports_interrupt_rejection_after_admission(ui):
    """An accepted async correction remains queued when interruption is declined."""
    controller = SessionController(ui)
    controller.request_interrupt = Mock(return_value=False)

    async def scenario():
        """Admit the correction while execution is active but decline interruption."""
        with controller.control.execution():
            return await controller.steer_async("correction", ui)

    assert asyncio.run(scenario()) is SteeringOutcome.INTERRUPT_REJECTED
    assert controller._inbox.size() == 1


def test_controller_accepts_durable_input_when_mailbox_has_capacity(ui):
    """Ordinary UI text enters durable pending state before its mailbox acknowledgment."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    controller.bind_command_manager(CommandManager())

    async def scenario():
        """Submit ordinary text through the controller admission path."""
        submitted = asyncio.get_running_loop().create_future()
        submitted.set_result("accepted")
        await controller._accept_async(submitted, route_idle_commands=False)

    asyncio.run(scenario())

    assert [event.content for event in manager.session.pending_inputs] == ["accepted"]
    assert controller._inbox.size() == 1


@pytest.mark.parametrize(
    ("submitted", "dispatch"),
    [
        ("/export", True),
        (SteeringMessage("/export from history"), False),
    ],
)
def test_recalled_input_routes_new_commands(ui, monkeypatch, submitted, dispatch):
    """A new slash command is dispatched and recalled literal messages stay text."""
    sessions = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(sessions)
    commands = CommandManager()
    handler = AsyncMock(return_value=True)
    monkeypatch.setattr(commands, "handle_user_command_async", handler)
    controller.bind_command_manager(commands)

    async def scenario():
        """Submit the replacement through the same admission boundary as the editor."""
        future = asyncio.get_running_loop().create_future()
        future.set_result(submitted)
        await controller._accept_async(future, route_idle_commands=False)
        if controller._command_task is not None:
            await controller._command_task

    asyncio.run(scenario())
    if dispatch:
        handler.assert_awaited_once()
        assert not sessions.session.pending_inputs
    else:
        handler.assert_not_awaited()
        assert [event.content for event in sessions.session.pending_inputs] == [submitted]


def test_controller_accepts_durable_input_during_its_live_run(ui):
    """A controller-owned durable run does not activate the abandoned-run recovery gate."""
    manager = SessionManager(session_store=MemorySessionStore())
    manager.add_user_message("active request")
    manager.begin_run()
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    controller.bind_command_manager(CommandManager())

    async def scenario():
        """Submit ordinary text while the controller owns an active run."""
        submitted = asyncio.get_running_loop().create_future()
        submitted.set_result("follow-up")
        with controller.control.execution():
            await controller._accept_async(submitted, route_idle_commands=False)

    asyncio.run(scenario())

    assert manager.recovery_state is not None
    assert manager.recovery_pending is True
    assert manager.continuable is True
    assert [event.content for event in manager.session.pending_inputs] == ["follow-up"]
    assert controller._inbox.size() == 1
    ui.warning.assert_not_called()


@pytest.mark.parametrize(
    ("mode", "expected_priority", "steering_pending", "interrupted"),
    [
        ("queue", 1, False, False),
        ("steer", 0, True, False),
    ],
)
def test_controller_routes_active_plain_text_through_the_configured_mode(
    ui,
    mode,
    expected_priority,
    steering_pending,
    interrupted,
):
    """Active plain text follows configured priority and interruption semantics."""
    manager = SessionManager(session_store=MemorySessionStore())
    manager.add_user_message("active request")
    manager.begin_run()
    controller = SessionController(ui, input_mode=mode)
    controller.bind_session_manager(manager)
    controller.bind_command_manager(CommandManager())

    async def scenario():
        """Submit ordinary text inside the active run's admission scope."""
        submitted = asyncio.get_running_loop().create_future()
        submitted.set_result("follow-up")
        with controller.control.execution():
            await controller._accept_async(submitted, route_idle_commands=False)
            assert controller.control.steering_pending is steering_pending
            assert controller.control.interrupted is interrupted

    asyncio.run(scenario())

    assert manager.session.pending_inputs[0].priority == expected_priority
    assert controller._inbox.size() == 1
    assert ui.warning.call_count == 0


@pytest.mark.parametrize("admitted", [False, True])
def test_controller_marks_in_memory_plain_text_steering_only_after_admission(ui, admitted):
    """In-memory steer mode marks steering only after its message enters the mailbox."""
    controller = SessionController(ui, input_mode="steer")
    controller.bind_command_manager(CommandManager())
    if not admitted:
        for sequence in range(controller._inbox.capacity):
            controller._inbox.try_put(
                InputAdmission(1, sequence, InputAdmissionKind.MESSAGE, "queued"),
            )

    async def scenario():
        """Submit plain text to an active non-durable controller."""
        submitted = asyncio.get_running_loop().create_future()
        submitted.set_result("follow-up")
        with controller.control.execution():
            await controller._accept_async(submitted, route_idle_commands=False)
            assert controller.control.steering_pending is admitted
            assert controller.control.interrupted is False

    asyncio.run(scenario())
    assert controller._inbox.size() == (1 if admitted else controller._inbox.capacity)
    assert ui.warning.call_count == (0 if admitted else 1)


def test_async_steer_input_waiting_between_runs_is_queued_for_the_next_run(ui):
    """An explicit correction remains accepted when its controller has no active run."""
    controller = SessionController(ui)

    async def scenario():
        """Keep the controller lifecycle open without activating a model run."""
        controller._loop = asyncio.get_running_loop()
        controller._ui_thread = get_ident()
        result = await controller.steer_async("correction", ui)
        fallback = await controller._enqueue_steering_async("ordinary fallback")
        controller._loop = None
        controller._ui_thread = None
        return result, fallback

    result, fallback = asyncio.run(scenario())

    assert result is SteeringOutcome.QUEUED
    assert fallback is True
    assert [
        (item.priority, str(item.message)) for item in sorted(controller._inbox.snapshot())
    ] == [
        (0, "correction"),
        (1, "ordinary fallback"),
    ]


def test_async_steer_input_between_runs_reports_a_full_mailbox(ui):
    """An explicit correction between runs is rejected visibly when capacity is exhausted."""
    controller = SessionController(ui)
    for sequence in range(controller._inbox.capacity):
        controller._inbox.try_put(
            InputAdmission(1, sequence, InputAdmissionKind.MESSAGE, "waiting"),
        )

    async def scenario():
        """Keep the controller alive between runs while the mailbox remains full."""
        controller._loop = asyncio.get_running_loop()
        controller._ui_thread = get_ident()
        result = await controller.steer_async("correction", ui)
        controller._loop = None
        controller._ui_thread = None
        return result

    assert asyncio.run(scenario()) is SteeringOutcome.QUEUE_FULL
    ui.warning.assert_called_once_with(
        "Input queue is full; this input was not accepted. Try again later.",
    )


def test_enqueue_methods_reject_new_input_after_shutdown_starts(ui):
    """Shutdown closes both synchronous and async mailbox admission without a false warning."""
    controller = SessionController(ui)
    controller._stopping = True

    async def scenario():
        """Try each asynchronous admission path after its shutdown guard is set."""
        assert await controller._enqueue_async("ordinary") is False
        with controller.control.execution():
            assert await controller._enqueue_steering_async("steering") is False

    assert controller._enqueue("ordinary") is False
    with controller.control.execution():
        assert controller._enqueue_steering("steering") is False
    asyncio.run(scenario())
    ui.warning.assert_not_called()


def test_steering_admission_reports_full_capacity_and_wakes_the_ui_owner(ui):
    """Full steering queues report rejection while accepted steering wakes the UI loop."""
    controller = SessionController(ui)
    for sequence in range(controller._inbox.capacity):
        controller._inbox.try_put(
            InputAdmission(1, sequence, InputAdmissionKind.MESSAGE, "waiting"),
        )
    with controller.control.execution():
        assert controller._enqueue_steering("overflow") is False
    ui.warning.assert_called_once_with(
        "Input queue is full; this input was not accepted. Try again later.",
    )

    controller = SessionController(ui)

    async def admit_from_ui_thread():
        """Use the synchronous library path while the current event loop owns the UI."""
        controller._loop = asyncio.get_running_loop()
        controller._ui_thread = get_ident()
        with controller.control.execution():
            assert controller._enqueue_steering("accepted") is True
        assert controller._input_signal.is_set()
        controller._loop = None
        controller._ui_thread = None

    asyncio.run(admit_from_ui_thread())


def test_async_admission_reports_full_capacity_when_requested(ui):
    """Async ordinary and steering admission report their own bounded-queue rejection."""
    controller = SessionController(ui)
    for sequence in range(controller._inbox.capacity):
        controller._inbox.try_put(
            InputAdmission(1, sequence, InputAdmissionKind.MESSAGE, "waiting"),
        )

    async def scenario():
        """Exercise the reporting async paths against a full mailbox."""
        assert await controller._enqueue_async("overflow") is False
        with controller.control.execution():
            assert await controller._enqueue_steering_async("overflow") is False

    asyncio.run(scenario())
    assert ui.warning.call_count == 2
    assert all(
        item.args[0] == "Input queue is full; this input was not accepted. Try again later."
        for item in ui.warning.call_args_list
    )


def test_controller_priority_commands_update_the_latest_waiting_message(ui):
    """Explicit priority commands durably reorder only messages still waiting in the mailbox."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    received = []

    async def scenario():
        """Run commands while a durable conversation input owner is active."""
        inputs = asyncio.Queue()
        release = asyncio.Event()
        working = asyncio.Event()
        queued_twice = asyncio.Event()
        steered = asyncio.Event()
        read_inputs(ui, inputs)
        queued_count = 0

        async def conversation(receive):
            """Hold a run while queuing, steering, then receive the priority order."""
            await receive(DummyCompleter())
            with controller.control.execution():
                controller.interaction.info("working")
                await release.wait()
            received.append((await receive(DummyCompleter())).message)
            received.append((await receive(DummyCompleter())).message)

        def report(message=""):
            """Expose command feedback as deterministic synchronization points."""
            nonlocal queued_count
            if message == "working":
                working.set()
            elif message.startswith("Queued input"):
                queued_count += 1
                if queued_count == 2:
                    queued_twice.set()
            elif message.startswith("Interrupt requested"):
                steered.set()

        ui.info.side_effect = report
        task = asyncio.create_task(controller.run_async(conversation))
        try:
            inputs.put_nowait("start")
            await working.wait()
            inputs.put_nowait("/queue first")
            inputs.put_nowait("/queue second")
            await queued_twice.wait()
            inputs.put_nowait("/steer")
            await steered.wait()
            release.set()
            await task
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())

    assert received == ["second", "first"]
    assert [
        (item.content, item.priority, item.sequence) for item in manager.session.pending_inputs
    ] == [
        ("second", 0, 2),
        ("start", 1, 0),
        ("first", 1, 1),
    ]
    assert [
        event.type for event in manager.session.events if event.type == "input_priority_changed"
    ] == ["input_priority_changed"]


def test_controller_priority_write_failure_keeps_the_mailbox_item_unchanged(ui):
    """A failed durable priority transition leaves its queued input at its previous priority."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    manager.change_input_priority_async = AsyncMock(side_effect=OSError("disk full"))

    async def scenario():
        """Queue input and fail its durable priority update before the mailbox mutation."""
        with controller.control.execution():
            assert await controller.queue_async("waiting", ui) is True
            with pytest.raises(OSError, match="disk full"):
                await controller.reprioritize_latest_async(steer=True)
            admission = await controller._get_input_async()
        return admission

    admission = asyncio.run(scenario())

    assert admission.priority == 1
    assert manager.session.pending_inputs[0].priority == 1
    assert [event.type for event in manager.session.events] == ["input_queued"]


def test_controller_reprioritization_keeps_an_unchanged_priority(ui):
    """Queueing an already ordinary input keeps its priority unchanged."""
    controller = SessionController(ui)

    async def scenario():
        """Queue an input and select the same priority again."""
        with controller.control.execution():
            assert await controller.queue_async("waiting", ui) is True
            assert await controller.reprioritize_latest_async(steer=False) is (
                PendingInputPriorityOutcome.UPDATED
            )
            assert controller.status_snapshot().queued_inputs == 1

    asyncio.run(scenario())


def test_controller_reprioritization_skips_inputs_already_delivered(ui):
    """The physical queue cannot reprioritize an input after durable delivery begins."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(manager)

    async def scenario():
        """Mark the accepted message delivered while leaving its stale envelope in the queue."""
        admission = await controller._durable_admission_async(
            "delivered",
            priority=1,
            bypass_commands=True,
        )
        assert controller._enqueue(admission.message, admission=admission) is True
        await manager.mark_input_delivered_async(admission.input_id)
        result = await controller.reprioritize_latest_async(steer=True)
        return admission, result

    admission, result = asyncio.run(scenario())

    assert result is PendingInputPriorityOutcome.NO_PENDING_INPUT
    assert controller._inbox.get_nowait() == admission
    assert manager.session.pending_inputs[0].priority == 1


def test_controller_reprioritization_reports_when_target_was_removed_during_write(ui):
    """A shutdown during durable priority persistence leaves the queue safely stopped."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(manager)

    async def remove_during_write(input_id, priority):
        """Stop the mailbox, then finish the durable priority transition."""
        controller._stop()
        manager.change_input_priority(input_id, priority)

    manager.change_input_priority_async = remove_during_write

    async def scenario():
        """Select one queued message and remove it while the persistence await is pending."""
        admission = await controller._durable_admission_async(
            "waiting",
            priority=1,
            bypass_commands=True,
        )
        assert controller._enqueue(admission.message, admission=admission) is True
        return await controller.reprioritize_latest_async(steer=True)

    assert asyncio.run(scenario()) is PendingInputPriorityOutcome.NO_PENDING_INPUT
    assert manager.session.pending_inputs[0].priority == 0
    assert controller._inbox.get_nowait().kind is InputAdmissionKind.STOP


@pytest.mark.parametrize(
    ("steer", "initial_priority", "expected_priority"),
    [(False, 0, 1), (True, 1, 0)],
)
def test_controller_reprioritizes_memory_only_input_when_storage_is_unbound(
    ui,
    steer,
    initial_priority,
    expected_priority,
):
    """Memory-only messages can move either way without a durable identity."""
    controller = SessionController(ui)
    controller._inbox.try_put(
        InputAdmission(initial_priority, 0, InputAdmissionKind.MESSAGE, "waiting"),
    )
    controller.request_interrupt = Mock(return_value=False)

    async def scenario():
        """Change a memory-only priority and decline any optional interruption."""
        if steer:
            with controller.control.execution():
                return await controller.reprioritize_latest_async(steer=steer)
        return await controller.reprioritize_latest_async(steer=False)

    result = asyncio.run(scenario())

    assert result is PendingInputPriorityOutcome.UPDATED
    assert controller._inbox.get_nowait().priority == expected_priority


def test_controller_refuses_to_reprioritize_durable_identity_without_its_manager(ui):
    """A durable identity without its owning session cannot be priority updated."""
    controller = SessionController(ui)
    controller._inbox.try_put(
        InputAdmission(
            0,
            0,
            InputAdmissionKind.MESSAGE,
            "waiting",
            input_id="input-1",
        ),
    )

    assert asyncio.run(controller.reprioritize_latest_async(steer=False)) is (
        PendingInputPriorityOutcome.NO_PENDING_INPUT
    )
    assert controller._inbox.get_nowait().priority == 0


@pytest.mark.parametrize("committed", [False, True])
def test_controller_priority_cancellation_keeps_durable_and_mailbox_state_aligned(ui, committed):
    """Cancellation leaves the mailbox unchanged or synchronizes a completed durable write."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(manager)

    async def scenario():
        """Cancel reprioritization before or just after its durable transition commits."""
        with controller.control.execution():
            assert await controller.queue_async("waiting", ui) is True

            async def cancel_priority(input_id, priority):
                """Optionally commit the update before propagating task cancellation."""
                if committed:
                    manager.change_input_priority(input_id, priority)
                raise asyncio.CancelledError

            manager.change_input_priority_async = cancel_priority
            with pytest.raises(asyncio.CancelledError):
                await controller.reprioritize_latest_async(steer=True)
            return await controller._get_input_async()

    admission = asyncio.run(scenario())
    expected_priority = 0 if committed else 1

    assert admission.priority == expected_priority
    assert manager.session.pending_inputs[0].priority == expected_priority


def test_controller_recall_does_not_remove_input_when_durable_write_fails(ui):
    """A failed recall write leaves the accepted message in the mailbox and session."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    manager.recall_input_async = AsyncMock(side_effect=OSError("disk full"))

    async def scenario():
        """Queue one durable input and attempt to recall it during active ownership."""
        with controller.control.execution():
            assert await controller.queue_async("waiting", ui) is True
            with pytest.raises(OSError, match="disk full"):
                await controller.recall_latest_async()

    asyncio.run(scenario())

    assert controller.status_snapshot().queued_inputs == 1
    assert [item.content for item in manager.session.pending_inputs] == ["waiting"]


def test_controller_recall_reports_empty_and_supports_memory_only_inputs(ui):
    """Recall reports an empty mailbox and removes in-memory messages without storage."""
    controller = SessionController(ui)

    async def scenario():
        """Exercise the public recall boundary with no input and then one queued input."""
        assert await controller.recall_latest_async() is MessageRecallOutcome.NO_MESSAGE
        with controller.control.execution():
            assert await controller.queue_async("waiting", ui) is True
            result = await controller.recall_latest_async()
        return result

    assert asyncio.run(scenario()) is MessageRecallOutcome.RECALLED
    assert controller.status_snapshot().queued_inputs == 0


@pytest.mark.parametrize("settlement", ["delivered", "consumed"])
def test_controller_recall_skips_delivered_or_consumed_inputs(ui, settlement):
    """A pending delivery and a consumed admission both reject mailbox recall."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(manager)

    async def scenario():
        """Close an accepted input at the requested durable boundary before recall."""
        with controller.control.execution():
            assert await controller.queue_async("waiting", ui) is True
            accepted = manager.session.pending_inputs[0]
            if settlement == "delivered":
                await manager.mark_input_delivered_async(accepted.input_id)
            else:
                await manager.add_user_message_async("waiting", input_id=accepted.input_id)
            return await controller.recall_latest_async()

    if settlement == "delivered":
        with pytest.raises(ProblemException) as failure:
            asyncio.run(scenario())
        assert failure.value.problem.code == "conversation.input_awaiting_redelivery"
    else:
        assert asyncio.run(scenario()) is MessageRecallOutcome.NO_MESSAGE
    assert controller.status_snapshot().queued_inputs == 1
    assert not any(event.type == "input_recalled" for event in manager.session.events)


@pytest.mark.parametrize("committed", [False, True])
def test_controller_recall_cancellation_keeps_mailbox_aligned_with_durable_state(ui, committed):
    """Cancellation preserves an uncommitted input or removes a durably recalled one."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(manager)

    async def scenario():
        """Cancel before or after the session has persisted the recalled outcome."""
        with controller.control.execution():
            assert await controller.queue_async("waiting", ui) is True
            accepted = manager.session.pending_inputs[0]

            async def cancel_recall(input_id):
                """Optionally commit the terminal event before propagating cancellation."""
                if committed:
                    manager.recall_input(input_id)
                raise asyncio.CancelledError

            manager.recall_input_async = cancel_recall
            with pytest.raises(asyncio.CancelledError):
                await controller.recall_latest_async()
            return accepted.input_id

    asyncio.run(scenario())

    if committed:
        assert controller.status_snapshot().queued_inputs == 0
        assert manager.session.pending_inputs == ()
    else:
        assert controller.status_snapshot().queued_inputs == 1
        assert [item.content for item in manager.session.pending_inputs] == ["waiting"]


@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_controller_recall_at_idle_returns_the_last_saved_prompt(ui, saved, asynchronous):
    """An idle edit takes the saved user prompt or leaves an empty editor."""
    sessions = SessionManager(session_store=MemorySessionStore())
    if saved:
        sessions.add_user_message("/help as message text")
    controller = SessionController(ui)
    controller.bind_session_manager(sessions)
    ui.prompt_async.side_effect = ["/recall", False]

    async def conversation_async(receive):
        """Keep the async conversation idle while the edit command runs."""
        assert await receive(DummyCompleter()) is False

    def conversation(receive):
        """Keep the sync conversation idle while the edit command runs."""
        assert receive(DummyCompleter()) is False

    if asynchronous:
        asyncio.run(controller.run_async(conversation_async, route_idle_commands=True))
    else:
        controller.run(conversation, route_idle_commands=True)

    initial = ui.prompt_async.call_args_list[-1].kwargs["initial"]
    if saved:
        assert isinstance(initial, SteeringMessage) and initial == "/help as message text"
        assert sessions.session.events[-1].type == "turn_recalled"
    else:
        assert initial is None
        ui.warning.assert_called_once_with("No message to recall.")
    assert sessions.session.user_message_texts == ()


@pytest.mark.parametrize(
    "phase",
    [
        "unbound",
        "empty",
        "save",
        "write-failed",
        "session-changed",
        "message-removed",
        "later-message",
        "full",
    ],
)
def test_controller_edits_an_idle_message_only_when_its_draft_is_submitted(ui, caplog, phase):
    """Idle edits use the selected message even when its conversation has grown."""
    store = MemorySessionStore()
    sessions = SessionManager(session_store=store)
    session_id = sessions.session.id
    saved = phase not in {"unbound", "empty"}
    saved_edit = phase in {"save", "later-message"}
    if saved:
        sessions.add_user_message("original")
    controller = SessionController(ui)
    if phase != "unbound":
        controller.bind_session_manager(sessions)
    if phase == "write-failed":
        sessions.rewind_user_message_async = AsyncMock(side_effect=OSError("disk full"))

    async def scenario():
        """Observe the idle draft and acknowledge any committed replacement before exit."""
        reads = 0
        consumed = asyncio.Event()

        async def prompt(*_args, initial=None, **_kwargs):
            """Submit an edit with the selected session state at the time of saving."""
            nonlocal reads
            reads += 1
            if reads == 1:
                return "/edit"
            if reads == 2 and saved:
                assert isinstance(initial, EditDraft) and initial == "original"
                assert sessions.session.user_message_texts == ("original",)
                if phase == "session-changed":
                    sessions.new_session()
                elif phase == "message-removed":
                    message_event_id, _ = sessions.session.latest_user_message
                    await sessions.rewind_user_message_async(
                        session_id,
                        message_event_id=message_event_id,
                    )
                    await sessions.add_user_message_async("unrelated")
                elif phase == "later-message":
                    await sessions.add_user_message_async("later")
                elif phase == "full":
                    for index in range(16):
                        assert await controller.queue_async(f"follow-up {index}", ui)
                return "replacement"
            if saved_edit:
                assert initial is None
                await consumed.wait()
            elif phase in {"write-failed", "full"} and reads == 3:
                assert isinstance(initial, EditDraft) and initial == "replacement"
                return ""
            elif phase in {"session-changed", "message-removed"}:
                assert type(initial) is str and initial == "replacement"
            return False

        async def conversation(receive):
            """Consume only a correctly committed replacement as an ordinary user message."""
            admission = await receive(DummyCompleter())
            if saved_edit:
                assert admission.message == "replacement"
                await sessions.add_user_message_async(
                    admission.message,
                    input_id=admission.input_id,
                )
                consumed.set()
                admission = await receive(DummyCompleter())
            assert admission is False

        ui.prompt_async.side_effect = prompt
        async with asyncio.timeout(5):
            await controller.run_async(conversation, route_idle_commands=True)

    asyncio.run(scenario())

    if not saved:
        ui.warning.assert_called_once_with("No message to edit.")
        return
    expected = ("replacement",) if saved_edit else ("original",)
    if phase == "message-removed":
        expected = ("unrelated",)
    assert store.load(session_id).user_message_texts == expected
    if phase == "write-failed":
        assert ui.report.call_args.args[0].code == "conversation.edit_failed"
        assert "Could not save the edit" in caplog.text
    if phase == "full":
        assert len(store.load(session_id).pending_inputs) == 16


def test_controller_recalls_the_newest_parked_input_before_rewinding(ui):
    """An accepted input parked outside the live mailbox still takes precedence."""
    sessions = SessionManager(session_store=MemorySessionStore())
    sessions.add_user_message("still recoverable")
    sessions.queue_input("first waiting", priority=0)
    newest = sessions.queue_input("newest waiting", priority=1)
    controller = SessionController(ui)
    controller.bind_session_manager(sessions)
    ui.prompt_async.side_effect = ["/recall", False]

    async def conversation(receive):
        """Park ordinary admissions behind the session's recovery gate."""
        assert await receive(DummyCompleter()) is False

    asyncio.run(controller.run_async(conversation, route_idle_commands=True))

    assert sessions.session.user_message_texts == ("still recoverable",)
    assert sessions.session.events[-1].input_id == newest.input_id
    assert ui.prompt_async.call_args_list[-1].kwargs["initial"] == newest.content
    assert [event.content for event in sessions.session.pending_inputs] == ["first waiting"]


@pytest.mark.parametrize("command", ["/edit", "/recall"])
def test_controller_does_not_skip_the_latest_input_when_redelivery_is_parked(ui, command):
    """An unconsumed delivery restored after restart protects all earlier prompts."""
    store = MemorySessionStore()
    original = SessionManager(session_store=store)
    original.add_user_message("still recoverable")
    original.queue_input("first waiting", priority=1)
    newest = original.queue_input("awaiting redelivery", priority=0)
    original.mark_input_delivered(newest.input_id)
    sessions = SessionManager(session=original.session.id, session_store=store)
    assert sessions.recovery_pending and not sessions.queued_input_can_resume
    controller = SessionController(ui)
    controller.bind_session_manager(sessions)
    ui.prompt_async.side_effect = [command, False]

    async def conversation(receive):
        """Keep both admissions parked behind the session's recovery gate."""
        assert await receive(DummyCompleter()) is False

    asyncio.run(controller.run_async(conversation, route_idle_commands=True))

    assert sessions.session.events == original.session.events
    assert ui.prompt_async.call_args_list[-1].kwargs["initial"] is None
    assert ui.report.call_args.args[0].code == "conversation.input_awaiting_redelivery"


@pytest.mark.parametrize(
    ("phase", "command"),
    [
        ("active", "/recall"),
        ("preparing", "/recall"),
        ("delivered", "/recall"),
        ("rejected", "/recall"),
        ("owner-exit", "/recall"),
        ("write-failed", "/recall"),
        ("shutdown", "/recall"),
        ("shutdown-failed", "/recall"),
        ("active", "/edit"),
        ("delivered", "/edit"),
        ("shutdown", "/edit"),
        ("shutdown-failed", "/edit"),
    ],
)
def test_controller_rewinds_only_after_the_conversation_owner_settles(ui, caplog, phase, command):
    """Recall and submitted edits target the exact input after the foreground owner settles."""
    sessions = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(sessions)
    shutting_down = phase in {"shutdown", "shutdown-failed"}
    failed = phase in {"write-failed", "shutdown-failed"}
    editing = command == "/edit"

    async def scenario():
        """Join command input, run admission, settlement, and the next editor deterministically."""
        inputs, opened = asyncio.Queue(), asyncio.Queue()
        ready, requested, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        writing, settle_write, consumed = asyncio.Event(), asyncio.Event(), asyncio.Event()
        rewind = sessions.rewind_user_message_async

        async def write(*args, **kwargs):
            """Expose the storage boundary so shutdown can occur before it settles."""
            if shutting_down:
                writing.set()
                await settle_write.wait()
            if failed:
                raise OSError("disk full")
            return await rewind(*args, **kwargs)

        sessions.rewind_user_message_async = write

        async def prompt(*_args, initial=None, **_kwargs):
            """Expose each initial draft before accepting an ordinary input."""
            opened.put_nowait(initial)
            return await inputs.get()

        def info(message):
            """Observe the command while it waits for the owner to settle."""
            if message.startswith("Waiting for the current operation"):
                requested.set()

        async def conversation(receive):
            """Own the delivered input, optionally starting a cancellable agent run."""
            admission = await receive(DummyCompleter())
            if phase not in {"delivered", "rejected", "owner-exit"}:
                await sessions.add_user_message_async(
                    admission.message,
                    input_id=admission.input_id,
                )
            if phase != "active":
                ready.set()
                await release.wait()
            if phase in {"active", "preparing"}:
                with controller.control.execution(async_owner=True):
                    ready.set()
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.Future()
                    assert controller.control.interrupted
            if phase == "rejected":
                await sessions.reject_input_async(admission.input_id)
            if phase != "owner-exit":
                admission = await receive(DummyCompleter())
                if editing and not shutting_down:
                    assert admission.message == "edited input"
                    await sessions.add_user_message_async(
                        admission.message,
                        input_id=admission.input_id,
                    )
                    consumed.set()
                    admission = await receive(DummyCompleter())
                assert admission is False

        ui.prompt_async.side_effect = prompt
        ui.info.side_effect = info
        task = asyncio.create_task(controller.run_async(conversation, route_idle_commands=True))
        try:
            async with asyncio.timeout(5):
                assert await opened.get() is None
                inputs.put_nowait("change this")
                await ready.wait()
                assert await opened.get() is None
                inputs.put_nowait(command)
                if editing:
                    draft = await opened.get()
                    assert isinstance(draft, EditDraft) and draft == "change this"
                    assert not controller.control.interrupted
                    assert not requested.is_set()
                    inputs.put_nowait("edited input")
                await requested.wait()
                assert await controller.recall_latest_async() is MessageRecallOutcome.NO_MESSAGE
                release.set()
                if shutting_down:
                    await writing.wait()
                    controller.stop()
                    await deliver_callbacks()
                    settle_write.set()
                elif phase != "owner-exit":
                    if editing:
                        await consumed.wait()
                    expected = (
                        None if editing or phase in {"rejected", "write-failed"} else "change this"
                    )
                    assert await opened.get() == expected
                    inputs.put_nowait(False)
                await task
        finally:
            controller.stop()
            release.set()
            settle_write.set()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())

    if failed:
        assert sessions.session.user_message_texts == ("change this",)
        assert sessions.session.pending_inputs == ()
        ui.report.assert_called_once()
        operation = "edit" if editing else "recall"
        problem = ui.report.call_args.args[0]
        assert problem.code == f"conversation.{operation}_failed"
        assert problem.title in caplog.text
    elif editing:
        if shutting_down:
            assert sessions.session.user_message_texts == ()
            assert [item.content for item in sessions.session.pending_inputs] == ["edited input"]
            ui.warning.assert_not_called()
        else:
            assert sessions.session.user_message_texts == ("edited input",)
            assert sessions.session.pending_inputs == ()
    elif phase == "owner-exit":
        assert [event.content for event in sessions.session.pending_inputs] == ["change this"]
    elif phase == "rejected":
        assert sessions.session.user_message_texts == ()
        assert sessions.session.events[-1].type == "input_rejected"
        ui.warning.assert_called_once_with("No message to recall.")
    else:
        assert sessions.session.events[-1].type == "turn_recalled"
        assert sessions.session.user_message_texts == ()
        assert sessions.session.pending_inputs == ()
        ui.info.assert_any_call(
            "Message recalled and moved to the editor. Files and tool effects remain.",
        )


@pytest.mark.parametrize("command", ["/recall", "/edit"])
def test_rewind_abandoned_before_mailbox_ownership_preserves_the_input(ui, command):
    """Shutdown can abandon an edit or recall while its idle boundary waits for the mailbox."""
    sessions = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(sessions)

    async def scenario():
        """Stop between the owner's idle announcement and the rewind's mutation lock."""
        inputs = asyncio.Queue()
        preparing, drafting, requested, holding_mailbox, release_owner, release_writer = (
            asyncio.Event() for _ in range(6)
        )
        change_priority = sessions.change_input_priority_async

        async def change_priority_after_release(*args):
            """Hold normal queue reprioritization while the owner reaches idle."""
            holding_mailbox.set()
            await release_writer.wait()
            await change_priority(*args)

        def info(message):
            """Observe when editing opens and when the rewind starts waiting."""
            if message.startswith("Editing the message"):
                drafting.set()
            if message.startswith("Waiting for the current operation"):
                requested.set()

        async def conversation(receive):
            """Hold a delivered input before it can begin an agent run."""
            admission = await receive(DummyCompleter())
            assert admission.message == "selected"
            preparing.set()
            await release_owner.wait()
            assert await receive(DummyCompleter()) is False

        sessions.change_input_priority_async = change_priority_after_release
        ui.info.side_effect = info
        read_inputs(ui, inputs)
        task = asyncio.create_task(controller.run_async(conversation))
        background = []
        try:
            async with asyncio.timeout(5):
                inputs.put_nowait("selected")
                await preparing.wait()
                inputs.put_nowait(command)
                if command == "/edit":
                    await drafting.wait()
                    inputs.put_nowait("replacement")
                await requested.wait()
                assert await controller.queue_async("unrelated", ui)
                change = asyncio.create_task(controller.reprioritize_latest_async(steer=True))
                background.append(change)
                await holding_mailbox.wait()
                release_owner.set()
                while controller.status_snapshot().state != "Idle":
                    await deliver_callbacks()
                controller.stop()
                await deliver_callbacks()
                release_writer.set()
                await change
                await task
        finally:
            controller.stop()
            release_owner.set()
            release_writer.set()
            await asyncio.gather(task, *background, return_exceptions=True)

    asyncio.run(scenario())

    assert {item.content for item in sessions.session.pending_inputs} == {"selected", "unrelated"}
    assert all(event.type != "turn_recalled" for event in sessions.session.events)


@pytest.mark.parametrize("write_fails", [False, True])
def test_cancelled_recall_waiter_leaves_an_owned_write_to_settle(ui, write_fails):
    """A caller that leaves after writer admission cannot abort the rewind or strand the owner."""
    store = MemorySessionStore()
    sessions = SessionManager(session_store=store)
    controller = SessionController(ui)
    controller.bind_session_manager(sessions)

    async def scenario():
        """Cancel the request task while the controller owns its rewind."""
        inputs = asyncio.Queue()
        received, enter_idle, writing, finish_write = (asyncio.Event() for _ in range(4))
        rewind = sessions.rewind_user_message_async

        async def write(*args, **kwargs):
            """Allow the started write to succeed or fail after the caller cancels."""
            writing.set()
            await finish_write.wait()
            if write_fails:
                raise OSError("disk full")
            return await rewind(*args, **kwargs)

        def info(message):
            """Let the owner reach its idle boundary after recall has captured the target."""
            if message.startswith("Waiting for the current operation"):
                enter_idle.set()

        async def conversation(receive):
            """Persist the selected input and wait for the next owner acknowledgement."""
            admission = await receive(DummyCompleter())
            await sessions.add_user_message_async(admission.message, input_id=admission.input_id)
            received.set()
            await enter_idle.wait()
            assert await receive(DummyCompleter()) is False

        sessions.rewind_user_message_async = write
        ui.info.side_effect = info
        read_inputs(ui, inputs)
        task = asyncio.create_task(controller.run_async(conversation))
        recall = None
        try:
            async with asyncio.timeout(5):
                inputs.put_nowait("selected")
                await received.wait()
                recall = asyncio.create_task(controller.recall_latest_async())
                await writing.wait()
                recall.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await recall
                controller.stop()
                finish_write.set()
                await task
        finally:
            controller.stop()
            enter_idle.set()
            finish_write.set()
            if recall is not None:
                await asyncio.gather(recall, return_exceptions=True)
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())

    saved = store.load(sessions.session.id)
    assert saved.user_message_texts == (("selected",) if write_fails else ())
    assert saved.pending_inputs == ()


@pytest.mark.parametrize("cancel_driver", [False, True])
@pytest.mark.parametrize("command", ["/recall", "/edit"])
def test_controller_cancellation_during_rewind_settles_both_owners(ui, cancel_driver, command):
    """Cancellation during a rewind settles the driver and its waiting conversation owner."""
    store = MemorySessionStore()
    sessions = SessionManager(session_store=store)
    controller = SessionController(ui)
    controller.bind_session_manager(sessions)

    async def scenario():
        """Cancel either side while the idle acknowledgement is waiting on persistence."""
        inputs = asyncio.Queue()
        working, drafting, writing, release_write, received_stop = (
            asyncio.Event() for _ in range(5)
        )
        owner = None
        rewind = sessions.rewind_user_message_async

        async def write(*args, **kwargs):
            """Hold the acknowledgement after the storage commit has settled."""
            result = await rewind(*args, **kwargs)
            writing.set()
            await release_write.wait()
            return result

        def info(message):
            """Observe when the edit draft is ready for submission."""
            if message.startswith("Editing the message"):
                drafting.set()

        async def conversation(receive):
            """Release the foreground run, then wait for the controller's idle response."""
            nonlocal owner
            owner = asyncio.current_task()
            admission = await receive(DummyCompleter())
            await sessions.add_user_message_async(admission.message, input_id=admission.input_id)
            with controller.control.execution(async_owner=True):
                working.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.Future()
            assert await receive(DummyCompleter()) is False
            received_stop.set()

        sessions.rewind_user_message_async = write
        ui.info.side_effect = info
        read_inputs(ui, inputs)
        task = asyncio.create_task(controller.run_async(conversation))
        try:
            async with asyncio.timeout(5):
                inputs.put_nowait("recall this")
                await working.wait()
                inputs.put_nowait(command)
                if command == "/edit":
                    await drafting.wait()
                    inputs.put_nowait("replacement")
                await writing.wait()
                if cancel_driver:
                    task.cancel("shutdown during rewind")
                else:
                    owner.cancel("shutdown during rewind")
                    await deliver_callbacks()
                    release_write.set()
                done, _ = await asyncio.wait({task}, timeout=1)
                assert task in done
                with pytest.raises(asyncio.CancelledError, match="shutdown during rewind"):
                    await task
                assert received_stop.is_set() is cancel_driver
        finally:
            controller.stop()
            release_write.set()
            if not task.done() and owner is not None:
                owner.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())

    saved = store.load(sessions.session.id)
    assert saved.user_message_texts == ()
    assert any(event.type == "turn_recalled" for event in saved.events)
    expected = ["replacement"] if command == "/edit" else []
    assert [item.content for item in saved.pending_inputs] == expected


@pytest.mark.parametrize("action", ["/recall", "/queue"])
@pytest.mark.parametrize("earlier_steering", [False, True])
def test_withdrawn_deferred_steering_preserves_the_active_run(ui, action, earlier_steering):
    """Withdrawing the last deferred correction lets the active operation continue."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui, input_mode="steer")
    controller.bind_session_manager(manager)
    controller.bind_command_manager(
        CommandManager(providers=(ConversationCommands(controller),), interaction=ui),
    )

    async def scenario():
        """Submit steering and withdraw it before the active operation reaches its boundary."""
        inputs = asyncio.Queue()
        working, accepted, changed, release = (asyncio.Event() for _ in range(4))
        count = 0

        async def prompt(*_args, **kwargs):
            """Keep recalled text in the editor while the operation finishes."""
            if kwargs.get("initial") is not None:
                await release.wait()
            return await inputs.get()

        def report(message=""):
            """Expose admission and command completion to the test."""
            nonlocal count
            if message == "working":
                working.set()
            elif message.startswith("Steering accepted"):
                count += 1
                if count == (2 if earlier_steering else 1):
                    accepted.set()
            elif message in {
                "Pending message moved to the editor.",
                "Newest pending message set to queue priority.",
            }:
                changed.set()

        ui.prompt_async.side_effect = prompt
        ui.info.side_effect = report

        async def conversation(receive):
            """Observe the signal at the boundary following a held operation."""
            await receive(DummyCompleter())
            with controller.control.execution():
                controller.interaction.info("working")
                await release.wait()
                assert controller.control.steering_pending is earlier_steering
                assert not controller.control.cancellation_event.is_set()

        task = asyncio.create_task(controller.run_async(conversation))
        try:
            inputs.put_nowait("start")
            await working.wait()
            if earlier_steering:
                inputs.put_nowait("earlier correction")
            inputs.put_nowait("accidental answer")
            await accepted.wait()
            inputs.put_nowait(action)
            await changed.wait()
            release.set()
            await task
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    pending = [item.content for item in manager.session.pending_inputs]
    assert ("earlier correction" in pending) is earlier_steering
    assert ("accidental answer" in pending) is (action == "/queue")


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("action", ["recall", "queue"])
def test_withdrawal_ignores_steering_left_from_an_earlier_run(ui, durable, action):
    """An older waiting correction cannot keep a withdrawn run-scoped signal alive."""
    controller = SessionController(ui, input_mode="steer")
    if durable:
        controller.bind_session_manager(SessionManager(session_store=MemorySessionStore()))

    async def scenario():
        """Leave one earlier correction queued while the next run withdraws new steering."""
        inputs = asyncio.Queue()
        working, accepted, release = (asyncio.Event() for _ in range(3))
        read_inputs(ui, inputs)

        def report(message=""):
            """Expose execution and admission to the input owner."""
            if message == "working":
                working.set()
            elif message.startswith("Steering accepted"):
                accepted.set()

        ui.info.side_effect = report
        with controller.control.execution():
            assert await controller.steer_async("first", ui) is SteeringOutcome.INTERRUPTED
            assert await controller.steer_async("older waiting", ui) is SteeringOutcome.INTERRUPTED
        accepted.clear()

        async def conversation(receive):
            """Start the first correction, leaving the second in the mailbox."""
            await receive(DummyCompleter())
            with controller.control.execution():
                controller.interaction.info("working")
                await release.wait()
                assert controller.control.steering_pending is False

        task = asyncio.create_task(controller.run_async(conversation))
        try:
            await working.wait()
            inputs.put_nowait("accidental answer")
            await accepted.wait()
            if action == "recall":
                assert await controller.recall_latest_async() is MessageRecallOutcome.RECALLED
            else:
                assert await controller.reprioritize_latest_async(steer=False) is (
                    PendingInputPriorityOutcome.UPDATED
                )
            release.set()
            await task
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_recall_after_steering_boundary_preserves_the_committed_decision(ui):
    """A recall racing a committed boundary cannot make the runner resume its old batch."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui, input_mode="steer")
    controller.bind_session_manager(manager)

    async def scenario():
        """Commit steering while the durable recall write is still in progress."""
        inputs = asyncio.Queue()
        working, accepted, writing, finish_write, release = (asyncio.Event() for _ in range(5))
        read_inputs(ui, inputs)
        ui.info.side_effect = lambda message="": (
            working.set()
            if message == "working"
            else accepted.set()
            if message.startswith("Steering accepted")
            else None
        )
        recall_write = manager.recall_input_async

        async def held_recall(input_id):
            """Hold persistence until the active runner claims the steering boundary."""
            writing.set()
            await finish_write.wait()
            return await recall_write(input_id)

        manager.recall_input_async = held_recall

        async def conversation(receive):
            """Keep an operation active until the recall has completed."""
            await receive(DummyCompleter())
            with controller.control.execution():
                controller.interaction.info("working")
                await release.wait()
                assert controller.control.steering_pending is True

        task = asyncio.create_task(controller.run_async(conversation))
        recall = None
        try:
            inputs.put_nowait("start")
            await working.wait()
            inputs.put_nowait("correction")
            await accepted.wait()
            recall = asyncio.create_task(controller.recall_latest_async())
            await writing.wait()
            assert controller.control.commit_steering() is True
            finish_write.set()
            assert await recall is MessageRecallOutcome.RECALLED
            release.set()
            await task
        finally:
            finish_write.set()
            release.set()
            controller.stop()
            await asyncio.gather(task, *([recall] if recall else []), return_exceptions=True)

    asyncio.run(scenario())
    assert [item.content for item in manager.session.pending_inputs] == ["start"]


def test_recalling_explicit_steering_does_not_reverse_interruption(ui):
    """An explicit interruption remains in effect after its correction is recalled."""
    controller = SessionController(ui)

    async def scenario():
        """Interrupt an active run, then recall its pending correction."""
        with controller.control.execution():
            assert await controller.steer_async("correction", ui) is SteeringOutcome.INTERRUPTED
            assert await controller.recall_latest_async() is MessageRecallOutcome.RECALLED
            assert controller.control.interrupted is True
            assert controller.control.cancellation_event.is_set()

    asyncio.run(scenario())


@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("action", ["recall", "queue"])
def test_cancelled_withdrawal_preserves_the_deferred_steering_signal(ui, committed, action):
    """A cancelled durable withdrawal updates the signal only when its write committed."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui, input_mode="steer")
    controller.bind_session_manager(manager)

    async def scenario():
        """Admit ordinary steering through the running input reader and cancel its withdrawal."""
        inputs = asyncio.Queue()
        working, accepted, release = (asyncio.Event() for _ in range(3))
        read_inputs(ui, inputs)
        ui.info.side_effect = lambda message="": (
            working.set()
            if message == "working"
            else accepted.set()
            if message.startswith("Steering accepted")
            else None
        )

        async def conversation(receive):
            """Keep execution active until the withdrawal has settled."""
            await receive(DummyCompleter())
            with controller.control.execution():
                controller.interaction.info("working")
                await release.wait()

        async def cancel_write(input_id, *args):
            """Optionally persist the requested transition before cancellation."""
            if committed:
                if action == "recall":
                    manager.recall_input(input_id)
                else:
                    manager.change_input_priority(input_id, *args)
            raise asyncio.CancelledError

        task = asyncio.create_task(controller.run_async(conversation))
        try:
            inputs.put_nowait("start")
            await working.wait()
            inputs.put_nowait("correction")
            await accepted.wait()
            if action == "recall":
                manager.recall_input_async = cancel_write
                operation = controller.recall_latest_async()
            else:
                manager.change_input_priority_async = cancel_write
                operation = controller.reprioritize_latest_async(steer=False)
            with pytest.raises(asyncio.CancelledError):
                await operation
            assert controller.control.steering_pending is (not committed)
        finally:
            release.set()
            await task

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("edit_command", "cancel_edit"),
    [("/edit", False), ("/edit", True), ("/recall", False), ("/recall", True)],
)
def test_edit_and_recall_handle_waiting_messages_on_submission(ui, edit_command, cancel_edit):
    """Edit saves a waiting input in place, and recall closes it as soon as it opens."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    commands = CommandManager(providers=(ConversationCommands(controller),), interaction=ui)
    controller.bind_command_manager(commands)
    received = []

    async def scenario():
        """Run the editor through queue admission, recall, and optional resubmission."""
        inputs = asyncio.Queue()
        working = asyncio.Event()
        queued_twice = asyncio.Event()
        draft_ready = asyncio.Event()
        submit = asyncio.Event()
        editor_reopened = asyncio.Event()
        stopping = asyncio.Event()
        release = asyncio.Event()
        queued_count = 0

        async def prompt(*_args, **kwargs):
            """Return submitted commands and expose recalled text as an editor default."""
            initial = kwargs.get("initial")
            if initial is not None:
                if edit_command == "/edit":
                    assert isinstance(initial, EditDraft)
                    assert isinstance(initial.text, SteeringMessage)
                else:
                    assert isinstance(initial, SteeringMessage)
                assert initial == "/exit"
                draft_ready.set()
                await submit.wait()
                if cancel_edit:
                    return "" if edit_command == "/edit" else False
                return SteeringMessage(f"{initial} edited")
            if draft_ready.is_set():
                editor_reopened.set()
            return await inputs.get()

        def report(message=""):
            """Signal after both follow-ups are durably admitted."""
            nonlocal queued_count
            if message.startswith("Queued input"):
                queued_count += 1
                if queued_count == 2:
                    queued_twice.set()
            if message.startswith("Stopping after"):
                stopping.set()

        ui.prompt_async.side_effect = prompt
        ui.info.side_effect = report

        async def conversation(receive):
            """Receive the initial prompt and both remaining mailbox messages."""
            received.append(await receive(DummyCompleter()))
            with controller.control.execution():
                working.set()
                await release.wait()
            received.append(await receive(DummyCompleter()))
            if not cancel_edit or edit_command == "/edit":
                received.append(await receive(DummyCompleter()))

        task = asyncio.create_task(controller.run_async(conversation))
        try:
            inputs.put_nowait("start")
            await working.wait()
            inputs.put_nowait("/steer first")
            inputs.put_nowait("/queue /exit")
            await queued_twice.wait()
            inputs.put_nowait(edit_command)
            await draft_ready.wait()
            if edit_command == "/edit":
                assert [item.content for item in manager.session.pending_inputs] == [
                    "first",
                    "start",
                    "/exit",
                ]
            submit.set()
            if not cancel_edit or edit_command == "/edit":
                await editor_reopened.wait()
            else:
                await stopping.wait()
            release.set()
            await task
        finally:
            release.set()
            submit.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())

    queued = [event for event in manager.session.events if event.type == "input_queued"]
    recalled = [event for event in manager.session.events if event.type == "input_recalled"]
    if edit_command == "/edit":
        replacement = "/exit" if cancel_edit else "/exit edited"
        assert not recalled
        assert [event.content for event in queued] == ["start", "first", replacement]
        assert queued[-1].sequence == 2 and queued[-1].priority == 1
        assert [item.message for item in received[1:]] == ["first", replacement]
        assert received[2].input_id == queued[-1].input_id
        return
    assert [event.content for event in queued[:3]] == ["start", "first", "/exit"]
    assert (queued[1].priority, queued[2].priority) == (0, 1)
    assert len(recalled) == 1
    assert recalled[0].input_id == queued[2].input_id
    assert queued[2].input_id not in {event.input_id for event in manager.session.pending_inputs}
    if cancel_edit:
        assert len(queued) == 3
        assert received[1] is False
    else:
        assert [event.content for event in queued] == ["start", "first", "/exit", "/exit edited"]
        assert queued[-1].input_id != recalled[0].input_id
        assert queued[-1].sequence > queued[-2].sequence
        assert received[1].message == "first"
        assert received[2].message == "/exit edited"


@pytest.mark.parametrize("committed", [False, True])
def test_cancelled_waiting_edit_keeps_mailbox_in_step_with_the_saved_input(ui, committed):
    """A cancelled edit updates the mailbox only if the session writer saved it."""
    sessions = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(sessions)
    edit_waiting = sessions.edit_waiting_input_async

    async def write(*args):
        """Cancel as the writer reports its durable outcome."""
        if committed:
            await edit_waiting(*args)
        raise asyncio.CancelledError

    sessions.edit_waiting_input_async = write

    async def scenario():
        """Submit a waiting edit while an earlier, independent message has the owner."""
        inputs = asyncio.Queue()

        async def conversation(receive):
            """Keep the queued input waiting until the editor command settles."""
            original = await receive(DummyCompleter())
            assert original.message == "original turn"
            await sessions.add_user_message_async(original.message, input_id=original.input_id)
            with controller.control.execution(async_owner=True):
                assert await controller.queue_async("waiting", ui)
                inputs.put_nowait("/edit")
                inputs.put_nowait("edited")
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.Future()
            assert await receive(DummyCompleter()) is False

        read_inputs(ui, inputs)
        inputs.put_nowait("original turn")
        async with asyncio.timeout(5):
            with pytest.raises(asyncio.CancelledError):
                await controller.run_async(conversation)

    with patch.object(
        InputMailbox,
        "replace",
        autospec=True,
        side_effect=InputMailbox.replace,
    ) as replace_input:
        asyncio.run(scenario())

    (pending,) = sessions.session.pending_inputs
    assert pending.content == ("edited" if committed else "waiting")
    if committed:
        replace_input.assert_called_once()
        _, target, replacement = replace_input.call_args.args
        assert target.input_id == replacement.input_id == pending.input_id
        assert replacement.message == pending.content and replacement.bypass_commands
    else:
        replace_input.assert_not_called()


@pytest.mark.parametrize("phase", ["waiting", "delivered", "later-turn"])
def test_controller_edit_preserves_the_selected_input_across_delivery(ui, phase):
    """A queued edit retains its target even after a subsequent message starts processing."""
    controller = SessionController(ui)
    sessions = SessionManager(session_store=MemorySessionStore())
    if phase == "later-turn":
        controller.bind_session_manager(sessions)

    async def scenario():
        """Stage an edit while an earlier operation owns the conversation."""
        inputs, opened = asyncio.Queue(), asyncio.Queue()
        first, target_delivered, release, settle = (asyncio.Event() for _ in range(4))

        async def prompt(*_args, initial=None, **_kwargs):
            """Expose the draft and accept the next submitted input."""
            opened.put_nowait(initial)
            return await inputs.get()

        async def finish(admission):
            """Settle a durable turn so the next queued message can be delivered."""
            await sessions.add_user_message_async(admission.message, input_id=admission.input_id)
            run = await sessions.begin_run_async()
            count = len(sessions.session.messages)
            await sessions.record_run_async(
                AgentRunStopReason.COMPLETED,
                run.started_at,
                RunMetrics(
                    active_duration_seconds=0,
                    model_duration_seconds=0,
                    tool_duration_seconds=0,
                    item_count=count,
                    message_count=count,
                ),
            )

        async def conversation(receive):
            """Deliver the original queue entry or its edit in mailbox order."""
            admission = await receive(DummyCompleter())
            with controller.control.execution():
                first.set()
                await release.wait()
            if phase == "later-turn":
                await finish(admission)
            target = await receive(DummyCompleter())
            if phase == "waiting":
                assert target == "replacement"
                return
            if phase == "later-turn":
                assert target.message == "target"
                await finish(target)
                latest = await receive(DummyCompleter())
                await sessions.add_user_message_async(latest.message, input_id=latest.input_id)
                with controller.control.execution(async_owner=True):
                    target_delivered.set()
                    with pytest.raises(asyncio.CancelledError):
                        await settle.wait()
                    assert controller.control.interrupted
                replacement = await receive(DummyCompleter())
                assert replacement.message == "replacement"
                await finish(replacement)
                return
            assert target == "target"
            with controller.control.execution():
                target_delivered.set()
                await settle.wait()

        ui.prompt_async.side_effect = prompt
        task = asyncio.create_task(controller.run_async(conversation))
        try:
            async with asyncio.timeout(5):
                assert await opened.get() is None
                inputs.put_nowait("start")
                await first.wait()
                assert await opened.get() is None
                assert await controller.queue_async("target", ui)
                inputs.put_nowait("/edit")
                initial = await opened.get()
                assert isinstance(initial, EditDraft) and initial == "target"
                if phase == "later-turn":
                    assert await controller.queue_async("later", ui)
                if phase != "waiting":
                    release.set()
                    await target_delivered.wait()
                inputs.put_nowait("replacement")
                if phase == "waiting":
                    assert await opened.get() is None
                    release.set()
                elif phase == "delivered":
                    draft = await opened.get()
                    assert draft == "replacement" and not isinstance(draft, EditDraft)
                    assert not controller.control.interrupted
                    settle.set()
                await task
        finally:
            release.set()
            settle.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())

    if phase == "later-turn":
        assert sessions.session.user_message_texts == ("start", "replacement")
        assert sessions.session.pending_inputs == ()


@pytest.mark.parametrize("method", ["queue", "steer"])
def test_durable_sync_control_rejects_mailbox_overflow(ui, method):
    """Durable synchronous controls close accepted records when the mailbox is full."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    controller.bind_command_manager(CommandManager())
    for sequence in range(controller._inbox.capacity):
        controller._inbox.try_put(InputAdmission(1, sequence, InputAdmissionKind.MESSAGE, "queued"))

    with controller.control.execution():
        if method == "queue":
            result = controller.queue("overflow", ui)
            assert result is False
        else:
            result = controller.steer("overflow", ui)
            assert result is SteeringOutcome.QUEUE_FULL

    assert manager.session.pending_inputs == ()
    assert manager.session.events[-1].type == "input_rejected"
    ui.warning.assert_called_once_with(
        "Input queue is full; this input was not accepted. Try again later.",
    )


def test_async_durable_control_admission_and_overflow(ui):
    """Async controls persist accepted input and reject mailbox overflow safely."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(manager)

    async def scenario():
        """Exercise async queue and steer success plus both overflow paths."""
        with controller.control.execution():
            assert await controller.queue_async("follow up", ui) is True
            assert await controller.steer_async("correction", ui) is SteeringOutcome.INTERRUPTED
            for sequence in range(controller._inbox.capacity - controller._inbox.size()):
                controller._inbox.try_put(
                    InputAdmission(1, sequence, InputAdmissionKind.MESSAGE, "queued"),
                )
            assert await controller.queue_async("queue overflow", ui) is False
            assert (
                await controller.steer_async("steer overflow", ui)
            ) is SteeringOutcome.QUEUE_FULL

    asyncio.run(scenario())

    assert {event.content for event in manager.session.pending_inputs} == {
        "follow up",
        "correction",
    }
    assert [event.type for event in manager.session.events[-4:]] == [
        "input_queued",
        "input_rejected",
        "input_queued",
        "input_rejected",
    ]
    assert ui.warning.call_count == 2


def test_controller_bind_session_manager_after_start_is_rejected(ui):
    """Session persistence must be attached before the controller lifecycle starts."""
    controller = SessionController(ui)
    asyncio.run(controller._run_sync_callback_async(lambda _receive: None))

    with pytest.raises(RuntimeError, match="Bind session persistence before running"):
        controller.bind_session_manager(SessionManager())


def test_controller_receives_durable_inputs_as_async_envelopes(ui):
    """Async owners receive delivery-confirmed identities for durable mailbox items."""
    manager = SessionManager(session_store=MemorySessionStore())
    event = manager.queue_input("async message", priority=1, bypass_commands=True)
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    controller._inbox.try_put(controller._admission_from_event(event))

    async def send(event):
        """Acknowledge the direct unit-test owner boundary."""
        event.result.set_result(None)

    controller._send_async = send

    result = asyncio.run(controller._receive_async(DummyCompleter()))

    assert result == AdmittedConversationInput(
        input_id=event.input_id,
        session_id=manager.session.id,
        message="async message",
        bypass_commands=True,
    )
    assert manager.session.events[-1].type == "input_delivered"


def test_sync_receive_rechecks_the_queue_after_an_empty_read_race(ui):
    """A message inserted between an empty read and condition wait is not lost."""
    controller = SessionController(ui)
    admission = InputAdmission(1, 0, InputAdmissionKind.MESSAGE, "arrived")
    original_get = controller._inbox.get_nowait
    inserted = False

    def get_with_racing_insert(**kwargs):
        """Insert input after the first empty read, before the receiver waits."""
        nonlocal inserted
        if not inserted:
            inserted = True
            controller._inbox.try_put(admission)
            raise Empty
        return original_get(**kwargs)

    controller._inbox.get_nowait = get_with_racing_insert
    controller._send = lambda event: event.result.set_result(None)

    with controller._gate:
        result = controller._receive(DummyCompleter())

    assert result == "arrived"


def test_sync_receive_returns_when_a_closed_mailbox_has_no_items(ui):
    """Finish input reception if shutdown was already consumed by another owner."""
    controller = SessionController(ui)
    stop = InputAdmission(1, 0, InputAdmissionKind.STOP)
    controller._inbox.stop_and_replace(stop)
    controller._inbox.get_nowait()
    controller._send = lambda event: event.result.set_result(None)

    with controller._gate:
        result = controller._receive(DummyCompleter())

    assert result is False


@pytest.mark.parametrize("asynchronous", [False, True])
def test_controller_skips_mailbox_items_from_another_session(ui, asynchronous):
    """A stale durable envelope is dropped before it reaches the conversation owner."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    controller._inbox.try_put(
        InputAdmission(
            0,
            0,
            InputAdmissionKind.MESSAGE,
            "stale",
            input_id="stale-input",
            session_id="different-session",
        ),
    )
    controller._inbox.try_put(InputAdmission(1, 1, InputAdmissionKind.MESSAGE, "current"))

    def send(event):
        """Acknowledge the direct unit-test owner boundary."""
        event.result.set_result(None)

    async def send_async(event):
        """Acknowledge the direct async unit-test owner boundary."""
        event.result.set_result(None)

    controller._send = send
    controller._send_async = send_async

    if asynchronous:
        result = asyncio.run(controller._receive_async(DummyCompleter()))
    else:
        with controller._gate:
            result = controller._receive(DummyCompleter())

    assert result == "current"
    ui.warning.assert_called_once_with(
        "Queued input belongs to a different session and was skipped.",
    )


def test_controller_durable_admission_reject_helpers_preserve_memory_only_inputs(ui):
    """In-memory admission records need no durable rejection writes."""
    controller = SessionController(ui)
    admission = InputAdmission(1, 0, InputAdmissionKind.MESSAGE, "ordinary")

    controller._reject_admission(admission)
    asyncio.run(controller._reject_admission_async(admission))

    assert controller._queued_input_ids == set()


def test_controller_restores_pending_inputs_up_to_mailbox_capacity(ui):
    """Recovery restores pending accepted inputs in order and respects bounded capacity."""
    manager = SessionManager(session_store=MemorySessionStore())
    accepted = [manager.queue_input(str(index), priority=1) for index in range(17)]
    controller = SessionController(ui)
    controller.bind_session_manager(manager)

    asyncio.run(controller._restore_pending_inputs_async())

    restored = [controller._inbox.get_nowait() for _ in range(controller._inbox.capacity)]
    assert [admission.input_id for admission in restored] == [
        event.input_id for event in accepted[: controller._inbox.capacity]
    ]
    assert len(controller._queued_input_ids) == controller._inbox.capacity


def test_controller_pending_input_restore_handles_queue_race_and_skip_states(ui, monkeypatch):
    """Restore tolerates a full mailbox race and skips stopped or absent persistence."""
    manager = SessionManager(session_store=MemorySessionStore())
    manager.queue_input("pending", priority=1)
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    for sequence in range(controller._inbox.capacity):
        controller._inbox.try_put(InputAdmission(1, sequence, InputAdmissionKind.MESSAGE, "full"))
    monkeypatch.setattr(controller._inbox, "size", lambda: 0)
    asyncio.run(controller._restore_pending_inputs_async())

    controller._session_manager = None
    asyncio.run(controller._restore_pending_inputs_async())
    controller._session_manager = manager
    controller._stopping = True
    asyncio.run(controller._restore_pending_inputs_async())


def test_controller_stops_restoring_when_shutdown_races_with_mailbox_recovery(ui, monkeypatch):
    """A shutdown during pending-input restoration leaves only the stop marker in memory."""
    manager = SessionManager(session_store=MemorySessionStore())
    manager.queue_input("pending", priority=1)
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    put = controller._put_mailbox_item_locked

    def stop_before_restore(admission):
        """Start shutdown just before the restore attempts to add its record."""
        controller._stop()
        return put(admission)

    monkeypatch.setattr(controller, "_put_mailbox_item_locked", stop_before_restore)

    asyncio.run(controller._restore_pending_inputs_async())

    assert controller._inbox.size() == 1
    assert controller._inbox.get_nowait().kind is InputAdmissionKind.STOP
    assert controller._queued_input_ids == set()


def test_controller_async_durable_rejection_discards_queued_identity(ui):
    """A rejected durable admission is removed from the controller's deduplication set."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    event = manager.queue_input("rejected", priority=1)
    admission = controller._admission_from_event(event)

    asyncio.run(controller._reject_admission_async(admission))

    assert event.input_id not in controller._queued_input_ids
    assert manager.session.pending_inputs == ()


def test_controller_durable_admission_without_session_manager_remains_in_memory(ui):
    """Standalone controllers preserve their legacy in-memory admission behavior."""
    controller = SessionController(ui)

    admission = asyncio.run(
        controller._durable_admission_async("correction", priority=0, bypass_commands=True),
    )

    assert isinstance(admission.message, SteeringMessage)
    assert admission.message == SteeringMessage("correction")
    assert admission.input_id is None


@pytest.mark.parametrize("active", [False, True])
def test_controller_accept_rejects_durable_input_when_mailbox_is_full(ui, active):
    """New durable input is closed when either ordinary or steering admission is full."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    controller.bind_command_manager(CommandManager())
    for sequence in range(controller._inbox.capacity):
        controller._inbox.try_put(InputAdmission(1, sequence, InputAdmissionKind.MESSAGE, "queued"))

    async def scenario():
        """Submit an ordinary message under the requested controller activity state."""
        submitted = asyncio.get_running_loop().create_future()
        submitted.set_result("overflow")
        if active:
            with controller.control.execution():
                await controller._accept_async(submitted, route_idle_commands=False)
        else:
            await controller._accept_async(submitted, route_idle_commands=False)

    asyncio.run(scenario())

    assert manager.session.pending_inputs == ()
    assert manager.session.events[-1].type == "input_rejected"
    ui.warning.assert_called_once_with(
        "Input queue is full; this input was not accepted. Try again later.",
    )


def test_controller_reports_generic_mailbox_overflow(ui):
    """Direct bounded admission reports overflow only when requested by its caller."""
    controller = SessionController(ui)
    for sequence in range(controller._inbox.capacity):
        controller._inbox.try_put(InputAdmission(1, sequence, InputAdmissionKind.MESSAGE, "queued"))

    assert controller._enqueue("overflow", report_full=False) is False
    ui.warning.assert_not_called()
    assert controller._enqueue("overflow") is False
    ui.warning.assert_called_once_with(
        "Input queue is full; this input was not accepted. Try again later.",
    )


def test_durable_interaction_request_cancellation_is_propagated(ui):
    """Cancellation during durable interaction registration reaches the async owner."""
    manager = SessionManager(session_store=MemorySessionStore())
    manager.record_interaction_requested_async = AsyncMock(side_effect=asyncio.CancelledError())
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    request = InteractionCall(ui.prompt, ("Question?",), {}, kind=EVENT_PROMPT)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(controller._deliver_async(request))

    assert isinstance(request.result.exception(), asyncio.CancelledError)
    ui.prompt_async.assert_not_awaited()


def test_revoked_request_commit_failure_releases_interaction_ownership(ui):
    """A revoked registration failure preserves cancellation and releases its session lease."""
    manager = SessionManager()
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    owners, cancelled = [], []

    async def fail_registration(*_args, **_kwargs):
        """Cancel the owner request while its durable registration is failing."""
        owners[0].cancel()
        await deliver_callbacks()
        raise OSError("registration unavailable")

    async def conversation(_receive):
        """Handle cancellation of the waiting owner before registration completes."""
        owners.append(asyncio.current_task())
        try:
            await controller.interaction.prompt_async("Question?")
        except asyncio.CancelledError:
            cancelled.append(True)

    manager.record_interaction_requested_async = fail_registration
    read_inputs(ui, asyncio.Queue())
    asyncio.run(controller.run_async(conversation))

    assert cancelled == [True]
    ui.prompt_async.assert_not_awaited()
    manager.new_session()


@pytest.mark.parametrize("revocation", ["stop", "interrupt", "cancel"])
def test_successful_registration_rechecks_revocation_before_presenting_input(ui, revocation):
    """A committed request revoked during registration never opens or grants its prompt."""
    store = MemorySessionStore()
    manager = SessionManager(interaction=ui, session_store=store)
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    register = manager.record_interaction_requested_async
    owners, answers, revoked = [], [], []

    async def register_then_revoke(*args, **kwargs):
        """Commit the request before the controller observes cancellation at the await boundary."""
        await register(*args, **kwargs)
        if revocation == "stop":
            controller.stop()
        elif revocation == "interrupt":
            assert controller.request_interrupt()
        else:
            owners[0].cancel()
        await deliver_callbacks()

    async def conversation(_receive):
        """Catch revocation of an idle-command question without accepting an answer."""
        owners.append(asyncio.current_task())
        with (
            manager.execution(allow_session_selection=True),
            controller.control.execution(async_owner=True),
        ):
            try:
                answers.append(await controller.interaction.confirm_async("Overwrite?"))
            except KeyboardInterrupt, RunInterrupted, asyncio.CancelledError:
                revoked.append(True)

    manager.record_interaction_requested_async = register_then_revoke
    ui.confirm_async = AsyncMock(return_value=True)
    read_inputs(ui, asyncio.Queue())
    asyncio.run(controller.run_async(conversation))

    assert revoked == [True] and answers == []
    ui.confirm_async.assert_not_awaited()
    assert manager.session.pending_interactions == ()
    assert manager.session.events[-1].outcome == "revoked"
    assert sum(event.type == "interaction_settled" for event in manager.session.events) == 1
    manager.new_session()


@pytest.mark.parametrize("expires", [False, True])
def test_modal_editor_rechecks_ownership_before_opening(ui, expires):
    """An editor scheduled for a retired request displays neither scope nor input."""
    manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    register = manager.record_interaction_requested_async
    expired = asyncio.Event()
    ui.prompt_async.return_value = "allow"

    async def register_before_revocation(*args, **kwargs):
        """Schedule revocation after registration, before the editor task starts."""
        await register(*args, **kwargs)
        revoke = expired.set if expires else controller.request_interrupt
        asyncio.get_running_loop().call_soon(revoke)

    async def conversation(_receive):
        """Observe retirement of a scoped approval without consuming a decision."""
        expected = nullcontext() if expires else pytest.raises(RunInterrupted)
        with controller.control.execution(), expected:
            answer = await controller.interaction.prompt_while_async(
                "Proceed?",
                intro="Review scope",
                choices={"deny": "Deny", "allow": "Allow"},
                index={"deny": "N", "allow": "Y"},
                expired=expired.is_set if expires else None,
            )
            assert answer is False

    manager.record_interaction_requested_async = register_before_revocation
    asyncio.run(controller.run_async(conversation))

    ui.prompt_async.assert_not_awaited()
    ui.prompt_context.assert_not_called()
    assert manager.session.pending_interactions == ()
    assert manager.session.events[-1].outcome == "revoked"


@pytest.mark.parametrize("late_value", [False, True])
def test_requester_cancellation_settles_its_open_input_without_an_answer(ui, late_value):
    """Cancelling an owner cancels its matching input and ignores any stale value it returns."""
    manager = SessionManager(interaction=ui, session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    ready, release, cancelled = asyncio.Event(), asyncio.Event(), asyncio.Event()
    owners, answers = [], []

    async def confirm(*_args, **_kwargs):
        """Keep input open until cancellation, optionally returning a stale affirmative value."""
        ready.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled.set()
            if not late_value:
                raise
        return True

    async def conversation(_receive):
        """End the waiting request without abandoning controller settlement."""
        owners.append(asyncio.current_task())
        with manager.execution(allow_session_selection=True):
            try:
                answers.append(await controller.interaction.confirm_async("Overwrite?"))
            except asyncio.CancelledError:
                pass

    async def scenario():
        """Cancel the owner and observe input cancellation before releasing the fallback gate."""
        task = asyncio.create_task(controller.run_async(conversation))
        try:
            await ready.wait()
            owners[0].cancel()
            await owners[0]
            await deliver_callbacks()
            await deliver_callbacks()
            assert cancelled.is_set()
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
        await task

    ui.confirm_async.side_effect = confirm
    read_inputs(ui, asyncio.Queue())
    asyncio.run(scenario())

    assert answers == []
    assert manager.session.pending_interactions == ()
    assert manager.session.events[-1].outcome == "revoked"
    manager.new_session()


def test_requester_cancellation_ignores_an_input_value_already_returned(ui):
    """A completed input task cannot grant an answer to an owner that has just cancelled."""
    manager = SessionManager(interaction=ui)
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    owners, answers = [], []

    async def confirm(*_args, **_kwargs):
        """Cancel the owner immediately before the input coroutine returns its stale value."""
        owners[0].cancel()
        return True

    async def conversation(_receive):
        """Observe cancellation rather than consuming a returned input value."""
        owners.append(asyncio.current_task())
        try:
            answers.append(await controller.interaction.confirm_async("Overwrite?"))
        except asyncio.CancelledError:
            pass

    ui.confirm_async.side_effect = confirm
    read_inputs(ui, asyncio.Queue())
    asyncio.run(controller.run_async(conversation))

    assert answers == []
    assert manager.session.pending_interactions == ()
    assert manager.session.events[-1].outcome == "revoked"


@pytest.mark.parametrize(
    ("error", "outcome"),
    [
        (KeyboardInterrupt(), "revoked"),
        (RunInterrupted(), "revoked"),
        (ValueError("stale response"), "failed"),
    ],
)
def test_controller_interaction_settlement_tracks_revocation_and_failure(ui, error, outcome):
    """Durable settlement reflects revoked owner requests and failed UI answers."""
    manager = SessionManager(session_store=MemorySessionStore())
    request_id = "settlement-request"
    asyncio.run(
        manager.record_interaction_requested_async(
            request_id,
            kind=EVENT_PROMPT,
            session_id=manager.session.id,
            run_id="run-id",
            operation_id="operation-id",
        ),
    )
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    request = InteractionCall(
        ui.prompt,
        ("Question?",),
        {},
        kind=EVENT_PROMPT,
        request_id=request_id,
    )
    request.result.set_exception(error)
    controller._pending = request
    ui.prompt_async = AsyncMock(return_value="answer")

    asyncio.run(controller._answer_async())

    assert manager.session.pending_interactions == ()
    assert manager.session.events[-1].outcome == outcome


@pytest.mark.parametrize("prompt_fails", [False, True])
def test_controller_surfaces_interaction_settlement_storage_failure(ui, prompt_fails):
    """Settlement write failures propagate or annotate the original prompt error."""
    store = MemorySessionStore()
    manager = SessionManager(session_store=store)
    request_id = "settlement-failure"
    asyncio.run(
        manager.record_interaction_requested_async(
            request_id,
            kind=EVENT_PROMPT,
            session_id=manager.session.id,
            run_id=None,
            operation_id=None,
        ),
    )
    controller = SessionController(ui)
    controller.bind_session_manager(manager)
    request = InteractionCall(
        ui.prompt,
        ("Question?",),
        {},
        kind=EVENT_PROMPT,
        request_id=request_id,
    )
    controller._pending = request
    if prompt_fails:
        ui.prompt_async = AsyncMock(side_effect=ValueError("prompt failed"))
        expected_error = "prompt failed"
    else:
        ui.prompt_async = AsyncMock(return_value="answer")
        expected_error = "store unavailable"

    async def scenario():
        """Fail the settlement snapshot after the request has already been recorded."""
        with (
            patch.object(store, "save", side_effect=OSError("store unavailable")),
            pytest.raises((ValueError, OSError), match=expected_error) as captured,
        ):
            await controller._answer_async()
        return captured.value

    failure = asyncio.run(scenario())

    if prompt_fails:
        assert any("settlement also failed with OSError" in note for note in failure.__notes__)
        assert isinstance(request.result.exception(), ValueError)
    else:
        assert isinstance(failure, OSError)
        assert request.result.done()
        assert request.result.exception() is failure
    assert manager.session.pending_interactions


def test_controller_commands_appear_in_help_and_complete_values_while_busy(ui):
    """Registered responsive controls and later argument values remain discoverable."""
    controller = SessionController(ui)
    manager = CommandManager(providers=(ConversationCommands(controller),), interaction=ui)
    controller.bind_command_manager(manager)

    def choose(context: CommandContext, color: str) -> None:
        """Choose a configured color."""

    def queued() -> None:
        """Run after the active operation settles."""

    def unavailable() -> None:
        """Remain unavailable while the active operation is running."""

    manager.register(
        CommandRegistration(
            choose,
            capabilities=frozenset({CommandCapability.RUN_ACTIVE}),
            completion=CommandCompletion(values=(CompletionValue("blue"),)),
        ),
    )
    manager.register(queued)
    manager.register(unavailable)
    manager.call("help")
    setup_names = {item.name for item in ui.table.call_args.args[0]}
    assert {
        "interrupt",
        "pause",
        "stop",
        "respond",
        "status",
        "steer",
        "queue",
        "choose",
    }.isdisjoint(setup_names)
    assert "queued" in setup_names

    async def scenario():
        """Read a completion request while the conversation owns active work."""
        inputs = asyncio.Queue()
        working, captured = asyncio.Event(), asyncio.Event()
        release = Event()
        busy_completions = []
        busy_command_completions = []
        busy_help_names = []

        async def read(*_args, **kwargs):
            """Capture command completion before waiting for the next mailbox input."""
            completer = kwargs["completer"]
            completions = list(completer.get_completions(Document("/choose b"), CompleteEvent()))
            if working.is_set():
                busy_completions[:] = completions
                busy_command_completions[:] = list(
                    completer.get_completions(Document("/"), CompleteEvent()),
                )
                captured.set()
            return await inputs.get()

        ui.prompt_async.side_effect = read

        def conversation(receive):
            """Hold execution ownership after accepting the initial message."""
            receive(DummyCompleter())
            with controller.control.execution():
                controller.interaction.info("working")
                assert release.wait(timeout=5), "test synchronization was not released"
            receive(DummyCompleter())

        ui.info.side_effect = lambda message="": working.set() if message == "working" else None
        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            inputs.put_nowait("start")
            await working.wait()
            await manager.handle_user_command_async("/help", interaction=ui)
            busy_help_names[:] = [item.name for item in ui.table.call_args.args[0]]
            inputs.put_nowait("/status")
            await captured.wait()
            assert [item.text for item in busy_completions] == ["blue"]
            commands = {item.text: item for item in busy_command_completions}
            assert "/choose" in commands
            assert "/respond" not in commands
            assert "/queued" not in commands
            assert "/unavailable" not in commands
            assert "/edit" in commands
            assert "/recall" in commands
            assert "/pause" in commands
            assert "/stop" in commands
            assert set(busy_help_names) == {
                "help",
                "exit",
                "quit",
                "interrupt",
                "pause",
                "stop",
                "status",
                "steer",
                "queue",
                "edit",
                "recall",
                "choose",
            }
            release.set()
            inputs.put_nowait(False)
            await task
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    assert "status" not in {item.name for item in manager.active_commands}


def test_controller_rejects_inactive_and_unknown_slash_input_without_queueing(ui):
    """Inactive commands and unknown slash input are explained instead of queued as messages."""
    controller = SessionController(ui)
    manager = CommandManager(providers=(ConversationCommands(controller),), interaction=ui)

    def serialized() -> None:
        """Represent a command owned by the conversation loop."""

    manager.register(serialized)
    controller.bind_command_manager(manager)
    received = []

    async def scenario():
        """Reject slash input during execution, then admit an ordinary follow-up."""
        inputs = asyncio.Queue()
        working = asyncio.Event()
        inactive_rejected = asyncio.Event()
        unknown_rejected = asyncio.Event()
        release = Event()
        read_inputs(ui, inputs)
        ui.info.side_effect = lambda message="": working.set() if message == "working" else None
        ui.warning.side_effect = lambda _message: inactive_rejected.set()
        ui.report.side_effect = lambda _problem: unknown_rejected.set()

        def conversation(receive):
            """Consume a normal input before and after an active run scope."""
            received.append(receive(DummyCompleter()))
            with controller.control.execution():
                controller.interaction.info("working")
                assert release.wait(timeout=5), "test synchronization was not released"
            received.append(receive(DummyCompleter()))

        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            inputs.put_nowait("start")
            await working.wait()
            inputs.put_nowait("/serialized")
            await inactive_rejected.wait()
            inputs.put_nowait("/missing value")
            await unknown_rejected.wait()
            assert received == ["start"]
            release.set()
            inputs.put_nowait("follow-up")
            await task
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    assert received == ["start", "follow-up"]


def test_controller_routes_idle_commands_through_the_conversation_owner(ui):
    """Idle commands can prompt through the async UI without sync prompt-toolkit calls."""
    controller = SessionController(ui)
    selected = []

    def choose_scope(context: CommandContext) -> None:
        """Choose a scope through the command interaction."""
        selected.append(
            context.interaction.prompt(
                "Choose configuration scope:",
                choices={"user": "Save for current user", "session": "This session only"},
                index={"user": "u", "session": "s"},
            ),
        )

    manager = CommandManager(
        commands=(choose_scope,),
        interaction=controller.interaction,
    )
    controller.bind_command_manager(manager)
    prompts = []
    received = []
    inputs = asyncio.Queue()

    async def prompt(*args, **kwargs):
        """Return deterministic editor input and a selected native prompt response."""
        if args == ("Choose configuration scope:",):
            prompts.append((args, kwargs))
            return "session"
        return await inputs.get()

    async def scenario():
        """Dispatch an idle command and open its choice prompt without another Enter."""
        ui.prompt_async.side_effect = prompt
        ui.prompt.side_effect = AssertionError("Synchronous UI input used during async runtime.")
        inputs.put_nowait("/choose_scope")
        inputs.put_nowait(False)

        def conversation(receive):
            """Dispatch commands on the conversation owner between idle reads."""
            while (value := receive(DummyCompleter())) is not False:
                received.append(value)
                manager.handle_user_command(value)

        task = asyncio.create_task(
            controller._run_sync_callback_async(conversation, route_idle_commands=True),
        )
        try:
            await task
        finally:
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())

    assert received == ["/choose_scope"]
    assert selected == ["session"]
    assert len(prompts) == 1
    assert prompts[0][0] == ("Choose configuration scope:",)
    assert prompts[0][1]["choices"] == {
        "user": "Save for current user",
        "session": "This session only",
    }
    assert prompts[0][1]["index"] == {"user": "u", "session": "s"}
    ui.prompt.assert_not_called()


@pytest.mark.parametrize(
    ("kind", "expected"),
    [("prompt", "session"), ("confirm", True)],
)
def test_active_commands_use_native_async_blocking_interactions(ui, kind, expected):
    """Run-active commands resolve prompts and confirmations through the native async UI."""
    controller = SessionController(ui)
    release = Event()
    active, question_open, completed = (asyncio.Event() for _ in range(3))
    answers = []

    def choose(context: CommandContext) -> None:
        """Request the configured blocking interaction from an eligible command."""
        if kind == "prompt":
            answer = context.interaction.prompt(
                "Choose a scope:",
                choices={"session": "This session only"},
            )
        else:
            answer = context.interaction.confirm("Continue?", default=False)
        answers.append(answer)
        context.interaction.info("command completed")

    manager = CommandManager(
        commands=(
            CommandRegistration(choose, capabilities=frozenset({CommandCapability.RUN_ACTIVE})),
        ),
        interaction=controller.interaction,
    )
    controller.bind_command_manager(manager)
    inputs = asyncio.Queue()

    async def prompt(*args, **_kwargs):
        """Answer the command question and wait for ordinary editor input otherwise."""
        if kind == "prompt" and args == ("Choose a scope:",):
            question_open.set()
            return expected
        return await inputs.get()

    async def confirm(*_args, **_kwargs):
        """Answer the command confirmation through the async confirmation API."""
        question_open.set()
        return expected

    def info(message=""):
        """Expose worker activity and command completion to the test event loop."""
        if message == "working":
            active.set()
        elif message == "command completed":
            completed.set()

    ui.prompt_async.side_effect = prompt
    ui.confirm_async.side_effect = confirm
    ui.info.side_effect = info

    def conversation(receive):
        """Hold an active execution while the command asks its blocking question."""
        receive(DummyCompleter())
        with controller.control.execution():
            controller.interaction.info("working")
            assert release.wait(timeout=5), "test synchronization was not released"
        receive(DummyCompleter())

    async def scenario():
        """Submit an active command and wait for its UI question to resolve."""
        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            inputs.put_nowait("start")
            await active.wait()
            inputs.put_nowait("/choose")
            await question_open.wait()
            await completed.wait()
            release.set()
            controller.stop()
            await task
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())

    assert answers == [expected]
    if kind == "prompt":
        ui.prompt_async.assert_any_await(
            "Choose a scope:",
            completer=None,
            choices={"session": "This session only"},
            index=None,
            default=None,
            secret=False,
        )
        ui.confirm_async.assert_not_awaited()
    else:
        ui.confirm_async.assert_awaited_once_with("Continue?", default=False)


def test_active_command_finishes_after_conversation_worker_and_keeps_prompt_open(ui):
    """Finish an active command's prompt after its conversation worker returns."""
    controller = SessionController(ui)
    command_started, prompt_returned, command_release = (Event() for _ in range(3))
    prompt_open = asyncio.Event()
    inputs = asyncio.Queue()
    answers = []

    def choose(context: CommandContext) -> None:
        """Wait for one choice and hold command completion until the test releases it."""
        command_started.set()
        answers.append(
            context.interaction.prompt("Choose a scope:", choices={"session": "Session"}),
        )
        prompt_returned.set()
        assert command_release.wait(timeout=5), "test synchronization was not released"

    manager = CommandManager(
        commands=(
            CommandRegistration(choose, capabilities=frozenset({CommandCapability.RUN_ACTIVE})),
        ),
        interaction=controller.interaction,
    )
    controller.bind_command_manager(manager)

    async def prompt(*args, **_kwargs):
        """Return ordinary input or wait for the blocking scope response."""
        if args == ("Choose a scope:",):
            prompt_open.set()
        return await inputs.get()

    ui.prompt_async.side_effect = prompt

    def conversation(receive):
        """Return when active command dispatch proves its prompt has started."""
        receive(DummyCompleter())
        assert command_started.wait(timeout=5), "test synchronization was not released"

    async def scenario():
        """Resolve the prompt after conversation execution ends, then finish the command."""
        with controller.control.execution():
            task = asyncio.create_task(controller._run_sync_callback_async(conversation))
            try:
                inputs.put_nowait("start")
                inputs.put_nowait("/choose")
                await prompt_open.wait()
                inputs.put_nowait("session")
                await asyncio.to_thread(prompt_returned.wait)
                command_release.set()
                await task
            finally:
                command_release.set()
                controller.stop()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())

    assert answers == ["session"]


def test_stopping_releases_an_active_command_confirmation(ui):
    """Shutdown cancels an active command confirmation without granting approval."""
    session_manager = SessionManager(session_store=MemorySessionStore())
    controller = SessionController(ui)
    controller.bind_session_manager(session_manager)
    release = Event()
    active, question_open = asyncio.Event(), asyncio.Event()
    answers = []

    def approve(context: CommandContext) -> None:
        """Request approval through the controller mailbox."""
        answers.append(context.interaction.confirm("Continue?", default=False))

    manager = CommandManager(
        commands=(
            CommandRegistration(approve, capabilities=frozenset({CommandCapability.RUN_ACTIVE})),
        ),
        interaction=controller.interaction,
    )
    controller.bind_command_manager(manager)
    inputs = asyncio.Queue()
    read_inputs(ui, inputs)

    async def confirm(*_args, **_kwargs):
        """Keep confirmation open until controller shutdown cancels it."""
        question_open.set()
        await asyncio.Future()

    def info(message=""):
        """Signal when conversation execution has become active."""
        if message == "working":
            active.set()

    ui.confirm_async.side_effect = confirm
    ui.info.side_effect = info

    def conversation(receive):
        """Hold active execution while the confirmation command is entered."""
        receive(DummyCompleter())
        with controller.control.execution():
            controller.interaction.info("working")
            assert release.wait(timeout=5), "test synchronization was not released"

    async def scenario():
        """Stop after the command confirmation opens and wait for clean settlement."""
        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            inputs.put_nowait("start")
            await active.wait()
            inputs.put_nowait("/approve")
            await question_open.wait()
            release.set()
            controller.stop()
            await task
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())

    assert answers == []
    ui.confirm_async.assert_awaited_once_with("Continue?", default=False)
    assert session_manager.session.pending_interactions == ()
    assert session_manager.session.events[-1].type == "interaction_settled"
    assert session_manager.session.events[-1].outcome == "revoked"


def test_command_dispatch_preserves_unexpected_keyboard_interrupt(ui):
    """Propagate an unexpected interruption instead of treating it as shutdown control flow."""
    controller = SessionController(ui)

    def interrupt() -> None:
        """Raise the keyboard interruption being handled by command dispatch."""
        raise KeyboardInterrupt

    manager = CommandManager(
        commands=(interrupt,),
        interaction=ui,
    )
    with pytest.raises(KeyboardInterrupt):
        controller._run_command(manager, "/interrupt")


def test_sync_command_dispatch_suppresses_interrupt_after_shutdown(ui):
    """A synchronous command interruption is normal once controller shutdown is requested."""
    controller = SessionController(ui)
    controller.control.stop()
    manager = Mock()
    manager.handle_user_command.side_effect = KeyboardInterrupt

    assert controller._run_command(manager, "/interrupt") is True


def test_async_command_dispatch_normalizes_only_expected_interruptions(ui):
    """Async command dispatch preserves unexpected interrupts and consumes stopped work."""
    controller = SessionController(ui)
    interrupted = Mock()
    interrupted.handle_user_command_async = AsyncMock(side_effect=RunInterrupted())
    assert asyncio.run(controller._run_command_async(interrupted, "/interrupt")) is True

    unexpected = Mock()
    unexpected.handle_user_command_async = AsyncMock(side_effect=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(controller._run_command_async(unexpected, "/interrupt"))

    controller.control.stop()
    stopped = Mock()
    stopped.handle_user_command_async = AsyncMock(side_effect=KeyboardInterrupt())
    assert asyncio.run(controller._run_command_async(stopped, "/interrupt")) is True


@pytest.mark.parametrize("async_owner", [False, True])
def test_controller_dispatches_registered_async_commands_on_the_async_path(ui, async_owner):
    """Registered asynchronous commands run through async dispatch in either controller mode."""
    controller = SessionController(ui)
    called = asyncio.Event()

    async def asynchronous_command():
        """Record execution on the event loop that accepted the command."""
        called.set()

    commands = CommandManager(commands=(asynchronous_command,))
    controller.bind_command_manager(commands)
    controller._async_owner = async_owner

    async def scenario():
        """Submit one registered asynchronous callback through controller input handling."""
        submitted = asyncio.get_running_loop().create_future()
        submitted.set_result("/asynchronous_command")
        await controller._accept_async(submitted, route_idle_commands=False)
        await controller._command_task

    asyncio.run(scenario())
    assert called.is_set()


def test_interrupted_active_command_does_not_stop_the_controller(ui):
    """A run interruption releases a blocking command and leaves shutdown unset."""
    controller = SessionController(ui)
    release = Event()
    active, question_open = asyncio.Event(), asyncio.Event()

    def approve(context: CommandContext) -> None:
        """Request approval through the controller mailbox."""
        context.interaction.confirm("Continue?", default=False)

    manager = CommandManager(
        commands=(
            CommandRegistration(approve, capabilities=frozenset({CommandCapability.RUN_ACTIVE})),
        ),
        interaction=controller.interaction,
    )
    controller.bind_command_manager(manager)
    inputs = asyncio.Queue()
    read_inputs(ui, inputs)

    async def confirm(*_args, **_kwargs):
        """Wait until an active run interruption cancels this confirmation."""
        question_open.set()
        await asyncio.Future()

    ui.confirm_async.side_effect = confirm
    ui.info.side_effect = lambda message="": active.set() if message == "working" else None

    def conversation(receive):
        """Hold active execution until the confirmation request is interrupted."""
        receive(DummyCompleter())
        with controller.control.execution():
            controller.interaction.info("working")
            assert release.wait(timeout=5), "test synchronization was not released"

    async def scenario():
        """Interrupt the pending approval and allow both owners to settle normally."""
        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            inputs.put_nowait("start")
            await active.wait()
            inputs.put_nowait("/approve")
            await question_open.wait()
            assert controller.request_interrupt() is True
            release.set()
            await task
            assert controller.control.stopped is False
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())

    assert controller.running is False
    ui.confirm_async.assert_awaited_once_with("Continue?", default=False)


def test_failed_active_command_is_reported_during_controller_settlement(ui):
    """Preserve a UI failure and note a distinct active-command failure during settlement."""
    controller = SessionController(ui)
    release = Event()
    active, question_open = asyncio.Event(), asyncio.Event()

    def fail(context: CommandContext) -> None:
        """Replace an interaction failure with a command failure for cleanup reporting."""
        try:
            context.interaction.confirm("Continue?", default=False)
        except RuntimeError as error:
            raise ValueError("command failed") from error

    manager = CommandManager(
        commands=(
            CommandRegistration(fail, capabilities=frozenset({CommandCapability.RUN_ACTIVE})),
        ),
        interaction=controller.interaction,
    )
    controller.bind_command_manager(manager)
    inputs = asyncio.Queue()
    read_inputs(ui, inputs)

    async def confirm(*_args, **_kwargs):
        """Release the conversation worker before reporting a simulated UI failure."""
        question_open.set()
        release.set()
        raise RuntimeError("confirmation UI failed")

    ui.confirm_async.side_effect = confirm
    ui.info.side_effect = lambda message="": active.set() if message == "working" else None

    def conversation(receive):
        """Wait for the command interaction while the conversation remains active."""
        receive(DummyCompleter())
        with controller.control.execution():
            controller.interaction.info("working")
            assert release.wait(timeout=5), "test synchronization was not released"

    async def scenario():
        """Raise the UI failure after controller cleanup settles both owners."""
        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            inputs.put_nowait("start")
            await active.wait()
            inputs.put_nowait("/fail")
            await question_open.wait()
            with pytest.raises(RuntimeError, match="confirmation UI failed") as error:
                await task
            assert any(
                "Command also stopped with ValueError." in note for note in error.value.__notes__
            )
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_response_command_completions_follow_the_pending_request(ui):
    """Selectable response prompts expose their accepted values through the command catalog."""
    controller = SessionController(ui)
    request = InteractionCall(
        function=ui.prompt,
        args=("Choose one:",),
        kwargs={"choices": {"red": "Red", "blue": "Blue"}},
        kind=EVENT_PROMPT,
    )
    controller._pending = request

    assert [item.value for item in controller.response_completions()] == ["Red", "Blue"]
    assert controller.request_response("bLuE") is ResponseOutcome.ANSWERED
    assert request.result.result() == "blue"
    assert controller._pending is None


def test_command_capabilities_track_active_run_pending_response_and_settlement(ui):
    """Conversation controls appear only while the corresponding lifecycle state exists."""
    controller = SessionController(ui)
    manager = CommandManager(providers=(ConversationCommands(controller),), interaction=ui)
    controller.bind_command_manager(manager)

    def names():
        return {command.name for command in manager.active_commands}

    assert {
        "interrupt",
        "pause",
        "stop",
        "respond",
        "status",
        "steer",
        "queue",
        "edit",
        "recall",
    }.isdisjoint(names())
    controller._loop = Mock()
    idle_names = names()
    assert {"status", "steer", "queue", "edit", "recall"} <= idle_names
    assert {"interrupt", "pause", "stop"}.isdisjoint(idle_names)
    with controller.control.execution():
        active_names = names()
        assert {
            "interrupt",
            "pause",
            "stop",
            "status",
            "steer",
            "queue",
            "edit",
            "recall",
        } <= active_names
        assert "respond" not in active_names
        controller._pending = InteractionCall(
            function=ui.prompt,
            args=("Choose:",),
            kwargs={"choices": {"yes": "Yes", "no": "No"}},
            kind=EVENT_PROMPT,
        )
        assert "respond" in names()
        completer = CompletionManager((manager.completion_adapter,))
        completions = list(completer.get_completions(Document("/respond y"), CompleteEvent()))
        assert [item.text for item in completions] == ["Yes"]
    controller._pending = None
    controller._loop = None
    assert {
        "interrupt",
        "pause",
        "stop",
        "respond",
        "status",
        "steer",
        "queue",
        "edit",
        "recall",
    }.isdisjoint(names())


def test_recovery_command_visibility_follows_run_events_and_live_pause(ui):
    """Continue and retry visibility follows durable run events and cooperative pause state."""
    session_manager = SessionManager(session_store=MemorySessionStore())
    session_manager.add_user_message("unfinished")
    run = session_manager.begin_run()
    controller = SessionController(ui)
    controller.bind_session_manager(session_manager)

    class RecoveryControl:
        """Expose durable and live recovery state to the command registry."""

        @property
        def continuable(self):
            """Return whether a durable boundary or live pause can continue."""
            return controller.control.paused or session_manager.continuable

        @property
        def retry_pending(self):
            """Return whether a durable failure event authorizes retry."""
            return session_manager.retry_pending

        async def recover_pending_async(self, *, retry=False):
            """Resume a live pause or persist retry authorization."""
            if retry:
                await session_manager.begin_run_retry_async()
            if controller.control.continue_run():
                return False
            return False

    commands = CommandManager(
        providers=(
            ConversationCommands(controller),
            ConversationRecoveryCommands(RecoveryControl()),
        ),
        interaction=ui,
    )
    controller.bind_command_manager(commands)
    controller._loop = Mock()

    active_names = {command.name for command in commands.active_commands}
    assert "continue" in active_names
    assert "retry" in active_names

    session_manager.record_run_failure()
    retry_names = {command.name for command in commands.active_commands}
    assert "retry" in retry_names
    assert "continue" in retry_names
    completion = CompletionManager((commands.completion_adapter,))
    suggestions = {item.text for item in completion.get_completions(Document("/"), CompleteEvent())}
    assert "/retry" in suggestions
    assert "/continue" in suggestions

    session_manager.begin_run_retry()
    with controller.control.execution():
        controller.control.pause()
        active_names = {command.name for command in commands.active_commands}
        assert {"continue", "pause", "stop"} <= active_names
        assert controller.status_snapshot().state == "Paused"

    assert "retry" in {command.name for command in commands.active_commands}
    session_manager.record_run(
        "completed",
        run.started_at,
        RunMetrics(
            active_duration_seconds=0,
            model_duration_seconds=0,
            tool_duration_seconds=0,
            message_count=1,
            item_count=1,
        ),
    )
    assert {"continue", "retry"}.isdisjoint(command.name for command in commands.active_commands)
    assert controller.status_snapshot().state == "Idle"


def test_pause_and_continue_restore_the_same_conversation_input_owner(ui):
    """A paused run continues in place and restores the same input prompt afterward."""
    controller = SessionController(ui)
    session_manager = SessionManager(session_store=MemorySessionStore())
    controller.bind_session_manager(session_manager)
    run_started, pause_reported, resumed, run_completed, followup_received = (
        asyncio.Event() for _ in range(5)
    )

    class RecoveryControl:
        """Resume the controller's parked run through its shared state control."""

        @property
        def continuable(self):
            """Return whether the run is parked or has a durable recovery boundary."""
            return controller.control.paused or session_manager.continuable

        @property
        def retry_pending(self):
            """Return whether a failed event can be retried."""
            return session_manager.retry_pending

        async def recover_pending_async(self, *, retry=False):
            """Release the cooperative checkpoint after the continue command arrives."""
            return not controller.control.continue_run()

    manager = CommandManager(
        providers=(
            ConversationCommands(controller),
            ConversationRecoveryCommands(RecoveryControl()),
        ),
        interaction=ui,
    )
    controller.bind_command_manager(manager)
    inputs = asyncio.Queue()
    prompt_started = [asyncio.Event() for _ in range(4)]
    prompt_count = 0
    messages = []

    async def prompt(*_args, **_kwargs):
        """Read scripted input and expose each restored editor to the test."""
        nonlocal prompt_count
        prompt_count += 1
        if prompt_count <= len(prompt_started):
            prompt_started[prompt_count - 1].set()
        return await inputs.get()

    def info(message=""):
        """Track pause feedback and follow-up admission."""
        if message == "Run paused at its next safe checkpoint.":
            pause_reported.set()
        elif message == "Run continued.":
            resumed.set()

    ui.prompt_async.side_effect = prompt
    ui.info.side_effect = info

    async def conversation(receive):
        """Run one durable turn, pause it, continue it, then receive another input."""
        value = await receive(DummyCompleter())
        await session_manager.add_user_message_async(value.message, input_id=value.input_id)
        messages.append(value.message)
        run = await session_manager.begin_run_async()
        with controller.control.execution(async_owner=True):
            run_started.set()
            await controller.control.wait_async(3600)
        await session_manager.record_run_async(
            "completed",
            run.started_at,
            RunMetrics(
                active_duration_seconds=0,
                model_duration_seconds=0,
                tool_duration_seconds=0,
                message_count=1,
                item_count=1,
            ),
        )
        run_completed.set()
        value = await receive(DummyCompleter())
        if isinstance(value, AdmittedConversationInput):
            messages.append(value.message)
        followup_received.set()

    async def scenario():
        """Pause and continue a run, confirm prompt restoration, then exit the controller."""
        task = asyncio.create_task(controller.run_async(conversation, route_idle_commands=True))
        try:
            await prompt_started[0].wait()
            await inputs.put("start")
            await run_started.wait()
            await prompt_started[1].wait()
            await inputs.put("/pause")
            await pause_reported.wait()
            await prompt_started[2].wait()
            assert controller.status_snapshot().state == "Paused"
            assert "continue" in {command.name for command in manager.active_commands}
            await inputs.put("/continue")
            await resumed.wait()
            await run_completed.wait()
            await prompt_started[3].wait()
            await inputs.put("after continue")
            await followup_received.wait()
            await task
        finally:
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())

    assert messages == ["start", "after continue"]
    assert prompt_count >= 4
    assert controller.control.cancelled is False


def test_idle_command_activity_waiter_is_cancelled_when_the_owner_finishes(ui):
    """Release the recovery activity waiter when an idle command ends its owner."""
    controller = SessionController(ui)
    waiter_started, waiter_cancelled = asyncio.Event(), asyncio.Event()

    async def wait_until_active():
        """Hold the activity waiter until controller shutdown settles it."""
        waiter_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            waiter_cancelled.set()
            raise

    controller.control.wait_until_active_async = wait_until_active
    ui.prompt_async.return_value = "/finish"

    def finish():
        """Provide a registered command that the owner can consume and then finish."""

    manager = CommandManager(commands=(finish,), interaction=ui)
    controller.bind_command_manager(manager)

    async def conversation(receive):
        """Return after receiving the idle command and observing the activity waiter."""
        assert await receive(DummyCompleter()) == "/finish"
        await waiter_started.wait()

    asyncio.run(controller.run_async(conversation, route_idle_commands=True))

    assert waiter_cancelled.is_set()


def test_idle_command_activity_waiter_completion_releases_input_routing(ui):
    """An active owner releases the gate for queued idle-command dispatch."""
    controller = SessionController(ui)
    controller._events = asyncio.Queue()
    controller._idle_command_pending = True
    controller.control.wait_until_active_async = AsyncMock(return_value=True)

    async def scenario():
        """Complete the activity waiter and worker in the same event-loop turn."""
        worker = asyncio.create_task(deliver_callbacks())
        await controller._drive_async(worker, route_idle_commands=True)

    asyncio.run(scenario())

    controller.control.wait_until_active_async.assert_awaited_once_with()
    assert controller._idle_command_pending is False


def test_command_capabilities_during_shutdown_allow_only_inspection(ui):
    """Shutdown keeps inspection available while refusing conversation controls and edits."""
    controller = SessionController(ui)
    controller._loop = Mock()
    controller._stopping = True

    assert controller.command_capabilities() == frozenset({CommandCapability.CONTEXT_READ})


def test_response_completion_caches_one_shot_prompt_choices(ui):
    """Completion does not consume one-shot choices before direct response validation."""
    controller = SessionController(ui)
    request = InteractionCall(
        ui.prompt,
        ("Choose one:",),
        {"choices": (value for value in ("red", "blue"))},
        kind=EVENT_PROMPT,
    )
    controller._pending = request

    assert [item.value for item in controller.response_completions()] == ["red", "blue"]
    assert controller.request_response("blue") is ResponseOutcome.ANSWERED
    assert request.result.result() == "blue"


@pytest.mark.parametrize(
    ("kind", "kwargs", "answer", "outcome"),
    [
        (EVENT_PROMPT, {}, "A free form answer", ResponseOutcome.ANSWERED),
        (EVENT_PROMPT, {"secret": True}, "secret", ResponseOutcome.MASKED_INPUT_REQUIRED),
        (EVENT_TERMINAL, {}, "answer", ResponseOutcome.PROMPT_REQUIRED),
        (EVENT_PROMPT, {"choices": ("first", "second")}, "3", ResponseOutcome.INVALID),
        (EVENT_PROMPT, {"choices": ("first", "second")}, "2", ResponseOutcome.ANSWERED),
        (
            EVENT_PROMPT,
            {"choices": ("first", "second"), "index": ("same", "same")},
            "first",
            ResponseOutcome.INVALID,
        ),
        (EVENT_CONFIRM, {}, "y", ResponseOutcome.ANSWERED),
        (EVENT_CONFIRM, {}, "maybe", ResponseOutcome.INVALID),
        ("unknown", {}, "answer", ResponseOutcome.PROMPT_REQUIRED),
    ],
)
def test_direct_response_resolves_supported_prompt_kinds(ui, kind, kwargs, answer, outcome):
    """Direct responses preserve free text, typed choices, and confirmation values."""
    controller = SessionController(ui)
    request = InteractionCall(function=ui.prompt, args=("Question",), kwargs=kwargs, kind=kind)
    controller._pending = request

    assert controller.request_response(answer) is outcome
    if outcome is ResponseOutcome.ANSWERED:
        assert request.result.done()
    else:
        assert not request.result.done()


@pytest.mark.parametrize(
    ("kind", "kwargs", "expected"),
    [
        (EVENT_CONFIRM, {}, False),
        (EVENT_CONFIRM, {"default": True}, True),
        (EVENT_PROMPT, {"default": "fallback"}, "fallback"),
    ],
)
def test_empty_direct_response_uses_the_prompt_default(ui, kind, kwargs, expected):
    """An empty direct answer applies a declared confirmation or prompt default."""
    controller = SessionController(ui)
    request = InteractionCall(function=ui.prompt, args=("Question",), kwargs=kwargs, kind=kind)
    controller._pending = request

    assert controller.request_response("") is ResponseOutcome.ANSWERED
    assert request.result.result() == expected


def test_empty_direct_response_without_a_default_is_rejected(ui):
    """An empty free-form answer stays pending when the prompt has no default."""
    controller = SessionController(ui)
    request = InteractionCall(function=ui.prompt, args=("Question",), kwargs={}, kind=EVENT_PROMPT)
    controller._pending = request

    assert controller.request_response("") is ResponseOutcome.INVALID
    assert controller._pending is request


@pytest.mark.parametrize(
    ("kind", "kwargs"),
    [(EVENT_PROMPT, {}), (EVENT_CONFIRM, {})],
)
def test_direct_response_does_not_bypass_an_active_native_prompt(ui, kind, kwargs):
    """Direct responses cannot resolve a request while its native UI owns the input."""
    controller = SessionController(ui)
    request = InteractionCall(function=ui.prompt, args=("Question",), kwargs=kwargs, kind=kind)
    controller._pending = request

    async def scenario():
        """Keep a live async input task while rejecting a competing direct answer."""
        answer_input = asyncio.get_running_loop().create_future()
        controller._answer_input = answer_input
        try:
            assert controller.request_response("answer") is ResponseOutcome.PROMPT_REQUIRED
            assert controller._pending is request
            assert not request.result.done()
        finally:
            answer_input.cancel()
            controller._answer_input = None

    asyncio.run(scenario())


def test_direct_response_requires_the_native_prompt_for_a_scoped_review(ui):
    """A scoped approval requires its review editor even while that editor is opening."""
    controller = SessionController(ui)
    request = InteractionCall(
        ui.prompt,
        ("Proceed?",),
        {"choices": {"deny": "Deny", "approve": "Allow"}, "index": {"deny": "N", "approve": "Y"}},
        kind=EVENT_PROMPT,
        intro="Review scope",
    )
    controller._pending = request

    assert controller.request_response("Y") is ResponseOutcome.PROMPT_REQUIRED
    assert not request.result.done()


@pytest.mark.parametrize("already_expired", [True, False])
def test_direct_response_cannot_publish_an_expired_answer(ui, already_expired):
    """Revocation wins when an owner expires before or during a direct response."""
    controller = SessionController(ui)
    request = InteractionCall(
        ui.prompt,
        ("Question?",),
        {},
        kind=EVENT_PROMPT,
        expired=Mock(side_effect=[True] if already_expired else [False, True]),
    )
    controller._pending = request

    assert controller.request_response("answer") is ResponseOutcome.NO_REQUEST
    assert request.result.cancelled()


def test_direct_response_keeps_an_editor_that_started_during_selection(ui):
    """An editor that takes input ownership during validation keeps the request."""
    controller = SessionController(ui)

    def choices():
        """Model the editor starting while the allowed responses are normalized."""
        controller._answer_input = Mock()
        yield "Allow"

    request = InteractionCall(ui.prompt, ("Question?",), {"choices": choices()}, kind=EVENT_PROMPT)
    controller._pending = request

    assert controller.request_response("1") is ResponseOutcome.PROMPT_REQUIRED
    assert controller._pending is request
    assert not request.result.done()


def test_direct_response_keeps_a_replacement_request_during_selection(ui):
    """Publish a response only to the same question that supplied the choices."""
    controller = SessionController(ui)
    replacement = InteractionCall(ui.prompt, ("New question?",), {}, kind=EVENT_PROMPT)

    def choices():
        """Replace the request while the allowed responses are normalized."""
        controller._pending = replacement
        yield "Allow"

    request = InteractionCall(
        ui.prompt,
        ("Old question?",),
        {"choices": choices()},
        kind=EVENT_PROMPT,
    )
    controller._pending = request

    assert controller.request_response("1") is ResponseOutcome.NO_REQUEST
    assert controller._pending is replacement
    assert not request.result.done()


def test_direct_response_rejects_concurrent_cancellation_at_result_publication(ui):
    """When cancellation wins the result race, a direct answer leaves it cancelled."""
    controller = SessionController(ui)
    request = InteractionCall(ui.prompt, ("Question?",), {}, kind=EVENT_PROMPT)
    controller._pending = request
    set_result = request.result.set_result

    def publish(value):
        """Cancel after validation, at the result publication boundary."""
        request.result.cancel()
        set_result(value)

    request.result.set_result = publish

    assert controller.request_response("answer") is ResponseOutcome.NO_REQUEST
    assert request.result.cancelled()


def test_request_response_without_value_keeps_the_native_prompt_active(ui):
    """A bare response request leaves an unanswered question active for its native prompt."""
    controller = SessionController(ui)
    assert controller.request_response() is ResponseOutcome.NO_REQUEST
    request = InteractionCall(function=ui.prompt, args=("Question",), kwargs={}, kind=EVENT_PROMPT)
    controller._pending = request

    assert controller.request_response() is ResponseOutcome.PROMPTED
    assert controller._pending is request


def test_request_response_rejects_a_revoked_request(ui):
    """A completed stale request cannot receive another direct answer."""
    controller = SessionController(ui)
    request = InteractionCall(ui.prompt, ("Question",), {}, kind=EVENT_PROMPT)
    request.result.set_exception(KeyboardInterrupt())
    controller._pending = request

    assert controller.request_response("late answer") is ResponseOutcome.NO_REQUEST
    assert controller._pending is None


def test_request_response_does_not_clear_a_replacement_request(ui):
    """A concurrent replacement stays pending when an older request is already revoked."""
    controller = SessionController(ui)
    request = InteractionCall(ui.prompt, ("Old question",), {}, kind=EVENT_PROMPT)
    replacement = InteractionCall(ui.prompt, ("New question",), {}, kind=EVENT_PROMPT)
    controller._pending = request

    def done():
        """Simulate a new request becoming current before stale-state cleanup."""
        controller._pending = replacement
        return True

    request.result.done = done

    assert controller.request_response("late answer") is ResponseOutcome.NO_REQUEST
    assert controller._pending is replacement


def test_interrupt_preserves_a_response_that_won_the_race(ui):
    """An interrupt cannot overwrite a response future completed just before revocation."""
    controller = SessionController(ui)
    request = InteractionCall(ui.prompt, ("Question",), {}, kind=EVENT_PROMPT)
    request.result.set_result("answered")
    controller._pending = request

    with controller.control.execution():
        assert controller.request_interrupt() is True

    assert request.result.result() == "answered"
    assert controller._pending is None


def test_interrupt_does_not_clear_a_replacement_request(ui):
    """An interrupt leaves a newer request untouched when revocation races with delivery."""
    controller = SessionController(ui)
    request = InteractionCall(ui.prompt, ("Old question",), {}, kind=EVENT_PROMPT)
    replacement = InteractionCall(ui.prompt, ("New question",), {}, kind=EVENT_PROMPT)
    controller._pending = request

    def done():
        """Simulate delivery replacing the old request during revocation."""
        controller._pending = replacement
        return True

    request.result.done = done

    with controller.control.execution():
        assert controller.request_interrupt() is True

    assert controller._pending is replacement


def test_shutdown_preserves_a_response_that_won_the_race(ui):
    """Shutdown leaves an already completed request intact while clearing pending state."""
    controller = SessionController(ui)
    request = InteractionCall(ui.prompt, ("Question",), {}, kind=EVENT_PROMPT)
    request.result.set_result("answered")
    controller._pending = request

    controller._stop()

    assert request.result.result() == "answered"
    assert controller._pending is None


def test_shutdown_does_not_clear_a_replacement_request(ui):
    """Shutdown cleanup cannot erase a request installed after its stale snapshot."""
    controller = SessionController(ui)
    request = InteractionCall(ui.prompt, ("Old question",), {}, kind=EVENT_PROMPT)
    replacement = InteractionCall(ui.prompt, ("New question",), {}, kind=EVENT_PROMPT)
    controller._pending = request

    def done():
        """Simulate a replacement appearing while shutdown revokes the old future."""
        controller._pending = replacement
        return True

    request.result.done = done
    controller._stop()

    assert controller._pending is replacement


def test_deliver_ignores_an_interaction_revoked_before_ui_delivery(ui):
    """A revoked request waiting in the event queue is not presented to the user."""
    controller = SessionController(ui)
    request = InteractionCall(ui.prompt, ("Question",), {}, kind=EVENT_PROMPT)
    request.result.set_exception(KeyboardInterrupt())

    asyncio.run(controller._deliver_async(request))

    assert controller._pending is None
    ui.prompt_async.assert_not_awaited()


def test_late_prompt_value_cannot_complete_a_revoked_interaction(ui):
    """Shutdown ignores a UI adapter that returns a value after prompt cancellation."""
    controller = SessionController(ui)
    started = asyncio.Event()

    async def late_prompt(*_args, **_kwargs):
        """Return a stale value after cancellation to exercise the revoked request race."""
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            return "stale approval"

    ui.prompt_async.side_effect = late_prompt
    request = InteractionCall(ui.prompt, ("Approve?",), {}, kind=EVENT_PROMPT)
    controller._pending = request

    async def scenario():
        """Cancel the native prompt and let its adapter return a late value."""
        answering = asyncio.create_task(controller._answer_async())
        await started.wait()
        controller._stop()
        await answering

    asyncio.run(scenario())

    assert isinstance(request.result.exception(), KeyboardInterrupt)
    assert controller._pending is None


@pytest.mark.parametrize("revocation", ["interrupt", "stop", "cancel", "interrupt_then_cancel"])
def test_revoked_prompt_keeps_input_until_the_native_editor_closes(ui, revocation):
    """Revocation waits for native cleanup and preserves conversation cancellation."""
    controller = SessionController(ui)
    interrupt = revocation in ("interrupt", "interrupt_then_cancel")
    cancel = revocation in ("cancel", "interrupt_then_cancel")
    expected = RunInterrupted if interrupt else KeyboardInterrupt

    async def scenario():
        """Revoke a visible question while its editor has asynchronous cleanup to do."""
        opened, closing, release, closed = (asyncio.Event() for _ in range(4))

        async def prompt(*_args, **_kwargs):
            """Release the input only after asynchronous native cleanup completes."""
            opened.set()
            try:
                await asyncio.Future()
            finally:
                closing.set()
                await release.wait()
                assert asyncio.current_task().cancelling() == 1
                closed.set()

        async def conversation(_receive):
            """Check that the request owner sees the authoritative revocation."""
            with controller.control.execution(), pytest.raises(expected):
                await controller.interaction.prompt_while_async(
                    "Proceed?",
                    intro="Permission details",
                    choices={"allow": "Allow", "deny": "Deny"},
                    index={"allow": "Y", "deny": "N"},
                    expired=lambda: False,
                )

        ui.prompt_async.side_effect = prompt
        task = asyncio.create_task(controller.run_async(conversation))
        try:
            async with asyncio.timeout(5):
                await opened.wait()
                if interrupt:
                    assert controller.request_interrupt()
                elif revocation == "stop":
                    controller.stop()
                if cancel:
                    task.cancel()
                await closing.wait()
                if cancel:
                    task.cancel()
                await deliver_callbacks()
                assert not task.done()
        finally:
            release.set()
            if cancel:
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                await task
        assert closed.is_set()

    asyncio.run(scenario())


@pytest.mark.parametrize("late_error", [False, True])
def test_late_prompt_completion_preserves_a_replacement_answer_task(ui, late_error):
    """A late prompt value or error cannot clear a newer answer task."""
    controller = SessionController(ui)
    started = asyncio.Event()
    release = asyncio.Event()

    async def late_prompt(*_args, **_kwargs):
        """Wait through cancellation until the test releases a stale completion."""
        started.set()
        with suppress(asyncio.CancelledError):
            await release.wait()
        if late_error:
            raise ValueError("stale prompt failure")
        return "stale answer"

    ui.prompt_async.side_effect = late_prompt
    request = InteractionCall(ui.prompt, ("Question?",), {}, kind=EVENT_PROMPT)
    controller._pending = request

    async def scenario():
        """Revoke one request while another input task occupies the controller slot."""
        answering = asyncio.create_task(controller._answer_async())
        await started.wait()
        replacement_input = asyncio.get_running_loop().create_future()
        controller._answer_input = replacement_input
        controller._stop()
        release.set()
        await answering
        assert controller._answer_input is replacement_input

    asyncio.run(scenario())

    assert isinstance(request.result.exception(), KeyboardInterrupt)
    assert controller._pending is None


def test_response_completions_handle_confirm_secret_free_text_and_invalid_choices(ui):
    """Only valid, non-secret choices are completed for pending responses."""
    controller = SessionController(ui)
    assert controller.response_completions() == ()

    controller._pending = InteractionCall(ui.prompt, ("Confirm?",), {}, kind=EVENT_CONFIRM)
    assert [item.value for item in controller.response_completions()] == ["Yes", "No"]

    controller._pending = InteractionCall(
        ui.prompt,
        ("Secret?",),
        {"secret": True, "choices": ("a", "b")},
        kind=EVENT_PROMPT,
    )
    assert controller.response_completions() == ()

    controller._pending = InteractionCall(ui.prompt, ("Exclusive?",), {}, kind=EVENT_TERMINAL)
    assert controller.response_completions() == ()

    controller._pending = InteractionCall(ui.prompt, ("Text?",), {}, kind=EVENT_PROMPT)
    assert controller.response_completions() == ()

    controller._pending = InteractionCall(
        ui.prompt,
        ("Invalid choices?",),
        {"choices": ("a", "b"), "index": ("same", "same")},
        kind=EVENT_PROMPT,
    )
    assert controller.response_completions() == ()

    controller._pending = InteractionCall(ui.prompt, ("Unknown?",), {}, kind="unknown")
    assert controller.response_completions() == ()


def test_steering_reports_when_active_control_already_rejects_interruption(ui):
    """A stopped control refuses interruption even while its execution scope is unwinding."""
    controller = SessionController(ui)

    with controller.control.execution():
        controller.control.stop()
        outcome = controller.steer("correction", ui)

    assert outcome is SteeringOutcome.INTERRUPT_REJECTED


def test_steering_rejects_when_no_run_is_active(ui):
    """Steering cannot admit corrections while the run control is idle."""
    controller = SessionController(ui)

    assert controller.steer("correction", ui) is SteeringOutcome.RUN_INACTIVE
    assert controller.status_snapshot().queued_inputs == 0


def test_status_reports_cancellation_in_progress_and_after_settlement(ui):
    """Status distinguishes active cancellation cleanup from a settled cancelled run."""
    controller = SessionController(ui)

    with controller.control.execution():
        assert controller.control.interrupt() is True
        assert controller.status_snapshot().state == "Interrupting"

    assert controller.status_snapshot().state == "Cancelled"

    with controller.control.execution():
        controller.control.stop()
        assert controller.status_snapshot().state == "Cancelling"

    assert controller.status_snapshot().state == "Cancelled"


def test_queue_requires_a_run_and_preserves_command_like_text(ui):
    """Queued messages preserve text that resembles commands."""
    controller = SessionController(ui)

    assert controller.queue("/exit", ui) is False
    with controller.control.execution():
        assert controller.queue("/exit", ui) is True

    admission = controller._inbox.get_nowait()
    assert admission.priority == 1
    assert admission.kind is InputAdmissionKind.MESSAGE
    assert admission.message == SteeringMessage("/exit")
    assert isinstance(admission.message, SteeringMessage)


def test_default_steering_admission_falls_back_to_ordinary_input_while_idle(ui):
    """A steering admission racing with an idle boundary remains ordinary input."""
    controller = SessionController(ui)

    assert controller._enqueue_steering("message") is True

    admission = controller._inbox.get_nowait()
    assert admission.kind is InputAdmissionKind.MESSAGE
    assert admission.message == "message"
    assert not isinstance(admission.message, SteeringMessage)


def test_steering_admission_without_a_controller_loop_still_queues(ui):
    """An active execution can admit steering before controller startup."""
    controller = SessionController(ui)

    with controller.control.execution():
        assert controller._enqueue_steering("message") is True

    admission = controller._inbox.get_nowait()
    assert admission.kind is InputAdmissionKind.MESSAGE
    assert admission.message == SteeringMessage("message")


def test_steering_admission_from_a_non_ui_thread_wakes_the_controller_loop(ui):
    """Cross-thread steering admission schedules its mailbox wake on the owning loop."""
    controller = SessionController(ui)

    async def scenario():
        """Use a live loop with a distinct UI-thread marker to exercise thread-safe wakeup."""
        controller._loop = asyncio.get_running_loop()
        controller._ui_thread = -1
        with controller.control.execution():
            assert controller._enqueue_steering("message") is True
        await deliver_callbacks()
        return controller._input_signal.is_set()

    assert asyncio.run(scenario()) is True


def test_controller_accepts_messages_and_status_during_serialized_work(ui):
    """UI input remains live while execution retains one owner and processes queued inputs FIFO."""
    controller = SessionController(ui)
    release = Event()
    received, execution_threads, output_threads = [], [], []

    async def scenario():
        """Queue messages behind a controlled execution boundary."""
        inputs = asyncio.Queue()
        started, queued, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
        read_inputs(ui, inputs)

        def output(message=""):
            """Observe presentation on the UI thread and signal execution boundaries."""
            output_threads.append(get_ident())
            if message == "working":
                started.set()
            elif message.startswith("Queued input"):
                queued.set()
            elif message == "processed":
                finished.set()

        ui.info.side_effect = output

        def conversation(receive):
            """Own mutable conversation state while blocking work is in progress."""
            while (message := receive(DummyCompleter())) is not False:
                received.append(message)
                execution_threads.append(get_ident())
                if message == "first":
                    controller.interaction.info("working")
                    assert release.wait(timeout=5), "test synchronization was not released"
                else:
                    controller.interaction.info("processed")
            controller.interaction.conversation_ended()

        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            inputs.put_nowait("first")
            await started.wait()
            inputs.put_nowait("/status")
            inputs.put_nowait("second")
            await queued.wait()
            assert received == ["first"]
            assert controller.running is True
            assert "Working; 0 queued inputs." in [item.args[0] for item in ui.info.call_args_list]
            release.set()
            await finished.wait()
            inputs.put_nowait(False)
            await task
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)
        assert set(output_threads) == {get_ident()}

    asyncio.run(scenario())
    assert received == ["first", "second"]
    assert len(set(execution_threads)) == 1
    assert execution_threads[0] != get_ident()
    ui.conversation_ended.assert_called_once_with()


def test_sync_receive_discards_admitted_input_when_stop_arrives_at_boundary(ui):
    """A stop that races input consumption prevents the owner from starting more work."""
    controller = SessionController(ui)
    controller._inbox.try_put(InputAdmission(1, 0, InputAdmissionKind.MESSAGE, "late"))
    events = []

    def send(event):
        """Request stop after publishing the idle boundary but before reading input."""
        events.append(event)
        controller._control.stop()

    controller._send = send
    with controller._gate:
        assert controller._receive(DummyCompleter()) is False

    assert len(events) == 1


def test_async_receive_discards_admitted_input_when_stop_arrives_at_boundary(ui):
    """A stop that races async input consumption prevents the owner from starting more work."""
    controller = SessionController(ui)
    controller._inbox.try_put(InputAdmission(1, 0, InputAdmissionKind.MESSAGE, "late"))
    events = []

    async def send(event):
        """Request stop after publishing the idle boundary but before reading input."""
        events.append(event)
        controller._control.stop()

    controller._send_async = send

    assert asyncio.run(controller._receive_async(DummyCompleter())) is False
    assert len(events) == 1


def test_ordinary_input_during_active_run_is_deferred_steering(ui):
    """Active ordinary input finishes the current operation, then returns as a correction."""
    controller = SessionController(ui, input_mode="steer")
    release = Event()
    received = []

    async def scenario():
        """Submit a correction while an execution scope is active."""
        inputs = asyncio.Queue()
        working, accepted, consumed = (asyncio.Event() for _ in range(3))
        read_inputs(ui, inputs)
        ui.info.side_effect = lambda message="": (
            working.set()
            if message == "working"
            else accepted.set()
            if message.startswith("Steering accepted")
            else None
        )

        def conversation(receive):
            """Complete the current boundary and receive the correction next."""
            received.append(receive(DummyCompleter()))
            with controller.control.execution():
                controller.interaction.info("working")
                assert release.wait(timeout=5), "test synchronization was not released"
                assert controller.control.steering_pending is True
                assert controller.control.interrupted is False
                controller.control.checkpoint()
            received.append(receive(DummyCompleter()))
            consumed.set()
            receive(DummyCompleter())

        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            inputs.put_nowait("first")
            await working.wait()
            inputs.put_nowait("correction")
            await accepted.wait()
            assert controller.status_snapshot().state == "Steering"
            release.set()
            await consumed.wait()
            inputs.put_nowait(False)
            await task
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())

    assert received == ["first", SteeringMessage("correction")]
    assert controller.control.steering_pending is False


@pytest.mark.parametrize(
    ("options", "answer", "expected"),
    [
        ({}, "a typed clarification", "a typed clarification"),
        ({"completer": WordCompleter(["custom answer"])}, "custom answer", "custom answer"),
        ({"exit_commands": ("quit",)}, "a typed clarification", "a typed clarification"),
        ({"choices": {"first": "First", "second": "Second"}}, "second", "second"),
    ],
)
def test_controller_uses_the_native_prompt_for_blocking_interactions(ui, options, answer, expected):
    """Blocking questions preserve prompt options for the source's native async UI."""
    controller = SessionController(ui)
    responses = []

    async def scenario():
        """Open a blocking question in the regular editor and submit its response."""
        inputs = asyncio.Queue()
        question_visible, answered = asyncio.Event(), asyncio.Event()

        async def prompt(*args, **kwargs):
            """Answer the blocking request while ordinary input stays in the message editor."""
            if args == ("Choose a target?",):
                question_visible.set()
                return answer
            return await inputs.get()

        ui.prompt_async.side_effect = prompt

        def info(message=""):
            """Observe completion of the blocking request."""
            if message == "answered":
                answered.set()

        ui.info.side_effect = info

        def conversation(receive):
            """Pause the owner on a prompt and then continue its input loop."""
            receive(DummyCompleter())
            responses.append(controller.interaction.prompt("Choose a target?", **options))
            controller.interaction.info("answered")
            receive(DummyCompleter())

        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            inputs.put_nowait("start")
            await question_visible.wait()
            await answered.wait()
            inputs.put_nowait("/exit")
            await task
        finally:
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    assert responses == [expected]
    question_calls = [call for call in ui.prompt_async.await_args_list if call.args]
    assert len(question_calls) == 1
    assert question_calls[0].args == ("Choose a target?",)
    assert question_calls[0].kwargs["choices"] == options.get("choices")
    assert question_calls[0].kwargs["completer"] is options.get("completer")
    if options.get("exit_commands"):
        assert question_calls[0].kwargs["exit_commands"] == ("quit",)
    ui.confirm_async.assert_not_awaited()
    ui.prompt.assert_not_called()


def test_controller_answers_blocking_prompt_when_no_editor_task_is_active(ui):
    """A startup question uses the source's native async prompt before chat input starts."""
    controller = SessionController(ui)
    ui.prompt_async.return_value = "answer"
    responses = []

    def conversation(_receive):
        """Request clarification before opening the ordinary message editor."""
        responses.append(controller.interaction.prompt("Clarify this value?"))

    asyncio.run(controller._run_sync_callback_async(conversation))

    assert responses == ["answer"]
    ui.prompt_async.assert_awaited_once()
    assert ui.prompt_async.await_args.args == ("Clarify this value?",)


def test_pending_confirmation_uses_the_native_confirmation_ui(ui):
    """A confirmation delegates unchanged to the source's native confirmation interaction."""
    controller = SessionController(ui)
    ui.confirm_async.return_value = False
    decisions = []

    def conversation(_receive):
        """Ask for approval before opening the ordinary message editor."""
        decisions.append(controller.interaction.confirm("Continue?", default=False))

    asyncio.run(controller._run_sync_callback_async(conversation))

    assert decisions == [False]
    ui.confirm_async.assert_awaited_once_with("Continue?", default=False)
    ui.prompt_async.assert_not_awaited()


def test_pending_question_preserves_choices_for_the_native_prompt(ui):
    """Blocking choice prompts pass their choices to the source UI without rewriting them."""
    controller = SessionController(ui)
    responses = []

    async def scenario():
        """Resolve a selected answer through the source's regular choice prompt."""
        inputs = asyncio.Queue()
        question_open, answered = asyncio.Event(), asyncio.Event()

        async def prompt(*args, **kwargs):
            """Return the selected choice key through the native prompt interface."""
            if args == ("Clarify the target?",):
                question_open.set()
                return "second"
            return await inputs.get()

        ui.prompt_async.side_effect = prompt

        def info(message=""):
            """Observe the completed interaction."""
            if message == "answered":
                answered.set()

        ui.info.side_effect = info

        def conversation(receive):
            """Ask for a selected response and then return to ordinary conversation input."""
            receive(DummyCompleter())
            responses.append(
                controller.interaction.prompt(
                    "Clarify the target?",
                    choices={"first": "First", "second": "Second"},
                ),
            )
            controller.interaction.info("answered")
            receive(DummyCompleter())

        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            inputs.put_nowait("start")
            await question_open.wait()
            await answered.wait()
            inputs.put_nowait("/exit")
            await task
        finally:
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())

    assert responses == ["second"]
    question_call = next(call for call in ui.prompt_async.await_args_list if call.args)
    assert question_call.args == ("Clarify the target?",)
    assert question_call.kwargs["choices"] == {"first": "First", "second": "Second"}
    assert question_call.kwargs["completer"] is None


def test_declining_a_pending_question_keeps_the_conversation_available(ui):
    """Declining a native confirmation does not close the regular conversation editor."""
    controller = SessionController(ui)
    answers, messages = [], []

    async def scenario():
        """Decline the active request and then submit another ordinary message."""
        inputs = asyncio.Queue()
        question_open, continued, completed = (asyncio.Event() for _ in range(3))

        async def confirm(*_args, **_kwargs):
            """Return a negative decision through the native confirmation UI."""
            question_open.set()
            return False

        read_inputs(ui, inputs)
        ui.confirm_async.side_effect = confirm
        ui.info.side_effect = lambda message="": (
            continued.set()
            if message == "continued"
            else completed.set()
            if message == "done"
            else None
        )

        def conversation(receive):
            """Continue reading after receiving a negative result from the interaction."""
            receive(DummyCompleter())
            answers.append(controller.interaction.confirm("Approve?"))
            controller.interaction.info("continued")
            messages.append(receive(DummyCompleter()))
            controller.interaction.info("done")
            receive(DummyCompleter())

        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            inputs.put_nowait("start")
            await question_open.wait()
            await continued.wait()
            assert controller.control.stopped is False
            inputs.put_nowait("later")
            await completed.wait()
            inputs.put_nowait("/exit")
            await task
        finally:
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())

    assert answers == [False]
    assert messages == ["later"]


def test_stop_discards_input_completed_at_the_shutdown_boundary(ui):
    """Input that finishes as shutdown begins is not admitted to conversation execution."""
    controller = SessionController(ui)
    messages = []

    async def prompt(*_args, **_kwargs):
        """Request shutdown immediately before returning one late editor value."""
        controller.stop()
        return "late input"

    ui.prompt_async.side_effect = prompt

    def conversation(receive):
        """Wait for input and record the shutdown signal instead of late text."""
        messages.append(receive(DummyCompleter()))

    asyncio.run(controller._run_sync_callback_async(conversation))

    assert messages == [False]


@pytest.mark.parametrize("scoped", [False, True])
def test_cancelling_a_prompt_handoff_releases_the_editor_and_waiting_request(ui, scoped):
    """Shutdown completes editor cleanup and revokes a request already taken from the queue."""
    controller = SessionController(ui)

    async def scenario():
        """Cancel the conversation while chat input is closing for a pending confirmation."""
        editing, closing, release, closed, revoked = (asyncio.Event() for _ in range(5))
        owner = None
        started = False

        def expired():
            """Permit live review while the operation's expiry check is still available."""
            if controller.control.stopped:
                raise LookupError("approval owner shut down")
            return False

        async def prompt(*_args, **_kwargs):
            """Submit the first message and hold cleanup for the following draft."""
            nonlocal started
            if not started:
                started = True
                return "start"
            editing.set()
            try:
                await asyncio.Future()
            finally:
                closing.set()
                await release.wait()
                assert asyncio.current_task().cancelling() == 1
                closed.set()

        async def conversation(receive):
            """Wait for the approval to be revoked before the execution owner can exit."""
            nonlocal owner
            assert await receive(DummyCompleter()) == "start"
            owner = asyncio.current_task()
            await editing.wait()
            with pytest.raises(KeyboardInterrupt):
                if scoped:
                    await controller.interaction.prompt_while_async(
                        "Proceed?",
                        choices={"deny": "Deny", "allow": "Allow"},
                        index={"deny": "N", "allow": "Y"},
                        intro="Review scope",
                        expired=expired,
                    )
                else:
                    await controller.interaction.confirm_async("Proceed?")
            revoked.set()

        ui.prompt_async.side_effect = prompt
        task = asyncio.create_task(controller.run_async(conversation))
        try:
            async with asyncio.timeout(5):
                await closing.wait()
                task.cancel("conversation shutdown")
                await deliver_callbacks()
                task.cancel()
                release.set()
                with pytest.raises(asyncio.CancelledError, match="conversation shutdown"):
                    await task
        finally:
            release.set()
            if not revoked.is_set() and owner is not None:
                owner.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert revoked.is_set()
        assert closed.is_set()

    asyncio.run(scenario())
    ui.confirm_async.assert_not_awaited()
    ui.prompt_context.assert_not_called()


def test_failed_chat_editor_cleanup_aborts_approval_handoff(ui):
    """The native editor must release input successfully before an approval can open."""
    controller = SessionController(ui)
    failure = OSError("chat editor cleanup failed")
    ui.confirm_async.return_value = True

    async def scenario():
        """Fail native editor cleanup after an approval is dequeued, before it can read."""
        editing = asyncio.Event()
        first_input = iter(("start",))
        revoked = asyncio.Event()

        async def edit(**_kwargs):
            """Submit the first message and fail when the next editor is cancelled."""
            if (message := next(first_input, None)) is not None:
                return message
            editing.set()
            try:
                await asyncio.Future()
            finally:
                raise failure

        async def conversation(receive):
            """Observe revocation when the editor cannot hand its input to the approval."""
            assert await receive(DummyCompleter()) == "start"
            await editing.wait()
            async with asyncio.timeout(5):
                try:
                    await controller.interaction.confirm_async("Proceed?")
                except KeyboardInterrupt:
                    revoked.set()

        ui.prompt_async.side_effect = edit
        with pytest.raises(OSError) as caught:
            await controller.run_async(conversation)
        assert caught.value is failure
        assert revoked.is_set()

    asyncio.run(scenario())
    ui.confirm_async.assert_not_awaited()


@pytest.mark.parametrize("conversation_fails", [False, True])
@pytest.mark.parametrize("cancel_during_cleanup", [False, True])
def test_shutdown_preserves_chat_editor_cleanup_failure(
    ui,
    conversation_fails,
    cancel_during_cleanup,
):
    """Report an editor cleanup error while preserving the conversation's earlier failure."""
    controller = SessionController(ui)
    cleanup_error = OSError("chat editor cleanup failed")
    conversation_error = LookupError("conversation failed")

    async def scenario():
        """Let the owner finish while a native editor still has cleanup to do."""
        editing, closing, release = (asyncio.Event() for _ in range(3))
        first_input = iter(("start",))

        async def edit(**_kwargs):
            """Submit the first message and fail during cleanup of the next editor."""
            if (message := next(first_input, None)) is not None:
                return message
            editing.set()
            try:
                await asyncio.Future()
            finally:
                closing.set()
                await release.wait()
                raise cleanup_error

        async def conversation(receive):
            """Finish the conversation while its ordinary editor is waiting for input."""
            assert await receive(DummyCompleter()) == "start"
            await editing.wait()
            if conversation_fails:
                raise conversation_error

        ui.prompt_async.side_effect = edit
        task = asyncio.create_task(controller.run_async(conversation))
        try:
            async with asyncio.timeout(5):
                await closing.wait()
                if cancel_during_cleanup:
                    task.cancel()
                    await deliver_callbacks()
                    assert not task.done()
        finally:
            release.set()
            if conversation_fails:
                expected = LookupError
            elif cancel_during_cleanup:
                expected = asyncio.CancelledError
            else:
                expected = OSError
            with pytest.raises(expected) as caught:
                await task

        if conversation_fails:
            assert caught.value is conversation_error
        elif not cancel_during_cleanup:
            assert caught.value is cleanup_error
        if conversation_fails or cancel_during_cleanup:
            assert caught.value.__notes__ == ["Chat editor cleanup also failed with OSError."]

    asyncio.run(scenario())


def test_interrupt_cancels_a_modal_prompt_and_restores_the_editor_draft(ui):
    """Interruption closes masked prompts without losing the suspended chat draft."""
    controller = SessionController(ui)
    messages = []

    async def scenario():
        """Interrupt a masked request and continue through the restored main editor."""
        inputs = asyncio.Queue()
        prompt_open, interrupted, processed = (asyncio.Event() for _ in range(3))
        ui.current_input.return_value = "unfinished draft"

        async def prompt(*_args, **kwargs):
            """Block on the masked prompt while normal messages use the input queue."""
            if kwargs.get("secret"):
                prompt_open.set()
                await asyncio.Future()
            return await inputs.get()

        ui.prompt_async.side_effect = prompt
        ui.info.side_effect = lambda message="": (
            interrupted.set()
            if message == "interrupted"
            else processed.set()
            if message == "processed"
            else None
        )

        def conversation(receive):
            """Catch an interrupted secret request and accept a later chat message."""
            receive(DummyCompleter())
            with controller.control.execution(), pytest.raises(RunInterrupted):
                controller.interaction.prompt("Credential:", secret=True, exit_commands=())
            controller.interaction.info("interrupted")
            messages.append(receive(DummyCompleter()))
            controller.interaction.info("processed")
            receive(DummyCompleter())

        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            inputs.put_nowait("start")
            await prompt_open.wait()
            assert controller.request_interrupt() is True
            await interrupted.wait()
            inputs.put_nowait("later")
            await processed.wait()
            assert ui.set_current_input.call_args.args == ("",)
            assert any(
                call.kwargs.get("initial") == "unfinished draft"
                for call in ui.prompt_async.await_args_list
            )
            inputs.put_nowait("/exit")
            await task
        finally:
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    assert messages == ["later"]


@pytest.mark.parametrize("cancel_driver", [False, True])
def test_revoked_modal_editor_cleanup_failure_stops_input(ui, cancel_driver):
    """Keep the approval revoked and stop before accepting input on a failed terminal."""
    controller = SessionController(ui)
    failure = OSError("approval editor cleanup failed")

    async def scenario():
        """Revoke an open approval and fail its native teardown."""
        opened, revoked = asyncio.Event(), asyncio.Event()

        async def edit(*_args, **_kwargs):
            """Hold the approval editor open until revocation cancels input."""
            opened.set()
            try:
                await asyncio.Future()
            finally:
                raise failure

        async def conversation(receive):
            """Observe revocation before seeking ordinary conversation input again."""
            expected_revocation = KeyboardInterrupt if cancel_driver else RunInterrupted
            with controller.control.execution(), pytest.raises(expected_revocation):
                await controller.interaction.confirm_async("Proceed?")
            revoked.set()
            if not cancel_driver:
                await receive(DummyCompleter())

        ui.confirm_async.side_effect = edit
        ui.prompt_async.return_value = False
        task = asyncio.create_task(controller.run_async(conversation))
        try:
            async with asyncio.timeout(5):
                await opened.wait()
                if cancel_driver:
                    task.cancel()
                else:
                    assert controller.request_interrupt() is True
                expected = asyncio.CancelledError if cancel_driver else OSError
                with pytest.raises(expected) as caught:
                    await task
        finally:
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

        assert revoked.is_set()
        if cancel_driver:
            assert caught.value.__notes__ == ["Modal editor cleanup also failed with OSError."]
        else:
            assert caught.value is failure

    asyncio.run(scenario())
    ui.prompt_async.assert_not_awaited()


def test_submitted_chat_remains_queued_when_a_modal_question_arrives(ui):
    """Input completed before a blocking question is delivered stays ordinary conversation text."""
    controller = SessionController(ui)
    request = InteractionCall(
        function=ui.prompt,
        args=("Credential:",),
        kwargs={"secret": True},
        kind=EVENT_PROMPT,
    )
    controller._ready = True
    controller._completer = DummyCompleter()

    async def scenario():
        """Complete normal input and modal interaction together through the controller loop."""
        controller._loop = asyncio.get_running_loop()
        controller._events = asyncio.Queue()
        controller._events.put_nowait(request)
        inputs = []

        async def prompt(*_args, **_kwargs):
            """Return queued chat first and a masked response to the blocking request second."""
            inputs.append("ordinary chat" if not inputs else "private response")
            return inputs[-1]

        ui.prompt_async.side_effect = prompt
        controller.bind_command_manager(
            CommandManager(providers=(ConversationCommands(controller),), interaction=ui),
        )
        worker = asyncio.ensure_future(asyncio.wrap_future(request.result))

        await controller._drive_async(worker, route_idle_commands=False)

    asyncio.run(scenario())
    assert controller._inbox.get_nowait().message == "ordinary chat"
    assert controller._pending is None
    assert request.result.result() == "private response"


def test_cancelled_editor_task_does_not_block_a_modal_question(ui):
    """A cancelled editor task is ignored while its blocking interaction is answered."""
    controller = SessionController(ui)
    request = InteractionCall(
        function=ui.prompt,
        args=("Credential:",),
        kwargs={"secret": True},
        kind=EVENT_PROMPT,
    )
    controller._ready = True
    controller._completer = DummyCompleter()
    prompt_calls = 0

    async def prompt(*_args, **_kwargs):
        """Cancel ordinary editor input, then answer the masked interaction."""
        nonlocal prompt_calls
        prompt_calls += 1
        if prompt_calls == 1:
            raise asyncio.CancelledError
        return "private response"

    async def scenario():
        """Deliver the modal request alongside an editor task that cancels immediately."""
        controller._loop = asyncio.get_running_loop()
        controller._events = asyncio.Queue()
        controller._events.put_nowait(request)
        ui.prompt_async.side_effect = prompt
        controller.bind_command_manager(
            CommandManager(providers=(ConversationCommands(controller),), interaction=ui),
        )
        worker = asyncio.ensure_future(asyncio.wrap_future(request.result))

        await controller._drive_async(worker, route_idle_commands=False)

    asyncio.run(scenario())
    assert request.result.result() == "private response"
    assert prompt_calls == 3
    assert [call.kwargs.get("secret", False) for call in ui.prompt_async.await_args_list] == [
        False,
        True,
        False,
    ]


def test_controller_preserves_startup_prompts_and_masked_input(ui):
    """Prompts before the first ordinary input boundary retain their exact typed results."""
    controller = SessionController(ui)
    ui.prompt_async.return_value = "private-value"
    values = []

    def conversation(_receive):
        """Read a startup secret through the UI without ordinary mailbox input."""
        values.append(controller.interaction.prompt("Credential:", secret=True, exit_commands=()))

    asyncio.run(controller._run_sync_callback_async(conversation))

    assert values == ["private-value"]
    ui.prompt_async.assert_awaited_once_with(
        "Credential:",
        completer=None,
        choices=None,
        index=None,
        default=None,
        secret=True,
        exit_commands=(),
    )
    ui.prompt.assert_not_called()


def test_controller_stops_before_startup_without_opening_input(ui):
    """A pre-start stop request prevents admission and leaves interaction usable afterward."""
    controller = SessionController(ui)
    controller.stop()
    values = []
    asyncio.run(
        controller._run_sync_callback_async(
            lambda receive: values.append(receive(DummyCompleter())),
        ),
    )

    assert values == [False]
    assert controller.control.stopped is True
    assert controller.running is False
    ui.prompt_async.assert_not_awaited()
    ui.conversation_ended.assert_called_once_with()


def test_controller_bounds_queued_inputs_and_reports_unexecuted_inputs_on_exit(ui):
    """Full admission explicitly rejects input and shutdown does not execute queued work."""
    controller = SessionController(ui)
    release = Event()
    messages = []

    async def scenario():
        """Fill the bounded queue while execution waits at an owned operation."""
        inputs = asyncio.Queue()
        started, rejected, stopping = asyncio.Event(), asyncio.Event(), asyncio.Event()
        read_inputs(ui, inputs)
        ui.info.side_effect = lambda message="": (
            started.set()
            if message == "working"
            else stopping.set()
            if message.startswith("Stopping")
            else None
        )
        ui.warning.side_effect = lambda message: (
            rejected.set() if "queue is full" in message else None
        )

        def conversation(receive):
            """Keep the execution owner busy until the test releases it."""
            messages.append(receive(DummyCompleter()))
            with controller.control.execution():
                controller.interaction.info("working")
                assert release.wait(timeout=5), "test synchronization was not released"
                messages.append(receive(DummyCompleter()))

        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            inputs.put_nowait("first")
            await started.wait()
            for index in range(17):
                inputs.put_nowait(f"queued {index}")
            await rejected.wait()
            inputs.put_nowait("/exit")
            await stopping.wait()
            assert not task.done()
            release.set()
            await task
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    assert messages == ["first", False]
    assert any(
        "16 queued inputs were not executed" in item.args[0] for item in ui.warning.call_args_list
    )


def test_controller_revokes_pending_approval_on_shutdown(ui):
    """Shutdown unblocks a waiting execution owner without granting pending approval."""
    controller = SessionController(ui)
    decisions = []

    async def scenario():
        """Stop after the native confirmation prompt opens but before the user answers."""
        inputs = asyncio.Queue()
        prompted = asyncio.Event()
        read_inputs(ui, inputs)

        async def confirm(*_args, **_kwargs):
            """Signal that approval input opened, then wait for its cancellation."""
            prompted.set()
            return await inputs.get()

        ui.confirm_async.side_effect = confirm

        def conversation(receive):
            """Request a decision from the independent approval channel."""
            receive(DummyCompleter())
            decisions.append(controller.interaction.confirm("Approve?", default=True))

        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            inputs.put_nowait("start")
            await prompted.wait()
            controller.stop()
            await task
        finally:
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    assert decisions == []
    ui.confirm_async.assert_awaited_once_with("Approve?", default=True)


def test_controller_keeps_live_completion_reads_out_of_active_execution(ui):
    """Live completion works when idle and does not inspect services during active mutation."""
    controller = SessionController(ui)
    release = Event()
    completions = []

    async def scenario():
        """Inspect the supplied completion capability at idle and busy input boundaries."""
        inputs = asyncio.Queue()
        started, busy_read = asyncio.Event(), asyncio.Event()
        ui.info.side_effect = lambda text="": started.set() if text == "working" else None

        async def read(*_args, **kwargs):
            """Use the UI's injected completer without accessing controller state."""
            if started.is_set():
                completions.append(
                    list(kwargs["completer"].get_completions(Document("he"), CompleteEvent())),
                )
                busy_read.set()
            else:
                completions.append(
                    list(kwargs["completer"].get_completions(Document("he"), CompleteEvent())),
                )
            return await inputs.get()

        ui.prompt_async.side_effect = read

        def conversation(receive):
            """Hold the owner gate around a synchronous operation."""
            receive(WordCompleter(["hello"]))
            controller.interaction.info("working")
            assert release.wait(timeout=5), "test synchronization was not released"

        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            inputs.put_nowait("start")
            await started.wait()
            # An already-open editor can submit status to start a fresh completion request.
            inputs.put_nowait("/status")
            await busy_read.wait()
            release.set()
            await task
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    assert [item.text for item in completions[0]] == ["hello"]
    assert completions[-1] == []


def test_controller_propagates_worker_errors_and_restores_direct_interaction(ui):
    """Execution errors settle their owner before the controller restores setup interaction."""
    controller = SessionController(ui)

    def conversation(_receive):
        """Fail at the execution boundary without leaving background operations."""
        raise ValueError("execution failed")

    with pytest.raises(ValueError, match="execution failed"):
        asyncio.run(controller._run_sync_callback_async(conversation))

    assert controller.running is False
    controller.interaction.info("after failure")
    ui.info.assert_called_with("after failure")


def test_controller_cancellation_waits_for_execution_cleanup(ui):
    """Task cancellation drains UI cleanup and retains ownership until the worker settles."""
    controller = SessionController(ui)
    release = Event()
    cleanup_threads = []

    async def scenario():
        """Cancel during active work and then release its deterministic cleanup boundary."""
        started, cleaned = asyncio.Event(), asyncio.Event()
        ui.info.side_effect = lambda text="": (
            started.set() if text == "working" else cleaned.set() if text == "cleaned" else None
        )

        def conversation(_receive):
            """Finalize presentation after an in-progress synchronous operation settles."""
            try:
                controller.interaction.info("working")
                assert release.wait(timeout=5), "test synchronization was not released"
            finally:
                cleanup_threads.append(get_ident())
                controller.interaction.info("cleaned")

        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            await started.wait()
            task.cancel()
            # Scheduling an ordinary UI callback remains possible while shutdown is pending.
            await asyncio.get_running_loop().run_in_executor(None, release.set)
            await cleaned.wait()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    assert len(cleanup_threads) == 1
    assert controller.running is False


def test_controller_hands_off_exclusive_terminal_without_starting_another_editor(ui):
    """Direct authentication owns stdin until its scope and nested approvals have settled."""
    controller = SessionController(ui)
    release = Event()
    decisions = []

    async def scenario():
        """Explicitly hand off the terminal before simulating direct authentication."""
        inputs = asyncio.Queue()
        held, finished = asyncio.Event(), asyncio.Event()
        read_inputs(ui, inputs)

        def output(message=""):
            """Observe terminal ownership without sharing domain objects."""
            if message == "held":
                held.set()
            elif message == "released":
                finished.set()

        ui.info.side_effect = output
        ui.confirm_async.return_value = False

        def conversation(receive):
            """Reserve stdin around an operation that uses direct authentication."""
            receive(DummyCompleter())
            with controller.interaction.terminal_context():
                decisions.append(controller.interaction.confirm("Install?"))
                controller.interaction.info("held")
                assert release.wait(timeout=5), "test synchronization was not released"
            controller.interaction.info("released")
            receive(DummyCompleter())

        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            inputs.put_nowait("manage")
            await held.wait()
            count = ui.prompt_async.await_count
            assert count == 2
            ui.confirm_async.assert_awaited_once_with("Install?", default=False)
            release.set()
            await finished.wait()
            inputs.put_nowait(False)
            await task
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    assert decisions == [False]


def test_terminal_entry_failure_restores_chat_input(ui):
    """A failed native context entry releases its reservation without exiting that context."""
    controller = SessionController(ui)
    scope = MagicMock()
    scope.__enter__.side_effect = OSError("terminal unavailable")
    ui.terminal_context.side_effect = lambda: scope
    messages = []

    def reserve_terminal():
        """Request terminal ownership from outside the UI loop."""
        with controller.interaction.terminal_context():
            pytest.fail("A failed terminal entry must prevent the operation from running")

    async def scenario():
        """Resume the ordinary editor after a terminal operation fails to enter."""
        inputs = asyncio.Queue()
        failed = asyncio.Event()
        read_inputs(ui, inputs)

        async def conversation(receive):
            """Observe the entry error and read another chat message."""
            assert await receive(DummyCompleter()) == "start"
            with pytest.raises(OSError, match="terminal unavailable"):
                await asyncio.to_thread(reserve_terminal)
            failed.set()
            messages.append(await receive(DummyCompleter()))

        task = asyncio.create_task(controller.run_async(conversation))
        try:
            async with asyncio.timeout(5):
                inputs.put_nowait("start")
                await failed.wait()
                inputs.put_nowait("continued")
                await asyncio.shield(task)
        finally:
            controller.stop()
            await task

    asyncio.run(scenario())

    assert messages == ["continued"]
    scope.__exit__.assert_not_called()


@pytest.mark.parametrize("stage", ["output", "settlement"])
def test_controller_rechecks_terminal_ownership_before_handoff(ui, stage, monkeypatch):
    """An interruption during output or durable settlement revokes the waiting handoff."""
    controller = SessionController(ui)
    sessions = SessionManager(session_store=MemorySessionStore())
    controller.bind_session_manager(sessions)
    granted = Mock()

    async def scenario():
        """Interrupt the active owner while it is still waiting for the terminal."""
        waiting, release = asyncio.Event(), asyncio.Event()
        settle = sessions.record_interaction_settled_async

        async def flush():
            """Hold the output barrier in the first review case."""
            if stage == "output":
                waiting.set()
                await release.wait()

        async def record(*args):
            """Hold durable settlement in the second review case."""
            if stage == "settlement":
                waiting.set()
                await release.wait()
            await settle(*args)

        def reserve_terminal():
            """Attempt to enter the direct terminal scope from a synchronous worker."""
            with pytest.raises(RunInterrupted), controller.interaction.terminal_context():
                granted()

        async def conversation(_receive):
            """Keep the run active until the terminal request settles."""
            with controller.control.execution():
                await asyncio.to_thread(reserve_terminal)

        ui.flush_output_async.side_effect = flush
        monkeypatch.setattr(sessions, "record_interaction_settled_async", record)
        task = asyncio.create_task(controller.run_async(conversation))
        try:
            async with asyncio.timeout(5):
                await waiting.wait()
                assert controller.request_interrupt()
                release.set()
                await task
        finally:
            release.set()
            await task

    asyncio.run(scenario())

    ui.flush_output_async.assert_awaited_once_with()
    assert ui.terminal_context.call_count == (stage == "settlement")
    granted.assert_not_called()


def test_controller_rejects_blocking_mailbox_calls_from_its_ui_thread(ui):
    """Accidental synchronous UI calls fail explicitly instead of deadlocking the mailbox."""
    controller = SessionController(ui)

    async def scenario():
        """Exercise the public injected interaction while the controller is active."""
        ready = asyncio.Event()

        def show(message=""):
            """Check the UI-thread ownership guard from inside real dispatch."""
            if message == "ready":
                with pytest.raises(RuntimeError, match="outside the UI thread"):
                    controller.interaction.info("invalid nested call")
                ready.set()

        ui.info.side_effect = show
        await controller._run_sync_callback_async(
            lambda _receive: controller.interaction.info("ready"),
        )
        assert ready.is_set()

    asyncio.run(scenario())


def test_async_controller_keeps_conversation_on_ui_loop_and_routes_approval(ui):
    """Async work can await a separate approval while the UI driver owns input."""
    controller = SessionController(ui)
    inputs = asyncio.Queue()
    read_inputs(ui, inputs)
    ui.confirm_async.return_value = True
    owner_thread = []

    async def conversation(receive):
        """Read admitted input, then request approval through the controller mailbox."""
        owner_thread.append(get_ident())
        assert await receive(DummyCompleter()) == "hello"
        assert await controller.interaction.confirm_async("Approve operation?") is True
        controller.interaction.info("approved")

    ui_thread = get_ident()

    async def scenario():
        """Run the async owner and submit its first ordinary message."""
        task = asyncio.create_task(controller.run_async(conversation))
        await deliver_callbacks()
        await inputs.put("hello")
        await task

    asyncio.run(scenario())

    assert owner_thread == [ui_thread]
    ui.confirm_async.assert_awaited_once_with("Approve operation?", default=False)
    ui.info.assert_any_call("approved")
    assert controller.running is False


def test_async_controller_processes_status_while_conversation_is_suspended(ui):
    """A read-only control command remains available during async work."""
    controller = SessionController(ui)
    inputs = asyncio.Queue()
    read_inputs(ui, inputs)
    working, status_seen, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    displayed = []

    def record_info(message=""):
        """Capture output and signal only after the status response is displayed."""
        displayed.append(message)
        if message.endswith("queued inputs."):
            status_seen.set()

    ui.info.side_effect = record_info

    async def conversation(receive):
        """Wait at an async operation boundary after consuming its initiating message."""
        assert await receive(DummyCompleter()) == "hello"
        working.set()
        await release.wait()

    async def scenario():
        """Keep the agent suspended while the UI executes its status command."""
        task = asyncio.create_task(controller.run_async(conversation))
        await deliver_callbacks()
        await inputs.put("hello")
        await working.wait()
        await inputs.put("/status")
        await status_seen.wait()
        release.set()
        await task

    asyncio.run(scenario())

    assert any(message.endswith("queued inputs.") for message in displayed)


def test_async_controller_rejects_reuse_and_suppresses_requested_keyboard_interrupt(ui):
    """The async controller remains single-use and normalizes stopped input reads."""
    controller = SessionController(ui)
    controller.stop()

    async def conversation(receive):
        """Observe the stop sentinel without running another operation."""
        assert await receive(DummyCompleter()) is False

    async def scenario():
        """Run once after stop, then verify the single-use lifecycle guard."""
        await controller.run_async(conversation)
        with pytest.raises(RuntimeError, match="only run once"):
            await controller.run_async(conversation)

    asyncio.run(scenario())

    ui.conversation_ended.assert_called_once_with()


def test_async_controller_wakes_a_pending_receive_when_stopped(ui):
    """A stop request wakes the async mailbox reader and rejects a later message."""
    controller = SessionController(ui)
    inputs = asyncio.Queue()
    read_inputs(ui, inputs)
    input_prompted = asyncio.Event()

    async def prompt(*args, **kwargs):
        """Signal that the owner is waiting for admitted input."""
        input_prompted.set()
        return await inputs.get()

    ui.prompt_async.side_effect = prompt

    async def conversation(receive):
        """Wait for a message that the stop request replaces with its sentinel."""
        assert await receive(DummyCompleter()) is False

    async def scenario():
        """Request shutdown only after the async receive is waiting."""
        task = asyncio.create_task(controller.run_async(conversation))
        await input_prompted.wait()
        controller.stop()
        await task

    asyncio.run(scenario())

    assert controller.control.stopped is True


def test_async_controller_rechecks_queue_after_a_racing_admission(ui):
    """A queued input arriving at the clear-and-wait boundary is not lost."""
    controller = SessionController(ui)
    inputs = asyncio.Queue()
    read_inputs(ui, inputs)

    class RacingMailbox(InputMailbox):
        """Force one empty read followed by a visible queued input."""

        _first_read: bool

        def __init__(self):
            """Initialize a pre-admitted message and one synthetic read race."""
            super().__init__(controller._inbox.capacity)
            self._first_read = True
            self.try_put(InputAdmission(1, 0, InputAdmissionKind.MESSAGE, "raced"))

        def get_nowait(self, **kwargs):
            """Publish the raced admission's wakeup after one synthetic empty read."""
            if self._first_read:
                self._first_read = False
                controller._input_signal.set()
                raise Empty
            return super().get_nowait(**kwargs)

    controller._inbox = RacingMailbox()
    received = []

    async def conversation(receive):
        """Read the input admitted just before the mailbox wait."""
        received.append(await receive(DummyCompleter()))

    asyncio.run(controller.run_async(conversation))

    assert received == ["raced"]


def test_async_controller_handles_inline_output_and_rejects_sync_input(ui):
    """Async owners present output inline and cannot issue blocking UI input calls."""
    controller = SessionController(ui)
    ui.info.side_effect = ValueError("display failed")
    terminal_exit = InteractionCall(lambda: None, (), {}, kind="terminal_exit")
    controller._terminal_owned = True

    async def conversation(_receive):
        """Exercise inline output failure, terminal cleanup, and sync-input rejection."""
        with pytest.raises(ValueError, match="display failed"):
            controller._send(InteractionCall(ui.info, ("bad",), {}))
        with pytest.raises(RuntimeError, match="Synchronous mailbox input"):
            controller._send(InteractionCall(ui.confirm, ("Approve?",), {}, kind=EVENT_CONFIRM))
        controller._send(terminal_exit)

    asyncio.run(controller.run_async(conversation))

    assert terminal_exit.result.result() is None
    assert controller._terminal_owned is False


def test_async_controller_settles_failures_and_reports_discarded_input(ui):
    """Execution failures remain primary while queue-reporting errors are attached."""
    controller = SessionController(ui)
    controller._inbox.try_put(InputAdmission(1, 0, InputAdmissionKind.MESSAGE, "queued"))
    ui.warning.side_effect = OSError("warning failed")

    async def conversation(_receive):
        """Fail the async owner after the controller has started it."""
        raise RuntimeError("operation failed")

    with pytest.raises(RuntimeError, match="operation failed") as error:
        asyncio.run(controller.run_async(conversation))

    assert any(
        "Queue cancellation reporting also failed with OSError" in note
        for note in error.value.__notes__
    )
    assert controller.running is False


def test_async_controller_propagates_unsolicited_keyboard_interrupt(ui):
    """Keyboard interrupts remain visible unless the controller requested shutdown."""
    controller = SessionController(ui)

    async def conversation(_receive):
        """Raise an unsolicited interrupt from the conversation owner."""
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(controller.run_async(conversation))


def test_async_controller_waits_for_owned_work_after_repeated_cancellation(ui):
    """A second cancellation cannot abandon async work still owned by the controller."""
    controller = SessionController(ui)
    inputs = asyncio.Queue()
    read_inputs(ui, inputs)
    operation_started, cleanup_started, release = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )
    settle = controller._settle_async

    async def observe_settlement(worker):
        """Expose the cleanup boundary before delegating to the real settlement loop."""
        cleanup_started.set()
        return await settle(worker)

    controller._settle_async = observe_settlement

    async def conversation(receive):
        """Keep owned work active until the test releases it."""
        assert await receive(DummyCompleter()) == "hello"
        operation_started.set()
        await release.wait()

    async def scenario():
        """Cancel twice while cleanup waits, then allow the operation to settle."""
        await inputs.put("hello")
        task = asyncio.create_task(controller.run_async(conversation))
        await operation_started.wait()
        task.cancel()
        await cleanup_started.wait()
        task.cancel()
        await deliver_callbacks()
        assert task.done() is False
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())

    assert controller.running is False


def test_async_controller_settles_a_sync_command_after_conversation_completion(ui, monkeypatch):
    """Cancellation awaits a sync command after the conversation owner finishes."""
    controller = SessionController(ui)
    commands = CommandManager()

    def held() -> None:
        """Represent one synchronous extension command held by its executor future."""

    commands.register(
        CommandRegistration(
            held,
            name="held",
            capabilities=frozenset({CommandCapability.CONTEXT_READ}),
        ),
    )
    controller.bind_command_manager(commands)
    inputs = asyncio.Queue()
    read_inputs(ui, inputs)

    async def scenario():
        """Control owner and command completion independently at their public async boundaries."""
        loop = asyncio.get_running_loop()
        started, command_started, finish_owner, owner_finished, settling = (
            asyncio.Event() for _ in range(5)
        )
        pending = loop.create_future()
        owner = None

        def execute(*args):
            """Represent a still-running command at the native executor boundary."""
            command_started.set()
            return pending

        monkeypatch.setattr(loop, "run_in_executor", execute)
        original_wait = asyncio.wait

        async def observe_wait(futures, **kwargs):
            """Expose command cleanup after the cancelled driver releases its completed owner."""
            if task.cancelling() and controller._command_task in futures:
                assert owner.done()
                settling.set()
            return await original_wait(futures, **kwargs)

        monkeypatch.setattr(controller_module.asyncio, "wait", observe_wait)

        async def conversation(receive):
            """Finish ordinary conversation work while command cleanup remains pending."""
            nonlocal owner
            owner = asyncio.current_task()
            assert await receive(DummyCompleter()) == "hello"
            started.set()
            await finish_owner.wait()
            owner_finished.set()

        task = asyncio.create_task(controller.run_async(conversation))
        try:
            await inputs.put("hello")
            await started.wait()
            await inputs.put("/held")
            await command_started.wait()
            finish_owner.set()
            await owner_finished.wait()
            task.cancel()
            await settling.wait()
            assert not task.done()
            pending.set_result(True)
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            finish_owner.set()
            if not pending.done():
                pending.set_result(True)
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    assert controller.running is False
    commands.close()


def test_async_controller_preserves_primary_and_secondary_failures(ui):
    """UI, command, and conversation failures remain visible with the primary error first."""
    controller = SessionController(ui)
    command_failure = RuntimeError("command failed")

    async def fail_after_owner(worker, *, route_idle_commands):
        """Wait for the conversation failure, then report a separate UI failure."""
        await asyncio.gather(worker, return_exceptions=True)
        raise ValueError("driver failed")

    async def settle_with_command_failure(_worker):
        """Return a late command failure for the controller to attach."""
        return command_failure

    async def conversation(_receive):
        """Fail the conversation owner independently of the UI driver."""
        raise OSError("conversation failed")

    controller._drive_async = fail_after_owner
    controller._settle_async = settle_with_command_failure

    with pytest.raises(ValueError, match="driver failed") as error:
        asyncio.run(controller.run_async(conversation))

    assert any("Command also stopped with RuntimeError" in note for note in error.value.__notes__)
    assert any("Conversation also stopped with OSError" in note for note in error.value.__notes__)


def test_approval_editor_failure_survives_cancelling_the_async_owner(ui):
    """Shutting down the bound execution owner preserves the original editor error."""
    controller = SessionController(ui)
    failure = OSError("approval editor unavailable")
    cancelled = asyncio.Event()
    ui.confirm_async.side_effect = failure

    async def conversation(_receive):
        """Keep the active owner alive until the controller cancels it."""
        with controller.control.execution(async_owner=True):
            try:
                try:
                    await controller.interaction.confirm_async("Proceed?")
                except OSError as error:
                    assert error is failure
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled.set()
                raise

    with pytest.raises(OSError) as caught:
        asyncio.run(controller.run_async(conversation))

    assert caught.value is failure
    assert cancelled.is_set()


def test_async_controller_preserves_the_owners_original_cancellation(ui):
    """A conversation that cancels itself preserves its original cancellation reason."""
    controller = SessionController(ui)

    async def conversation(_receive):
        """Cancel the owner task before submitting any input request."""
        asyncio.current_task().cancel("owner cancelled")
        await asyncio.Future()

    with pytest.raises(asyncio.CancelledError, match="owner cancelled"):
        asyncio.run(controller.run_async(conversation))


def test_async_controller_reports_discarded_input_failure_without_primary_error(ui):
    """A failure reporting discarded queued input surfaces after normal settlement."""
    controller = SessionController(ui)
    inputs = asyncio.Queue()
    read_inputs(ui, inputs)
    ui.warning.side_effect = OSError("warning failed")
    started, stopping = asyncio.Event(), asyncio.Event()

    def observe_info(message=""):
        """Signal when the UI accepted its terminal-exit response."""
        if message.startswith("Stopping after"):
            stopping.set()

    ui.info.side_effect = observe_info

    async def conversation(receive):
        """Wait for UI exit while a previously queued input is discarded."""
        assert await receive(DummyCompleter()) == "hello"
        controller._inbox.try_put(InputAdmission(1, 0, InputAdmissionKind.MESSAGE, "queued"))
        started.set()
        await stopping.wait()

    async def scenario():
        """Submit a message, then exit while the owner is doing asynchronous work."""
        task = asyncio.create_task(controller.run_async(conversation))
        await inputs.put("hello")
        await started.wait()
        await inputs.put(False)
        with pytest.raises(OSError, match="warning failed"):
            await task

    asyncio.run(scenario())


def test_async_controller_stop_without_start_and_requested_keyboard_interrupt(ui):
    """Stop-before-start wakes no foreign loop and suppresses its owned interrupt."""
    controller = SessionController(ui)
    assert controller._stop() == 0

    async def conversation(_receive):
        """Raise an interrupt after shutdown has already been requested."""
        raise KeyboardInterrupt

    asyncio.run(controller.run_async(conversation))

    ui.conversation_ended.assert_called_once_with()


def test_async_controller_stop_signals_from_a_foreign_thread_identity(ui):
    """The stop signal uses thread-safe scheduling when the caller is not the UI owner."""
    controller = SessionController(ui)
    inputs = asyncio.Queue()
    read_inputs(ui, inputs)
    input_prompted = asyncio.Event()

    async def prompt(*args, **kwargs):
        """Signal that the conversation owner is waiting for a message."""
        input_prompted.set()
        return await inputs.get()

    ui.prompt_async.side_effect = prompt

    async def conversation(receive):
        """Wait for the stop sentinel."""
        assert await receive(DummyCompleter()) is False

    async def scenario():
        """Exercise the thread-safe input wakeup while remaining on one event loop."""
        task = asyncio.create_task(controller.run_async(conversation))
        await input_prompted.wait()
        controller._ui_thread = -1
        controller._stop()
        await task

    asyncio.run(scenario())


def test_async_controller_marks_inline_conversation_end_as_delivered(ui):
    """One completion message is delivered after shutdown through a wrapped interaction."""

    class WrappedInteraction(MailboxInteraction):
        """Forward completion through a wrapper that can be recreated on lookup."""

        @property
        def conversation_ended(self):
            """Return a fresh callable for each lookup of the completion operation."""
            return partial(super().conversation_ended)

    controller = SessionController(WrappedInteraction(ui))
    controller.stop()

    async def conversation(_receive):
        """Deliver the terminal event through the async owner's UI thread."""
        controller.interaction.conversation_ended()

    asyncio.run(controller.run_async(conversation))

    ui.conversation_ended.assert_called_once_with()


def test_controller_preserves_output_failures_at_the_execution_boundary(ui):
    """Presentation failures return to their blocked owner and do not leave a running worker."""
    controller = SessionController(ui)
    ui.answer.side_effect = ValueError("render failed")

    with pytest.raises(ValueError, match="render failed"):
        asyncio.run(
            controller._run_sync_callback_async(
                lambda _receive: controller.interaction.answer("answer"),
            ),
        )

    assert controller.running is False


def test_controller_applies_backpressure_to_concurrent_tool_output(ui):
    """Auxiliary tool threads cannot overflow UI dispatch or render outside its owner."""
    controller = SessionController(ui)
    threads = []
    ui.info.side_effect = lambda _text: threads.append(get_ident())

    def conversation(_receive):
        """Join all tool-owned output producers before releasing conversation ownership."""
        with ThreadPoolExecutor(max_workers=3) as executor:
            list(executor.map(controller.interaction.info, (str(index) for index in range(30))))

    asyncio.run(controller._run_sync_callback_async(conversation))

    assert sorted(int(item.args[0]) for item in ui.info.call_args_list) == list(range(30))
    assert set(threads) == {get_ident()}


def test_controller_reports_blank_input_and_missing_response_requests(ui):
    """UI control commands never become model input when their request is absent."""
    controller = SessionController(ui)

    async def scenario():
        """Submit idle UI controls before closing the ordinary input channel."""
        inputs = asyncio.Queue()
        read_inputs(ui, inputs)
        for value in (
            "",
            "/respond",
            "/interrupt",
            "/steer",
            "/status",
            False,
        ):
            inputs.put_nowait(value)
        await controller._run_sync_callback_async(lambda receive: receive(DummyCompleter()))

    asyncio.run(scenario())
    assert [item.args[0] for item in ui.warning.call_args_list] == [
        "Please enter a message!",
        (
            "Command '/respond' is unavailable in the current conversation state. "
            "Type /help to see commands that can run now."
        ),
        (
            "Command '/interrupt' is unavailable in the current conversation state. "
            "Type /help to see commands that can run now."
        ),
        "No pending message to steer",
    ]
    ui.info.assert_any_call("Idle; 0 queued inputs.")


@pytest.mark.parametrize("cancelled", [False, True])
def test_controller_propagates_errors_and_cancellation_from_active_request_input(ui, cancelled):
    """Input failures revoke their own request and leave no blocked execution owner."""
    controller = SessionController(ui)

    async def answer(*_args, **_kwargs):
        """Fail while a startup confirmation owns the input surface."""
        if cancelled:
            raise asyncio.CancelledError
        raise ValueError("input failed")

    ui.confirm_async.side_effect = answer
    expected = asyncio.CancelledError if cancelled else ValueError
    with pytest.raises(expected):
        asyncio.run(
            controller._run_sync_callback_async(
                lambda _receive: controller.interaction.confirm("Approve?"),
            ),
        )

    assert controller.running is False


def test_controller_external_stop_cancels_an_active_decision_prompt(ui):
    """A stop request revokes an opened approval without waiting for a stale user reply."""
    controller = SessionController(ui)

    async def scenario():
        """Stop while a confirmation is actively waiting for terminal input."""
        opened = asyncio.Event()

        async def answer(*_args, **_kwargs):
            """Keep the approval surface open until the controller cancels it."""
            opened.set()
            await asyncio.Event().wait()

        ui.confirm_async.side_effect = answer
        task = asyncio.create_task(
            controller._run_sync_callback_async(
                lambda _receive: controller.interaction.confirm("Approve?", default=True),
            ),
        )
        try:
            await opened.wait()
            controller.stop()
            await task
        finally:
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    assert controller.running is False
    ui.conversation_ended.assert_called_once_with()


def test_controller_external_stop_cancels_an_active_secret_prompt(ui):
    """Shutdown cancels a masked request before releasing exclusive prompt ownership."""
    controller = SessionController(ui)

    async def scenario():
        """Stop while a masked prompt is actively waiting for terminal input."""
        opened = asyncio.Event()

        async def answer(*_args, **kwargs):
            """Keep the masked request open until the controller cancels its input task."""
            if kwargs.get("secret"):
                opened.set()
                await asyncio.Event().wait()

        ui.prompt_async.side_effect = answer
        task = asyncio.create_task(
            controller._run_sync_callback_async(
                lambda _receive: controller.interaction.prompt("Credential:", secret=True),
            ),
        )
        try:
            await opened.wait()
            controller.stop()
            await task
        finally:
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())

    assert controller.running is False
    assert any(call.kwargs.get("secret") for call in ui.prompt_async.await_args_list)


@pytest.mark.parametrize("failure", [asyncio.CancelledError, ValueError])
def test_controller_propagates_failures_from_a_masked_prompt(ui, failure):
    """Masked prompt failures are returned to the execution owner without being swallowed."""
    controller = SessionController(ui)
    ui.prompt_async.side_effect = failure

    with pytest.raises(failure):
        asyncio.run(
            controller._run_sync_callback_async(
                lambda _receive: controller.interaction.prompt("Credential:", secret=True),
            ),
        )

    assert controller.running is False


def test_controller_rejects_a_new_approval_requested_after_stop(ui):
    """An operation finishing during shutdown cannot open or obtain a new approval."""
    controller = SessionController(ui)
    release = Event()

    async def scenario():
        """Stop while work is active and let it attempt a late input request."""
        started = asyncio.Event()
        ui.info.side_effect = lambda text="": started.set() if text == "working" else None

        def conversation(_receive):
            """Attempt confirmation after the active operation has settled."""
            controller.interaction.info("working")
            assert release.wait(timeout=5), "test synchronization was not released"
            controller.interaction.confirm("Too late", default=True)

        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            await started.wait()
            controller.stop()
            release.set()
            await task
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    ui.confirm_async.assert_not_awaited()


def test_controller_retains_cleanup_failure_evidence_during_repeated_cancellation(ui):
    """Repeated cancellation cannot detach the owner or hide a cleanup failure."""
    controller = SessionController(ui)
    release = Event()

    async def scenario():
        """Cancel again after the worker has observed shutdown and before releasing it."""
        started, cleaning = asyncio.Event(), asyncio.Event()
        ui.info.side_effect = lambda text="": (
            started.set() if text == "working" else cleaning.set() if text == "cleaning" else None
        )

        def conversation(_receive):
            """Wait for shutdown, report cleanup, then fail after explicit release."""
            controller.interaction.info("working")
            # Waiting uses the public stop signal, with no elapsed-time assertion.
            try:
                controller.control.wait(60)
            except KeyboardInterrupt:
                controller.interaction.info("cleaning")
                assert release.wait(timeout=5), "test synchronization was not released"
            raise ValueError("cleanup failed")

        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            await started.wait()
            task.cancel()
            await cleaning.wait()
            task.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError) as raised:
                await task
            assert any("ValueError" in note for note in raised.value.__notes__)
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("returned_input", [False, True])
def test_controller_external_stop_releases_an_idle_reader_without_admitting_late_input(
    ui,
    returned_input,
):
    """Stopping an idle owner cancels its editor and rejects input returned during shutdown."""
    controller = SessionController(ui)
    messages = []

    async def scenario():
        """Stop with either an open editor or a completed input waiting for dispatch."""
        opened = asyncio.Event()

        async def read(*_args, **_kwargs):
            """Return text concurrently with stop or remain suspended until cancelled."""
            opened.set()
            if returned_input:
                controller.stop()
                return "late input"
            await asyncio.Event().wait()

        ui.prompt_async.side_effect = read
        task = asyncio.create_task(
            controller._run_sync_callback_async(
                lambda receive: messages.append(receive(DummyCompleter())),
            ),
        )
        try:
            await opened.wait()
            if not returned_input:
                controller.stop()
            await task
        finally:
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    assert messages == [False]
    assert controller.running is False


def test_controller_preserves_unrequested_worker_interruption(ui):
    """An unexpected worker interrupt is propagated after execution has settled."""
    controller = SessionController(ui)

    def conversation(_receive):
        """Interrupt without receiving a cooperative stop request."""
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(controller._run_sync_callback_async(conversation))
    assert controller.running is False


def test_controller_stop_tolerates_the_event_loop_settling_in_another_thread(ui, monkeypatch):
    """A concurrent stop remains harmless when execution settles before its callback is sent."""
    controller = SessionController(ui)
    release_worker, release_stopper = Event(), Event()
    errors = []
    stopper_id = []

    async def scenario():
        """Hold a public scheduler call across the execution lifecycle's final boundary."""
        started, stopping = asyncio.Event(), asyncio.Event()
        loop = asyncio.get_running_loop()
        schedule = loop.call_soon_threadsafe
        ui.info.side_effect = lambda _text: started.set()

        def call_soon(callback, *args, **kwargs):
            """Model a loop closing after a stopper has read its active reference."""
            if stopper_id and get_ident() == stopper_id[0]:
                schedule(stopping.set)
                assert release_stopper.wait(timeout=5), "test synchronization was not released"
                raise RuntimeError("event loop closed")
            return schedule(callback, *args, **kwargs)

        def stop():
            """Request shutdown from an external caller and retain any unexpected error."""
            stopper_id.append(get_ident())
            try:
                controller.stop()
            except RuntimeError as error:
                errors.append(error)

        def conversation(_receive):
            """Keep execution active until the stop scheduler is paused."""
            controller.interaction.info("working")
            assert release_worker.wait(timeout=5), "test synchronization was not released"

        monkeypatch.setattr(loop, "call_soon_threadsafe", call_soon)
        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        thread = Thread(target=stop)
        try:
            await started.wait()
            thread.start()
            await stopping.wait()
            release_worker.set()
            await task
        finally:
            release_worker.set()
            release_stopper.set()
            monkeypatch.setattr(loop, "call_soon_threadsafe", schedule)
            await loop.run_in_executor(None, thread.join)
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    assert errors == []
    assert controller.control.stopped is True


def test_controller_stop_preserves_real_scheduler_failures(ui, monkeypatch):
    """An active loop's scheduling failure is not mistaken for an already-settled lifecycle."""
    controller = SessionController(ui)

    async def scenario():
        """Fail a stop submission while the UI still owns the active lifecycle."""
        loop = asyncio.get_running_loop()

        def output(_text):
            """Exercise stop on a blocked owner without affecting later scheduling."""

            def fail(*_args, **_kwargs):
                """Report an actual scheduler failure before execution has settled."""
                raise RuntimeError("scheduler failed")

            with monkeypatch.context() as patch:
                patch.setattr(loop, "call_soon_threadsafe", fail)
                with pytest.raises(RuntimeError, match="scheduler failed"):
                    controller.stop()

        ui.info.side_effect = output
        await controller._run_sync_callback_async(
            lambda _receive: controller.interaction.info("working"),
        )

    asyncio.run(scenario())


def test_controller_cancellation_does_not_lose_dequeued_output(ui, monkeypatch):
    """An interaction already removed from the mailbox is acknowledged during cancellation."""
    real_queue = asyncio.Queue
    controller = SessionController(ui)

    async def scenario():
        """Cancel exactly when the public queue receive returns its first interaction."""
        cancelled = False

        class CancellationQueue(real_queue):
            """Expose cancellation at a deterministic mailbox receive boundary."""

            async def get(self):
                """Cancel the owning controller after dequeuing its first item."""
                nonlocal cancelled
                item = await super().get()
                if not cancelled:
                    cancelled = True
                    task.cancel()
                return item

        monkeypatch.setattr(controller_module.asyncio, "Queue", CancellationQueue)
        task = asyncio.create_task(
            controller._run_sync_callback_async(
                lambda _receive: controller.interaction.info("buffered output"),
            ),
        )
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    ui.info.assert_called_once_with("buffered output")
    assert controller.running is False


@pytest.mark.parametrize("worker_failure", [False, True])
def test_controller_reports_discarded_inputs_without_hiding_primary_failures(ui, worker_failure):
    """Queue cancellation is reported after settlement, with primary failure evidence retained."""
    controller = SessionController(ui)
    release = Event()
    ui.warning.side_effect = ValueError("queue display failed")

    async def scenario():
        """Keep one queued input pending while shutdown or execution failure ends the owner."""
        inputs = asyncio.Queue()
        working, queued, stopping = asyncio.Event(), asyncio.Event(), asyncio.Event()
        read_inputs(ui, inputs)
        ui.info.side_effect = lambda text="": (
            working.set()
            if text == "working"
            else queued.set()
            if text.startswith("Queued")
            else stopping.set()
            if text.startswith("Stopping")
            else None
        )

        def conversation(receive):
            """Fail or settle only after a second input has been admitted to the queue."""
            receive(DummyCompleter())
            controller.interaction.info("working")
            assert release.wait(timeout=5), "test synchronization was not released"
            if worker_failure:
                raise LookupError("worker failed")

        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            inputs.put_nowait("first")
            await working.wait()
            inputs.put_nowait("unexecuted")
            await queued.wait()
            if not worker_failure:
                inputs.put_nowait(False)
                await stopping.wait()
            release.set()
            expected = LookupError if worker_failure else ValueError
            with pytest.raises(expected) as raised:
                await task
            if worker_failure:
                assert "queue cancellation reporting" in raised.value.__notes__[0].casefold()
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    ui.warning.assert_called_once_with("Stopped; 1 queued inputs were not executed.")


def test_steering_precedes_queued_messages_and_keeps_corrections_in_submission_order(ui):
    """Corrections interrupt the current scope, then retain FIFO ahead of ordinary queued text."""

    controller = SessionController(ui)
    release = Event()
    messages = []

    async def scenario():
        """Keep the execution owner held until both corrections and status are acknowledged."""
        inputs = asyncio.Queue()
        working, interrupted, status, completed = (asyncio.Event() for _ in range(4))
        read_inputs(ui, inputs)
        requests = []

        def info(text=""):
            """Observe UI transitions without inspecting controller state."""
            if text == "working":
                working.set()
            elif text.startswith("Interrupt requested"):
                requests.append(text)
                if len(requests) == 2:
                    interrupted.set()
            elif text == "Interrupting; 4 queued inputs.":
                status.set()
            elif text == "done":
                completed.set()

        ui.info.side_effect = info

        def conversation(receive):
            """Simulate an active tool boundary and then consume four admitted inputs."""
            messages.append(receive(DummyCompleter()))
            with controller.control.execution():
                controller.interaction.info("working")
                assert release.wait(timeout=5), "test synchronization was not released"
                with pytest.raises(RunInterrupted):
                    controller.control.checkpoint()
            for _ in range(4):
                messages.append(receive(DummyCompleter()))
            controller.interaction.info("done")
            receive(DummyCompleter())

        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            inputs.put_nowait("first")
            await working.wait()
            for value in (
                "/queue queued one",
                "/queue queued two",
                "/steer correction",
                "/steer /new",
            ):
                inputs.put_nowait(value)
            await interrupted.wait()
            inputs.put_nowait("/status")
            await status.wait()
            release.set()
            await completed.wait()
            inputs.put_nowait("/exit")
            await task
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    assert messages == ["first", "correction", "/new", "queued one", "queued two"]
    assert all(isinstance(value, SteeringMessage) for value in messages[1:3])


def test_run_interruption_revokes_pending_approval_without_ending_the_chat(ui):
    """An active approval is revoked by run control and leaves the chat available."""
    controller = SessionController(ui)
    decisions, messages = [], []

    async def scenario():
        """Interrupt the native question, then accept a fresh conversation message."""
        inputs = asyncio.Queue()
        prompted, finished, processed = (asyncio.Event() for _ in range(3))
        read_inputs(ui, inputs)

        async def confirm(*_args, **_kwargs):
            """Signal that approval input opened, then wait until run control cancels it."""
            prompted.set()
            await asyncio.Event().wait()

        ui.confirm_async.side_effect = confirm

        def info(text=""):
            """Observe the execution owner after its approval request is revoked."""
            if text == "interrupted":
                finished.set()
            elif text == "processed":
                processed.set()

        ui.info.side_effect = info

        def conversation(receive):
            """Catch only a run interrupt and leave the reader open for another message."""
            receive(DummyCompleter())
            with controller.control.execution(), pytest.raises(RunInterrupted):
                decisions.append(controller.interaction.confirm("Approve?", default=True))
            controller.interaction.info("interrupted")
            messages.append(receive(DummyCompleter()))
            controller.interaction.info("processed")
            receive(DummyCompleter())

        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            inputs.put_nowait("first")
            await prompted.wait()
            assert controller.request_interrupt() is True
            await finished.wait()
            assert controller.control.stopped is False
            inputs.put_nowait("later")
            await processed.wait()
            inputs.put_nowait("/exit")
            await task
        finally:
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    assert decisions == []
    assert messages == ["later"]
    ui.confirm_async.assert_awaited_once_with("Approve?", default=True)


def test_rejected_steering_does_not_interrupt_or_displace_a_full_mailbox(ui):
    """Capacity refusal leaves the active run and all sixteen accepted queued messages intact."""
    controller = SessionController(ui)
    release = Event()
    interrupted = []
    received = []

    async def scenario():
        """Fill the queue behind an active scope, reject steering, then end normally."""
        inputs = asyncio.Queue()
        working, rejected, checked = (asyncio.Event() for _ in range(3))
        read_inputs(ui, inputs)

        def info(text=""):
            """Expose controlled execution boundaries through UI output."""
            if text == "working":
                working.set()
            elif text == "checked":
                checked.set()

        ui.info.side_effect = info
        ui.warning.side_effect = lambda text: rejected.set() if "queue is full" in text else None

        def conversation(receive):
            """Hold active ownership until rejected admission is observable."""
            receive(DummyCompleter())
            with controller.control.execution():
                controller.interaction.info("working")
                assert release.wait(timeout=5), "test synchronization was not released"
                interrupted.append(controller.control.interrupted)
                controller.control.checkpoint()
            for _ in range(16):
                received.append(receive(DummyCompleter()))
            controller.interaction.info("checked")

        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            inputs.put_nowait("first")
            await working.wait()
            for index in range(16):
                inputs.put_nowait(f"/queue queued {index}")
            inputs.put_nowait("/steer rejected")
            await rejected.wait()
            release.set()
            await checked.wait()
            await task
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    assert interrupted == [False]
    assert received == [f"queued {index}" for index in range(16)]
    assert sum("queue is full" in call.args[0] for call in ui.warning.call_args_list) == 1


@pytest.mark.parametrize("operation", ["prompt", "confirm", "terminal_context"])
def test_interrupted_runs_cannot_open_late_questions_or_terminal_handoffs(ui, operation):
    """A question arriving after the control is accepted is revoked before any UI is opened."""
    controller = SessionController(ui)
    release = Event()

    async def scenario():
        """Accept interruption while the execution owner is held before requesting UI."""
        inputs = asyncio.Queue()
        working, interrupted, completed = (asyncio.Event() for _ in range(3))
        read_inputs(ui, inputs)

        def info(text=""):
            """Expose the request and interrupt ordering through UI acknowledgements."""
            if text == "working":
                working.set()
            elif text.startswith("Interrupt requested"):
                interrupted.set()
            elif text == "completed":
                completed.set()

        ui.info.side_effect = info

        def conversation(receive):
            """Try to open a stale approval or terminal scope after interruption."""
            receive(DummyCompleter())
            with controller.control.execution(), pytest.raises(RunInterrupted):
                controller.interaction.info("working")
                assert release.wait(timeout=5), "test synchronization was not released"
                if operation == "terminal_context":
                    with controller.interaction.terminal_context():
                        pytest.fail("Interrupted work must not obtain terminal ownership")
                else:
                    getattr(controller.interaction, operation)("Approve?")
            controller.interaction.info("completed")
            receive(DummyCompleter())

        task = asyncio.create_task(controller._run_sync_callback_async(conversation))
        try:
            inputs.put_nowait("first")
            await working.wait()
            inputs.put_nowait("/interrupt")
            await interrupted.wait()
            release.set()
            await completed.wait()
            inputs.put_nowait("/exit")
            await task
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    ui.confirm_async.assert_not_awaited()
    ui.terminal_context.assert_not_called()
    assert all(not call.args for call in ui.prompt_async.call_args_list)
