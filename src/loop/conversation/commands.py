"""Expose responsive controls for an active conversation."""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING, Annotated, Protocol

from ..commands import CommandContext, CommandRegistration, CommandRemainder
from ..completion import CommandCompletion, CompletionValue
from ..errors import Problem, ProblemException
from ..models import CommandCapability
from ..session.models import SessionExecutionConflictError
from .models import (
    ConversationStatus,
    MessageRecallOutcome,
    PendingInputPriorityOutcome,
    ResponseOutcome,
    SteeringOutcome,
)

if TYPE_CHECKING:
    from ..interaction import Interaction

STEER_COMMAND = "steer"
QUEUE_COMMAND = "queue"
EDIT_COMMAND = "edit"
RECALL_COMMAND = "recall"


class ConversationControl(Protocol):
    """Describe conversation actions available to the command provider."""

    def request_interrupt(self) -> bool:
        """Request interruption of the active run.

        Returns:
            bool: Whether an active run accepted the interruption request.
        """

    def request_pause(self) -> bool:
        """Pause an active run while leaving the conversation available.

        Returns:
            bool: Whether an active run accepted the pause request.
        """

    def request_stop_run(self) -> bool:
        """Settle the active run while keeping its conversation owner available.

        Returns:
            bool: Whether the active run accepted the cold-stop request.
        """

    def request_response(self, answer: str | None = None) -> ResponseOutcome:
        """Submit a direct response when the native prompt does not own input.

        Args:
            answer (str | None): Answer text to submit directly, or ``None`` to keep the request
                in its native prompt.

        Returns:
            ResponseOutcome: Whether the pending request was answered, prompted, or rejected.
        """

    def response_completions(self) -> tuple[CompletionValue, ...]:
        """Return the choices accepted by the pending response request.

        Returns:
            tuple[CompletionValue, ...]: Current response values, or an empty tuple when the
                request accepts unrestricted text or requires masked input.
        """

    def status_snapshot(self) -> ConversationStatus:
        """Return the current activity and queued input count.

        Returns:
            ConversationStatus: Snapshot suitable for displaying to the user.
        """

    def steer(self, message: str, interaction: Interaction) -> SteeringOutcome:
        """Queue a correction and request interruption of the active run.

        Args:
            message (str): Correction text to prioritize ahead of ordinary input.
            interaction (Interaction): UI used to report queue admission feedback.

        Returns:
            SteeringOutcome: Result distinguishing interruption, inactivity, and backpressure.
        """

    async def steer_async(self, message: str, interaction: Interaction) -> SteeringOutcome:
        """Queue a correction and request interruption of the active run.

        Args:
            message (str): Correction text to prioritize ahead of ordinary input.
            interaction (Interaction): UI used to report queue admission feedback.

        Returns:
            SteeringOutcome: Result distinguishing interruption, inactivity, and backpressure.

        Raises:
            asyncio.CancelledError: If durable admission is cancelled after its write settles.
        """

    def queue(self, message: str, interaction: Interaction) -> bool:
        """Queue a message to run after the active agent run completes.

        Args:
            message (str): Text to add to the conversation queue.
            interaction (Interaction): UI used to report queue admission feedback.

        Returns:
            bool: Whether the message was admitted.
        """

    async def queue_async(self, message: str, interaction: Interaction) -> bool:
        """Queue a message to run after the active agent run completes.

        Args:
            message (str): Text to add to the conversation queue.
            interaction (Interaction): UI used to report queue admission feedback.

        Returns:
            bool: Whether the message was admitted.

        Raises:
            asyncio.CancelledError: If durable admission is cancelled after its write settles.
        """

    async def reprioritize_latest_async(
        self,
        *,
        steer: bool,
    ) -> PendingInputPriorityOutcome:
        """Change the newest input still waiting in the conversation mailbox.

        Args:
            steer (bool): Whether to move the input to steering priority.

        Returns:
            PendingInputPriorityOutcome: Whether an input changed and the run was interrupted.

        Raises:
            asyncio.CancelledError: If durable persistence settles after cancellation.
        """

    async def recall_latest_async(self) -> MessageRecallOutcome:
        """Return the newest waiting or started user message to the editor.

        Returns:
            MessageRecallOutcome: Whether Loop recalled an input or rewound the conversation.

        Raises:
            ProblemException: The newest pending input is awaiting redelivery.
            SessionExecutionConflictError: Another owner holds the session.
            ValueError: The session selection or persisted state is invalid.
            OSError: Session storage cannot be locked or saved.
            sqlite3.Error: If the session database cannot commit the recall.
            asyncio.CancelledError: If durable persistence settles after cancellation.
        """

    async def edit_latest_async(self) -> bool:
        """Open an edit of the newest waiting or started user message.

        Returns:
            bool: Whether a message was found and opened for editing.

        Raises:
            ProblemException: The newest pending input is awaiting redelivery.
            asyncio.CancelledError: If opening the editor is cancelled.
        """


class ConversationRecoveryControl(Protocol):
    """Describe continuation and retry state for conversation commands."""

    @property
    def continuable(self) -> bool:
        """Return whether a paused or stopped run can be resumed.

        Returns:
            bool: Whether ``/continue`` is available.
        """

    @property
    def retry_pending(self) -> bool:
        """Return whether an incomplete run can be retried.

        Returns:
            bool: Whether ``/retry`` is available.
        """

    async def recover_pending_async(self, *, retry: bool = False) -> bool:
        """Resume a live pause or run durable recovery.

        Args:
            retry (bool): Whether to persist explicit retry authorization first. Defaults to
                ``False``.

        Returns:
            bool: Whether recovery remains pending after the attempt.

        Raises:
            asyncio.CancelledError: If the recovery operation is cancelled.
        """


class ConversationCommands:
    """Register user-facing controls for an asynchronous conversation.

    Args:
        control (ConversationControl): Conversation lifecycle actions used by each command.
    """

    _control: ConversationControl

    def __init__(self, control: ConversationControl) -> None:
        self._control = control

    def get_commands(self) -> tuple[CommandRegistration, ...]:
        """Return controls annotated with the conversation states that support them.

        Returns:
            tuple[CommandRegistration, ...]: Commands exposed by this provider.
        """
        return (
            CommandRegistration(
                self.interrupt,
                capabilities=frozenset({CommandCapability.RUN_ACTIVE}),
            ),
            CommandRegistration(
                self.pause,
                capabilities=frozenset({CommandCapability.RUN_ACTIVE}),
            ),
            CommandRegistration(
                self.stop,
                capabilities=frozenset({CommandCapability.RUN_ACTIVE}),
            ),
            CommandRegistration(
                self.respond,
                completion=CommandCompletion(provider=self._control.response_completions),
                capabilities=frozenset({CommandCapability.PENDING_RESPONSE}),
            ),
            CommandRegistration(
                self.status,
                capabilities=frozenset(
                    {CommandCapability.CONVERSATION_ACTIVE, CommandCapability.CONTEXT_READ},
                ),
            ),
            CommandRegistration(
                self.steer_async,
                name=STEER_COMMAND,
                completion=CommandCompletion(),
                capabilities=frozenset({CommandCapability.CONVERSATION_ACTIVE}),
            ),
            CommandRegistration(
                self.queue_async,
                name=QUEUE_COMMAND,
                completion=CommandCompletion(),
                capabilities=frozenset({CommandCapability.CONVERSATION_ACTIVE}),
            ),
            CommandRegistration(
                self.edit_async,
                name=EDIT_COMMAND,
                capabilities=frozenset({CommandCapability.CONVERSATION_ACTIVE}),
            ),
            CommandRegistration(
                self.recall_async,
                name=RECALL_COMMAND,
                capabilities=frozenset({CommandCapability.CONVERSATION_ACTIVE}),
            ),
        )

    def interrupt(self, context: CommandContext) -> None:
        """Interrupt the active run while leaving the conversation open.

        Args:
            context (CommandContext): Interaction used to report the outcome.
        """
        if self._control.request_interrupt():
            context.interaction.info(
                "Interrupt requested; waiting for the active operation to settle...",
            )
        else:
            context.interaction.warning("No agent run is active.")

    def pause(self, context: CommandContext) -> None:
        """Pause the active run while preserving its durable continuation point.

        Args:
            context (CommandContext): Interaction used to report the outcome.
        """
        if self._control.request_pause():
            context.interaction.info("Run paused at its next safe checkpoint.")
        else:
            context.interaction.warning("No agent run is active.")

    def stop(self, context: CommandContext) -> None:
        """Stop the active run while preserving its durable continuation point.

        Args:
            context (CommandContext): Interaction used to report the outcome.
        """
        if self._control.request_stop_run():
            context.interaction.info(
                f"Run stop requested. Use {context.marker}continue to resume it later.",
            )
        else:
            context.interaction.warning("No agent run is active.")

    def respond(
        self,
        context: CommandContext,
        answer: Annotated[tuple[str, ...], CommandRemainder()] = (),
    ) -> None:
        """Submit an answer to a pending question when direct responses are available.

        Args:
            context (CommandContext): Interaction used to report a missing request.
            answer (tuple[str, ...]): Optional response text, completed from the pending request's
                selectable choices when it has any. Defaults to an empty tuple.
        """
        text = " ".join(answer)
        outcome = self._control.request_response(text if text.strip() else None)
        if outcome is ResponseOutcome.NO_REQUEST:
            context.interaction.warning("No input request is pending.")
        elif outcome is ResponseOutcome.INVALID:
            context.interaction.warning("Choose one of the listed responses.")
        elif outcome is ResponseOutcome.PROMPT_REQUIRED:
            context.interaction.warning("Answer this request in its active prompt.")
        elif outcome is ResponseOutcome.MASKED_INPUT_REQUIRED:
            context.interaction.warning("Answer this request in its masked prompt.")

    def status(self, context: CommandContext) -> None:
        """Show conversation activity and the number of queued inputs.

        Args:
            context (CommandContext): Interaction used to display conversation state.
        """
        status = self._control.status_snapshot()
        context.interaction.info(f"{status.state}; {status.queued_inputs} queued inputs.")

    async def steer_async(
        self,
        context: CommandContext,
        message: Annotated[tuple[str, ...], CommandRemainder()] = (),
    ) -> None:
        """Prioritize a correction message and interrupt the active run.

        Args:
            context (CommandContext): Interaction used to report the steering outcome.
            message (tuple[str, ...]): Optional correction text split into shell tokens. An empty
                tuple reprioritizes the newest pending message. Defaults to an empty tuple.

        Returns:
            None: After reporting the control outcome.

        Raises:
            asyncio.CancelledError: If durable admission is cancelled after its write settles.
        """
        text = " ".join(message)
        if not text:
            outcome = await self._control.reprioritize_latest_async(steer=True)
            if outcome is PendingInputPriorityOutcome.NO_PENDING_INPUT:
                context.interaction.warning("No pending message to steer")
            elif outcome is PendingInputPriorityOutcome.INTERRUPTED:
                context.interaction.info(
                    "Interrupt requested; waiting for the active operation to settle...",
                )
            else:
                context.interaction.info("Newest pending message set to steering priority.")
            return

        outcome = await self._control.steer_async(text, context.interaction)
        if outcome is SteeringOutcome.RUN_INACTIVE:
            context.interaction.warning("No agent run is active; send a normal message instead.")
        elif outcome is SteeringOutcome.INTERRUPT_REJECTED:
            context.interaction.warning("No agent run is active.")
        elif outcome is SteeringOutcome.INTERRUPTED:
            context.interaction.info(
                "Interrupt requested; waiting for the active operation to settle...",
            )
        elif outcome is SteeringOutcome.QUEUED:
            context.interaction.info("Steering input accepted for the next run.")

    async def queue_async(
        self,
        context: CommandContext,
        message: Annotated[tuple[str, ...], CommandRemainder()] = (),
    ) -> None:
        """Queue a message to run after the current agent run completes.

        Args:
            context (CommandContext): Interaction used to report the queue outcome.
            message (tuple[str, ...]): Optional message text split into shell tokens. An empty
                tuple reprioritizes the newest pending message. Defaults to an empty tuple.

        Returns:
            None: After reporting the queue outcome.

        Raises:
            asyncio.CancelledError: If durable admission is cancelled after its write settles.
        """
        text = " ".join(message)
        if not text:
            outcome = await self._control.reprioritize_latest_async(steer=False)
            if outcome is PendingInputPriorityOutcome.NO_PENDING_INPUT:
                context.interaction.warning("No pending message to queue")
            else:
                context.interaction.info("Newest pending message set to queue priority.")
        elif not await self._control.queue_async(text, context.interaction):
            context.interaction.warning("No agent run is active; send a normal message instead.")
        elif self._control.status_snapshot().state == "Idle":
            context.interaction.info("Queued input for the next run.")

    async def edit_async(self, context: CommandContext) -> None:
        """Open the latest message for editing and apply changes on submission.

        Args:
            context (CommandContext): Interaction used to report edit availability.

        Raises:
            ProblemException: The newest pending input is awaiting redelivery.
            asyncio.CancelledError: If opening the editor is cancelled.
        """
        if await self._control.edit_latest_async():
            context.interaction.info(
                "Editing the message. Press Enter to save or Ctrl+C to cancel.",
            )
        else:
            context.interaction.warning("No message to edit.")

    async def recall_async(self, context: CommandContext) -> None:
        """Remove the newest waiting message or rewind from the selected user message.

        Args:
            context (CommandContext): Interaction used to report the recall outcome.

        Returns:
            None: After reporting the recall outcome.

        Raises:
            ProblemException: If the message could not be recalled safely.
            asyncio.CancelledError: If durable persistence is cancelled after its write settles.
        """
        try:
            outcome = await self._control.recall_latest_async()
        except (OSError, ValueError, sqlite3.Error, SessionExecutionConflictError) as error:
            raise ProblemException(
                Problem.from_exception(
                    error,
                    code="conversation.recall_failed",
                    title="Could not recall the message",
                    detail="The message could not be recalled from the active session.",
                    operation="recall",
                ),
            ) from error
        if outcome is MessageRecallOutcome.NO_MESSAGE:
            context.interaction.warning("No message to recall.")
        elif outcome is MessageRecallOutcome.REWOUND:
            context.interaction.info(
                "Message recalled and moved to the editor. Files and tool effects remain.",
            )
        else:
            context.interaction.info("Pending message moved to the editor.")


class ConversationRecoveryCommands:
    """Expose continue and retry controls for pending durable run recovery.

    Args:
        control (ConversationRecoveryControl): Application state and recovery operation.
    """

    _control: ConversationRecoveryControl

    def __init__(self, control: ConversationRecoveryControl) -> None:
        self._control = control

    def get_commands(self) -> tuple[CommandRegistration, ...]:
        """Register recovery commands for their available runtime states.

        Returns:
            tuple[CommandRegistration, ...]: Continue and retry declarations.
        """
        return (
            CommandRegistration(
                self.continue_async,
                name="continue",
                capabilities=frozenset({CommandCapability.RUN_CONTINUABLE}),
            ),
            CommandRegistration(
                self.retry_async,
                name="retry",
                capabilities=frozenset({CommandCapability.RUN_RETRYABLE}),
            ),
        )

    async def continue_async(self, context: CommandContext) -> None:
        """Continue a paused, stopped, or otherwise recoverable run.

        Args:
            context (CommandContext): Interaction used to report recovery status.

        Raises:
            asyncio.CancelledError: If the recovery operation is cancelled.
        """
        if not self._control.continuable:
            context.interaction.warning("There is no run to continue.")
            return
        if await self._control.recover_pending_async():
            context.interaction.warning(
                f"Recovery remains pending. Use {context.marker}retry to try again.",
            )
        else:
            context.interaction.info("Run continued.")

    async def retry_async(self, context: CommandContext) -> None:
        """Retry a paused or incomplete run.

        Args:
            context (CommandContext): Interaction used to report recovery status.

        Raises:
            asyncio.CancelledError: If the recovery operation is cancelled.
        """
        if not self._control.retry_pending:
            context.interaction.warning("There is nothing to retry.")
            return
        if await self._control.recover_pending_async(retry=True):
            context.interaction.warning(
                f"Recovery remains pending. Use {context.marker}retry to try again.",
            )
        else:
            context.interaction.info("Recovery completed.")
