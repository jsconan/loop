"""Define user interaction abstractions."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Callable, Generator, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager
from inspect import getattr_static
from typing import Any, Self, cast

from prompt_toolkit.completion import Completer
from rich.markdown import Markdown
from rich.text import Text

from .. import constants
from ..errors import Problem, ProblemException, log_problem
from ..models import RAW_TOOL_RESULT_PRESENTATION, RunMetrics, ToolResultPresentationSpec
from ..telemetry import RunStage, measure_stage
from ..utils import ChoiceItem, ShutdownRequested, render_terminal_text
from .models import ListMarker

_LOGGER = logging.getLogger(__name__)

type ActivityCompletion = Callable[[float, str | None], None]


def notify_activity[T, **P](
    callback: Callable[P, T] | None,
    *args: P.args,
    **kwargs: P.kwargs,
) -> T | None:
    """Keep optional activity presentation independent of execution and its result.

    Args:
        callback (Callable[P, T] | None): Optional thread-safe activity callback.
        *args (P.args): Positional arguments forwarded to the callback.
        **kwargs (P.kwargs): Keyword arguments forwarded to the callback.

    Returns:
        T | None: The callback's result, or ``None`` if it is unavailable or fails.
    """
    if callback is None:
        return None
    try:
        return callback(*args, **kwargs)
    except Exception as error:  # noqa: BLE001  # pylint: disable=broad-exception-caught
        log_problem(
            _LOGGER,
            Problem(
                code="interaction.activity_callback_failed",
                title="Could not update the activity indicator",
                detail="The optional activity callback failed.",
                severity="warning",
                operation="notify_activity",
            ),
            error,
        )
        return None


class InteractionInput(ABC):
    """Read user messages and explicit confirmations independently of presentation."""

    def replace_input_history(
        self,
        entries: Sequence[str],
        *,
        is_user_command: Callable[[str], bool] | None = None,
    ) -> None:
        """Replace the conversation's editor history when supported.

        Args:
            entries (Sequence[str]): Input history ordered from oldest to newest.
            is_user_command (Callable[[str], bool] | None): Command recognizer for stripped
                conversation input. Defaults to retaining the current recognizer.
        """

    @property
    def supports_fresh_host_approval(self) -> bool:
        """Report whether the input is configured for fresh human host decisions.

        Returns:
            bool: False unless an interactive implementation explicitly supports this decision.
        """
        return False

    @abstractmethod
    def prompt(
        self,
        message: str | None = None,
        completer: Completer | None = None,
        exit_commands: str | Iterable[str] | None = None,
        choices: Iterable[str | ChoiceItem] | Mapping[object, str] | None = None,
        index: Iterable[str] | Mapping[object, str] | None = None,
        default: object | None = None,
        secret: bool = False,
    ) -> object | False:
        """Read a non-empty user message or an exit command.

        Args:
            message (str | None): Prompt message displayed before reading input.
                Defaults to ``None``.
            completer (Completer | None): Optional input completer. Defaults to no completion.
            exit_commands (str | Iterable[str] | None): Optional list of exit terms that end the
                prompt. Defaults to ``None``.
            choices (Iterable[str | ChoiceItem] | Mapping[object, str] | None): Optional selectable
                values. Mapping keys are returned while mapping values become displayed names.
                Implementations may adapt their presentation to the catalog size. Defaults to
                ``None``.
            index (Iterable[str] | Mapping[object, str] | None): Optional indexes to display and
                accept alongside choices. Defaults to automatic numeric indexes.
            default (object | None): Value returned for empty input, or ``None`` to require
                non-empty input. Defaults to ``None``.
            secret (bool): Whether entered text must be masked by the interaction. Defaults to
                ``False``.

        Returns:
            object | False: The selected value or stripped text entered by the user, or ``False``
            when the user requests to exit.

        Raises:
            ValueError: If choices or their selection indexes are invalid, or choices cannot be
                combined with the supplied completer.
        """

    @abstractmethod
    def confirm(self, message: str, *, default: bool = False) -> bool:
        """Ask the user to approve an operation.

        Args:
            message (str): Confirmation question to display.
            default (bool): Answer to use when the user enters no response.

        Returns:
            bool: Whether the user approved the operation.
        """


class EditDraft(str):
    """Mark an editor draft whose interruption cancels an edit.

    Args:
        text (str): Editor text, including its original literal-message marker if present.
    """

    text: str

    def __new__(cls, text: str) -> Self:
        draft = super().__new__(cls, text)
        draft.text = text
        return draft


class AsyncInteractionInput(ABC):
    """Provide optional native asynchronous input without changing synchronous adapters."""

    def current_input(self) -> str | None:
        """Return text currently being edited when the UI can inspect it.

        Returns:
            str | None: Unsubmitted editor text with any literal message marker preserved, or
                ``None`` when unavailable.
        """
        return None

    def set_current_input(self, value: str) -> None:
        """Replace current editor text when the UI supports preserving its draft.

        Args:
            value (str): Text to place in the editor.
        """

    @abstractmethod
    async def prompt_async(
        self,
        message: str | None = None,
        completer: Completer | None = None,
        exit_commands: str | Iterable[str] | None = None,
        choices: Iterable[str | ChoiceItem] | Mapping[object, str] | None = None,
        index: Iterable[str] | Mapping[object, str] | None = None,
        default: object | None = None,
        secret: bool = False,
        initial: str | None = None,
    ) -> object | False:
        """Read user input without blocking the event loop.

        Args:
            message (str | None): Prompt message displayed before reading input.
                Defaults to ``None``.
            completer (Completer | None): Optional input completer. Defaults to no completion.
            exit_commands (str | Iterable[str] | None): Optional list of exit terms that end the
                prompt. Defaults to ``None``.
            choices (Iterable[str | ChoiceItem] | Mapping[object, str] | None): Optional selectable
                values. Mapping keys are returned while mapping values become displayed names.
                Implementations may adapt their presentation to the catalog size. Defaults to
                ``None``.
            index (Iterable[str] | Mapping[object, str] | None): Optional indexes to display and
                accept alongside choices. Defaults to automatic numeric indexes.
            default (object | None): Value returned for empty input, or ``None`` to require
                non-empty input. Defaults to ``None``.
            secret (bool): Whether entered text must be masked by the interaction. Defaults to
                ``False``.
            initial (str | None): Initial editor text. A ``SteeringMessage`` stays literal while
                its leading word stays the same. An ``EditDraft`` can be cancelled by returning
                an empty string. Defaults to ``None``.

        Returns:
            object | False: The selected value or stripped text entered by the user, or ``False``
            when the user requests to exit.

        Raises:
            ValueError: If choices or their selection indexes are invalid, or choices cannot be
                combined with the supplied completer.
            asyncio.CancelledError: If the input task is cancelled.
        """

    async def prompt_choice_or_message_async(
        self,
        message: str,
        *,
        choices: Iterable[str | ChoiceItem] | Mapping[object, str],
        index: Iterable[str] | Mapping[object, str] | None = None,
        default: object | None = None,
        initial: str | None = None,
    ) -> object | False:
        """Read an approval choice or, on capable adapters, a literal steering message.

        Args:
            message (str): Question shown to the user.
            choices (Iterable[str | ChoiceItem] | Mapping[object, str]): Selectable values.
            index (Iterable[str] | Mapping[object, str] | None): Optional selection indexes.
            default (object | None): Empty-input value, or None to require a response.
            initial (str | None): Unsent draft to restore on adapters that accept messages.

        Returns:
            object | False: The selected value, a ``SteeringMessage`` for free text on capable
                adapters, or ``False`` on exit. The default implementation reads choices only.

        Raises:
            ValueError: If choices or their selection indexes are invalid.
            asyncio.CancelledError: If the input task is cancelled.
        """
        return await self.prompt_async(
            message,
            exit_commands=None,
            choices=choices,
            index=index,
            default=default,
        )

    @abstractmethod
    async def confirm_async(self, message: str, *, default: bool = False) -> bool:
        """Request approval without blocking the event loop.

        Args:
            message (str): Confirmation question to display.
            default (bool): Answer to use when the user enters no response.

        Returns:
            bool: Whether the user approved the operation.

        Raises:
            asyncio.CancelledError: If the input task is cancelled.
        """


class InteractionOutput(ABC):
    """Present user-visible output without reading input."""

    def start_activity(self, *, tool_name: str | None = None) -> ActivityCompletion | None:
        """Report active work from any execution thread without blocking it.

        Args:
            tool_name (str | None): Registered tool name, or ``None`` for a model request.

        Returns:
            ActivityCompletion | None: Thread-safe callback taking elapsed seconds and a safe
                failure summary (``None`` on success), or ``None`` on unsupported surfaces.
        """
        return None

    @abstractmethod
    def response_context(self) -> AbstractContextManager[None]:
        """Create a presentation scope for one model response.

        Returns:
            AbstractContextManager[None]: Scope that finalizes response presentation on exit.
        """

    @abstractmethod
    def user(self, message: str) -> None:
        """Display a completed user message.

        Args:
            message (str): Complete user message text to display.
        """

    @abstractmethod
    def reasoning(self, message: str) -> None:
        """Display model reasoning output.

        Args:
            message (str): Complete reasoning text to display.
        """

    @abstractmethod
    def reasoning_delta(self, delta: str) -> None:
        """Display a streamed model reasoning delta.

        Args:
            delta (str): Incremental reasoning text to display.
        """

    @abstractmethod
    def answer(self, message: str) -> None:
        """Display model answer output.

        Args:
            message (str): Complete answer text to display.
        """

    @abstractmethod
    def answer_delta(self, delta: str) -> None:
        """Display a streamed model answer delta.

        Args:
            delta (str): Incremental answer text to display.
        """

    @abstractmethod
    def report(self, problem: Problem) -> None:
        """Display a structured application problem.

        Args:
            problem (Problem): Safe problem to present consistently.
        """

    @abstractmethod
    def error(self, message: str) -> None:
        """Display an error message.

        Args:
            message (str): Error text to display.
        """

    @abstractmethod
    def warning(self, message: str) -> None:
        """Display a warning message.

        Args:
            message (str): Warning text to display.
        """

    @abstractmethod
    def debug(self, value: Any) -> None:
        """Display diagnostic output.

        Args:
            value (Any): Diagnostic value to display.
        """

    @abstractmethod
    def info(self, message: str | Text | Markdown = "") -> None:
        """Display neutral status information.

        Args:
            message (str | Text | Markdown): Literal, styled, or Markdown status text.
                An empty string displays a blank line.
        """

    @abstractmethod
    def table(
        self,
        items: Iterable[object | Mapping[str, Any]],
        *,
        title: str | Text | None = None,
        prefix: str = "  ",
        columns: Iterable[str] = ("name", "description"),
        no_wrap_columns: Iterable[str] = (),
        wrap: bool = True,
        max_width: int | None = constants.TABULAR_MAX_WIDTH,
        max_rows: int | None = None,
    ) -> None:
        """Display mapping fields or object attributes as a table.

        Args:
            items (Iterable[object | Mapping[str, Any]]): Rows whose mappings or attributes
                provide the displayed values. Rich Text cells retain their styling.
            title (str | Text | None): Optional title to display above the table.
            prefix (str): Text to prepend to the first value in each row.
            columns (Iterable[str]): Attribute names to display as columns.
            no_wrap_columns (Iterable[str]): Names of columns to keep on one line when they fit.
            wrap (bool): Whether to wrap long cells. With ``False``, long cells end in an ellipsis.
            max_width (int | None): Maximum table width in characters. Defaults to
                ``TABULAR_MAX_WIDTH``. Pass ``None`` to use the interaction's available width.
            max_rows (int | None): Maximum number of objects to display. Displays every object
                when unset.

        Raises:
            ValueError: If ``max_width`` is not positive or ``max_rows`` is negative.
        """

    @abstractmethod
    def columns(
        self,
        values: Iterable[object] | Mapping[object, str],
        *,
        marker: ListMarker = "plain",
    ) -> None:
        """Display values in terminal-width-aware columns.

        Args:
            values (Iterable[object] | Mapping[object, str]): Values to display. Mapping values are
                displayed while their keys remain available to callers that also retain the
                mapping.
            marker (ListMarker): Prefix style for each displayed
                value. Defaults to ``"plain"``.
        """

    @abstractmethod
    def list(
        self,
        values: Iterable[object] | Mapping[object, str],
        *,
        marker: ListMarker = "plain",
    ) -> None:
        """Display values as a vertical list.

        Args:
            values (Iterable[object] | Mapping[object, str]): Values to display. Mapping values are
                displayed while their keys remain available to callers that also retain the
                mapping.
            marker (ListMarker): Prefix style for each displayed
                value. Defaults to ``"plain"``.
        """

    @abstractmethod
    def json(self, value: Any) -> None:
        """Display a structured value as formatted JSON.

        Args:
            value (Any): JSON-compatible value to display.
        """

    @abstractmethod
    def tree(self, entries: Iterable[Mapping[str, str]]) -> None:
        """Display typed path entries as a hierarchical tree.

        Args:
            entries (Iterable[Mapping[str, str]]): Entries containing ``path`` and ``type``
                fields, where type is ``"file"`` or ``"folder"``.
        """

    @abstractmethod
    def content(
        self,
        text: str,
        *,
        identifier: str,
        start_line: int | None = None,
    ) -> None:
        """Display syntax-highlighted textual content.

        Args:
            text (str): Textual content to display.
            identifier (str): Source name used to select a syntax lexer.
            start_line (int | None): First source line number, or ``None`` to omit line numbers.
        """

    @abstractmethod
    def tool_call(self, name: str, arguments: str) -> None:
        """Display a model-requested tool call.

        Args:
            name (str): Name of the requested tool.
            arguments (str): JSON arguments supplied to the tool.
        """

    @abstractmethod
    def tool_result(
        self,
        result: str,
        presentation: ToolResultPresentationSpec = RAW_TOOL_RESULT_PRESENTATION,
    ) -> None:
        """Display a serialized tool result for a user.

        Args:
            result (str): Serialized result returned by the tool.
            presentation (ToolResultPresentationSpec): Semantic presentation requested by the
                tool execution. Defaults to generic raw presentation.
        """

    @abstractmethod
    def run_metrics(self, metrics: RunMetrics) -> None:
        """Display one completed agent run's durable statistics.

        Args:
            metrics (RunMetrics): Complete run statistics and current context occupancy.
        """

    @abstractmethod
    def permission(self, prompt: str, decision: str) -> None:
        """Display one originally prompted permission decision.

        Args:
            prompt (str): Exact original prompt or a replay fallback.
            decision (str): Effective decision label.
        """

    @abstractmethod
    def conversation_ended(self) -> None:
        """Display that the conversation has ended."""


class Interaction(InteractionInput, InteractionOutput):
    """Combine synchronous input and output for existing interaction adapters."""

    def confirm_host(self, message: str) -> bool:
        """Request a fresh human decision for application or native setup maintenance.

        Args:
            message (str): Exact question shown to the user.

        Returns:
            bool: Whether a direct interactive owner explicitly approved the operation.
        """
        return (
            self.supports_fresh_host_approval is True
            and self.confirm(message, default=False) is True
        )

    async def confirm_host_async(self, message: str) -> bool:
        """Request a fresh human maintenance decision through asynchronous input.

        Args:
            message (str): Exact question shown to the user.

        Returns:
            bool: Whether a direct interactive owner explicitly approved the operation.

        Raises:
            ProblemException: The direct input owner cannot accept asynchronous confirmation.
        """
        if self.supports_fresh_host_approval is not True:
            return False
        owner = require_async_interaction(self, "host confirmation")
        return await owner.confirm_async(message, default=False) is True

    @asynccontextmanager
    async def conversation_context_async(self) -> AsyncGenerator[None]:
        """Own the presentation surface for the lifetime of a conversation.

        Yields:
            None: Control while the conversation is using the surface.
        """
        yield

    async def flush_output_async(self) -> None:
        """Finish presenting pending output before handing the surface to another operation."""

    @property
    def worker_calls_routed(self) -> bool:
        """Report whether synchronous calls from workers are relayed to the UI owner.

        Returns:
            bool: ``True`` when blocking callbacks may use this interaction from a worker.
        """
        return False

    @contextmanager
    def prompt_context(self, intro: str) -> Generator[None]:
        """Present context for a question within its input owner's modal scope.

        Args:
            intro (str): Literal text shown before accepting an answer.

        Yields:
            None: Control while the question is active.
        """
        self.info(render_terminal_text(intro))
        yield

    @contextmanager
    def terminal_context(self) -> Generator[None]:
        """Reserve exclusive terminal access for a directly interactive operation.

        Synchronous adapters need no handoff. Mailbox adapters suspend the ordinary editor
        before entering this scope, preserving explicit consent and direct authentication.

        Yields:
            None: Control while the operation owns terminal input.
        """
        yield


def require_async_interaction(
    interaction: Interaction | None,
    operation: str,
) -> AsyncInteractionInput:
    """Require native asynchronous input for one async operation.

    Args:
        interaction (Interaction | None): Interaction expected to receive asynchronous input.
        operation (str): Operation that requires asynchronous input.

    Returns:
        AsyncInteractionInput: Interaction providing native async prompt and confirmation methods.

    Raises:
        ProblemException: If the interaction is unavailable or provides only synchronous input.
    """
    if not isinstance(interaction, AsyncInteractionInput) and not all(
        callable(getattr(interaction, name, None)) for name in ("prompt_async", "confirm_async")
    ):
        raise ProblemException(
            Problem(
                code="interaction.async_required",
                title="Asynchronous interaction required",
                detail=(
                    f"The {operation} operation requires an interaction with asynchronous input."
                ),
                operation=operation,
            ),
        )
    return cast(AsyncInteractionInput, interaction)


def _direct_prompt_context(interaction: Interaction, intro: str) -> AbstractContextManager[None]:
    """Keep the scope with a direct prompt and display literal text on simple adapters."""
    if callable(getattr_static(interaction, "prompt_context", None)):
        return interaction.prompt_context(intro)
    return Interaction.prompt_context(interaction, intro)


def prompt_with_context(
    interaction: Interaction,
    question: str,
    *,
    intro: str,
    choices: Mapping[str, str] | None = None,
    index: Mapping[str, str] | None = None,
    default: object | None = None,
    expired: Callable[[], bool] | None = None,
    recorded_question: str | None = None,
    offer_message: bool = False,
) -> object:
    """Present a scoped synchronous question through the available input owner.

    Args:
        interaction (Interaction): Surface receiving the review and choices.
        question (str): Question shown in the editor.
        intro (str): Context shown before the choices.
        choices (Mapping[str, str] | None): Allowed values and display labels, or None for text.
        index (Mapping[str, str] | None): Shortcuts by choice value, or None for numbered choices.
        default (object | None): Value for empty input, or None to require a response.
        expired (Callable[[], bool] | None): Optional owner-expiration check. Routed input can
            retire while it is still waiting for a response.
        recorded_question (str | None): Optional safe question text for the session record.
        offer_message (bool): Let the conversation owner offer steering during an agent review.

    Returns:
        object: Choice or text returned by the input owner, or False on exit or retirement.
    """
    with measure_stage(RunStage.USER_WAIT):
        if callable(getattr_static(interaction, "prompt_while", None)):
            return interaction.prompt_while(
                question,
                choices=choices,
                index=index,
                expired=expired,
                intro=intro,
                recorded_question=recorded_question,
                default=default,
                offer_message=offer_message,
            )
        if expired is not None and expired():
            return False
        with _direct_prompt_context(interaction, intro):
            answer = interaction.prompt(
                question,
                exit_commands=None,
                choices=choices,
                index=index,
                **({"default": default} if default is not None else {}),
            )
        return False if expired is not None and expired() else answer


async def prompt_with_context_async(
    interaction: Interaction,
    question: str,
    *,
    intro: str,
    choices: Mapping[str, str] | None = None,
    index: Mapping[str, str] | None = None,
    default: object | None = None,
    recorded_question: str | None = None,
    operation: str,
    offer_message: bool = False,
) -> object:
    """Present a scoped question through the available asynchronous input owner.

    Args:
        interaction (Interaction): Surface receiving the review and choices.
        question (str): Question shown in the editor.
        intro (str): Context shown before the choices.
        choices (Mapping[str, str] | None): Allowed values and display labels, or None for text.
        index (Mapping[str, str] | None): Shortcuts by choice value, or None for numbered choices.
        default (object | None): Value for empty input, or None to require a response.
        recorded_question (str | None): Optional safe question text for the session record.
        operation (str): Operation requiring asynchronous input.
        offer_message (bool): Let the conversation owner offer steering during an agent review.

    Returns:
        object: Choice returned by the input owner, or False on exit.

    Raises:
        ProblemException: If asynchronous interaction is unavailable.
        asyncio.CancelledError: If the input task is cancelled.
    """
    async_interaction = require_async_interaction(interaction, operation)
    defaults = {"default": default} if default is not None else {}
    with measure_stage(RunStage.USER_WAIT):
        if callable(getattr_static(async_interaction, "prompt_while_async", None)):
            return await async_interaction.prompt_while_async(
                question,
                choices=choices,
                index=index,
                intro=intro,
                offer_message=offer_message,
                **defaults,
                **(
                    {"recorded_question": recorded_question}
                    if recorded_question is not None
                    else {}
                ),
            )
        with _direct_prompt_context(interaction, intro):
            return await async_interaction.prompt_async(
                question,
                exit_commands=None,
                choices=choices,
                index=index,
                **defaults,
            )


def _recovery_choice(choice: object, choices: dict[str, str]) -> str:
    """Return a listed action or halt when recovery was not explicitly selected."""
    if not isinstance(choice, str) or choice == "exit" or choice not in choices:
        raise ShutdownRequested() from None
    return choice


def _recovery_options(
    continue_label: str | None,
    reset_label: str | None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Build the supported recovery actions and their consistent shortcuts."""
    choices = {"retry": "Reload after fixing the problem"}
    index = {"retry": "R"}
    if continue_label is not None:
        choices["continue"] = continue_label
        index["continue"] = "C"
    if reset_label is not None:
        choices["reset"] = reset_label
        index["reset"] = "T"
    choices["exit"] = "Halt"
    index["exit"] = "Q"
    return choices, index


def prompt_recovery(
    interaction: Interaction,
    question: str,
    *,
    continue_label: str | None = None,
    reset_label: str | None = None,
) -> str:
    """Request an explicit synchronous recovery choice.

    Args:
        interaction (Interaction): Interface receiving the recovery prompt.
        question (str): Recovery prompt text.
        continue_label (str | None): Description of an available bypass, or None to omit it.
        reset_label (str | None): Description of an available repair, or None to omit it.

    Returns:
        str: The explicitly selected non-exit action.

    Raises:
        ShutdownRequested: If the user exits or input is not a listed action.
    """
    choices, index = _recovery_options(continue_label, reset_label)
    choice = interaction.prompt(question, exit_commands=(), choices=choices, index=index)
    return _recovery_choice(choice, choices)


async def prompt_recovery_async(
    interaction: Interaction,
    question: str,
    *,
    operation: str,
    continue_label: str | None = None,
    reset_label: str | None = None,
) -> str:
    """Request an explicit asynchronous recovery choice, halting on exit or invalid input.

    Args:
        interaction (Interaction): Interface receiving the recovery prompt.
        question (str): Recovery prompt text.
        operation (str): Operation requiring asynchronous input.
        continue_label (str | None): Description of an available bypass, or None to omit it.
        reset_label (str | None): Description of an available repair, or None to omit it.

    Returns:
        str: The explicitly selected non-exit action.

    Raises:
        ShutdownRequested: If the user exits or input is not a listed action.
        ProblemException: If asynchronous interaction is unavailable.
    """
    choices, index = _recovery_options(continue_label, reset_label)
    choice = await require_async_interaction(interaction, operation).prompt_async(
        question,
        exit_commands=(),
        choices=choices,
        index=index,
    )
    return _recovery_choice(choice, choices)
