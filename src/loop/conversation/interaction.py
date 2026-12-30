"""Marshal execution-thread interaction onto its owning UI event loop."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Generator, Iterable, Mapping, Sequence
from concurrent.futures import CancelledError
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, Any

from prompt_toolkit.completion import Completer
from rich.markdown import Markdown
from rich.text import Text

from .. import constants
from ..errors import Problem
from ..interaction import (
    ActivityCompletion,
    AsyncInteractionInput,
    Interaction,
    ListMarker,
    require_async_interaction,
)
from ..models import RAW_TOOL_RESULT_PRESENTATION, RunMetrics, ToolResultPresentationSpec
from ..telemetry import RunStage, measure_stage
from ..utils import ChoiceItem, choice_items, current_interaction_correlation
from .models import (
    EVENT_CONFIRM,
    EVENT_OUTPUT,
    EVENT_PROMPT,
    EVENT_TERMINAL,
    EVENT_TERMINAL_EXIT,
    InteractionCall,
)

if TYPE_CHECKING:
    from ..permissions import PermissionManager


class MailboxInteraction(Interaction, AsyncInteractionInput):
    """Route interaction through a controller while retaining direct setup interaction.

    Args:
        source (Interaction): Actual UI surface, owned by the controller's event loop.

    Attributes:
        input_history_recognizer (Callable[[str], bool] | None): Command recognizer supplied by
            the controller before dispatch begins. Defaults to using each history update's
            recognizer.
    """

    input_history_recognizer: Callable[[str], bool] | None

    _source: Interaction
    _dispatch: Callable[[InteractionCall], Any] | None
    _dispatch_async: Callable[[InteractionCall], Awaitable[Any]] | None
    _input_history_ready: bool
    _conversation_end_reported: bool

    def __init__(self, source: Interaction) -> None:
        self._source = source
        self.input_history_recognizer = None
        self._dispatch = None
        self._dispatch_async = None
        self._input_history_ready = False
        self._conversation_end_reported = False

    def bind(
        self,
        dispatch: Callable[[InteractionCall], Any] | None,
        dispatch_async: Callable[[InteractionCall], Awaitable[Any]] | None = None,
    ) -> None:
        """Bind active mailbox dispatch or restore direct setup interaction.

        Args:
            dispatch (Callable[[InteractionCall], Any] | None): Active controller dispatcher,
                or ``None`` outside its execution lifecycle.
            dispatch_async (Callable[[InteractionCall], Awaitable[Any]] | None): Optional async
                dispatcher for input requests. Defaults to direct source input when unbound.
        """
        if dispatch is not None:
            self._input_history_ready = False
            self._conversation_end_reported = False
        self._dispatch = dispatch
        self._dispatch_async = dispatch_async

    def replace_input_history(
        self,
        entries: Sequence[str],
        *,
        is_user_command: Callable[[str], bool] | None = None,
    ) -> None:
        """Replace the source's conversation input history on the UI owner.

        Args:
            entries (Sequence[str]): Input history ordered from oldest to newest.
            is_user_command (Callable[[str], bool] | None): Command recognizer for stripped
                conversation input. The active controller supplies its recognizer. Outside that
                lifecycle, omission retains the source's current recognizer.
        """
        if self._dispatch is not None and self.input_history_recognizer is not None:
            is_user_command = self.input_history_recognizer
        self._call(self._replace_input_history, entries, is_user_command=is_user_command)

    def _replace_input_history(
        self,
        entries: Sequence[str],
        *,
        is_user_command: Callable[[str], bool] | None,
    ) -> None:
        """Install history and record successful setup on the UI owner."""
        self._source.replace_input_history(entries, is_user_command=is_user_command)
        self._input_history_ready = True

    @property
    def input_history_ready(self) -> bool:
        """Report whether the editor has received history.

        Returns:
            bool: Whether history was installed since creation or the latest dispatcher binding.
        """
        return self._input_history_ready

    @property
    def conversation_end_reported(self) -> bool:
        """Report whether the UI has presented the conversation's end.

        Returns:
            bool: Whether completion was displayed since creation or the latest dispatcher binding.
        """
        return self._conversation_end_reported

    @property
    def supports_fresh_host_approval(self) -> bool:
        """Report whether the underlying input supports fresh human host decisions.

        Returns:
            bool: True only when the underlying input explicitly supports the decision.
        """
        return getattr(self._source, "supports_fresh_host_approval", False) is True

    @property
    def worker_calls_routed(self) -> bool:
        """Report whether this interaction currently relays worker calls to its owner.

        Returns:
            bool: ``True`` while a controller dispatcher owns the UI interaction.
        """
        return self._dispatch is not None

    def current_input(self) -> str | None:
        """Return the source's unsubmitted editor text when it supports drafts.

        Returns:
            str | None: Current draft, or None when the source cannot inspect it.
        """
        current = getattr(self._source, "current_input", None)
        return current() if callable(current) else None

    def set_current_input(self, value: str) -> None:
        """Restore editor text through an input source that supports drafts.

        Args:
            value (str): Text to place in the source editor.
        """
        setter = getattr(self._source, "set_current_input", None)
        if callable(setter):
            setter(value)

    def _call(
        self,
        function: Callable[..., Any],
        *args: Any,
        kind=EVENT_OUTPUT,
        **kwargs: Any,
    ) -> Any:
        """Execute locally during setup or wait for an acknowledged UI operation."""
        with (
            measure_stage(RunStage.USER_WAIT)
            if kind in (EVENT_PROMPT, EVENT_CONFIRM)
            else nullcontext()
        ):
            if self._dispatch is None:
                return function(*args, **kwargs)
            return self._dispatch(self._interaction_call(function, args, kwargs, kind))

    async def _call_async(
        self,
        function: Callable[..., Any],
        *args: Any,
        kind=EVENT_OUTPUT,
        **kwargs: Any,
    ) -> Any:
        """Request input through the controller's correlated async interaction channel."""
        with (
            measure_stage(RunStage.USER_WAIT)
            if kind in (EVENT_PROMPT, EVENT_CONFIRM)
            else nullcontext()
        ):
            if self._dispatch_async is None:
                if self._dispatch is not None:
                    return self._dispatch(self._interaction_call(function, args, kwargs, kind))
                return await function(*args, **kwargs)
            return await self._dispatch_async(self._interaction_call(function, args, kwargs, kind))

    @staticmethod
    def _interaction_call(
        function: Callable[..., Any],
        args: tuple,
        kwargs: dict,
        kind: str,
    ) -> InteractionCall:
        """Create a request envelope with the active execution identity."""
        correlation = current_interaction_correlation()
        return InteractionCall(
            function,
            args,
            kwargs,
            kind,
            session_id=correlation.session_id,
            run_id=correlation.run_id,
            operation_id=correlation.operation_id,
        )

    def start_activity(self, *, tool_name: str | None = None) -> ActivityCompletion | None:
        """Schedule activity independently of mailbox requests that await user input.

        Args:
            tool_name (str | None): Registered tool name, or ``None`` for a model request.

        Returns:
            ActivityCompletion | None: Thread-safe callback taking elapsed seconds and a safe
                failure summary (``None`` on success), or ``None`` on unsupported surfaces.
        """
        return self._source.start_activity(tool_name=tool_name)

    @contextmanager
    def response_context(self) -> Generator[None]:
        """Finalize a response presentation scope on its owning UI thread.

        Yields:
            None: Control while response output is being presented.
        """
        yield from self._scope(self._source.response_context)

    @contextmanager
    def terminal_context(self) -> Generator[None]:
        """Reserve the terminal before starting a directly interactive operation.

        Yields:
            None: Control while ordinary mailbox input is suspended.

        Raises:
            KeyboardInterrupt: If shutdown revokes the pending terminal handoff.
        """
        yield from self._scope(self._source.terminal_context, EVENT_TERMINAL, EVENT_TERMINAL_EXIT)

    def _scope(
        self,
        function: Callable,
        kind=EVENT_OUTPUT,
        exit_kind=EVENT_OUTPUT,
    ) -> Generator[None]:
        """Marshal context entry and exception-aware cleanup to the UI owner."""
        scope = self._call(function, kind=kind)
        # A failed entry still needs to release the UI reservation.
        exit_scope = nullcontext().__exit__
        try:
            self._call(scope.__enter__)
            exit_scope = scope.__exit__
            yield
        except BaseException as error:
            if not self._call(
                exit_scope,
                type(error),
                error,
                error.__traceback__,
                kind=exit_kind,
            ):
                raise
        else:
            self._call(exit_scope, None, None, None, kind=exit_kind)

    def prompt(
        self,
        message: str | None = None,
        completer: Completer | None = None,
        exit_commands: str | Iterable[str] | None | constants.Omit = constants.OMIT,
        choices: Iterable[str | ChoiceItem] | Mapping[object, str] | None = None,
        index: Iterable[str] | Mapping[object, str] | None = None,
        default: object | None = None,
        secret: bool = False,
    ) -> object | False:
        """Request input through the source interaction's native asynchronous prompt.

        Args:
            message (str | None): Question to display, or ``None`` for the default prompt.
            completer (Completer | None): Optional completion provider.
            exit_commands (str | Iterable[str] | None | constants.Omit): Exit terms. Omission
                preserves the source UI's default; ``None`` disables exit terms.
            choices (Iterable[str | ChoiceItem] | Mapping[object, str] | None): Accepted choices,
                or ``None`` for unrestricted text.
            index (Iterable[str] | Mapping[object, str] | None): Optional choice indexes.
            default (object | None): Empty-input default, or ``None`` to require input.
            secret (bool): Whether input must be masked. Defaults to ``False``.

        Returns:
            object | False: Selected value or text, or ``False`` on terminal exit.

        Raises:
            ValueError: If the supplied prompt choices or completion options are invalid.
            KeyboardInterrupt: If the controller stops before input is provided.
        """
        options = {} if exit_commands is constants.OMIT else {"exit_commands": exit_commands}
        return self._call(
            self._source.prompt,
            message,
            completer=completer,
            choices=choices,
            index=index,
            default=default,
            secret=secret,
            kind=EVENT_PROMPT,
            **options,
        )

    async def prompt_async(
        self,
        message: str | None = None,
        completer: Completer | None = None,
        exit_commands: str | Iterable[str] | None | constants.Omit = constants.OMIT,
        choices: Iterable[str | ChoiceItem] | Mapping[object, str] | None = None,
        index: Iterable[str] | Mapping[object, str] | None = None,
        default: object | None = None,
        secret: bool = False,
        initial: str | None = None,
    ) -> object | False:
        """Read input through the UI owner without blocking the conversation event loop.

        Args:
            message (str | None): Prompt message, or ``None`` for the default prompt.
            completer (Completer | None): Optional completion provider.
            exit_commands (str | Iterable[str] | None | constants.Omit): Exit terms, or omission
                to preserve the source UI default.
            choices (Iterable[str | ChoiceItem] | Mapping[object, str] | None): Optional choices.
            index (Iterable[str] | Mapping[object, str] | None): Optional choice indexes.
            default (object | None): Value returned for empty input, or ``None`` to require input.
            secret (bool): Whether input must be masked. Defaults to ``False``.
            initial (str | None): Initial editor text. Defaults to ``None``.

        Returns:
            object | False: Selected value or text, or ``False`` when input requests exit.

        Raises:
            ValueError: If the prompt choices or completion options are invalid.
            CancelledError: If the input task is cancelled.
        """
        source = require_async_interaction(self._source, "mailbox input")
        options = {} if exit_commands is constants.OMIT else {"exit_commands": exit_commands}
        return await self._call_async(
            source.prompt_async,
            message,
            completer=completer,
            choices=choices,
            index=index,
            default=default,
            secret=secret,
            initial=initial,
            kind=EVENT_PROMPT,
            **options,
        )

    def prompt_while(
        self,
        message: str,
        *,
        choices: Mapping[str, str] | None = None,
        index: Mapping[str, str] | None = None,
        expired: Callable[[], bool] | None = None,
        intro: str | None = None,
        recorded_question: str | None = None,
        default: object | None = None,
        offer_message: bool = False,
    ) -> object:
        """Ask a scoped question that retires when its originating operation expires.

        Args:
            message (str): Question to show in the UI.
            choices (Mapping[str, str] | None): Allowed values and labels, or None for text.
            index (Mapping[str, str] | None): Shortcuts by choice value, or None for numbering.
            expired (Callable[[], bool] | None): Optional thread-safe check for loss of this
                input's owner.
            intro (str | None): Text to display before the choices within the modal prompt.
            recorded_question (str | None): Safe question text to use in the session record.
            default (object | None): Value for empty input, or None to require a response.
            offer_message (bool): Whether the UI may offer steering during an agent review.

        Returns:
            object: Selected value or text, or False when the request retires without an answer.

        Raises:
            CancelledError: The input was cancelled while its owner was still active.
        """
        if self._dispatch is None and isinstance(self._source, MailboxInteraction):
            return self._source.prompt_while(
                message,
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
        request = self._scoped_prompt_request(
            self._source.prompt,
            message,
            choices=choices,
            index=index,
            expired=expired,
            intro=intro,
            recorded_question=recorded_question,
            default=default,
            offer_message=offer_message,
        )
        if self._dispatch is None:
            with self._source.prompt_context(intro) if intro is not None else nullcontext():
                answer = request.function(*request.args, **request.kwargs)
            return False if expired is not None and expired() else answer
        return self._dispatch_scoped_prompt(self._dispatch, request)

    async def prompt_while_async(
        self,
        message: str,
        *,
        choices: Mapping[str, str] | None = None,
        index: Mapping[str, str] | None = None,
        expired: Callable[[], bool] | None = None,
        intro: str | None = None,
        recorded_question: str | None = None,
        default: object | None = None,
        offer_message: bool = False,
    ) -> object:
        """Await a scoped question through the asynchronous UI owner.

        Args:
            message (str): Question to show in the UI.
            choices (Mapping[str, str] | None): Allowed values and labels, or None for text.
            index (Mapping[str, str] | None): Shortcuts by choice value, or None for numbering.
            expired (Callable[[], bool] | None): Optional thread-safe check for loss of this
                input's owner.
            intro (str | None): Text to display before the choices within the modal prompt.
            recorded_question (str | None): Safe question text to use in the session record.
            default (object | None): Value for empty input, or None to require a response.
            offer_message (bool): Whether the UI may offer steering during an agent review.

        Returns:
            object: Selected value or text, or False when the request retires without an answer.

        Raises:
            ProblemException: The source does not support asynchronous input.
            CancelledError: The caller or a still-current input request is cancelled.
        """
        if (
            self._dispatch_async is None
            and self._dispatch is None
            and isinstance(self._source, MailboxInteraction)
        ):
            return await self._source.prompt_while_async(
                message,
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
        source = require_async_interaction(self._source, "scoped mailbox input")
        request = self._scoped_prompt_request(
            source.prompt_async,
            message,
            choices=choices,
            index=index,
            expired=expired,
            intro=intro,
            recorded_question=recorded_question,
            default=default,
            offer_message=offer_message,
        )
        if self._dispatch_async is None:
            if self._dispatch is not None:
                return self._dispatch_scoped_prompt(self._dispatch, request)
            with self._source.prompt_context(intro) if intro is not None else nullcontext():
                answer = await request.function(*request.args, **request.kwargs)
            return False if expired is not None and expired() else answer
        try:
            return await self._dispatch_async(request)
        except asyncio.CancelledError:
            if expired is not None and not asyncio.current_task().cancelling() and expired():
                return False
            raise

    @staticmethod
    def _dispatch_scoped_prompt(
        dispatch: Callable[[InteractionCall], Any],
        request: InteractionCall,
    ) -> object:
        """Treat owner expiry as denial through the synchronous relay."""
        try:
            return dispatch(request)
        except CancelledError:
            if request.expired is not None and request.expired():
                return False
            raise

    def _scoped_prompt_request(
        self,
        function: Callable[..., Any],
        message: str,
        *,
        choices: Mapping[str, str] | None,
        index: Mapping[str, str] | None,
        expired: Callable[[], bool] | None,
        intro: str | None,
        recorded_question: str | None,
        default: object | None,
        offer_message: bool,
    ) -> InteractionCall:
        """Attach the same ownership and display context to either kind of dispatcher."""
        request = self._interaction_call(
            function,
            (message,),
            {"choices": choices, "index": index, "exit_commands": None},
            EVENT_PROMPT,
        )
        request.expired = expired
        request.intro = intro
        request.recorded_question = recorded_question
        request.offer_message = offer_message
        if default is not None:
            request.kwargs["default"] = default
        return request

    def confirm(self, message: str, *, default: bool = False) -> bool:
        """Request explicit approval through the source interaction's native confirmation UI.

        Args:
            message (str): Exact confirmation question.
            default (bool): Empty-input decision. Defaults to ``False``.

        Returns:
            bool: Whether the user explicitly approved the operation.

        Raises:
            KeyboardInterrupt: If the controller stops before approval is provided.
        """
        return self._call(self._source.confirm, message, default=default, kind=EVENT_CONFIRM)

    async def confirm_async(self, message: str, *, default: bool = False) -> bool:
        """Request explicit approval through the controller's correlated async channel.

        Args:
            message (str): Exact confirmation question.
            default (bool): Empty-input decision. Defaults to ``False``.

        Returns:
            bool: Whether the user explicitly approved the operation.

        Raises:
            CancelledError: If the confirmation task is cancelled.
        """
        source = require_async_interaction(self._source, "mailbox confirmation")
        return await self._call_async(
            source.confirm_async,
            message,
            default=default,
            kind=EVENT_CONFIRM,
        )

    def confirm_host(self, message: str) -> bool:
        """Relay a fresh maintenance decision to the direct synchronous input owner.

        Args:
            message (str): Exact question shown to the user.

        Returns:
            bool: The direct input owner's explicit decision.
        """
        if self.supports_fresh_host_approval is not True:
            return False
        return self._call(self._source.confirm_host, message, kind=EVENT_CONFIRM)

    async def confirm_host_async(self, message: str) -> bool:
        """Relay a fresh maintenance decision to the direct asynchronous input owner.

        Args:
            message (str): Exact question shown to the user.

        Returns:
            bool: The direct input owner's explicit decision.
        """
        if self.supports_fresh_host_approval is not True:
            return False
        return await self._call_async(self._source.confirm_host_async, message, kind=EVENT_CONFIRM)

    def user(self, message: str) -> None:
        """Display a completed user message.

        Args:
            message (str): Complete user message text to display.
        """
        self._call(self._source.user, message)

    def reasoning(self, message: str) -> None:
        """Display model reasoning output.

        Args:
            message (str): Complete reasoning text to display.
        """
        self._call(self._source.reasoning, message)

    def reasoning_delta(self, delta: str) -> None:
        """Display a streamed model reasoning delta.

        Args:
            delta (str): Incremental reasoning text to display.
        """
        self._call(self._source.reasoning_delta, delta)

    def answer(self, message: str) -> None:
        """Display model answer output.

        Args:
            message (str): Complete answer text to display.
        """
        self._call(self._source.answer, message)

    def answer_delta(self, delta: str) -> None:
        """Display a streamed model answer delta.

        Args:
            delta (str): Incremental answer text to display.
        """
        self._call(self._source.answer_delta, delta)

    def report(self, problem: Problem) -> None:
        """Display a structured application problem.

        Args:
            problem (Problem): Safe problem to present consistently.
        """
        self._call(self._source.report, problem)

    def error(self, message: str) -> None:
        """Display an error message.

        Args:
            message (str): Error text to display.
        """
        self._call(self._source.error, message)

    def warning(self, message: str) -> None:
        """Display a warning message.

        Args:
            message (str): Warning text to display.
        """
        self._call(self._source.warning, message)

    def debug(self, value: Any) -> None:
        """Display diagnostic output.

        Args:
            value (Any): Diagnostic value to display.
        """
        self._call(self._source.debug, value)

    def info(self, message: str | Text | Markdown = "") -> None:
        """Display neutral status information.

        Args:
            message (str | Text | Markdown): Literal, styled, or Markdown status text.
                An empty string displays a blank line.
        """
        self._call(self._source.info, message)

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
        self._call(
            self._source.table,
            items,
            title=title,
            prefix=prefix,
            columns=columns,
            no_wrap_columns=no_wrap_columns,
            wrap=wrap,
            max_width=max_width,
            max_rows=max_rows,
        )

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
        self._call(self._source.columns, values, marker=marker)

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
        self._call(self._source.list, values, marker=marker)

    def json(self, value: Any) -> None:
        """Display a structured value as formatted JSON.

        Args:
            value (Any): JSON-compatible value to display.
        """
        self._call(self._source.json, value)

    def tree(self, entries: Iterable[Mapping[str, str]]) -> None:
        """Display typed path entries as a hierarchical tree.

        Args:
            entries (Iterable[Mapping[str, str]]): Entries containing ``path`` and ``type``
                fields, where type is ``"file"`` or ``"folder"``.
        """
        self._call(self._source.tree, entries)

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
        self._call(self._source.content, text, identifier=identifier, start_line=start_line)

    def tool_call(self, name: str, arguments: str) -> None:
        """Display a model-requested tool call.

        Args:
            name (str): Name of the requested tool.
            arguments (str): JSON arguments supplied to the tool.
        """
        self._call(self._source.tool_call, name, arguments)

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
        self._call(self._source.tool_result, result, presentation)

    def run_metrics(self, metrics: RunMetrics) -> None:
        """Display one completed agent run's durable statistics.

        Args:
            metrics (RunMetrics): Complete run statistics and current context occupancy.
        """
        self._call(self._source.run_metrics, metrics)

    def permission(self, prompt: str, decision: str) -> None:
        """Display one originally prompted permission decision.

        Args:
            prompt (str): Exact original prompt or a replay fallback.
            decision (str): Effective decision label.
        """
        self._call(self._source.permission, prompt, decision)

    def conversation_ended(self) -> None:
        """Display that the conversation has ended."""
        self._call(self._report_conversation_end)

    def _report_conversation_end(self) -> None:
        """Record completion after the UI presents it."""
        self._source.conversation_ended()
        self._conversation_end_reported = True


class ApprovalInteraction(MailboxInteraction):
    """Apply the permission decision mechanism to ordinary application confirmations.

    Args:
        source (Interaction): Underlying interactive or headless presentation.
        permissions (PermissionManager): Current trusted confirmation policy.
    """

    permissions: PermissionManager

    def __init__(self, source: Interaction, permissions: PermissionManager) -> None:
        super().__init__(source)
        self.permissions = permissions

    @classmethod
    def for_permissions(
        cls,
        source: Interaction,
        permissions: PermissionManager,
    ) -> ApprovalInteraction:
        """Bind the supplied interaction to the current permission manager.

        Args:
            source (Interaction): Existing presentation or approval adapter.
            permissions (PermissionManager): Authority for confirmation decisions.

        Returns:
            ApprovalInteraction: Adapter using the supplied authority without nested adapters.
        """
        while isinstance(source, cls):
            if source.permissions is permissions and not isinstance(source._source, cls):
                return source
            source = source._source
        return cls(source, permissions)

    @property
    def yolo(self) -> bool:
        """Return whether trusted configuration currently enables YOLO.

        Returns:
            bool: Current no-prompt state.
        """
        return self.permissions.yolo

    @property
    def worker_calls_routed(self) -> bool:
        """Preserve the source owner's worker relay capability.

        Returns:
            bool: Whether this wrapper or its source currently routes worker calls.
        """
        return super().worker_calls_routed or self._source.worker_calls_routed is True

    def confirm(self, message: str, *, default: bool = False) -> bool:
        """Resolve an ordinary confirmation through current policy or human input.

        Args:
            message (str): Confirmation question shown when YOLO is inactive.
            default (bool): Human input default when YOLO is inactive.

        Returns:
            bool: Effective confirmation decision.
        """
        decision = self.permissions.confirmation_decision()
        return decision if decision is not None else super().confirm(message, default=default)

    @staticmethod
    def _single_choice(
        choices: Iterable[str | ChoiceItem] | Mapping[object, str],
        *,
        completer: Completer | None,
        exit_commands: str | Iterable[str] | None | constants.Omit,
        index: Iterable[str] | Mapping[object, str] | None,
    ) -> tuple[bool, object, Iterable[str | ChoiceItem] | Mapping[object, str]]:
        """Validate a console picker's implicit one-choice confirmation."""
        entries = choices if isinstance(choices, Mapping) else tuple(choices)
        if len(entries) != 1:
            return False, None, entries
        selected = choice_items(entries, index=index)[0]
        exits = (
            ("q",)
            if exit_commands is constants.OMIT
            else (exit_commands,)
            if isinstance(exit_commands, str)
            else tuple(exit_commands or ())
        )
        if selected.index.casefold() in {command.strip().casefold() for command in exits}:
            raise ValueError("selection indexes cannot conflict with exit commands.")
        if completer is not None:
            raise ValueError("choices cannot be combined with a custom completer.")
        return True, selected.value, entries

    def prompt(
        self,
        message: str | None = None,
        completer: Completer | None = None,
        exit_commands: str | Iterable[str] | None | constants.Omit = constants.OMIT,
        choices: Iterable[str | ChoiceItem] | Mapping[object, str] | None = None,
        index: Iterable[str] | Mapping[object, str] | None = None,
        default: object | None = None,
        secret: bool = False,
    ) -> object | False:
        """Forward information input, or accept the console's sole choice under YOLO.

        Args:
            message (str | None): Prompt message.
            completer (Completer | None): Optional completion provider.
            exit_commands (str | Iterable[str] | None | constants.Omit): Exit terms or omission.
            choices (Iterable[str | ChoiceItem] | Mapping[object, str] | None): Options to select.
            index (Iterable[str] | Mapping[object, str] | None): Display indexes for options.
            default (object | None): Empty-input value.
            secret (bool): Whether to mask entered text.

        Returns:
            object | False: Selected value or exit result.
        """
        if self.yolo and choices is not None:
            sole, value, choices = self._single_choice(
                choices,
                completer=completer,
                exit_commands=exit_commands,
                index=index,
            )
            if sole and self.permissions.confirmation_decision() is True:
                return value
        options = {}
        if completer is not None:
            options["completer"] = completer
        if exit_commands is not constants.OMIT:
            options["exit_commands"] = exit_commands
        if choices is not None:
            options["choices"] = choices
        if index is not None:
            options["index"] = index
        if default is not None:
            options["default"] = default
        if secret:
            options["secret"] = True
        args = () if message is None else (message,)
        return self._call(self._source.prompt, *args, kind=EVENT_PROMPT, **options)

    async def prompt_async(
        self,
        message: str | None = None,
        completer: Completer | None = None,
        exit_commands: str | Iterable[str] | None | constants.Omit = constants.OMIT,
        choices: Iterable[str | ChoiceItem] | Mapping[object, str] | None = None,
        index: Iterable[str] | Mapping[object, str] | None = None,
        default: object | None = None,
        secret: bool = False,
        initial: str | None = None,
    ) -> object | False:
        """Forward native async information input or accept the sole choice under YOLO.

        Args:
            message (str | None): Prompt message.
            completer (Completer | None): Optional completion provider.
            exit_commands (str | Iterable[str] | None | constants.Omit): Exit terms or omission.
            choices (Iterable[str | ChoiceItem] | Mapping[object, str] | None): Options to select.
            index (Iterable[str] | Mapping[object, str] | None): Display indexes for options.
            default (object | None): Empty-input value.
            secret (bool): Whether to mask entered text.
            initial (str | None): Initial editor text.

        Returns:
            object | False: Selected value or exit result.

        Raises:
            ProblemException: If the source has no native asynchronous input.
        """
        if self.yolo and choices is not None:
            sole, value, choices = self._single_choice(
                choices,
                completer=completer,
                exit_commands=exit_commands,
                index=index,
            )
            if sole and self.permissions.confirmation_decision() is True:
                return value
        require_async_interaction(self._source, "approval input")
        return await super().prompt_async(
            message,
            completer=completer,
            exit_commands=exit_commands,
            choices=choices,
            index=index,
            default=default,
            secret=secret,
            initial=initial,
        )

    async def confirm_async(self, message: str, *, default: bool = False) -> bool:
        """Resolve confirmation without blocking the asynchronous owner.

        Args:
            message (str): Confirmation question shown when YOLO is inactive.
            default (bool): Human input default when YOLO is inactive.

        Returns:
            bool: Effective confirmation decision.
        """
        decision = self.permissions.confirmation_decision()
        if decision is not None:
            return decision
        require_async_interaction(self._source, "approval confirmation")
        return await super().confirm_async(message, default=default)
