"""Define user interaction abstractions and tool invocation context."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import termios
from collections.abc import AsyncGenerator, Callable, Generator, Iterable, Mapping, Sequence
from contextlib import (
    asynccontextmanager,
    contextmanager,
    nullcontext,
    redirect_stderr,
    redirect_stdout,
    suppress,
)
from contextvars import Context, ContextVar, copy_context
from dataclasses import dataclass, replace
from functools import partial
from itertools import islice
from pprint import pformat
from typing import Any, Literal, TextIO, cast

from markdown_it import MarkdownIt
from prompt_toolkit import PromptSession
from prompt_toolkit.application import Application, get_app_session, in_terminal
from prompt_toolkit.buffer import Buffer, CompletionState
from prompt_toolkit.completion import (
    CompleteEvent,
    Completer,
    Completion,
    DummyCompleter,
    WordCompleter,
)
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import AnyFormattedText
from prompt_toolkit.history import DummyHistory, History, InMemoryHistory
from prompt_toolkit.input import PipeInput
from prompt_toolkit.input.typeahead import clear_typeahead
from prompt_toolkit.input.vt100 import Vt100Input
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent, merge_key_bindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.output import DummyOutput, Output
from prompt_toolkit.output.plain_text import PlainTextOutput
from prompt_toolkit.utils import get_cwidth, is_dumb_terminal
from rich.columns import Columns
from rich.console import Console
from rich.constrain import Constrain
from rich.json import JSON
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm
from rich.syntax import Syntax
from rich.table import Column, Table
from rich.text import Text
from rich.tree import Tree

from .. import constants
from ..errors import Problem, log_problem
from ..models import (
    RAW_TOOL_RESULT_PRESENTATION,
    RunMetrics,
    SteeringMessage,
    ToolResultPresentation,
    ToolResultPresentationSpec,
)
from ..utils import (
    ChoiceItem,
    ChoiceLabel,
    choice_items,
    format_bytes,
    format_duration,
    format_tool_call_arguments,
    render_terminal_text,
    settle_future_async,
)
from .interaction import ActivityCompletion, AsyncInteractionInput, EditDraft, Interaction
from .models import ListMarker
from .response import format_run_metrics

_LOGGER = logging.getLogger(__name__)


class MarkdownStream:
    """Append structurally complete Markdown blocks to a console.

    Earlier reference-style links are not held for definitions in later blocks. Supporting that
    uncommon CommonMark feature would require buffering the entire response and defeat streaming.
    """

    _parser = MarkdownIt().enable("strikethrough").enable("table")

    def __init__(self, console: Console, *, style: str) -> None:
        self._console = console
        self._style = style
        self._pending = ""

    def write(self, delta: str) -> None:
        """Buffer a delta and print any structurally stable prefix."""
        self._pending += delta
        if not self._pending.endswith(("\n", "\r")):
            return
        boundary = self._stable_boundary()
        if boundary is None:
            return
        stable = self._pending[:boundary]
        self._pending = self._pending[boundary:]
        self._console.print(Markdown(stable, style=self._style))

    def finish(self) -> None:
        """Print the final buffered block, treating end-of-stream as its boundary."""
        if self._pending:
            self._console.print(Markdown(self._pending, style=self._style))
        self._pending = ""

    def _stable_boundary(self) -> int | None:
        """Return the source offset before the final top-level Markdown block."""
        block_starts = [
            token.map[0]
            for token in self._parser.parse(self._pending)
            if token.level == 0 and token.map is not None
        ]
        if len(block_starts) < 2:
            return None
        final_start = block_starts[-1]
        lines = self._pending.splitlines(keepends=True)
        return sum(len(line) for line in lines[:final_start])


def _is_terminal_output(output: Output) -> bool:
    """Check terminal support on the stream owner, including closed outputs."""
    with suppress(OSError, ValueError):
        stream = output.stdout
        return bool(stream is not None and stream.isatty())
    return False


class _TerminalOutput:
    """Publish stdout and stderr in order on the loop that owns the terminal editor."""

    _loop: asyncio.AbstractEventLoop
    _context: Context
    _output: Output
    _activity_terminal: Output | None
    _is_terminal: bool
    _editor_can_render_activity: bool
    _line: list[str]
    _pending: list[tuple[str, bool]]
    _render: asyncio.Task[None] | None
    _render_allowed: asyncio.Event
    _activities: dict[object, str | None]
    _activity_editor: Application[str] | None
    _activity_closed: bool
    _prompt_open: bool
    _terminal_reserved: bool
    _activity_visible: bool
    _at_line_start: bool

    def __init__(self, editor_output: Output) -> None:
        self._loop = asyncio.get_running_loop()
        self._context = copy_context()
        self._output = get_app_session().output
        self._is_terminal = _is_terminal_output(self._output)
        output_can_render_activity = self._is_terminal and not isinstance(
            self._output,
            PlainTextOutput,
        )
        self._editor_can_render_activity = (
            output_can_render_activity
            if editor_output is self._output
            else not isinstance(editor_output, PlainTextOutput)
            and _is_terminal_output(editor_output)
        )
        self._activity_terminal = None
        if output_can_render_activity:
            self._activity_terminal = self._output
        elif self._editor_can_render_activity:
            self._activity_terminal = editor_output
        self._line = []
        self._pending = []
        self._render = None
        self._render_allowed = asyncio.Event()
        self._render_allowed.set()
        self._activities = {}
        self._activity_editor = None
        self._activity_closed = False
        self._prompt_open = False
        self._terminal_reserved = False
        self._activity_visible = False
        self._at_line_start = True

    def write(self, text: str) -> int:
        """Schedule terminal text from the UI or a synchronous worker."""
        self._loop.call_soon_threadsafe(self._buffer_write, text, context=self._context)
        return len(text)

    def flush(self) -> None:
        """Queue any partial line for rendering on the terminal loop."""
        self._loop.call_soon_threadsafe(self._queue_line, context=self._context)

    @property
    def encoding(self) -> str:
        """Report the terminal stream encoding."""
        return self._output.encoding()

    @property
    def errors(self) -> str:
        """Report the stream's strict encoding policy."""
        return "strict"

    def fileno(self) -> int:
        """Return the terminal stream descriptor."""
        return self._output.fileno()

    def isatty(self) -> bool:
        """Report whether the active output stream is a terminal."""
        return self._is_terminal

    def start_activity(self, tool_name: str | None) -> ActivityCompletion | None:
        """Schedule activity and bind its completion to this terminal owner."""
        if self._activity_closed:
            return None
        key = object()
        self._schedule_activity(key, tool_name)

        def complete(duration_seconds: float, failure: str | None) -> None:
            """Schedule the final duration and outcome on the owning loop."""
            self._schedule_activity(key, tool_name, duration_seconds, failure)

        return complete

    def _schedule_activity(
        self,
        key: object,
        tool_name: str | None,
        duration_seconds: float | None = None,
        failure: str | None = None,
    ) -> None:
        """Post activity without waiting on the UI or retaining another conversation."""
        with suppress(RuntimeError):  # A detached command may settle after the UI loop closes.
            self._loop.call_soon_threadsafe(
                self._set_activity,
                key,
                tool_name,
                duration_seconds,
                failure,
                context=self._context,
            )

    def _set_activity(
        self,
        key: object,
        tool_name: str | None,
        duration_seconds: float | None,
        failure: str | None,
    ) -> None:
        """Start live activity or replace it with a durable completion line."""
        if self._activity_closed:
            return
        if duration_seconds is None:
            self._activities[key] = tool_name
            self._redraw_activity()
        elif key in self._activities:
            del self._activities[key]
            name = "Model" if tool_name is None else tool_name
            elapsed = format_duration(duration_seconds)
            if failure is None:
                status = f"{name} finished in {elapsed}"
            else:
                safe_failure = render_terminal_text(failure).replace("\n", "␊")
                status = f"{name} {safe_failure} after {elapsed}"
            if not self._terminal_reserved:
                self._queue_line()
            self._pending.append((f"{status}\n", True))
            self._schedule_render()

    def _redraw_activity(self) -> None:
        """Refresh only the output that owns the activity line."""
        if self._activity_editor is not None:
            self._activity_editor.invalidate()
        elif not self._prompt_open and self._activity_terminal is not None:
            self._schedule_render()

    def _activity_text(self, output: Output) -> str:
        """Fit current work on one terminal line."""
        if not self._activities:
            return ""
        columns = max(0, output.get_size().columns - 1)
        tool_name = self._activities[next(reversed(self._activities))]
        label = "Waiting for model" if tool_name is None else f"Running {tool_name}"
        others = len(self._activities) - 1
        if others:
            label = f"{label} (+{others} active)"
        if get_cwidth(label) > columns:
            label = "Working"[:columns]
        return label

    def prompt_message(self, prompt: ConsolePrompt) -> AnyFormattedText:
        """Use the editor's leading blank line without committing activity to scrollback."""
        editor = self._activity_editor
        if (
            editor is not None
            and not editor.is_done
            and (status := self._activity_text(editor.output))
        ):
            return [("fg:ansicyan", status), ("", prompt.message)]
        return prompt.message

    @contextmanager
    def activity_prompt(self, editor: Application[str] | None = None) -> Generator[None]:
        """Reserve the terminal for input and show activity only in the chat editor."""
        self._erase_activity()
        previous_open, previous_editor = self._prompt_open, self._activity_editor
        self._prompt_open = True
        self._activity_editor = editor if self._editor_can_render_activity else None
        try:
            yield
        finally:
            self._prompt_open = previous_open
            self._activity_editor = previous_editor
            if self._activities:
                self._redraw_activity()

    @contextmanager
    def reserve_terminal(self) -> Generator[None]:
        """Keep activity off the screen while an external operation owns the terminal."""
        previous = self._terminal_reserved
        self._terminal_reserved = True
        try:
            with self.activity_prompt():
                yield
        finally:
            self._terminal_reserved = previous
            if not previous and self._pending:
                self._schedule_render()

    def finish_activity(self) -> None:
        """Clear the display as the conversation releases its terminal."""
        self._activity_closed = True
        self._activities.clear()
        if self._activity_visible:
            self._schedule_render()

    @contextmanager
    def defer_rendering(self) -> Generator[None]:
        """Keep queued output off the terminal while the editor needs echo disabled."""
        self._render_allowed.clear()
        try:
            yield
        finally:
            self._render_allowed.set()

    def _buffer_write(self, text: str) -> None:
        """Keep partial writes together until a newline or flush can publish them."""
        complete, newline, partial = text.rpartition("\n")
        if newline:
            self._line.append(complete + newline)
            self._queue_line()
        self._line.append(partial)

    def _queue_line(self) -> None:
        """Batch displayable output until the terminal is available."""
        text = "".join(self._line)
        self._line.clear()
        if text:
            self._pending.append((text, False))
            self._schedule_render()

    def _schedule_render(self) -> None:
        """Coalesce pending output and activity into one terminal render."""
        if self._render is None:
            self._render = self._loop.create_task(self._render_pending_async())

    def _erase_activity(self) -> None:
        """Erase the transient line used while the ordinary editor is absent."""
        if self._activity_visible and (output := self._activity_terminal) is not None:
            self._activity_visible = False
            with self._activity_terminal_io():
                output.erase_end_of_line()
                output.flush()

    def _render_activity(self) -> None:
        """Draw a transient line without leaving the cursor or advancing scrollback."""
        output = self._activity_terminal
        if (
            self._prompt_open
            or output is None
            or (output is self._output and not self._at_line_start)
        ):
            return
        with self._activity_terminal_io():
            label = self._activity_text(output)
            if label:
                output.write(label)
                output.cursor_backward(get_cwidth(label))
                if output is not self._output:
                    output.flush()
                self._activity_visible = True

    @contextmanager
    def _activity_terminal_io(self) -> Generator[None]:
        """Handle loss of the transient terminal independently of ordinary output."""
        try:
            yield
        except (OSError, ValueError) as error:
            self._activity_terminal = None
            log_problem(
                _LOGGER,
                Problem(
                    code="interaction.activity_terminal_unavailable",
                    title="Could not update the terminal activity line",
                    detail="The terminal could not display transient activity.",
                    severity="warning",
                    operation="render_activity",
                ),
                error,
            )

    def _publish_lines(self) -> None:
        """Publish queued lines and hold completions during an exclusive terminal handoff."""
        lines, deferred = [], []
        at_line_start = self._at_line_start
        for text, completion in self._pending:
            if completion:
                if self._terminal_reserved:
                    deferred.append((text, completion))
                    continue
                if not at_line_start:
                    lines.append("\n")
            lines.append(text)
            at_line_start = text.endswith("\n")
        self._pending = deferred
        self._output.write_raw("".join(lines))
        self._at_line_start = at_line_start

    def _can_render_pending(self) -> bool:
        """Allow only ordinary output while the terminal is reserved."""
        return not self._terminal_reserved or any(not completion for _, completion in self._pending)

    async def _render_pending_async(self) -> None:
        """Publish a batch above any active editor and let it redraw."""
        await self._render_allowed.wait()
        if not self._can_render_pending():
            self._render = None
            return
        async with in_terminal():
            if self._can_render_pending():
                self._output.enable_autowrap()
                self._erase_activity()
                if self._pending:
                    self._publish_lines()
                self._render_activity()
                self._output.flush()
        self._render = None

    async def drain_async(self) -> None:
        """Wait for the render including all writes scheduled before this boundary."""
        self.flush()
        scheduled = self._loop.create_future()
        self._loop.call_soon(scheduled.set_result, None)
        await asyncio.shield(scheduled)
        if self._render is not None:
            await asyncio.shield(self._render)


@dataclass(frozen=True)
class ConsolePrompt:
    """Keep validated prompt state shared by synchronous and asynchronous readers."""

    session: PromptSession[str]
    secret_question_output: Output | None
    message: str
    completer: Completer | None
    choices: tuple[ChoiceItem, ...] | None
    exit_commands: tuple[str, ...]
    is_user_command: Callable[[str], bool] | None
    scoped: bool
    modal: bool
    allow_message: bool

    def is_command(self, text: str) -> bool:
        """Match a submission against editor exits and conversation command syntax.

        Args:
            text (str): Stripped terminal input.

        Returns:
            bool: Whether the prompt recognizes the input as a command.
        """
        return text.casefold() in self.exit_commands or (
            self.is_user_command is not None and self.is_user_command(text)
        )


class _ChoiceCompleter(WordCompleter):
    """Complete choice names and highlight an exact selection index.

    Args:
        choices (tuple[ChoiceItem, ...]): Validated choices with unique indexes and names.
        displayed_choices (Mapping[object, str]): Rendered review labels by choice value.
    """

    _choices: tuple[ChoiceItem, ...]
    _positions: dict[str, int]

    def __init__(
        self,
        choices: tuple[ChoiceItem, ...],
        displayed_choices: Mapping[object, str],
    ) -> None:
        super().__init__(
            [choice.name for choice in choices],
            ignore_case=True,
            sentence=True,
            match_middle=True,
            display_dict={choice.name: displayed_choices[choice.value] for choice in choices},
        )
        self._choices = choices
        self._positions = {
            choice.index.casefold(): position for position, choice in enumerate(choices)
        }

    def get_completions(
        self,
        document: Document,
        complete_event: CompleteEvent,
    ) -> Generator[Completion]:
        """Offer label matches when the input is available for text completion.

        Args:
            document (Document): Current editor input and cursor position.
            complete_event (CompleteEvent): Trigger for the completion request.

        Yields:
            Completion: Matching labels with their selection indexes displayed.
        """
        if self._index_position(document.text) is None:
            yield from super().get_completions(document, complete_event)

    def _index_position(self, text: str) -> int | None:
        """Return the catalog position for an exact selection index."""
        return self._positions.get(text.strip().casefold())

    @contextmanager
    def highlight_indexes(self, session: PromptSession[str]) -> Generator[None]:
        """Keep the full choice menu navigable when an exact index is entered.

        Args:
            session (PromptSession[str]): Editor used to read the choice.

        Yields:
            None: Control while the prompt is active.
        """
        buffer = session.default_buffer
        index_menu: CompletionState | None = None
        bindings = KeyBindings()

        def show_menu(offset: int = 0) -> None:
            """Focus the typed index and move from it when navigating."""
            nonlocal index_menu
            text = buffer.text
            position = self._index_position(text)
            if position is None:
                return
            if index_menu is None or buffer.complete_state is not index_menu:
                # Replace the whole index when navigating, even if the caret is inside it.
                index_menu = CompletionState(
                    Document(text),
                    completions=[
                        Completion(
                            text if row == position else choice.index,
                            start_position=-len(text),
                            display=self.display_dict[choice.name],
                        )
                        for row, choice in enumerate(self._choices)
                    ],
                    complete_index=position,
                )
                buffer.complete_state = index_menu
            else:
                index_menu.go_to_index(position)
            if offset:
                buffer.go_to_completion((position + offset) % len(self._choices))

        def highlight(app: Application[str]) -> None:
            """Show the menu without replacing the typed index."""
            if not app.is_done and app.current_buffer is buffer:
                show_menu()

        @Condition
        def selecting_index() -> bool:
            """Limit choice navigation to the editor containing an exact index."""
            return (
                session.app.current_buffer is buffer
                and self._index_position(buffer.text) is not None
            )

        @bindings.add(Keys.Up, filter=selecting_index)
        @bindings.add(Keys.Down, filter=selecting_index)
        def navigate(event: KeyPressEvent) -> None:
            """Move to another row even when the input has yet to redraw."""
            offset = -event.arg if event.key_sequence[-1].key == Keys.Up else event.arg
            show_menu(offset)

        @bindings.add(Keys.Tab, filter=selecting_index)
        @bindings.add(Keys.BackTab, filter=selecting_index)
        def keep_selection(_event: KeyPressEvent) -> None:
            """Keep an exact index selected when asked to complete it."""
            show_menu()

        previous_bindings = session.key_bindings
        session.key_bindings = (
            bindings
            if previous_bindings is None
            else merge_key_bindings([previous_bindings, bindings])
        )
        render = session.app.before_render
        render.add_handler(highlight)
        try:
            yield
        finally:
            render.remove_handler(highlight)
            session.key_bindings = previous_bindings


class _ConversationHistory(InMemoryHistory):
    """Recall saved messages and live input for one conversation."""

    _buffer: Buffer
    _backing: History | None
    _visible: list[str]
    _initial: str | None
    _is_command: Callable[[str], bool]

    def __init__(self, buffer: Buffer, entries: Sequence[str], backing: History | None) -> None:
        saved = () if isinstance(backing, DummyHistory) else entries
        super().__init__(history_strings=[SteeringMessage(entry) for entry in saved])
        self._buffer = buffer
        self._backing = backing
        self._visible = []
        self._initial = None
        self._is_command = lambda _text: False

    def start_prompt(self, initial: str | None, is_command: Callable[[str], bool]) -> None:
        """Set the draft origin and command syntax before the editor reads input.

        Args:
            initial (str | None): Draft text, including its literal message marker if present.
            is_command (Callable[[str], bool]): Command recognition for the current prompt.
        """
        self._initial = initial
        self._is_command = is_command
        self._visible.clear()

    async def _load_async(self) -> AsyncGenerator[str]:
        """Load the conversation's entries and track their positions in the editor.

        Yields:
            str: One editor entry, from newest to oldest.
        """
        self._visible.clear()
        async for entry in super().load():
            self._visible.append(entry)
            yield entry

    load = _load_async  # prompt-toolkit's History protocol names its async iterator load().

    def input_value(self, text: str) -> str:
        """Carry the origin of the selected or initial literal message through submission.

        Args:
            text (str): Current editor text.

        Returns:
            str: Editor text, marked with its origin where command dispatch depends on it.
        """
        # The buffer numbers loaded entries from oldest to newest, then the current draft.
        offset = len(self._visible) - self._buffer.working_index - 1
        original = self._visible[offset] if offset >= 0 else self._initial
        if isinstance(original, SteeringMessage) and (
            original.casefold().split(maxsplit=1)[:1] == text.casefold().split(maxsplit=1)[:1]
        ):
            return SteeringMessage(text)
        # A cached prompt-toolkit Document can still carry a marker from identical recalled text.
        return str(text)

    def append_string(self, string: str) -> None:
        """Keep commands local and record messages under the configured history policy.

        Args:
            string (str): Text accepted by the editor.
        """
        if isinstance(self._backing, DummyHistory):
            return
        value = self.input_value(string)
        if self._backing is not None and (
            isinstance(value, SteeringMessage) or not self._is_command(value.strip())
        ):
            previous = self._backing.get_strings().copy()
            self._backing.append_string(value)
            entries = self._backing.get_strings()
            # A declined submission can match the backend's previous last entry.
            if entries[-1:] != [value] or entries == previous:
                return
        super().append_string(value)

    def accepted_value(self, text: str) -> str:
        """Distinguish a literal submission from an identical command in history.

        Args:
            text (str): Text accepted by prompt-toolkit.

        Returns:
            str: The accepted text with its conversation message marker when applicable.
        """
        value = self.input_value(text)
        entries = self.get_strings()
        if (
            entries
            and entries[-1] == text
            and (isinstance(entries[-1], SteeringMessage) != isinstance(value, SteeringMessage))
        ):
            # Native history coalesces identical text even when the submission has a different role.
            self.append_string(text)
        return value


class ConsoleInteraction(Interaction, AsyncInteractionInput):
    """Interact with a user through a rich, editable process terminal.

    Args:
        console (Console | None): Rich console used for terminal output. Defaults to a new console.
        session (PromptSession[str] | None): Prompt session used for editable user input. Defaults
            to a new session with in-memory input history and limits set by its completer. When a
            conversation sets its editor history, an injected backend records new messages
            according to its policy. Commands stay in the active conversation's editor history.
        choices_session (PromptSession[str] | None): Prompt session used for editable user input
            with selectable choices. Defaults to a new session.
        markdown (bool): Whether to render model output as Markdown.
            Defaults to ``RENDER_MARKDOWN``.
        compact_choices (bool): Whether to show choices on the question line when the terminal
            supports autocomplete and the choices fit. Defaults to ``True``.
    """

    compact_choices: bool
    _console: Console
    _session: PromptSession[str]
    _supplied_history: History | None
    _is_user_command: Callable[[str], bool] | None
    _choices_session: PromptSession[str]
    _markdown: bool
    _stream_kind: Literal["reasoning", "answer"] | None
    _stream: MarkdownStream | None
    _plain_stream_has_output: bool
    _prompt_intro: str | None
    _terminal_output: _TerminalOutput | None
    _activity_output: ContextVar[_TerminalOutput]

    def __init__(
        self,
        *,
        console: Console | None = None,
        session: PromptSession[str] | None = None,
        choices_session: PromptSession[str] | None = None,
        markdown: bool = constants.RENDER_MARKDOWN,
        compact_choices: bool = True,
    ) -> None:
        self.compact_choices = compact_choices
        self._console = console or Console()
        self._session = session or PromptSession()
        if session is None:
            self._session.default_buffer.max_number_of_completions = sys.maxsize
        self._supplied_history = session.default_buffer.history if session is not None else None
        self._is_user_command = None
        self._choices_session = choices_session or PromptSession()
        self._markdown = markdown
        self._stream_kind = None
        self._stream = None
        self._plain_stream_has_output = False
        self._prompt_intro = None
        self._terminal_output = None
        self._activity_output = ContextVar("loop_terminal_activity_output")

    @asynccontextmanager
    async def conversation_context_async(self) -> AsyncGenerator[None]:
        """Route process output through the terminal editor's event loop.

        Yields:
            None: Control while the conversation owns the terminal.
        """
        output = _TerminalOutput(self._session.app.output)
        stream = cast(TextIO, output)
        self._terminal_output = output
        # Workers carrying this conversation context keep its terminal after a workspace switch.
        activity_token = self._activity_output.set(output)
        primary: BaseException | None = None
        try:
            with redirect_stdout(stream), redirect_stderr(stream):
                yield
        except BaseException as error:
            primary = error
            raise
        finally:
            # Consume completions already posted to the owner before closing its display.
            asyncio.get_running_loop().call_soon(output.finish_activity)
            drain = asyncio.create_task(output.drain_async())
            try:
                await asyncio.wait((drain,))
            except asyncio.CancelledError as cancellation:
                await settle_future_async(drain)
                if primary is None:
                    primary = cancellation
                    raise
            finally:
                try:
                    drain.result()
                except (Exception, asyncio.CancelledError) as error:
                    if primary is None:
                        raise
                    if error is not primary:
                        primary.add_note(
                            f"Terminal output also failed with {type(error).__name__}.",
                        )
                finally:
                    self._terminal_output = None
                    self._activity_output.reset(activity_token)

    async def flush_output_async(self) -> None:
        """Wait until earlier conversation output is visible at the terminal."""
        if self._terminal_output is not None:
            await self._terminal_output.drain_async()

    def start_activity(self, *, tool_name: str | None = None) -> ActivityCompletion | None:
        """Schedule a live indicator and print the completion in conversation output.

        Args:
            tool_name (str | None): Registered tool name, or ``None`` for a model request.

        Returns:
            ActivityCompletion | None: Thread-safe callback taking elapsed seconds and a safe
                failure summary (``None`` on success), or ``None`` outside a responsive
                conversation.
        """
        if (output := self._activity_output.get(self._terminal_output)) is None:
            return None
        if tool_name is not None:
            tool_name = render_terminal_text(tool_name).replace("\n", "␊")
        return output.start_activity(tool_name)

    @contextmanager
    def terminal_context(self) -> Generator[None]:
        """Keep activity updates off the screen while another program owns the terminal.

        Yields:
            None: Control during the reserved terminal interaction.
        """
        output = self._terminal_output
        with output.reserve_terminal() if output is not None else nullcontext():
            yield

    def replace_input_history(
        self,
        entries: Sequence[str],
        *,
        is_user_command: Callable[[str], bool] | None = None,
    ) -> None:
        """Start a conversation's input history with its saved user messages.

        Args:
            entries (Sequence[str]): Input history ordered from oldest to newest.
            is_user_command (Callable[[str], bool] | None): Command recognizer for stripped
                conversation input. Defaults to retaining the current recognizer.
        """
        buffer = self._session.default_buffer
        history = _ConversationHistory(buffer, entries, self._supplied_history)
        if is_user_command is not None:
            self._is_user_command = is_user_command
        # PromptSession retains the history separately from its editing buffer.
        self._session.history = history
        buffer.history = history

    @property
    def supports_fresh_host_approval(self) -> bool:
        """Report whether the choice session reads from a terminal input.

        Returns:
            bool: True when the choice session's input descriptor is a terminal.
        """
        try:
            return os.isatty(self._choices_session.input.fileno())
        except AttributeError, OSError, TypeError, ValueError:
            return False

    def current_input(self) -> str:
        """Return the current text in the normal message editor.

        Returns:
            str: Unsubmitted text currently held by the primary prompt buffer.
        """
        buffer = self._session.default_buffer
        history = buffer.history
        text = buffer.text
        return history.input_value(text) if isinstance(history, _ConversationHistory) else text

    def set_current_input(self, value: str) -> None:
        """Replace the text currently held in the normal message editor.

        Args:
            value (str): Text to place in the primary prompt buffer.
        """
        self._session.default_buffer.text = value

    @contextmanager
    def prompt_context(self, intro: str) -> Generator[None]:
        """Keep prompt context with its choices until the terminal takes input.

        Args:
            intro (str): Literal text shown before choices and the question.

        Yields:
            None: Control while the terminal owns this prompt.
        """
        previous = self._prompt_intro
        self._prompt_intro = intro
        try:
            yield
        finally:
            self._prompt_intro = previous

    @contextmanager
    def response_context(self) -> Generator[None]:
        """Present one model response and finalize streamed output.

        Yields:
            None: Control while the response is being presented.
        """
        try:
            yield
        finally:
            self._finish_markdown_stream()

    def _finish_markdown_stream(self) -> None:
        """Commit and clear the active model-output stream."""
        if self._stream is not None:
            self._stream.finish()
        elif self._plain_stream_has_output:
            self._console.print()
        self._stream_kind = None
        self._stream = None
        self._plain_stream_has_output = False

    def _write_markdown_delta(
        self,
        delta: str,
        *,
        kind: Literal["reasoning", "answer"],
    ) -> None:
        """Append stable Markdown blocks without rewriting terminal history."""
        if self._stream is None or self._stream_kind != kind:
            self._finish_markdown_stream()
            if kind == "reasoning":
                self._reasoning_heading()
            else:
                self._answer_heading()
            self._stream_kind = kind
            self._stream = MarkdownStream(
                self._console,
                style="dim" if kind == "reasoning" else "none",
            )
        self._stream.write(delta)

    def _write_plain_delta(self, delta: str, *, kind: Literal["reasoning", "answer"]) -> None:
        """Write a streamed model delta immediately without Markdown parsing."""
        if self._stream_kind != kind:
            self._finish_markdown_stream()
            if kind == "reasoning":
                self._reasoning_heading()
            else:
                self._answer_heading()
            self._stream_kind = kind
        self._console.print(
            delta,
            end="",
            style="dim" if kind == "reasoning" else None,
            markup=False,
        )
        self._plain_stream_has_output |= bool(delta)

    def prompt(
        self,
        message: str | None = None,
        completer: Completer | None = None,
        exit_commands: str | Iterable[str] | None = "q",
        choices: Iterable[str | ChoiceItem] | Mapping[object, str] | None = None,
        index: Iterable[str] | Mapping[object, str] | None = None,
        default: object | None = None,
        secret: bool = False,
    ) -> object | False:
        """Prompt for a non-empty user message or an exit command.

        Choice validation and input interpretation are shared with asynchronous prompts.

        Args:
            message (str | None): Prompt message displayed before reading input.
                Defaults to ``None`` for the default prompt.
            completer (Completer | None): Optional input completer. Defaults to no completion.
            exit_commands (str | Iterable[str] | None): Optional list of exit terms that end the
                prompt. Defaults to ``"q"``.
            choices (Iterable[str | ChoiceItem] | Mapping[object, str] | None): Optional selectable
                values. Mapping keys are returned while their values are displayed and accepted as
                input. One choice is confirmed directly. Multiple choices appear inline or as a
                full list according to terminal support and configuration. Defaults to ``None``.
            index (Iterable[str] | Mapping[object, str] | None): Optional selection indexes to
                display alongside each choice. In an unmasked list, an exact index highlights its
                row in the full menu. Arrow keys move the selection and Enter submits it.
                Defaults to numeric indexes.
            default (object | None): Value returned for empty input, or ``None`` to require
                non-empty input. Defaults to ``None``.
            secret (bool): Disable echo, completion and history. Defaults to ``False``.

        Returns:
            object | False: The selected value or entered message, or ``False`` when the user
            requests to exit.

        Raises:
            ValueError: If ``choices`` or ``index`` are invalid, or choices are used with a custom
                ``completer``.
            termios.error: If isolated input cannot be cleared or terminal echo stays enabled.
        """
        prompt = self._prepare_prompt(
            message,
            completer,
            exit_commands,
            choices,
            index,
            secret=secret,
        )
        if not secret and prompt.choices is not None and len(prompt.choices) == 1:
            choice = prompt.choices[0]
            approved = self.confirm(f"Use '{choice.name}'?", default=False)
            return choice.value if approved else False
        while True:
            with self._prompt_editor(prompt):
                try:
                    text = prompt.session.prompt(
                        prompt.message,
                        completer=prompt.completer,
                        complete_in_thread=True,
                        is_password=secret,
                    )
                except KeyboardInterrupt, EOFError:
                    return False
                accepted, value = self._prompt_value(prompt, text, default)
            if accepted:
                return value
            if secret:
                prompt = replace(prompt, session=self._private_prompt_session(prompt.session))

    async def prompt_async(
        self,
        message: str | None = None,
        completer: Completer | None = None,
        exit_commands: str | Iterable[str] | None = "q",
        choices: Iterable[str | ChoiceItem] | Mapping[object, str] | None = None,
        index: Iterable[str] | Mapping[object, str] | None = None,
        default: object | None = None,
        secret: bool = False,
        initial: str | None = None,
    ) -> object | False:
        """Read a user message without blocking the event loop.

        Preserve synchronous prompt choices, completion, defaults, and exit behavior.
        Task cancellation propagates to the caller. Terminal interruption returns ``False``
        during ordinary input and an empty string during an edit. Background output waits
        until the masked editor closes.

        Args:
            message (str | None): Prompt message displayed before reading input.
                Defaults to ``None`` for the default prompt.
            completer (Completer | None): Optional input completer. Defaults to no completion.
            exit_commands (str | Iterable[str] | None): Optional list of exit terms that end the
                prompt. Defaults to ``"q"``.
            choices (Iterable[str | ChoiceItem] | Mapping[object, str] | None): Optional selectable
                values. Mapping keys are returned while their values are displayed and accepted as
                input. One choice is confirmed directly. Multiple choices appear inline or as a
                full list according to terminal support and configuration. Defaults to ``None``.
            index (Iterable[str] | Mapping[object, str] | None): Optional selection indexes to
                display alongside each choice. In an unmasked list, an exact index highlights its
                row in the full menu. Arrow keys move the selection and Enter submits it.
                Defaults to numeric indexes.
            default (object | None): Value returned for empty input, or ``None`` to require
                non-empty input. Defaults to ``None``.
            secret (bool): Disable echo, completion and history. Defaults to ``False``.
            initial (str | None): Initial editor text. A ``SteeringMessage`` stays literal while
                its leading word stays the same. An ``EditDraft`` enables Ctrl+C to discard
                the draft. Defaults to ``None``.

        Returns:
            object | False: The selected value or entered message, or ``False`` when the user
            requests to exit.

        Raises:
            ValueError: If ``choices`` or ``index`` are invalid, or choices are used with a custom
                ``completer``.
            asyncio.CancelledError: If the input task is cancelled.
            termios.error: If isolated input cannot be cleared or terminal echo stays enabled.
        """
        prompt = self._prepare_prompt(
            message,
            completer,
            exit_commands,
            choices,
            index,
            secret=secret,
        )
        if not secret and prompt.choices is not None and len(prompt.choices) == 1:
            choice = prompt.choices[0]
            approved = await self.confirm_async(f"Use '{choice.name}'?", default=False)
            return choice.value if approved else False
        return await self._prompt_async(prompt, default, secret=secret, initial=initial)

    async def prompt_choice_or_message_async(
        self,
        message: str,
        *,
        choices: Iterable[str | ChoiceItem] | Mapping[object, str],
        index: Iterable[str] | Mapping[object, str] | None = None,
        default: object | None = None,
        initial: str | None = None,
    ) -> object | False:
        """Read an approval choice or a literal message in the same terminal editor.

        Args:
            message (str): Question shown to the user.
            choices (Iterable[str | ChoiceItem] | Mapping[object, str]): Selectable values.
            index (Iterable[str] | Mapping[object, str] | None): Optional selection indexes.
            default (object | None): Empty-input value, or None to require a response.
            initial (str | None): Unsent draft to restore in the editor.

        Returns:
            object | False: An exact choice, a ``SteeringMessage`` containing other nonblank text,
                or ``False`` on exit.

        Raises:
            ValueError: If choices or their selection indexes are invalid.
            asyncio.CancelledError: If the input task is cancelled.
            termios.error: If the terminal input boundary cannot be cleared for isolated input.
        """
        prompt = self._prepare_prompt(
            message,
            None,
            None,
            choices,
            index,
            secret=False,
            allow_message=True,
        )
        return await self._prompt_async(prompt, default, secret=False, initial=initial)

    async def _prompt_async(
        self,
        prompt: ConsolePrompt,
        default: object | None,
        *,
        secret: bool,
        initial: str | None,
    ) -> object | False:
        """Read from the prepared async editor until a submission satisfies the prompt."""
        edit = initial if isinstance(initial, EditDraft) else None
        if edit is not None:
            initial = edit.text
        output = self._terminal_output
        message = (
            partial(output.prompt_message, prompt)
            if output is not None and not prompt.modal
            else prompt.message
        )

        while True:
            if prompt.modal:
                await self.flush_output_async()
            with (
                output.activity_prompt(None if prompt.modal else prompt.session.app)
                if output is not None
                else nullcontext(),
                output.defer_rendering() if secret and output is not None else nullcontext(),
                self._prompt_editor(prompt, initial=initial),
            ):
                try:
                    text = await prompt.session.prompt_async(
                        message,
                        completer=prompt.completer,
                        complete_in_thread=True,
                        is_password=secret,
                        default=initial or "",
                    )
                except (KeyboardInterrupt, EOFError) as error:
                    return (
                        "" if edit is not None and isinstance(error, KeyboardInterrupt) else False
                    )
                accepted, value = self._prompt_value(prompt, text, default)
            if accepted:
                return value
            if secret:
                prompt = replace(prompt, session=self._private_prompt_session(prompt.session))

    def _prepare_prompt(
        self,
        message: str | None,
        completer: Completer | None,
        exit_commands: str | Iterable[str] | None,
        choices: Iterable[str | ChoiceItem] | Mapping[object, str] | None,
        index: Iterable[str] | Mapping[object, str] | None,
        *,
        secret: bool,
        allow_message: bool = False,
    ) -> ConsolePrompt:
        """Validate input choices and prepare their shared terminal presentation."""
        if index is not None and choices is None:
            raise ValueError("index requires choices.")
        normalized_choices = choice_items(choices, index=index) if choices is not None else None
        if isinstance(exit_commands, str):
            exit_commands = (exit_commands,)
        exits = tuple(
            command.strip().casefold() for command in exit_commands or () if command.strip()
        )
        if normalized_choices is not None and {
            choice.index.casefold() for choice in normalized_choices
        } & set(exits):
            raise ValueError("selection indexes cannot conflict with exit commands.")
        intro = self._prompt_intro
        session = (
            self._choices_session
            if normalized_choices is not None or intro is not None
            else self._session
        )
        if normalized_choices is not None and completer is not None:
            raise ValueError("choices cannot be combined with a custom completer.")
        conversation_prompt = message is None and normalized_choices is None and intro is None
        message = "\nYou:" if message is None else str(message).rstrip()
        if intro is not None:
            message = render_terminal_text(message)
        with self._console:
            if intro is not None:
                self.info(render_terminal_text(intro))
            if (
                normalized_choices is not None
                and len(normalized_choices) == 1
                and not allow_message
            ):
                label = render_terminal_text(normalized_choices[0].name)
                self.info(f"\nOnly one choice available: {label}")
                if secret:
                    message = f"Use '{label}'? [y/n] (n):"
            elif normalized_choices is not None:
                displayed_choices = {
                    choice.value: render_terminal_text(choice.label)
                    if intro is not None
                    else choice.label
                    for choice in normalized_choices
                }
                compact_message = None
                if (
                    self.compact_choices
                    and not secret
                    and not isinstance(session.app.output, (PlainTextOutput, DummyOutput))
                    and not is_dumb_terminal()
                ):
                    compact_message = self._compact_choice_prompt(message, normalized_choices)
                if compact_message is not None:
                    message = compact_message
                elif len(normalized_choices) >= constants.COLUMNS_THRESHOLD:
                    self.columns(displayed_choices)
                elif intro is not None:
                    self.info("\n".join(displayed_choices.values()))
                else:
                    self.list(displayed_choices)
                if not secret:
                    completer = _ChoiceCompleter(normalized_choices, displayed_choices)
        secret_question_output = None
        if secret:
            # The limited-terminal fallback writes inserted characters even in password mode.
            # Keep all rendering, completion and clipboard state apart from the shared editor.
            secret_question_output = session.output
            session = self._private_prompt_session(session)
            completer = DummyCompleter()
        return ConsolePrompt(
            session=session,
            secret_question_output=secret_question_output,
            message=f"{message} " if message else "",
            completer=completer,
            choices=normalized_choices,
            exit_commands=exits,
            is_user_command=self._is_user_command if conversation_prompt else None,
            scoped=intro is not None,
            modal=not conversation_prompt or secret,
            allow_message=allow_message,
        )

    @staticmethod
    def _private_prompt_session(session: PromptSession[str]) -> PromptSession[str]:
        """Use a fresh private editor and input parser for one secret attempt."""
        editor_input = session.input
        if isinstance(editor_input, Vt100Input) and not isinstance(editor_input, PipeInput):
            # Pipe inputs own their raw-mode and typeahead behavior. Terminal parsers
            # cannot discard an unfinished paste or partial character by flushing keys.
            editor_input = Vt100Input(editor_input.stdin)
        return PromptSession(
            input=editor_input,
            output=DummyOutput(),
            history=DummyHistory(),
        )

    def _compact_choice_prompt(self, message: str, choices: tuple[ChoiceItem, ...]) -> str | None:
        """Fit full labels, short labels, or shortcuts while leaving room for the cursor."""
        summaries = [", ".join(choice.label for choice in choices)]
        short = [self._short_choice_name(choice.name) for choice in choices]
        if len({name.casefold() for name in short}) == len(choices):
            summaries.append(
                ", ".join(f"{choice.index} {name}" for choice, name in zip(choices, short)),
            )
        if len(choices) >= constants.COLUMNS_THRESHOLD and all(
            choice.index == str(number) for number, choice in enumerate(choices, 1)
        ):
            summaries.append(f"1–{len(choices)}")
        else:
            summaries.append(", ".join(choice.index for choice in choices))
        width = self._console.width
        for summary in summaries:
            summary = render_terminal_text(summary).replace("\n", "␊")
            compact = f"{message} [{summary}]" if message else f"[{summary}]"
            if get_cwidth(compact.rsplit("\n", 1)[-1]) + 1 < width:
                return compact
        return None

    @staticmethod
    def _short_choice_name(name: str) -> str:
        """Use a supplied abbreviation or elide text after the initial whole word."""
        if isinstance(name, ChoiceLabel):
            return name.compact
        words = name.split(maxsplit=1)
        return f"{words[0]}…" if len(words) == 2 else name

    def _prompt_value(
        self,
        prompt: ConsolePrompt,
        text: str,
        default: object | None,
    ) -> tuple[bool, object]:
        """Interpret terminal input and report whether the prompt has been satisfied."""
        if (
            prompt.secret_question_output is not None
            and prompt.choices is not None
            and len(prompt.choices) == 1
        ):
            approved = self._confirmation_value(text, default=False)
            return approved is not None, prompt.choices[0].value if approved else False

        user_input = text.strip()
        if not user_input:
            if default is not None:
                return True, default
            self.warning("Please enter a message!")
            return False, None
        normalized_input = user_input.casefold()
        exit_requested = normalized_input in prompt.exit_commands
        if prompt.choices is None:
            history = prompt.session.default_buffer.history
            if (
                isinstance(history, _ConversationHistory)
                and prompt.is_command(user_input)
                and isinstance(history.accepted_value(text), SteeringMessage)
            ):
                user_input = SteeringMessage(user_input)
        if exit_requested and not isinstance(user_input, SteeringMessage):
            return True, False
        if prompt.choices is not None:
            for choice in prompt.choices:
                if normalized_input in (choice.index.casefold(), choice.name.casefold()):
                    return True, choice.value
            if prompt.allow_message:
                return True, SteeringMessage(text)
            self.warning("Select one of the listed choices by index or value.")
            return False, None
        return True, user_input

    @staticmethod
    @contextmanager
    def _editor_layout(session: PromptSession[str], message: str) -> Generator[None]:
        """Fit the completion menu and erase the editor when input is cancelled."""
        app = session.app
        reserved = session.reserve_space_for_menu
        prefix_rows = message.count("\n")
        erase_when_done = app.erase_when_done

        def layout(app: Application[str]) -> None:
            """Leave room for the prompt and discard a cancelled final frame."""
            available = max(0, app.output.get_size().rows - prefix_rows)
            session.reserve_space_for_menu = min(reserved, available)
            if app.future is not None and app.future.cancelled():
                app.erase_when_done = True

        app.before_render.add_handler(layout)
        try:
            yield
        finally:
            app.before_render.remove_handler(layout)
            app.erase_when_done = erase_when_done
            session.reserve_space_for_menu = reserved

    @classmethod
    @contextmanager
    def _prompt_editor(
        cls,
        prompt: ConsolePrompt,
        *,
        initial: str | None = None,
    ) -> Generator[None]:
        """Scope history, secret display and index highlighting to the active prompt."""
        session = prompt.session
        if (output := prompt.secret_question_output) is not None:
            # Disable terminal echo before inviting input, through the final typeahead flush.
            with session.input.raw_mode(), cls._isolated_editor_input(session) as terminal:
                if terminal is not None and termios.tcgetattr(terminal)[3] & termios.ECHO:
                    raise termios.error("Cannot disable terminal echo for secret input.")
                output.write(prompt.message)
                output.flush()
                try:
                    yield
                finally:
                    session.default_buffer.reset()
                    output.write("\r\n")
                    output.flush()
            return

        buffer = session.default_buffer
        history = buffer.history
        with (
            cls._editor_layout(session, prompt.message),
            cls._isolated_editor_input(session)
            if prompt.scoped or prompt.allow_message
            else nullcontext(),
            prompt.completer.highlight_indexes(session)
            if isinstance(prompt.completer, _ChoiceCompleter)
            else nullcontext(),
        ):
            if not (prompt.allow_message or prompt.scoped and prompt.choices is None):
                if isinstance(history, _ConversationHistory):
                    history.start_prompt(initial, prompt.is_command)
                yield
                return

            session_history = session.history
            session.history = buffer.history = DummyHistory()
            try:
                yield
            finally:
                session.history, buffer.history = session_history, history
                buffer.reset()

    def user(self, message: str) -> None:
        """Write a completed user message to the terminal.

        Args:
            message (str): Complete user message text to write.
        """
        self._console.print("\nYou:", end=" ", style="bold bright_blue", markup=False)
        self._console.print(message, markup=False, highlight=False)

    def _reasoning_heading(self) -> None:
        """Write a reasoning heading to the terminal."""
        self._console.print("\nThinking...\n", style="dim cyan", markup=False)

    def reasoning(self, message: str) -> None:
        """Render completed model reasoning as Markdown in the terminal.

        Args:
            message (str): Complete reasoning text to write.
        """
        self._finish_markdown_stream()
        self._reasoning_heading()
        self._console.print(
            Markdown(message, style="dim") if self._markdown else message,
            markup=False,
        )

    def reasoning_delta(self, delta: str) -> None:
        """Buffer streamed reasoning and append complete Markdown blocks.

        Args:
            delta (str): Incremental reasoning text to write.
        """
        if self._markdown:
            self._write_markdown_delta(delta, kind="reasoning")
        else:
            self._write_plain_delta(delta, kind="reasoning")

    def _answer_heading(self) -> None:
        """Write an answer heading to the terminal."""
        self._console.print("\nAnswer:", style="bold bright_green", markup=False)

    def answer(self, message: str) -> None:
        """Render a completed model answer as Markdown in the terminal.

        Args:
            message (str): Complete answer text to write.
        """
        self._finish_markdown_stream()
        self._answer_heading()
        self._console.print(Markdown(message) if self._markdown else message, markup=False)

    def answer_delta(self, delta: str) -> None:
        """Buffer streamed answers and append complete Markdown blocks.

        Args:
            delta (str): Incremental answer text to write.
        """
        if self._markdown:
            self._write_markdown_delta(delta, kind="answer")
        else:
            self._write_plain_delta(delta, kind="answer")

    def report(self, problem: Problem) -> None:
        """Write a structured problem to the terminal.

        Args:
            problem (Problem): Safe problem to render with a stable reference.
        """
        color = "yellow" if problem.severity == "warning" else "red"
        content = Text(render_terminal_text(problem.detail))
        content.append(f"\n\nReference: {render_terminal_text(problem.instance)}", style="dim")
        if problem.retryable:
            content.append("\nThis operation can be retried.", style="dim")
        self._console.print(
            Panel(content, title=Text(render_terminal_text(problem.title)), border_style=color),
        )

    def error(self, message: str) -> None:
        """Write an error to the terminal.

        Args:
            message (str): Error text to write.
        """
        self._console.print(f"Error: {message}", style="bold red", markup=False)

    def warning(self, message: str) -> None:
        """Write a warning to the terminal.

        Args:
            message (str): Warning text to write.
        """
        self._console.print(f"Warning: {message}", style="bold orange1", markup=False)

    def debug(self, value: Any) -> None:
        """Write diagnostic output to the terminal.

        Args:
            value (Any): Diagnostic value to write.
        """
        self._console.print(f"\n[DEBUG EVENT]: {type(value)}", style="dim blue", markup=False)
        self._console.print(pformat(value), style="dim", markup=False, highlight=False)

    def info(self, message: str | Text | Markdown = "") -> None:
        """Write neutral status information to the terminal.

        Args:
            message (str | Text | Markdown): Literal, styled, or Markdown status text.
                Markdown source is shown as text when Markdown rendering is disabled.
                An empty string writes a blank line.
        """
        if isinstance(message, Markdown) and not self._markdown:
            message = message.markup
        self._console.print(message, markup=False, highlight=False, emoji=False)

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
        """Write mapping fields or object attributes as a table.

        Args:
            items (Iterable[object | Mapping[str, Any]]): Rows whose mappings or attributes
                provide the displayed values. Rich Text cells retain their styling.
            title (str | Text | None): Optional title to write above the table.
            prefix (str): Text to prepend to the first value in each row.
            columns (Iterable[str]): Attribute names to display as columns.
            no_wrap_columns (Iterable[str]): Names of columns to keep on one line when they fit.
            wrap (bool): Whether to wrap long cells. With ``False``, long cells end in an ellipsis.
            max_width (int | None): Maximum table width in characters. Defaults to
                ``TABULAR_MAX_WIDTH``. Pass ``None`` to use the console's available width.
            max_rows (int | None): Maximum number of objects to display. Displays every object
                when unset.

        Raises:
            ValueError: If ``max_width`` is not positive or ``max_rows`` is negative.
        """
        if max_width is not None and max_width < 1:
            raise ValueError("max_width must be positive.")
        if max_rows is not None and max_rows < 0:
            raise ValueError("max_rows cannot be negative.")

        if title:
            self._console.print(title, markup=False, highlight=False)
        column_names = tuple(columns)
        unwrapped = frozenset(no_wrap_columns)
        table = Table(
            *(
                Column(name, no_wrap=name in unwrapped, overflow="ellipsis")
                for name in column_names
            ),
        )
        visible_items = items if max_rows is None else islice(items, max_rows)
        no_wrap = None if wrap else True
        for item in visible_items:
            cells = []
            for index, column in enumerate(column_names):
                value = self._value_for(item, column)
                cell = value.copy() if isinstance(value, Text) else Text(str(value))
                if no_wrap is not None:
                    cell.no_wrap = no_wrap
                if index == 0 and prefix:
                    cell = cell.blank_copy().append(prefix).append_text(cell)
                cells.append(cell)
            table.add_row(*cells)
        self._console.print(Constrain(table, max_width))

    def list(
        self,
        values: Iterable[object] | Mapping[object, str],
        *,
        marker: ListMarker = "plain",
    ) -> None:
        """Write values as a vertical list.

        Args:
            values (Iterable[object] | Mapping[object, str]): Values to display. Mapping values are
                displayed while their keys remain available to callers that also retain the
                mapping.
            marker (ListMarker): Prefix style for each displayed
                value. Defaults to ``"plain"``.
        """
        self._console.print("\n".join(self._marked_values(values, marker)))

    def columns(
        self,
        values: Iterable[object] | Mapping[object, str],
        *,
        marker: ListMarker = "plain",
    ) -> None:
        """Write values in terminal-width-aware columns.

        Args:
            values (Iterable[object] | Mapping[object, str]): Values to display. Mapping values are
                displayed while their keys remain available to callers that also retain the
                mapping.
            marker (ListMarker): Prefix style for each displayed
                value. Defaults to ``"plain"``.
        """
        renderables = [Text(value) for value in self._marked_values(values, marker)]
        self._console.print(
            Columns(renderables, padding=(0, 2), equal=True, expand=True, column_first=True),
        )

    def json(self, value: Any) -> None:
        """Write a structured value as formatted JSON.

        Args:
            value (Any): JSON-compatible value to write.
        """
        self._console.print(JSON.from_data(value))

    def tree(self, entries: Iterable[Mapping[str, str]]) -> None:
        """Write typed path entries as a hierarchical tree.

        Args:
            entries (Iterable[Mapping[str, str]]): Entries containing ``path`` and ``type``
                fields, where type is ``"file"`` or ``"folder"``.
        """
        root = Tree(Text("."), guide_style="dim")
        folders = {(): root}
        entry_types = {tuple(entry["path"].split("/")): entry["type"] for entry in entries}
        paths = set(entry_types)
        paths.update(path[:index] for path in entry_types for index in range(1, len(path)))

        for path in sorted(paths, key=lambda item: (len(item), item)):
            parent = folders[path[:-1]]
            is_folder = entry_types.get(path, "folder") == "folder"
            node = parent.add(Text(path[-1], style="bold blue" if is_folder else None))
            if is_folder:
                folders[path] = node
        self._console.print(root)

    def content(
        self,
        text: str,
        *,
        identifier: str,
        start_line: int | None = None,
    ) -> None:
        """Write syntax-highlighted textual content.

        Args:
            text (str): Textual content to write.
            identifier (str): Source name used to select a syntax lexer.
            start_line (int | None): First source line number, or ``None`` to omit line numbers.
        """
        self._console.print(
            Syntax(
                text,
                Syntax.guess_lexer(identifier, text),
                line_numbers=start_line is not None,
                start_line=start_line or 1,
                word_wrap=True,
            ),
        )

    def tool_call(self, name: str, arguments: str) -> None:
        """Write a model-requested tool call to the terminal.

        Args:
            name (str): Name of the requested tool.
            arguments (str): JSON arguments supplied to the tool.
        """
        display_name = render_terminal_text(name).replace("\n", "␊")
        display_arguments = render_terminal_text(format_tool_call_arguments(arguments)).replace(
            "\n",
            "␊",
        )
        self._console.print(
            f"\n[TOOL CALL]: {display_name}({display_arguments})",
            style="dim magenta",
            markup=False,
            emoji=False,
        )

    def tool_result(
        self,
        result: str,
        presentation: ToolResultPresentationSpec = RAW_TOOL_RESULT_PRESENTATION,
    ) -> None:
        """Write a serialized tool result in a user-readable form.

        Args:
            result (str): Serialized result returned by the tool.
            presentation (ToolResultPresentationSpec): Semantic presentation requested by the
                tool execution. Defaults to generic raw presentation.
        """
        value = json.loads(result)
        if not isinstance(value, dict) or not isinstance(value.get("ok"), bool):
            raise TypeError("Tool result must use the application result envelope.")
        if not value["ok"]:
            self.report(Problem.model_validate(value.get("problem")))
            return
        value = value.get("result")
        selected = self._value_at(value, presentation.value_path)
        if presentation.title:
            self.info(presentation.title)
        if presentation.kind is ToolResultPresentation.TREE and self._is_folder_result(selected):
            self.tree(selected)
            return
        if presentation.kind is ToolResultPresentation.TEXT and self._is_content_result(selected):
            identifier = selected.get("path", selected.get("source"))
            self._display_content_metadata(selected, identifier=identifier)
            return
        if presentation.kind is ToolResultPresentation.TABLE and self._is_table_result(selected):
            if presentation.columns:
                self.table(selected, columns=presentation.columns)
                return
            self.json(selected)
            return
        if presentation.kind is ToolResultPresentation.LIST and self._is_list_result(selected):
            self.list(selected, marker="bullet")
            return
        if presentation.kind is ToolResultPresentation.JSON:
            self.json(selected)
            return
        if isinstance(value, str):
            self.info(value)
        else:
            self.json(value)

    @staticmethod
    def _value_at(value: Any, path: tuple[str, ...]) -> Any:
        """Return the nested mapping value at a presentation path, or the root on mismatch."""
        selected = value
        for key in path:
            if not isinstance(selected, dict) or key not in selected:
                return value
            selected = selected[key]
        return selected

    @staticmethod
    def _is_folder_result(value: Any) -> bool:
        """Return whether a value is a typed folder-entry list."""
        return isinstance(value, list) and all(
            isinstance(entry, dict)
            and isinstance(entry.get("path"), str)
            and entry.get("type") in {"file", "folder"}
            for entry in value
        )

    @staticmethod
    def _is_content_result(value: Any) -> bool:
        """Return whether a value is a local or cached bounded-content envelope."""
        if not isinstance(value, dict):
            return False
        required = {"content", "size_bytes", "start_byte", "end_byte", "truncated"}
        has_identity = isinstance(value.get("path", value.get("source")), str)
        return required <= value.keys() and has_identity and isinstance(value["content"], str)

    @staticmethod
    def _is_table_result(value: Any) -> bool:
        """Return whether a value is a list of string-keyed records."""
        return isinstance(value, list) and all(
            isinstance(item, dict) and all(isinstance(key, str) for key in item) for item in value
        )

    @staticmethod
    def _is_list_result(value: Any) -> bool:
        """Return whether a value is a list of scalar labels."""
        return isinstance(value, list) and all(
            item is None or isinstance(item, (bool, int, float, str)) for item in value
        )

    def _display_content_metadata(self, value: dict[str, Any], *, identifier: str) -> None:
        """Write bounded-content metadata before its separately rendered body."""
        size = value["size_bytes"]
        total = format_bytes(size) if type(size) is int else str(size)
        range_text = f"bytes {value['start_byte']}–{value['end_byte']} · total {total}"
        metadata = Text(identifier, style="bold cyan")
        metadata.append(f" · {range_text}", style="dim")
        if value["truncated"]:
            reason = value.get("truncation_reason", "limit")
            metadata.append(f" · truncated ({reason})", style="yellow")
        if "handle" in value:
            metadata.append(f" · handle {value['handle']}", style="dim")
        self._console.print(metadata)
        self.content(value["content"], identifier=identifier, start_line=value.get("start_line"))

    @staticmethod
    def _value_for(item: object | Mapping[str, Any], column: str) -> Any:
        """Return one table cell value from a mapping row or an object row."""
        return item.get(column, "") if isinstance(item, Mapping) else getattr(item, column, "")

    @staticmethod
    def _marked_values(
        values: Iterable[object] | Mapping[object, str],
        marker: ListMarker,
    ) -> list[str]:
        """Return display values with a requested list marker."""
        if marker not in {"plain", "numbered", "bullet"}:
            raise ValueError("marker must be plain, numbered, or bullet.")
        labels = values.values() if isinstance(values, Mapping) else values
        prefix = "• " if marker == "bullet" else ""
        return [
            f"{index}. {label}" if marker == "numbered" else f"{prefix}{label}"
            for index, label in enumerate(labels, start=1)
        ]

    def run_metrics(self, metrics: RunMetrics) -> None:
        """Write one completed agent run's durable statistics.

        Args:
            metrics (RunMetrics): Complete run statistics and current context occupancy.
        """
        for line in format_run_metrics(metrics, model_label=metrics.model or "?"):
            self._console.print(
                line,
                style="dim cyan",
                markup=False,
                soft_wrap=True,
            )

    def permission(self, prompt: str, decision: str) -> None:
        """Write one originally prompted permission decision.

        Args:
            prompt (str): Exact original prompt or a replay fallback.
            decision (str): Effective decision label.
        """
        self._console.print(
            f"{prompt} [{decision}]",
            style="dim yellow",
            markup=False,
            soft_wrap=True,
        )

    def conversation_ended(self) -> None:
        """Report conversation termination in the terminal."""
        self.info("\nConversation ended.")

    def confirm(self, message: str, *, default: bool = False) -> bool:
        """Ask for a yes-or-no answer and apply an empty-answer default.

        Args:
            message (str): Literal confirmation question to display.
            default (bool): Answer to use when the user enters no response.

        Returns:
            bool: Whether the user approved the operation.
        """
        self._discard_pending_terminal_input()
        prompt = Text(render_terminal_text(message), style="prompt")
        return Confirm.ask(prompt, default=default, console=self._console)

    async def confirm_async(self, message: str, *, default: bool = False) -> bool:
        """Request an explicit yes-or-no answer without blocking the event loop.

        Write any leading context above a single editable question. Clear buffered terminal
        input at the editor boundary. Empty input uses the stated default. Terminal interruption
        or end-of-file declines.

        Args:
            message (str): Literal confirmation question to display.
            default (bool): Answer to use for empty input. Defaults to ``False``.

        Returns:
            bool: Whether the user approved the operation.

        Raises:
            asyncio.CancelledError: If the input task is cancelled.
            termios.error: If the terminal input boundary cannot be cleared.
        """
        session = self._choices_session
        confirmation = Confirm(Text(render_terminal_text(message)), console=self._console)
        context, separator, prompt = confirmation.make_prompt(default).plain.rpartition("\n")
        if separator:
            self.info(context)
        await self.flush_output_async()
        completer = WordCompleter(("yes", "no"), ignore_case=True)
        output = self._terminal_output
        while True:
            try:
                with (
                    output.activity_prompt() if output is not None else nullcontext(),
                    self._editor_layout(session, prompt),
                    self._isolated_editor_input(session),
                ):
                    answer = await session.prompt_async(
                        prompt,
                        completer=completer,
                        complete_in_thread=True,
                        default="",
                    )
            except KeyboardInterrupt, EOFError:
                return False
            approved = self._confirmation_value(answer, default=default)
            if approved is not None:
                return approved
            await self.flush_output_async()

    def _confirmation_value(self, answer: str, *, default: bool) -> bool | None:
        """Interpret a confirmation without repeating the entered text on invalid input."""
        normalized = answer.strip().casefold()
        if not normalized:
            return default
        if normalized in ("y", "yes"):
            return True
        if normalized in ("n", "no"):
            return False
        self._console.print(Confirm.validate_error_message, markup=True)
        return None

    @classmethod
    @contextmanager
    def _isolated_editor_input(cls, session: PromptSession[str]) -> Generator[int | None]:
        """Clear keys around one isolated prompt and yield its terminal descriptor, if any."""
        terminal = cls._discard_editor_typeahead(session)
        try:
            yield terminal
        finally:
            cls._discard_editor_typeahead(session)

    @staticmethod
    def _discard_editor_typeahead(session: PromptSession[str]) -> int | None:
        """Clear buffered keys and return the flushed terminal descriptor, if available."""
        editor_input = session.input
        clear_typeahead(editor_input)
        editor_input.flush_keys()
        try:
            descriptor = editor_input.fileno()
            terminal = os.isatty(descriptor)
        except NotImplementedError, OSError, TypeError, ValueError:
            return None
        if terminal:
            termios.tcflush(descriptor, termios.TCIFLUSH)
            return descriptor
        return None

    @staticmethod
    def _discard_pending_terminal_input() -> None:
        """Discard unread input from an interactive terminal when supported."""
        if not sys.stdin.isatty():
            return
        try:
            termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
        except AttributeError, OSError, ValueError:
            pass
