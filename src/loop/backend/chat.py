"""Decode Chat Completions inside the OpenAI backend."""

from collections.abc import Mapping
from dataclasses import dataclass

from pydantic import BaseModel

from ..models import (
    AnswerDelta,
    ReasoningDelta,
    ResponseEvent,
    ToolCall,
    ToolCallArgumentsDelta,
    Usage,
)
from .errors import BackendOutputLimitError, BackendResponseError


@dataclass(slots=True)
class ChatReply:
    """Carry a Chat response through the backend's shared generation pipeline.

    Args:
        value (object): SDK response or stream for the selected request.
        output_limit (int | None): Output cap submitted for that request, if any.
    """

    value: object
    output_limit: int | None


@dataclass(slots=True)
class _Call:
    """Collect one call indexed by the provider's streaming choice."""

    identity: str = ""
    name: str = ""
    arguments: str = ""


class ChatDecoder:
    """Collect a single Chat choice and require a valid terminal state.

    Args:
        stream (bool): Whether the provider emits delta chunks.
    """

    model: str | None
    response_id: str | None
    usage: Usage
    refused: bool
    _stream: bool
    _text: list[str]
    _reasoning: list[str]
    _finish: str | None
    _calls: dict[int, _Call]

    def __init__(self, stream: bool) -> None:
        self.model = None
        self.response_id = None
        self.usage = Usage()
        self.refused = False
        self._stream = stream
        self._text = []
        self._reasoning = []
        self._finish = None
        self._calls = {}

    @property
    def answer(self) -> str:
        """Return the accumulated answer.

        Returns:
            str: Answer text in wire order.
        """
        return "".join(self._text)

    @property
    def reasoning(self) -> str:
        """Return the accumulated provider reasoning.

        Returns:
            str: Reasoning text in wire order.
        """
        return "".join(self._reasoning)

    def feed(self, value: object) -> tuple[ResponseEvent, ...]:
        """Collect one SDK response or stream chunk.

        Args:
            value (object): Provider payload before normalization.

        Returns:
            tuple[ResponseEvent, ...]: Incremental text and tool argument events.

        Raises:
            BackendResponseError: If the provider payload or stream sequence is invalid.
        """
        data = _mapping(value)
        self.response_id = self.response_id or _text(data.get("id")) or None
        self.model = self.model or _text(data.get("model")) or None
        if data.get("usage") is not None:
            self.usage = _usage(_mapping(data["usage"]))
        choices = data.get("choices")
        if choices == [] and self._stream:
            return ()
        if not isinstance(choices, list) or len(choices) != 1:
            raise _invalid("expected exactly one choice")
        if self._finish is not None:
            raise _invalid("received a choice after its finish reason")
        choice = _mapping(choices[0])
        if _nonnegative_int(choice.get("index")) != 0:
            raise _invalid("received an unexpected choice index")
        message = _mapping(choice.get("delta" if self._stream else "message"))
        calls = message.get("tool_calls")
        if calls is not None and not isinstance(calls, list):
            raise _invalid("received an invalid function tool call list")
        reason = _text(message.get("reasoning_content") or message.get("reasoning"))
        answer = _text(message.get("content"))
        self._reasoning.append(reason)
        self._text.append(answer)
        self.refused |= bool(message.get("refusal"))
        self._finish = _text(choice.get("finish_reason")) or None
        events = []
        if self._stream and reason:
            events.append(ReasoningDelta(text=reason))
        if self._stream and answer:
            events.append(AnswerDelta(text=answer))
        for index, part in enumerate(calls or ()):
            if delta := self._add_call(_mapping(part), index):
                events.append(delta)
        return tuple(events)

    def _add_call(self, part: Mapping, index: int) -> ToolCallArgumentsDelta | None:
        """Append argument fragments without accepting a change of identity."""
        index = part.get("index") if self._stream else index
        if _nonnegative_int(index) is None or part.get("type") not in (None, "function"):
            raise _invalid("received an invalid function tool call")
        call = self._calls.setdefault(index, _Call())
        identity = _text(part.get("id"))
        if identity and call.identity and identity != call.identity:
            raise _invalid("a tool call changed identity")
        call.identity = identity or call.identity
        function = _mapping(part["function"]) if part.get("function") is not None else {}
        call.name += _text(function.get("name"))
        arguments = _text(function.get("arguments"))
        call.arguments += arguments
        if self._stream and arguments:
            return ToolCallArgumentsDelta(item_id=str(index), text=arguments)
        return None

    def finish(self, *, output_limit: int | None = None) -> tuple[ToolCall, ...]:
        """Check the terminal and return fully assembled typed calls.

        Args:
            output_limit (int | None): Submitted cap to verify against terminal usage, if any.

        Returns:
            tuple[ToolCall, ...]: Terminal function requests in provider order.

        Raises:
            BackendResponseError: If the generation is incomplete or invalid.
        """
        if self._finish == "length":
            error = BackendOutputLimitError(
                "Chat Completions reached the output token limit.",
                provider="openai",
                operation="create_response",
                request_id=self.response_id,
                details={
                    "terminal_state": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                },
            )
            if (
                not self.refused
                and output_limit is not None
                and self.usage.output_tokens == output_limit
            ):
                error.output_limit = output_limit
            raise error
        if self._finish == "content_filter":
            self.refused = True
        elif self._finish not in ("stop", "tool_calls"):
            raise _invalid("ended without a supported finish reason")
        if self._calls and self.refused:
            raise _invalid("received tool calls in a refused response")
        if self._finish == "tool_calls" and not self._calls:
            raise _invalid("ended with no function calls")
        calls = []
        identities = set()
        for _, call in sorted(self._calls.items()):
            if (
                not call.identity
                or not call.name
                or not call.arguments
                or call.identity in identities
            ):
                raise _invalid("ended with an incomplete or duplicate function call")
            identities.add(call.identity)
            calls.append(ToolCall(call_id=call.identity, name=call.name, arguments=call.arguments))
        return tuple(calls)


def _invalid(reason: str) -> BackendResponseError:
    """Describe a malformed or unterminated Chat response."""
    return BackendResponseError(
        f"Chat Completions {reason}.",
        provider="openai",
        operation="stream_response",
        details={"terminal_state": "invalid"},
    )


def _mapping(value: object) -> Mapping:
    """Require a provider object at structural positions."""
    if isinstance(value, (BaseModel, Mapping)):
        return dict(value)
    raise _invalid("received a malformed object")


def _text(value: object) -> str:
    """Read nullable string fields without coercing structural values."""
    if value is not None and not isinstance(value, str):
        raise _invalid("received an invalid text field")
    return value or ""


def _usage(data: Mapping) -> Usage:
    """Read optional Chat usage details without synthesizing absent counts."""
    prompt = _mapping(data.get("prompt_tokens_details") or {})
    completion = _mapping(data.get("completion_tokens_details") or {})
    return Usage(
        input_tokens=_nonnegative_int(data.get("prompt_tokens")),
        output_tokens=_nonnegative_int(data.get("completion_tokens")),
        total_tokens=_nonnegative_int(data.get("total_tokens")),
        cached_tokens=_nonnegative_int(prompt.get("cached_tokens")),
        reasoning_tokens=_nonnegative_int(completion.get("reasoning_tokens")),
    )


def _nonnegative_int(value: object) -> int | None:
    """Return a nonnegative wire integer, excluding booleans."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None
