"""Verify the Chat decoder through the OpenAI backend's public generation APIs."""

import asyncio
import json

import httpx
import pytest

from loop.backend import BackendError, BackendResponseError, OpenAIBackend
from loop.models import (
    AnswerDelta,
    ReasoningCompleted,
    ReasoningDelta,
    StructuredOutputFormat,
    StructuredOutputValidationError,
    ToolCallCompleted,
    Usage,
)


def chat_choice(*, delta=None, reason="stop", **extra):
    """Build a Chat wire choice with optional message fragments and a terminal reason."""
    return {"index": 0, "delta": delta or {}, "finish_reason": reason, **extra}


def chat_chunk(*choices, **extra):
    """Build one Chat SSE payload with independently optional usage."""
    return {
        "id": "chatcmpl-fixture",
        "model": "fixture",
        "created": 1,
        "object": "chat.completion.chunk",
        "choices": list(choices),
        **extra,
    }


def chat_sse(*chunks):
    """Build a finite Chat event stream using the SDK's real SSE parser."""
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return httpx.Response(
        200,
        text=body + "data: [DONE]\n\n",
        headers={"content-type": "text/event-stream"},
    )


@pytest.fixture
def serve_chat(monkeypatch):
    """Serve a Chat-only deployment at the HTTP boundary without a listening socket."""

    def configure(response):
        """Create a backend sharing the fixture's response across its SDK clients."""

        def handle(request):
            """Expose the Chat-only contract and no native discovery operations."""
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"object": "list", "data": []})
            if request.url.path in (
                "/v1/responses",
                "/openapi.json",
                "/api/v1/models",
                "/props",
                "/api/ps",
            ):
                return httpx.Response(404, json={"detail": "Not Found"})
            assert request.url.path == "/v1/chat/completions"
            return response

        transport = httpx.MockTransport(handle)
        monkeypatch.setattr(
            "loop.backend.openai.DefaultHttpxClient",
            lambda **options: httpx.Client(transport=transport, **options),
        )
        monkeypatch.setattr(
            "loop.backend.openai.DefaultAsyncHttpxClient",
            lambda **options: httpx.AsyncClient(transport=transport, **options),
        )
        return OpenAIBackend(
            base_url="https://chat.test/v1",
            api_key="fixture",
            default_model="fixture",
        )

    return configure


@pytest.mark.parametrize("with_usage_chunk", [False, True])
def test_chat_stream_keeps_usage_with_provider_timing_extensions(serve_chat, with_usage_chunk):
    """Keep usage from terminal chunks that also carry provider timing extensions."""
    timing = {"predicted_n": 20, "predicted_ms": 400}
    early = chat_chunk(chat_choice(reason=None, delta={"content": "Ready."}))
    finish = chat_chunk(
        chat_choice(),
        **({} if with_usage_chunk else {"timings": timing, "usage": {"completion_tokens": 20}}),
    )
    chunks = [early, finish]
    if with_usage_chunk:
        chunks.append(chat_chunk(timings=timing, usage={"completion_tokens": 20}))
    backend = serve_chat(chat_sse(*chunks))

    completion = list(backend.get_response("Hi", stream=True))[-1]

    assert completion.usage == Usage(output_tokens=20)
    assert "generation_timing" not in completion.model_dump()


@pytest.mark.parametrize(("asynchronous", "answer"), [(False, "Ready."), (True, "")])
def test_chat_stream_pairs_interleaved_fragments_and_terminal_usage(
    serve_chat,
    asynchronous,
    answer,
):
    """Calls are assembled by index and emitted only once a successful terminal arrives."""
    early = chat_choice(reason=None, delta={"reasoning_content": "check", "reasoning": "duplicate"})
    calls = chat_choice(
        reason=None,
        delta={
            "tool_calls": [
                {
                    "index": 1,
                    "id": "two",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{"},
                },
                {
                    "index": 0,
                    "id": "one",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                },
            ],
        },
    )
    final = chat_choice(
        reason="tool_calls",
        delta={
            "content": answer,
            "tool_calls": [{"index": 1, "function": {"arguments": '"x":2}'}}],
        },
    )
    usage = {
        "prompt_tokens": 19,
        "completion_tokens": 4,
        "total_tokens": 23,
        "prompt_tokens_details": {"cached_tokens": 3},
        "completion_tokens_details": {"reasoning_tokens": 2},
    }
    backend = serve_chat(
        chat_sse(
            chat_chunk(early),
            chat_chunk(calls),
            chat_chunk(final),
            chat_chunk(usage=usage),
        ),
    )
    trace = backend.start_generation_trace() if asynchronous else None

    async def stream_async():
        """Collect the stream on the asynchronous SDK client's owning loop."""
        try:
            return [event async for event in backend.get_response_async("Check", stream=True)]
        finally:
            await backend.close_async()

    if asynchronous:
        events = asyncio.run(stream_async())
    else:
        try:
            events = list(backend.get_response("Check", stream=True))
        finally:
            backend.close()

    deltas = [event for event in events if isinstance(event, (ReasoningDelta, AnswerDelta))]
    assert deltas == [ReasoningDelta(text="check"), *([AnswerDelta(text=answer)] if answer else [])]
    calls = [event.call for event in events if isinstance(event, ToolCallCompleted)]
    assert [(call.call_id, json.loads(call.arguments)) for call in calls] == [
        ("one", {}),
        ("two", {"x": 2}),
    ]
    assert events[-1].usage == Usage(
        input_tokens=19,
        output_tokens=4,
        total_tokens=23,
        cached_tokens=3,
        reasoning_tokens=2,
    )
    assert events[-1].model == "fixture"
    assert events[-1].items[-1].metadata.response_id == "chatcmpl-fixture"
    if trace is not None:
        rejected, accepted = trace.exchanges()
        assert not rejected.succeeded
        assert accepted.proposals == (("lookup", {}), ("lookup", {"x": 2}))


@pytest.mark.parametrize(
    ("chunks", "error", "match"),
    [
        ([chat_chunk()], BackendResponseError, "without a supported finish reason"),
        (
            [chat_chunk(chat_choice(reason=None))],
            BackendResponseError,
            "without a supported finish reason",
        ),
        ([chat_chunk(chat_choice(reason="length"))], BackendResponseError, "output token limit"),
        ([chat_chunk(chat_choice(reason="tool_calls"))], BackendResponseError, "no function calls"),
        (
            [chat_chunk(chat_choice()), chat_chunk(chat_choice())],
            BackendResponseError,
            "after its finish",
        ),
        ([chat_chunk(chat_choice(index=1))], BackendResponseError, "unexpected choice index"),
        ([chat_chunk(chat_choice(index=False))], BackendResponseError, "unexpected choice index"),
        (
            [chat_chunk(chat_choice(), chat_choice(index=1))],
            BackendResponseError,
            "exactly one choice",
        ),
        ([chat_chunk(error={"message": "provider failed"})], BackendError, "provider failed"),
        (
            [chat_chunk(chat_choice(delta={"content": 7}))],
            BackendResponseError,
            "invalid text field",
        ),
        (
            [chat_chunk(chat_choice(delta="not an object"))],
            BackendResponseError,
            "received a malformed object",
        ),
        (
            [chat_chunk(chat_choice(delta={"tool_calls": 7}))],
            BackendResponseError,
            "received an invalid function tool call list",
        ),
        (
            [
                chat_chunk(
                    chat_choice(
                        delta={
                            "tool_calls": [
                                {
                                    "index": -1,
                                    "id": "x",
                                    "type": "function",
                                    "function": {"name": "x", "arguments": "{}"},
                                },
                            ],
                        },
                    ),
                ),
            ],
            BackendResponseError,
            "invalid function",
        ),
        (
            [
                chat_chunk(
                    chat_choice(
                        delta={
                            "tool_calls": [
                                {"index": 0, "id": "x", "function": {"name": "x", "arguments": ""}},
                            ],
                        },
                        reason="tool_calls",
                    ),
                ),
            ],
            BackendResponseError,
            "incomplete or duplicate",
        ),
        (
            [
                chat_chunk(
                    chat_choice(
                        delta={
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "x",
                                    "function": {"name": "x", "arguments": "{}"},
                                },
                                {
                                    "index": 1,
                                    "id": "x",
                                    "function": {"name": "x", "arguments": "{}"},
                                },
                            ],
                        },
                        reason="tool_calls",
                    ),
                ),
            ],
            BackendResponseError,
            "incomplete or duplicate",
        ),
        (
            [
                chat_chunk(
                    chat_choice(
                        delta={
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "x",
                                    "function": {"name": "x", "arguments": "{}"},
                                },
                                {"index": 0, "id": "y"},
                            ],
                        },
                        reason="tool_calls",
                    ),
                ),
            ],
            BackendResponseError,
            "changed identity",
        ),
        (
            [
                chat_chunk(
                    chat_choice(
                        delta={
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "x",
                                    "function": {"name": "x", "arguments": "{}"},
                                },
                            ],
                        },
                        reason="content_filter",
                    ),
                ),
            ],
            BackendResponseError,
            "refused response",
        ),
    ],
)
def test_chat_rejects_invalid_terminals_before_exposing_tool_calls(
    serve_chat,
    chunks,
    error,
    match,
):
    """Incomplete, malformed, or failed Chat streams cannot produce executable calls."""
    backend = serve_chat(chat_sse(*chunks))
    seen = []

    try:
        with pytest.raises(error, match=match):
            seen.extend(backend.get_response("Check", stream=True))
    finally:
        backend.close()

    assert not any(isinstance(event, ToolCallCompleted) for event in seen)


@pytest.mark.parametrize("refusal", [False, True])
def test_buffered_chat_applies_loop_schema_validation(serve_chat, refusal):
    """The buffered Chat path preserves typed structured results and provider refusals."""
    choice = {
        "index": 0,
        "finish_reason": "content_filter" if refusal else "stop",
        "message": {"role": "assistant", "reasoning": "checked", "content": '{"ok": true}'},
    }
    data = {"object": "chat.completion", "id": "chat", "model": "fixture", "choices": [choice]}
    backend = serve_chat(httpx.Response(200, json=data))
    contract = StructuredOutputFormat(
        name="status",
        schema={"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
    )
    try:
        if refusal:
            with pytest.raises(StructuredOutputValidationError, match="refusal"):
                list(backend.get_response("Check", output_format=contract))
        else:
            events = list(backend.get_response("Check", output_format=contract))
            assert events[0] == ReasoningCompleted(text="checked")
            assert events[-1].structured_output == {"ok": True}
    finally:
        backend.close()


def test_chat_structured_stream_delivers_tool_calls_with_commentary(serve_chat):
    """Plain commentary before a Chat tool call does not trigger a structured-output retry."""
    comment = "I’ll check."
    call = {"index": 0, "id": "tool", "function": {"name": "lookup", "arguments": "{}"}}
    backend = serve_chat(
        chat_sse(
            chat_chunk(chat_choice(delta={"content": comment}, reason=None)),
            chat_chunk(chat_choice(delta={"tool_calls": [call]}, reason="tool_calls")),
        ),
    )
    contract = StructuredOutputFormat(name="status", schema={"type": "object"})

    try:
        events = list(backend.get_response("Check", stream=True, output_format=contract))
    finally:
        backend.close()

    assert [event.call.name for event in events if isinstance(event, ToolCallCompleted)] == [
        "lookup",
    ]
    assert events[-1].answer == comment
    assert events[-1].structured_output is None
