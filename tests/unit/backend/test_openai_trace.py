"""Verify benchmark capture and proposal extraction at the provider HTTP boundary."""

import asyncio
import gzip
import json

import httpx
import pytest
from openai import DefaultAsyncHttpxClient

from loop.backend.openai_trace import OpenAIWireTrace, proposals


def test_wire_capture_observes_request_and_stream_without_headers(tmp_path):
    """Repeated registration keeps one copy of the exact HTTP bodies without credentials."""
    body = gzip.compress(
        b'data: {"item":\ndata: {"type":"function_call","name":"read","arguments":"{}"}}\n\n'
        b": keepalive\n\n"
        b'data: {"response":{"model":"demo-revision","system_fingerprint":"build-5"}}\n\n',
    )
    seen = []

    class Stream(httpx.AsyncByteStream):
        """Serve the compressed generation as streamed transport bytes."""

        async def __aiter__(self):
            yield body

    async def transport(request):
        """Record the submitted body and serve an irrelevant catalog or model result."""
        seen.append(await request.aread())
        if request.method == "GET":
            return httpx.Response(200, json={"data": []})
        return httpx.Response(
            200,
            stream=Stream(),
            headers={"content-type": "text/event-stream", "content-encoding": "gzip"},
        )

    trace = OpenAIWireTrace()

    async def exercise():
        """Consume the exact decoded response through the SDK client."""
        async with DefaultAsyncHttpxClient(transport=httpx.MockTransport(transport)) as client:
            trace.attach(client)
            trace.attach(client)
            await client.get("https://provider.test/v1/models")
            async with client.stream(
                "POST",
                "https://provider.test/v1/responses?private=excluded",
                headers={"Authorization": "Bearer secret"},
                json={
                    "model": "demo",
                    "input": [{"role": "user", "content": "question"}],
                    "instructions": "guide",
                    "tools": [],
                },
            ) as response:
                return await response.aread()

    decoded = asyncio.run(exercise())
    trace.save(tmp_path)

    assert decoded.startswith(b"data:")
    assert len(trace) == 1
    [exchange] = trace.exchanges()
    assert exchange.active_user == 0 and exchange.succeeded
    assert exchange.proposals == (("read", {}),)
    assert exchange.model == "demo"
    assert exchange.reported_model == "demo-revision"
    assert exchange.deployment_fingerprint == "build-5"
    assert exchange.tools == b"[]" and b"guide" in exchange.prompt
    assert proposals(trace.records[0]) == [("read", {})]
    [record] = json.loads((tmp_path / "wire.json").read_bytes())
    assert record["route"] == "/v1/responses"
    assert record["content_encoding"] == "gzip"
    assert (tmp_path / record["request_file"]).read_bytes() == seen[1]
    assert (tmp_path / record["response_file"]).read_bytes() == body
    assert "secret" not in json.dumps(record) and "excluded" not in json.dumps(record)


def test_wire_capture_observes_buffered_body_and_failed_transport():
    """Preloaded bodies and attempted requests without a response stay distinguishable."""

    async def transport(request):
        """Return one buffered response and reject one generation."""
        if request.url.path.endswith("/responses"):
            raise httpx.ConnectError("unavailable")
        return httpx.Response(200, json={"choices": []})

    trace = OpenAIWireTrace()

    async def exercise():
        """Submit both requests through the configured client."""
        async with DefaultAsyncHttpxClient(transport=httpx.MockTransport(transport)) as client:
            trace.attach(client)
            await client.post("https://provider.test/chat/completions", json={"messages": []})
            with pytest.raises(httpx.ConnectError, match="unavailable"):
                await client.post("https://provider.test/responses", json={"input": "text"})

    asyncio.run(exercise())

    assert trace.records[0]["response"] == b'{"choices":[]}'
    assert "status" not in trace.records[1]
    [before, failed] = trace.exchanges()
    assert before.active_user is None
    assert failed.active_user == 0 and not failed.succeeded
    assert failed.proposals == ()
    assert failed.settings != before.settings


def test_wire_capture_excludes_only_an_application_message_in_an_active_scope():
    """Never drop an ordinary history item or let the request-local marker escape its scope."""
    trace = OpenAIWireTrace()

    async def transport(_request):
        """Serve the same buffered response to each request."""
        return httpx.Response(200, json={"choices": []})

    async def exercise():
        """Submit histories with and without a final application message."""
        url = "https://provider.test/chat/completions"
        user = {"role": "user", "content": "Question"}
        guidance = {"role": "system", "content": "Guide"}
        async with DefaultAsyncHttpxClient(transport=httpx.MockTransport(transport)) as client:
            trace.attach(client)
            with trace.request_tail(True):
                for history in ([], [user], [user, guidance]):
                    await client.post(url, json={"messages": history})
            await client.post(url, json={"messages": [user, guidance]})

    asyncio.run(exercise())

    empty, ordinary, scoped, outside = trace.exchanges()
    assert empty.prefix_bytes_without_tail is ordinary.prefix_bytes_without_tail is None
    assert scoped.prefix_bytes_without_tail == len(ordinary.prompt)
    assert outside.prefix_bytes_without_tail is None


def test_chat_stream_proposals_include_fragmented_malformed_and_legacy_calls():
    """Streaming pieces and invalid arguments still count as raw model proposals."""
    frames = [
        {
            "choices": [
                {"index": 0, "delta": {"tool_calls": [{"index": 0, "function": None}]}},
            ],
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"name": "find_", "arguments": '{"query"'}},
                            {"index": 1, "function": {"name": "malformed"}},
                        ],
                        "function_call": {"name": "old"},
                    },
                },
            ],
        },
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"function": {"name": "text", "arguments": ': "term"}'}},
                            {"function": {"arguments": "oops"}},
                        ],
                    },
                },
                {"message": None},
            ],
        },
    ]
    content = b"\n\n".join(b"data: " + json.dumps(frame).encode() for frame in frames)
    response = {"response": content + b"\n\ndata: [DONE]\n\n", "content_type": "text/event-stream"}

    result = proposals(response)

    assert result == [
        ("find_text", {"query": "term"}),
        ("malformed", {"<raw>": "oops"}),
        ("<legacy function_call>", {}),
    ]


@pytest.mark.parametrize(
    "trailing",
    [
        b'data: {"item":',
        b'data: {"item":{"type":"function_call","name":"extra","arguments":"{}"}}',
        (
            b"data: [DONE]\n\n"
            b'data: {"item":{"type":"function_call","name":"extra","arguments":"{}"}}\n\n'
        ),
    ],
)
def test_stream_proposals_require_a_complete_event_before_the_terminal_marker(trailing):
    """Keep delivered proposals when the captured bytes end outside a valid SSE event."""
    valid = b'data: {"item":{"type":"function_call","name":"read","arguments":"{}"}}\n\n'
    response = {"response": valid + trailing, "content_type": "text/event-stream"}

    assert proposals(response) == [("read", {})]


def test_responses_stream_proposals_preserve_completed_output_once():
    """A completed response supersedes its earlier pieces and preserves every call."""
    call = {"type": "function_call", "name": "search", "arguments": '{"query":"term"}'}
    frames = [
        {
            "type": "response.output_item.added",
            "output_index": 1,
            "item": {**call, "arguments": ""},
        },
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 1,
            "delta": '{"query":"term"}',
        },
        {
            "type": "response.completed",
            "response": {
                "output": [
                    {"type": "reasoning"},
                    call,
                    {**call, "name": "other", "arguments": "null"},
                ],
            },
        },
    ]
    raw = b"".join(b"data: " + json.dumps(frame).encode() + b"\n\n" for frame in frames)

    result = proposals({"response": raw, "content_type": "text/event-stream"})

    assert result == [("search", {"query": "term"}), ("other", {"<raw>": "null"})]
    assert proposals({"response": b""}) == []


@pytest.mark.parametrize("content_type", ["text/event-stream", "Text/Event-Stream; charset=utf-8"])
def test_responses_stream_records_finalized_arguments_even_without_a_completed_output(content_type):
    """Keep proposals that the provider finalized before the response could complete."""
    frames = [
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 0,
            "delta": '{"query":',
        },
        {
            "type": "response.function_call_arguments.done",
            "output_index": 0,
            "name": "search",
            "arguments": '{"query":"term"}',
        },
        {
            "type": "response.function_call_arguments.done",
            "output_index": 1,
            "name": "search",
            "arguments": '{"query":"first","query":"second"}',
        },
    ]
    raw = b"".join(b"data: " + json.dumps(frame).encode() + b"\n\n" for frame in frames)

    result = proposals({"response": raw, "content_type": content_type})

    assert result == [
        ("search", {"query": "term"}),
        ("search", {"<raw>": '{"query":"first","query":"second"}'}),
    ]
