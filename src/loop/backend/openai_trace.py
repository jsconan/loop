"""Observe OpenAI-compatible generation at the SDK HTTP boundary."""

import json
from collections.abc import AsyncIterator, Awaitable, Generator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from time import perf_counter

import httpx

from ..models import ModelCallMetrics, Usage
from ..utils import load_unique_json
from .trace import GenerationExchange

_EXCHANGE = "loop_benchmark_exchange"


class OpenAIWireTrace:
    """Collect body-only generation exchanges for one disposable case."""

    records: list[dict]
    _compaction: ContextVar[list[dict] | None]
    _replaceable_tail: ContextVar[bool]

    def __init__(self) -> None:
        self.records = []
        self._compaction = ContextVar("openai_compaction_exchanges", default=None)
        self._replaceable_tail = ContextVar("openai_replaceable_tail", default=False)

    def attach(self, client: httpx.AsyncClient) -> None:
        """Register body-only observations on a client owned by the backend.

        Args:
            client (httpx.AsyncClient): Client owned and closed by this trace's backend.
        """
        hooks = client.event_hooks
        for event, callback in (
            ("request", self._request_async),
            ("response", self._response_async),
        ):
            if callback not in hooks[event]:
                hooks[event].append(callback)

    def __len__(self) -> int:
        return len(self.records)

    def exchanges(self) -> tuple[GenerationExchange, ...]:
        """Project the captured OpenAI wire format onto the shared observation API."""
        return tuple(map(_exchange, self.records))

    @contextmanager
    def request_tail(self, replaceable: bool) -> Generator[None]:
        """Identify a request-local last message for this generation's wire observations.

        Args:
            replaceable (bool): Whether the renderer replaces the last application message.

        Yields:
            None: Active scope for the model operation.
        """
        token = self._replaceable_tail.set(replaceable)
        try:
            yield
        finally:
            self._replaceable_tail.reset(token)

    @contextmanager
    def compaction_scope(self) -> Generator[None]:
        """Associate this task's physical requests with the compaction operation.

        Yields:
            None: Scope active through native requests and portable fallback.
        """
        token = self._compaction.set([])
        try:
            yield
        finally:
            self._compaction.reset(token)

    def record_compaction(self, usage: Usage, model: str | None) -> None:
        """Attach the normalized completion to its traced compaction exchange.

        Args:
            usage (Usage): Usage from the completed provider response.
            model (str | None): Model identifier returned by the provider, if available.
        """
        if active := self._compaction.get():
            exchange = active[-1]
            exchange["compaction_metrics"] = ModelCallMetrics(
                model=model,
                duration_seconds=perf_counter() - exchange["started"],
                usage=usage,
            )

    async def _request_async(self, request: httpx.Request) -> None:
        """Record a generation request and associate the exchange through the SDK."""
        if request.method != "POST" or not request.url.path.endswith(
            ("/chat/completions", "/responses", "/responses/compact"),
        ):
            return
        body = await request.aread()
        exchange = {
            "request": json.loads(body),
            "request_bytes": body,
            "response": bytearray(),
            "route": request.url.path,
        }
        if self._replaceable_tail.get():
            history = _history(exchange["request"])
            if history and history[-1].get("role") in ("developer", "system"):
                exchange["replaceable_tail"] = True
        if (active := self._compaction.get()) is not None:
            exchange["compaction"] = True
            exchange["started"] = perf_counter()
            active.append(exchange)
        request.extensions[_EXCHANGE] = exchange
        self.records.append(exchange)

    async def _response_async(self, response: httpx.Response) -> None:
        """Copy the body as it is consumed, including provider streaming and failures."""
        exchange = response.request.extensions.get(_EXCHANGE)
        if exchange is None:
            return
        exchange["status"] = response.status_code
        exchange["content_type"] = response.headers.get("content-type", "")
        if response.is_stream_consumed:
            exchange["response"].extend(response.content)
        else:
            exchange["content_encoding"] = response.headers.get("content-encoding", "identity")
            response.stream = _ObservedStream(response.stream, exchange["response"])

    def save(self, directory: Path) -> None:
        """Write exact request and response bodies with their correlation and status.

        Args:
            directory (Path): Private trial directory created for the export.
        """
        index = []
        for number, record in enumerate(self.records, start=1):
            request_file = f"{number:02}.request.json"
            response_file = f"{number:02}.response"
            (directory / request_file).write_bytes(record["request_bytes"])
            (directory / response_file).write_bytes(record["response"])
            index.append(
                {
                    **{
                        name: value
                        for name, value in record.items()
                        if name
                        not in ("request_bytes", "response", "started", "compaction_metrics")
                    },
                    "request_file": request_file,
                    "response_file": response_file,
                },
            )
        (directory / "wire.json").write_text(json.dumps(index, indent=2), encoding="utf-8")


class _ObservedStream(httpx.AsyncByteStream):
    """Copy wire bytes while leaving decoding and stream lifetime to httpx."""

    _stream: httpx.AsyncByteStream
    _captured: bytearray

    def __init__(self, stream: httpx.AsyncByteStream, captured: bytearray) -> None:
        self._stream = stream
        self._captured = captured

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self._iterate_async()

    async def _iterate_async(self) -> AsyncIterator[bytes]:
        """Pass each chunk on as it is recorded."""
        async for part in self._stream:
            self._captured.extend(part)
            yield part

    def aclose(self) -> Awaitable[None]:
        return self._stream.aclose()


def _events(body: bytes) -> Iterator[dict]:
    """Decode complete SSE data events, joining multiple data lines as specified."""
    lines = []
    for line in body.splitlines():
        if line.startswith(b"data:"):
            lines.append(line[5:].removeprefix(b" "))
        elif not line and lines:
            data = b"\n".join(lines)
            lines.clear()
            if data.startswith(b"[DONE]"):
                return
            yield json.loads(data)


def proposals(record: dict) -> list[tuple[str, dict]]:
    """Recover proposals from OpenAI JSON or SSE before Loop normalizes or rejects them.

    Args:
        record (dict): One exchange observed at the SDK HTTP boundary.

    Returns:
        list[tuple[str, dict]]: Proposed tools and their original arguments in response order.
    """
    return _response_evidence(record)[0]


def _response_evidence(
    record: dict,
    *,
    include_proposals: bool = True,
) -> tuple[list[tuple[str, dict]], str | None, str | None, bool]:
    """Recover proposals, model identity, and explicit error evidence from a wire response."""
    body = httpx.Response(
        200,
        content=bytes(record["response"]),
        headers={"content-encoding": record.get("content_encoding", "identity")},
    ).content
    if record.get("content_type", "").partition(";")[0].strip().lower() == "text/event-stream":
        documents = _events(body)
    else:
        documents = [json.loads(body)] if body else []
    calls = {}
    reported_model = fingerprint = None
    rejected = False
    for doc in documents:
        nested = doc.get("response")
        response = nested if isinstance(nested, dict) else doc
        if (
            doc.get("error")
            or response.get("error")
            or doc.get("type") in ("error", "response.failed")
        ):
            rejected = True
        if isinstance(model := response.get("model"), str) and model:
            reported_model = model
        value = response.get("system_fingerprint") or doc.get("system_fingerprint")
        if isinstance(value, str) and value:
            fingerprint = value
        if not include_proposals:
            continue
        for index, choice in enumerate(doc.get("choices") or ()):
            message = choice.get("delta", choice.get("message", {})) or {}
            for offset, tool in enumerate(message.get("tool_calls", ()) or ()):
                key = (choice.get("index", index), tool.get("index", offset))
                call = calls.setdefault(key, {"name": "", "arguments": ""})
                function = tool.get("function") or {}
                call["name"] += function.get("name") or ""
                call["arguments"] += function.get("arguments") or ""
            if "function_call" in message and message["function_call"] is not None:
                calls[(index, -1)] = {"name": "<legacy function_call>", "arguments": "{}"}
        for offset, item in enumerate(response.get("output", ()) or ()):
            if item.get("type") == "function_call":
                key = (0, offset)
                calls[key] = {"name": item["name"], "arguments": item.get("arguments") or ""}
        item = doc.get("item", {})
        if item.get("type") == "function_call":
            key = (0, doc.get("output_index", 0))
            calls[key] = {"name": item["name"], "arguments": item.get("arguments") or ""}
        event_type = doc.get("type")
        if event_type in (
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
        ):
            key = (0, doc.get("output_index", 0))
            call = calls.setdefault(key, {"name": "", "arguments": ""})
            if event_type == "response.function_call_arguments.delta":
                call["arguments"] += doc["delta"]
            else:
                call.update(name=doc.get("name") or call["name"], arguments=doc["arguments"])
    result = []
    for key in sorted(calls, key=lambda position: (position[0], position[1] < 0, position[1])):
        call = calls[key]
        try:
            args = load_unique_json(
                call["arguments"],
                duplicate_message="Duplicate tool argument.",
            )
        except ValueError, TypeError, RecursionError:
            args = None
        result.append(
            (call["name"], args if isinstance(args, dict) else {"<raw>": call["arguments"]}),
        )
    return result, reported_model, fingerprint, rejected


def _wire_bytes(value: object) -> bytes:
    """Serialize parsed request data without reordering it."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def _history(request: dict) -> list:
    """Represent the two request formats as ordered prompt items for comparison."""
    history = request.get("messages", request.get("input", []))
    if isinstance(history, str):
        return [{"role": "user", "content": history}]
    return history


def prompt_sections(request: dict) -> tuple[bytes, ...]:
    """Project cache-relevant provider fields and history into ordered byte sections.

    Args:
        request (dict): Actual provider-facing generation request.

    Returns:
        tuple[bytes, ...]: Sections for a byte estimate independent of the provider tokenizer.
    """
    keys = (
        "model",
        "instructions",
        "tools",
        "reasoning",
        "reasoning_effort",
        "text",
        "response_format",
        "prompt_cache_key",
        "prompt_cache_retention",
        "previous_response_id",
    )
    fields = [{key: request[key]} for key in keys if key in request]
    return tuple(map(_wire_bytes, [*fields, *_history(request)]))


def _exchange(record: dict) -> GenerationExchange:
    """Normalize physical request structure without reordering fields or history."""
    request = record["request"]
    history = _history(request)
    history_key = "messages" if "messages" in request else "input"
    active = next(
        (
            i
            for i in reversed(range(len(history)))
            if isinstance(history[i], dict) and history[i].get("role") == "user"
        ),
        None,
    )
    succeeded = record.get("status") == 200
    native_compaction = record["route"].endswith("/responses/compact")
    compaction_metrics = record.get("compaction_metrics")
    calls, reported_model, fingerprint, rejected = (
        _response_evidence(record, include_proposals=not native_compaction)
        if succeeded and (not native_compaction or compaction_metrics is not None)
        else ([], None, None, False)
    )
    sections = prompt_sections(request)
    prompt = b"\n".join(sections)
    prefix_bytes_without_tail = (
        len(prompt) - len(sections[-1]) - int(len(sections) > 1)
        if record.get("replaceable_tail")
        else None
    )
    return GenerationExchange(
        route=record["route"],
        model=request.get("model"),
        succeeded=succeeded and not rejected,
        settings=_wire_bytes(
            {
                **request,
                history_key: []
                if isinstance(request.get(history_key), list)
                else request.get(history_key),
            },
        ),
        history=tuple(map(_wire_bytes, history)),
        prompt=prompt,
        active_user=active,
        instructions=_wire_bytes(request.get("instructions")),
        tools=_wire_bytes(request.get("tools")),
        proposals=tuple(calls),
        reported_model=reported_model,
        deployment_fingerprint=fingerprint,
        compaction=record.get("compaction", False),
        compaction_metrics=compaction_metrics,
        prefix_bytes_without_tail=prefix_bytes_without_tail,
    )
