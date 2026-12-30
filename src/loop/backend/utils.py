"""Project durable conversation data onto the explicit model-visible contract."""

import json
import re
from collections.abc import Iterable

from ..models import (
    CompactionContextItem,
    DeveloperInput,
    Message,
    ModelContextItem,
    Reasoning,
    ReasoningConfiguration,
    Response,
    ToolCall,
    ToolDefinition,
    ToolResult,
)
from ..utils.trial import TRIAL_INPUTS

_NON_DIGIT_BYTES = bytes(value for value in range(256) if value not in b"0123456789")
_NUMERIC_SEPARATOR = re.compile(rb"(?<=[0-9])[ .,:;/_-](?=[0-9])")


def project_context(item: ModelContextItem) -> dict:
    """Select only fields required to continue a conversation.

    Local snapshots, response metadata and artifact storage records are deliberately excluded.
    Provider checkpoint data remains provider-owned; adapters must validate its supported shape.

    Args:
        item (ModelContextItem): Durable conversation item to project.

    Returns:
        dict: Explicit semantic and protocol fields for generation or compaction.

    Raises:
        TypeError: If the item has no declared model-visible representation.
    """
    if isinstance(item, DeveloperInput):
        return {"role": "developer", "content": item.content}
    if isinstance(item, ReasoningConfiguration):
        return {"type": "configuration_update", "reasoning": {"effort": item.effort}}
    if isinstance(item, Message):
        projected = {
            "role": item.role,
            "content": item.content,
            "context": [
                {
                    "kind": ref.kind,
                    "path": ref.path,
                    **({"fragment": ref.fragment} if ref.fragment is not None else {}),
                    "content": ref.content,
                    "size_bytes": ref.size_bytes,
                    "included_bytes": ref.included_bytes,
                    "truncated": ref.truncated,
                    "handle": ref.handle,
                    "next_cursor": ref.next_cursor,
                    "version": ref.version,
                    "media_type": ref.media_type,
                    "payload_start_bytes": ref.payload_start_bytes,
                    "reused": ref.reused,
                    "payload_redacted": ref.payload_redacted,
                    **(
                        {"tail_start_byte": ref.tail_start_byte, "tail_content": ref.tail_content}
                        if ref.tail_start_byte is not None
                        else {}
                    ),
                }
                for ref in item.context
            ],
        }
        if (trial := TRIAL_INPUTS.get()) is not None:
            for reference in projected["context"]:
                trial.project_attachment(reference)
        return projected
    if isinstance(item, Reasoning):
        return {
            "content": item.content,
            "summary": item.summary,
            "encrypted_content": item.encrypted_content,
            "status": item.status,
            "id": item.id,
        }
    if isinstance(item, ToolCall):
        return {
            "call_id": item.call_id,
            "name": item.name,
            "arguments": item.arguments,
            "id": item.id,
        }
    if isinstance(item, ToolResult):
        trial = TRIAL_INPUTS.get()
        return {
            "call_id": item.call_id,
            "output": trial.output(item.output) if trial is not None else item.output,
        }
    if isinstance(item, CompactionContextItem):
        return item.model_dump()
    raise TypeError(f"Unsupported conversation item: {type(item).__name__}")


def project_portable_context(item: ModelContextItem) -> dict | None:
    """Select semantic history safe for provider-independent summarization.

    Args:
        item (ModelContextItem): Durable conversation item to summarize.

    Returns:
        dict | None: Semantic continuation data, or ``None`` for an opaque-only checkpoint.

    Raises:
        TypeError: If the item has no declared model-visible representation.
    """
    if isinstance(item, (DeveloperInput, ReasoningConfiguration)):
        return None
    if isinstance(item, Reasoning):
        return {"content": item.content, "summary": item.summary}
    if isinstance(item, ToolCall):
        return {"call_id": item.call_id, "name": item.name, "arguments": item.arguments}
    if isinstance(item, CompactionContextItem):
        return None
    projected = project_context(item)
    if isinstance(item, Message):
        for reference in projected["context"]:
            if isinstance(reference["content"], bytes):
                reference["content"] = None
    return projected


def estimate_context(
    items: Iterable[ModelContextItem],
    *,
    instructions: str | None = None,
    tools: Iterable[ToolDefinition] = (),
) -> int:
    """Estimate tokens from projected text, media, tool schemas, and item framing.

    Args:
        items (Iterable[ModelContextItem]): Model-visible context items.
        instructions (str | None): Separate leading or trailing developer instructions.
        tools (Iterable[ToolDefinition]): Ordered function definitions.

    Returns:
        int: Request estimate for budgeting, independent of billing.
    """
    tokens = 0
    for item in items:
        projected = project_context(item)
        if isinstance(item, Reasoning):
            projected.pop("encrypted_content")
        if isinstance(item, Message):
            references = projected.pop("context")
            for reference in references:
                content = reference.pop("content")
                tail = reference.pop("tail_content", None)
                if tail is None and (start := reference.get("tail_start_byte")) is not None:
                    tokens += (reference["size_bytes"] - start + 2) // 3
                elif tail:
                    tokens += estimate_text_tokens(tail)
                media_type = reference["media_type"] or ""
                if not reference["reused"] and reference["included_bytes"]:
                    if isinstance(content, bytes) or (
                        not content
                        and media_type.startswith(("application/pdf", "image/", "audio/", "video/"))
                    ):
                        tokens += max(1024, reference["included_bytes"] // 32)
                    else:
                        tokens += (
                            estimate_text_tokens(content)
                            if content
                            else (reference["included_bytes"] + 2) // 3
                        )
                projected.setdefault("references", []).append(reference)
        tokens += _estimate_json(projected) + 8
    return (
        tokens
        + _estimate_json(instructions or "")
        + sum(_estimate_json(tool.model_dump(exclude={"instructions"})) + 8 for tool in tools)
    )


def estimate_response_tokens(response: Response) -> int:
    """Estimate the captured model output without conversation framing or provider metadata.

    Args:
        response (Response): Completed output with normalized answer, reasoning, and tool calls.

    Returns:
        int: Estimated tokens for the available output, excluding opaque provider state.
    """
    answer = (
        "".join(
            item.content
            for item in response.items
            if isinstance(item, Message) and item.role == "assistant"
        )
        or response.answer
    )
    reasoning = (
        "".join(
            item.content or item.summary or ""
            for item in response.items
            if isinstance(item, Reasoning)
        )
        or response.reasoning
    )
    calls = response.tool_calls or tuple(
        item for item in response.items if isinstance(item, ToolCall)
    )
    return (
        estimate_text_tokens(answer)
        + estimate_text_tokens(reasoning)
        + sum(
            estimate_text_tokens(call.name) + estimate_text_tokens(call.arguments) for call in calls
        )
    )


def estimate_text_tokens(content: str) -> int:
    """Estimate the token count of captured text without wire framing.

    Args:
        content (str): Text to estimate.

    Returns:
        int: Estimated text tokens.
    """
    if not content:
        return 0
    payload = content.encode(errors="replace")
    numeric = len(payload.translate(None, _NON_DIGIT_BYTES))
    # A separator between numeric fields can consume its own token just like a digit.
    if numeric:
        numeric += len(_NUMERIC_SEPARATOR.findall(payload))
    return numeric + (len(payload) - numeric + 2) // 3


def _estimate_json(value: object) -> int:
    """Estimate text tokens with extra room for punctuation, markup, and Unicode."""
    return estimate_text_tokens(json.dumps(value, ensure_ascii=False))
