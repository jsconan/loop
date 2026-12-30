"""Bind model requests to visible retained output."""

import json
from collections.abc import Sequence
from typing import Literal

from ..instructions import SKILL_ACTION_DEFERRED
from ..models import (
    Message,
    ModelContextItem,
    Response,
    RetainedOutputTarget,
    ToolCall,
    ToolResult,
)
from ..utils import load_unique_json, validate_content_handle
from ..utils.trial import TRIAL_INPUTS

_SEARCH_TOOL = "search_retained_output"
_HANDLE_TOOLS = frozenset(
    {
        _SEARCH_TOOL,
        "read_cached_content",
        "poll_command_job",
        "read_command_output",
        "cancel_command_job",
        "control_command_terminal",
    },
)
type RetainedSearchPhase = Literal[
    "preview",
    "middle_context",
    "closing_line",
    "closing_context",
    "matches",
]


def _latest_result(
    context: Sequence[ModelContextItem],
    skill_tools: frozenset[str],
) -> tuple[int, ToolResult, bool] | None:
    """Locate task evidence and account for replies and intervening skill activation."""
    seen_user = False
    answered = False
    activated = False
    for index in range(len(context) - 1, -1, -1):
        item = context[index]
        if isinstance(item, Message):
            if item.role == "user" and seen_user:
                break
            seen_user |= item.role == "user"
            answered |= item.role == "assistant" and (seen_user or not activated)
        elif isinstance(item, ToolResult):
            if (
                skill_tools
                and not seen_user
                and not answered
                and _activation_step(
                    context,
                    index,
                    item,
                    skill_tools,
                    activated=activated,
                )
            ):
                activated = True
                continue
            return index, item, answered
    return None


def _result_call(
    context: Sequence[ModelContextItem],
    index: int,
    result: ToolResult,
) -> tuple[int, ToolCall] | None:
    """Find the nearest recorded call for a result."""
    for position in range(index - 1, -1, -1):
        call = context[position]
        if isinstance(call, ToolCall) and call.call_id == result.call_id:
            return position, call
    return None


def _activation_step(
    context: Sequence[ModelContextItem],
    index: int,
    item: ToolResult,
    skill_tools: frozenset[str],
    *,
    activated: bool,
) -> bool:
    """Recognize a loaded skill receipt or work deferred in its activation batch."""
    payload = _object(item.output)
    if payload is None:
        return False
    if activated and payload.get("ok") is False:
        problem = payload.get("problem")
        return isinstance(problem, dict) and problem.get("code") == SKILL_ACTION_DEFERRED
    result = payload.get("result")
    return (
        payload.get("ok") is True
        and isinstance(result, dict)
        and result.get("status") == "activated"
        and result.get("instructions_in_context") is True
        and (source := _result_call(context, index, item)) is not None
        and source[1].name in skill_tools
    )


def retained_search_evidence(
    context: Sequence[ModelContextItem],
    skill_tools: frozenset[str],
) -> tuple[RetainedSearchPhase, tuple[str, ...]] | None:
    """Recognize the evidence available for an unanswered retained-output offer.

    Args:
        context (Sequence[ModelContextItem]): History available to the current request.
        skill_tools (frozenset[str]): Registered skill activation names.

    Returns:
        tuple[RetainedSearchPhase, tuple[str, ...]] | None: Visible evidence state and
            stream names with the relevant excerpts or matches, or None without a current offer.
    """
    latest = _latest_result(context, skill_tools)
    if latest is None or latest[2] or (payload := _offer_payload(latest[1].output)) is None:
        return None
    source = _result_call(context, latest[0], latest[1])
    if source and source[1].name == _SEARCH_TOOL:
        matching = tuple(
            name
            for name in ("stdout", "stderr")
            if isinstance(stream := payload.get(name), dict) and stream.get("matches")
        )
        return "matches", matching
    sampled = tuple(
        name
        for name in ("stdout", "stderr")
        if isinstance(stream := payload.get(name), dict) and stream.get("middle_excerpts")
    )
    closing = payload.get("distinct_closing_line")
    if isinstance(closing, dict):
        if closing.get("preceding_line") or closing.get("middle_excerpt"):
            return "closing_context", ()
        channel = closing.get("stream")
        if channel in sampled:
            return "middle_context", (channel,)
        return "closing_line", ()
    return ("middle_context" if sampled else "preview"), sampled


def retained_search_references(
    context: Sequence[ModelContextItem],
    *,
    skill_tools: frozenset[str] = frozenset(),
) -> dict[str | None, RetainedOutputTarget]:
    """Bind searches to recent output and keep repeat searches within their reply.

    Args:
        context (Sequence[ModelContextItem]): Policy-prepared history used to build the request.
        skill_tools (frozenset[str]): Registered skill activation tool names.

    Returns:
        dict[str | None, RetainedOutputTarget]: Search references and their exact targets for this
            request only. None selects the default artifact or group of offered streams. A
            lookup that returns evidence keeps a named result selector for another query.
    """
    latest = _latest_result(context, skill_tools)
    if latest is None:
        return {}
    index, result, answered = latest
    if (payload := _offer_payload(result.output)) is None:
        return {}
    source = None
    completed_lookup = False
    if answered:
        source = _result_call(context, index, result)
        if source is None:
            return {}
        completed_lookup = "new_query" in payload or source[1].name == _SEARCH_TOOL
    references: dict[str | None, RetainedOutputTarget]
    searches = payload.get("output_search")
    if isinstance(searches, dict):
        if "streams" in searches:
            target = _group_target(payload, searches)
            if target is None:
                return {}
            reference = searches["arguments"].get("handle")
            if reference == "result":
                source = source or _result_call(context, index, result)
                if source is None or source[1].name != _SEARCH_TOOL:
                    return {}
                arguments = _object(dispatch_tool_arguments(source[1]))
                if arguments is None or arguments.get("handle") != target:
                    return {}
            references = {reference: target}
        else:
            references = _offer_bindings(searches, payload)
    else:
        references = _offer_bindings({"result": payload["new_query"]}, payload)
    if completed_lookup and (target := references.pop(None, None)) is not None:
        references["result"] = target
    return references


def _offer_payload(output: str) -> dict | None:
    """Unwrap only the first unambiguous search offer in a recorded result."""
    payload = _object(output)
    while isinstance(payload, dict):
        if isinstance(payload.get("output_search"), dict) or "new_query" in payload:
            return payload
        payload = payload.get("result") or payload.get("problem") or payload.get("metadata")
    return None


def _object(serialized: str) -> dict | None:
    """Read an unambiguous JSON object from the recorded exchange."""
    try:
        value = load_unique_json(serialized, duplicate_message="Ambiguous tool data.")
    except ValueError, RecursionError:
        return None
    return value if isinstance(value, dict) else None


def _group_target(result: dict, offer: dict) -> RetainedOutputTarget | None:
    """Get both exact artifacts from a visible combined search offer."""
    if offer.get("streams") not in (["stdout", "stderr"], ["stderr", "stdout"]):
        return None
    if offer.get("arguments") not in ({"query": None}, {"handle": "result", "query": None}):
        return None
    targets = {}
    for stream in offer["streams"]:
        if (handle := _offered_handle(offer, result.get(stream))) is None:
            return None
        targets[stream] = handle
    return targets


def _offer_bindings(offers: dict, result: dict) -> dict[str | None, RetainedOutputTarget]:
    """Bind named offers, allowing a default only when explicitly offered without ambiguity."""
    references: dict[str | None, RetainedOutputTarget] = {}
    for reference in ("stdout", "stderr", "result"):
        offer = offers.get(reference)
        if not isinstance(offer, dict):
            continue
        arguments = offer.get("arguments")
        if not isinstance(arguments, dict) or (
            "handle" not in arguments and set(arguments) != {"query"}
        ):
            continue
        selector = arguments.get("handle")
        if selector != reference and (selector is not None or len(offers) != 1):
            continue
        preview = result if reference == "result" else result.get(reference)
        if (handle := _offered_handle(offer, preview)) is not None:
            references[reference] = handle
            if selector is None:
                references[None] = handle
    if set(references) == {"stdout", "stderr"}:
        references[None] = dict(references)
    return references


def _offered_handle(offer: dict, preview: object) -> str | None:
    """Accept a search only with the same result's visible artifact metadata."""
    if offer.get("name") != _SEARCH_TOOL or not isinstance(preview, dict):
        return None
    handle = preview.get("handle")
    if not isinstance(handle, str) or offer.get("artifact_handle", handle) != handle:
        return None
    try:
        validate_content_handle(handle)
    except ValueError:
        return None
    return handle


def bind_retained_searches(
    response: Response,
    references: dict[str | None, RetainedOutputTarget],
) -> Response:
    """Record exact targets before retaining or dispatching a model reply.

    Args:
        response (Response): Collected model reply.
        references (dict[str | None, RetainedOutputTarget]): Targets offered in the prepared input.

    Returns:
        Response: Reply with exact dispatch targets stored separately from model arguments.
    """
    if not references:
        return response
    calls = tuple(_bind_call(call, references) for call in response.tool_calls)
    if all(bound is original for bound, original in zip(calls, response.tool_calls)):
        return response
    return response.model_copy(
        update={
            "tool_calls": calls,
            "items": tuple(
                _bind_call(item, references) if isinstance(item, ToolCall) else item
                for item in response.items
            ),
        },
    )


def _bind_call(call: ToolCall, references: dict[str | None, RetainedOutputTarget]) -> ToolCall:
    """Bind only a reference-only search and leave explicit handles for normal validation."""
    if call.name != _SEARCH_TOOL:
        return call
    arguments = _object(call.arguments)
    if arguments is None:
        return call
    reference = arguments.get("handle")
    if reference is not None and not isinstance(reference, str):
        return call
    if (handle := references.get(reference)) is None:
        return call
    return call.model_copy(update={"retained_output_target": handle})


def dispatch_tool_arguments(call: ToolCall) -> str:
    """Resolve bound targets and trial references before registry validation.

    Args:
        call (ToolCall): Original tool proposal and any bound retained-output target.

    Returns:
        str: Dispatch arguments with the original proposal preserved on the call.
    """
    if call.name == _SEARCH_TOOL and call.retained_output_target is not None:
        arguments = _object(call.arguments)
        if arguments is not None:
            return json.dumps({**arguments, "handle": call.retained_output_target})
    if (
        (trial := TRIAL_INPUTS.get()) is not None
        and call.name in _HANDLE_TOOLS
        and (arguments := _object(call.arguments))
    ):
        resolved = dict(arguments)
        for key in ("handle", "cursor", "stdout_cursor", "stderr_cursor"):
            if isinstance(value := arguments.get(key), str):
                resolved[key] = trial.resolve(value)
        if resolved != arguments:
            return json.dumps(resolved)
    return call.arguments
