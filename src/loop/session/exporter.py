"""Export session transcripts and portable archives."""

from __future__ import annotations

import json
import os
import re
import tempfile
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Literal
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from markdown_it import MarkdownIt

from ..interaction import format_model_call_metrics, format_run_metrics, format_usage_summary
from ..models import Message, ModelCallMetrics, Reasoning, ResponseMetadata, ToolCall, ToolResult
from ..utils import as_utc, content_digest, format_duration, is_sqlite_storage_path, utc_now
from ..workspace import Workspace
from .models import (
    CompactionEvent,
    ConversationItemEvent,
    InteractionRequestedEvent,
    InteractionSettledEvent,
    ModelRequestCompletedEvent,
    PermissionEvent,
    ReferenceArtifact,
    RunCompletedEvent,
    RunStartedEvent,
    SessionWorkspaceMismatchError,
    ToolExecutionCompletedEvent,
    TurnRecalledEvent,
    UnsupportedConversationItemError,
)
from .session import Session
from .store import SessionStore
from .usage import summarize_usage, unrecorded_model_calls

SessionExportFormat = Literal["markdown", "archive"]
_MARKDOWN = MarkdownIt("commonmark")


@dataclass(frozen=True, slots=True)
class _ResponseBoundary:
    """Identify where a model response ended in the durable transcript."""

    slot: int
    metadata: ResponseMetadata | None


def export_session(
    session: Session,
    store: SessionStore,
    destination: Path | str,
    *,
    workspace: Workspace | None = None,
    format: SessionExportFormat = "markdown",
    overwrite: bool = False,
) -> None:
    """Write a Markdown transcript with request statistics or a self-contained archive.

    Args:
        session (Session): Session to export.
        store (SessionStore): Store used to read persisted reference artifacts.
        destination (Path | str): File entry to create or replace, under its resolved parent.
        workspace (Workspace | None): Current identity and canonical root of the owning workspace.
        format (SessionExportFormat): Export representation. Defaults to ``"markdown"``.
        overwrite (bool): Whether to replace an existing destination. Defaults to ``False``.

    Raises:
        FileExistsError: If the destination exists and replacement was not authorized.
        OSError: If the destination cannot be written.
        SessionWorkspaceMismatchError: If a supplied workspace does not own the session.
        UnsupportedConversationItemError: If the session contains an unsupported item type.
        ValueError: If the format, session artifacts, or destination is invalid, or the destination
            refers to the session database or its sidecars.
    """
    if format not in {"markdown", "archive"}:
        raise ValueError(f"Unsupported session export format: {format!r}.")
    if workspace is not None and session.workspace_id not in {None, workspace.id}:
        raise SessionWorkspaceMismatchError(
            f"Workspace '{workspace.id}' does not own session '{session.id}'.",
        )

    target = Path(destination).expanduser()
    target = target.parent.resolve() / target.name
    store_path = getattr(store, "path", None)
    if store_path is not None and is_sqlite_storage_path(target, Path(store_path).expanduser()):
        raise ValueError("Export destination must not be the session database or its sidecars.")
    if target.is_dir(follow_symlinks=False):
        raise ValueError("Export destination must be a file.")
    if not overwrite and target.exists(follow_symlinks=False):
        raise FileExistsError(f"Export destination already exists: {target}")

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".loop-export-", dir=target.parent) as directory:
        temporary_path = Path(directory) / "export.tmp"
        temporary_path.touch(mode=0o600)
        os.chmod(temporary_path, 0o600)
        metadata = _export_metadata(session, workspace)
        if format == "markdown":
            temporary_path.write_text(
                _render_markdown(session, metadata),
                encoding="utf-8",
                errors="backslashreplace",
            )
        else:
            _write_archive(temporary_path, session, store, metadata)
        with temporary_path.open("rb+") as completed_file:
            completed_file.flush()
            os.fsync(completed_file.fileno())
        if overwrite:
            os.replace(temporary_path, target)
        else:
            os.link(temporary_path, target)


def _export_metadata(session: Session, workspace: Workspace | None) -> dict[str, str]:
    """Collect known session and workspace metadata for both export formats."""
    metadata = {"session_id": session.id, "exported_at": utc_now().isoformat()}
    if workspace is not None:
        metadata["workspace_path"] = str(workspace.root)
        if workspace.name is not None:
            metadata["workspace_name"] = workspace.name
    for key, timestamp in (("created_at", session.created_at), ("updated_at", session.updated_at)):
        if timestamp is not None:
            metadata[key] = as_utc(timestamp).isoformat()
    if session.model:
        metadata["model"] = session.model
    preference = session.model_preference
    if preference is not None:
        metadata["preferred_model"] = preference.model
        metadata["reasoning_effort"] = preference.reasoning_effort or "default"
    return metadata


def _render_markdown(session: Session, metadata: dict[str, str]) -> str:
    """Render reasoning and safe decisions without exposing encrypted provider state."""
    title = (session.name or "Untitled session").replace("\r", " ").replace("\n", " ")
    lines = [
        f"# {title}",
        "",
        f"- Session ID: {_inline_code(metadata['session_id'])}",
        f"- Model: {_inline_code(metadata.get('model', 'unknown'))}",
    ]
    if "preferred_model" in metadata:
        lines.append(
            f"- Preferred model: {_inline_code(metadata['preferred_model'])}"
            f" · Reasoning: {_inline_code(metadata['reasoning_effort'])}",
        )
    lines.extend(
        f"- {label}: {_inline_code(metadata[key])}"
        for key, label in (("workspace_name", "Workspace"), ("workspace_path", "Workspace path"))
        if key in metadata
    )
    lines.extend(
        f"- {label}: {metadata[key]}"
        for key, label in (
            ("created_at", "Created at"),
            ("updated_at", "Last updated at"),
            ("exported_at", "Exported at"),
        )
        if key in metadata
    )
    lines.append("")
    lines.extend(("## Session usage", ""))
    lines.extend(
        f"- {line}"
        for line in format_usage_summary(
            summarize_usage((session,)),
            model_label=_inline_code(session.model) if session.model else "?",
            context_tokens=session.context_tokens,
            context_window=session.context_window,
        )
    )
    lines.append("")
    item_events = {
        event.item_index: index
        for index, event in enumerate(session.events)
        if isinstance(event, ConversationItemEvent)
    }
    item_slots, resolved_calls = _unplaced_item_slots(session, item_events)
    placed_requests, unplaced_requests = _legacy_requests(session, item_events, item_slots)
    unpresented = defaultdict(list)
    for item_index, slot in sorted(item_slots.items()):
        unpresented[slot].append(item_index)
    interactions: dict[str, InteractionRequestedEvent] = {}
    for index, event in enumerate(chain(session.events, (None,))):
        for metrics in placed_requests.get(index, ()):
            _append_model_request(lines, metrics)
        for item_index in unpresented.get(index, ()):
            _append_item(
                lines,
                session.messages[item_index],
                pending=item_index not in resolved_calls,
            )
        if isinstance(event, ConversationItemEvent):
            _append_item(lines, session.messages[event.item_index])
        elif isinstance(event, CompactionEvent):
            lines.extend(("## Context compacted", "", "The active context was compacted.", ""))
        elif isinstance(event, TurnRecalledEvent):
            lines.extend(("## User message recalled", ""))
        elif isinstance(event, PermissionEvent):
            decision = event.result.decision.value
            if event.result.approval_choice is not None:
                decision += f" ({event.result.approval_choice.value})"
            lines.extend(
                (
                    "### Permission decision",
                    "",
                    f"Policy: {event.result.policy.decision.value}",
                    f"Outcome: {decision}",
                    f"Source: {event.result.source}",
                    "Reason:",
                    "",
                    _code_block(event.result.reason),
                    "",
                ),
            )
        elif isinstance(event, InteractionRequestedEvent):
            interactions[event.request_id] = event
            if event.kind != "terminal":
                lines.extend(
                    (
                        "### Interactive request",
                        "",
                        f"Request ID: {_inline_code(event.request_id)}",
                    ),
                )
                if event.operation_id:
                    lines.append(f"Operation ID: {_inline_code(event.operation_id)}")
                if event.question is not None:
                    lines.extend(("Question:", "", _code_block(event.question)))
                else:
                    lines.append("Question: not recorded")
                lines.append("")
        elif isinstance(event, InteractionSettledEvent):
            requested = interactions.get(event.request_id)
            if requested is None or requested.kind != "terminal":
                lines.extend(
                    (
                        "### Interactive response",
                        "",
                        f"Request ID: {_inline_code(event.request_id)}",
                        f"Outcome: {event.outcome}",
                    ),
                )
                if requested is not None and event.created_at >= requested.created_at:
                    seconds = (event.created_at - requested.created_at).total_seconds()
                    lines.append(f"Interactive wait: {format_duration(seconds, decimals=3)}")
                if event.selection is not None:
                    lines.extend(("Selected:", "", _code_block(event.selection)))
                elif event.outcome == "answered":
                    lines.append("Selection: not recorded")
                lines.append("")
        elif isinstance(event, ModelRequestCompletedEvent):
            _append_model_request(lines, event.metrics)
        elif isinstance(event, ToolExecutionCompletedEvent):
            outcome = "succeeded" if event.succeeded else "failed"
            lines.append(
                f"- Tool execution {_inline_code(event.call_id)}: "
                f"{format_duration(event.duration_seconds, decimals=3)} · {outcome}",
            )
            lines.append("")
        elif isinstance(event, RunCompletedEvent):
            lines.extend(("### Run completed", "", f"- Stop reason: {event.stop_reason}"))
            lines.extend(
                f"- {line}"
                for line in format_run_metrics(
                    event.metrics,
                    model_label=_inline_code(event.metrics.model) if event.metrics.model else "?",
                )
            )
            lines.append("")
            for metrics in unplaced_requests.get(index, ()):
                _append_model_request(
                    lines,
                    metrics,
                    heading="#### Model request (position unavailable)",
                )

    return "\n".join(lines).rstrip("\n") + "\n"


def _unplaced_item_slots(
    session: Session,
    item_events: dict[int, int],
) -> tuple[dict[int, int], dict[int, int]]:
    """Place unpresented calls before their results or the next known history boundary."""
    if len(item_events) == len(session.messages):
        return {}, {}
    results = session.tool_result_indices()
    summaries = {}
    for index, event in enumerate(session.events):
        if isinstance(event, RunCompletedEvent):
            summaries.setdefault(event.metrics.item_count, index)
    slots = {}
    following = len(session.events)
    for item_index in range(len(session.messages) - 1, -1, -1):
        following = min(following, summaries.get(item_index + 1, following))
        if item_index in item_events:
            following = item_events[item_index]
        else:
            slots[item_index] = item_events.get(results.get(item_index), following)
    return slots, results


def _legacy_requests(
    session: Session,
    item_events: dict[int, int],
    item_slots: dict[int, int],
) -> tuple[dict[int, list[ModelCallMetrics]], dict[int, list[ModelCallMetrics]]]:
    """Project saved summary measurements into the response boundaries of their own run."""
    placed = defaultdict(list)
    unplaced = defaultdict(list)
    boundaries = None
    run_start = 0
    recorded = []
    for index, event in enumerate(session.events):
        if isinstance(event, RunStartedEvent):
            run_start = index + 1
            recorded.clear()
        elif isinstance(event, ModelRequestCompletedEvent):
            recorded.append(event.metrics)
        elif isinstance(event, RunCompletedEvent):
            legacy = unrecorded_model_calls(recorded, event.metrics.model_calls)
            if legacy:
                if boundaries is None:
                    boundaries = _response_boundaries(session, item_events, item_slots)
                start = bisect_left(boundaries, run_start, key=lambda boundary: boundary.slot)
                end = bisect_right(boundaries, index, key=lambda boundary: boundary.slot)
                matches = _match_legacy_requests(legacy, boundaries[start:end])
                for ordinal, metrics in enumerate(legacy):
                    boundary = matches.get(ordinal)
                    if boundary is None:
                        unplaced[index].append(metrics)
                    else:
                        placed[boundary.slot].append(metrics)
            run_start = index + 1
            recorded.clear()
    return placed, unplaced


def _response_boundaries(
    session: Session,
    item_events: dict[int, int],
    item_slots: dict[int, int],
) -> list[_ResponseBoundary]:
    """Anchor responses after their text or at the first tool event for tool-only output."""
    boundaries = []
    positions = item_events | item_slots
    for group in _response_item_groups(session):
        text_events = [
            item_events[index]
            for index in group
            if index in item_events and not isinstance(session.messages[index], ToolCall)
        ]
        if text_events:
            slot = max(text_events) + 1
        else:
            # A later canonical item can precede dispatch or settlement of the tools.
            following = positions.get(group[-1] + 1, len(session.events))
            slot = min(following, *(positions[index] for index in group))
        metadata = next(
            (
                session.messages[index].metadata
                for index in group
                if session.messages[index].metadata
            ),
            None,
        )
        boundaries.append(_ResponseBoundary(slot, metadata))
    return sorted(boundaries, key=lambda boundary: boundary.slot)


def _response_item_groups(session: Session) -> Iterator[list[int]]:
    """Recover canonical response groups using dispatch positions and provider response IDs."""
    starts = {dispatch.position for dispatch in session.dispatches}
    starts.update(
        event.metrics.item_count for event in session.events if isinstance(event, RunCompletedEvent)
    )
    group = []
    response_id = None
    for index, item in enumerate(session.messages):
        generated = isinstance(item, (Reasoning, ToolCall)) or (
            isinstance(item, Message) and item.role == "assistant"
        )
        item_id = item.metadata.response_id if generated and item.metadata is not None else None
        if group and (
            not generated
            or index in starts
            or (response_id is not None and item_id is not None and item_id != response_id)
        ):
            yield group
            group = []
            response_id = None
        if generated:
            group.append(index)
            if item_id is not None:
                response_id = item_id
    if group:
        yield group


def _match_legacy_requests(
    calls: list[ModelCallMetrics],
    boundaries: list[_ResponseBoundary],
) -> dict[int, _ResponseBoundary]:
    """Use ordered response boundaries, falling back to unique reported usage on ambiguity."""
    reported = [call.usage.model_dump_json() for call in calls]
    observed = [
        boundary.metadata.usage.model_dump_json()
        if boundary.metadata is not None and boundary.metadata.usage is not None
        else "{}"
        for boundary in boundaries
    ]
    if len(calls) == len(boundaries) and all(
        expected == actual or "{}" in (expected, actual)
        for expected, actual in zip(reported, observed, strict=True)
    ):
        return dict(enumerate(boundaries))

    reported_counts = Counter(reported)
    observed_counts = Counter(observed)
    unique = {
        usage: boundary
        for usage, boundary in zip(observed, boundaries, strict=True)
        if usage != "{}" and observed_counts[usage] == 1
    }
    matches = {
        index: unique[usage]
        for index, usage in enumerate(reported)
        if reported_counts[usage] == 1 and usage in unique
    }
    slots = [boundary.slot for boundary in matches.values()]
    return matches if slots == sorted(slots) else {}


def _append_model_request(
    lines: list[str],
    metrics: ModelCallMetrics,
    *,
    heading: str = "### Model request",
) -> None:
    """Append statistics for one generation request."""
    label = _inline_code(metrics.model) if metrics.model else "?"
    lines.extend((heading, ""))
    lines.extend(f"- {line}" for line in format_model_call_metrics(metrics, model_label=label))
    lines.append("")


def _append_item(
    lines: list[str],
    item: object,
    *,
    pending: bool = False,
) -> None:
    """Append one conversation item to a Markdown transcript."""
    if isinstance(item, Message):
        role = "User" if item.role == "user" else "Assistant"
        lines.extend((f"## {role}", ""))
        if text := _compact_markdown(item.content):
            lines.extend((text, ""))
    elif isinstance(item, Reasoning):
        text = _compact_markdown(item.summary or item.content)
        if text:
            heading = "Reasoning summary" if item.summary else "Reasoning"
            lines.extend((f"### {heading}", "", text, ""))
    elif isinstance(item, ToolCall):
        heading = "Pending tool call" if pending else "Tool call"
        lines.extend(
            (
                f"### {heading}: {_inline_code(item.name)}",
                "",
                f"Call ID: {_inline_code(item.call_id)}",
                "",
                "Arguments:",
                "",
                _code_block(item.arguments, "json"),
                "",
            ),
        )
    elif isinstance(item, ToolResult):
        output = item.output
        language = "text"
        try:
            output = json.dumps(json.loads(output), ensure_ascii=False, indent=2)
        except json.JSONDecodeError:
            pass
        else:
            language = "json"
        lines.extend(
            (
                f"### Tool result: {_inline_code(item.call_id)}",
                "",
                _code_block(output, language),
                "",
            ),
        )
    else:
        raise UnsupportedConversationItemError(
            f"Unsupported conversation item type: {type(item).__name__}.",
        )


def _compact_markdown(text: str) -> str:
    """Keep single prose separators and preserve literal Markdown blocks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    literal_lines = {
        line
        for token in _MARKDOWN.parse(text)
        if token.type in {"fence", "code_block", "html_block"} and token.map is not None
        for line in range(*token.map)
    }
    lines = []
    pending_blank = False
    for index, line in enumerate(text.split("\n")):
        if line.strip(" \t") or index in literal_lines:
            if pending_blank and lines:
                lines.append("")
            lines.append(line)
            pending_blank = False
        else:
            pending_blank = True
    return "\n".join(lines)


def _inline_code(value: str) -> str:
    """Render an identifier faithfully, using labelled JSON for nonprintable characters."""
    encoded = not value or any(not character.isprintable() for character in value)
    if encoded:
        value = json.dumps(value, ensure_ascii=True)
    fence = "`" * (max((len(match) for match in re.findall(r"`+", value)), default=0) + 1)
    padding = (
        " "
        if value.startswith("`")
        or value.endswith("`")
        or (value.startswith(" ") and value.endswith(" ") and value.strip(" "))
        else ""
    )
    label = "JSON " if encoded else ""
    return f"{label}{fence}{padding}{value}{padding}{fence}"


def _code_block(value: str, language: str = "text") -> str:
    """Fence arbitrary text without allowing embedded backticks to close the block."""
    fence = "```"
    while fence in value:
        fence += "`"
    separator = "" if not value or value.endswith(("\n", "\r")) else "\n"
    return f"{fence}{language}\n{value}{separator}{fence}"


def _write_archive(
    path: Path,
    session: Session,
    store: SessionStore,
    metadata: dict[str, str],
) -> None:
    """Write versioned session data and all referenced immutable artifacts to a ZIP file."""
    snapshot = session.persistence_snapshot()
    artifacts = _collect_artifacts(session, snapshot.reference_artifacts, store)
    artifact_entries = [
        {
            "digest": digest,
            "path": f"artifacts/sha256/{digest.removeprefix('sha256:')}",
            "size_bytes": len(content),
        }
        for digest, content in sorted(artifacts.items())
    ]
    manifest = {
        "format": "loop-session-archive",
        "format_version": 1,
        **metadata,
        "session_file": "session.json",
        "usage": summarize_usage((session,)).model_dump(mode="json", exclude={"model_calls"}),
        "artifacts": artifact_entries,
    }
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(
            "manifest.json",
            (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode(
                "utf-8",
                errors="backslashreplace",
            ),
        )
        archive.writestr("session.json", snapshot.payload)
        for entry in artifact_entries:
            archive.writestr(
                entry["path"],
                artifacts[entry["digest"]],
                compress_type=ZIP_STORED,
            )


def _collect_artifacts(
    session: Session,
    transient_artifacts: tuple[ReferenceArtifact, ...],
    store: SessionStore,
) -> dict[str, bytes]:
    """Load and verify every immutable content reference used by the session."""
    transient = {artifact.digest: artifact.content for artifact in transient_artifacts}
    artifacts = {}
    for item in session.messages:
        if not isinstance(item, Message):
            continue
        for reference in item.context:
            if reference.version is None:
                raise ValueError(f"Referenced snapshot '{reference.path}' has incomplete identity.")
            content = transient.get(reference.version)
            if content is None and reference.size_bytes == 0:
                content = b""
            elif content is None:
                content = store.load_reference(reference.version)
            if content is None:
                raise ValueError(f"Referenced snapshot '{reference.path}' is unavailable.")
            if (
                not isinstance(content, bytes)
                or content_digest(content) != reference.version
                or len(content) != reference.size_bytes
            ):
                raise ValueError(f"Referenced snapshot '{reference.path}' failed integrity check.")
            artifacts[reference.version] = content
    return artifacts
