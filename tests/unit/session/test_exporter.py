"""Verify session transcript and archive exports."""

import json
import os
import stat
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
from markdown_it import MarkdownIt

from loop import (
    Action,
    Agent,
    ApprovalChoice,
    CompactionEvent,
    ContextReference,
    ConversationItemEvent,
    Decision,
    FileTarget,
    InstructionsManager,
    InteractionRequestedEvent,
    InteractionSettledEvent,
    MemorySessionStore,
    Message,
    ModelCallMetrics,
    ModelRequestCompletedEvent,
    Operation,
    PermissionEvent,
    PolicyDecision,
    Reasoning,
    Response,
    ResponseMetadata,
    ResponseMetrics,
    RunCompletedEvent,
    RunMetrics,
    RunStartedEvent,
    Session,
    TokenTiming,
    ToolCall,
    ToolExecutionCompletedEvent,
    ToolExecutionStartedEvent,
    ToolResult,
    Usage,
    export_session,
)
from loop.models import ModelPreference, ReasoningConfiguration, RequestedGenerationSettings
from loop.permissions import AuthorizationResult
from loop.session import (
    ModelDispatch,
    ModelWindow,
    SessionStore,
    SessionWorkspaceMismatchError,
    UnsupportedConversationItemError,
    WindowSettings,
)
from loop.session import exporter as exporter_module
from loop.session.models import SessionPersistenceSnapshot
from loop.utils import content_digest, content_identity, encode_content_cursor
from loop.workspace import Workspace


def _context_reference(content: bytes) -> ContextReference:
    """Build a complete immutable file reference for one session message."""
    handle, digest = content_identity(content)
    text = content.decode("utf-8")
    return ContextReference(
        kind="file",
        path="inputs/source.txt",
        content=text,
        size_bytes=len(content),
        included_bytes=len(content),
        truncated=False,
        handle=handle,
        version=digest,
        media_type="text/plain",
    )


def _permission_event(approval: ApprovalChoice | None = None) -> PermissionEvent:
    """Build one prompted permission event for transcript output."""
    operation = Operation(
        tool_id="read",
        action=Action.FILESYSTEM_READ,
        target=FileTarget(path="$WORKSPACE_ROOT/source.txt"),
    )
    return PermissionEvent(
        id=f"permission-event-{approval or 'none'}",
        created_at=datetime(2026, 8, 20, tzinfo=UTC),
        result=AuthorizationResult(
            operations=(operation,),
            policy=PolicyDecision(
                decision=Decision.ASK,
                reason="approval required",
                sources=("default:filesystem.read",),
            ),
            decision=Decision.ALLOW,
            prompted=True,
            prompt="Private prompt details",
            reason="allowed",
            source="user",
            approval_choice=approval,
        ),
    )


def _external_reference_session(content: bytes) -> Session:
    """Return a session whose serialized reference content must come from its store."""
    session = Session(
        messages=[
            Message(role="user", content="Inspect this.", context=(_context_reference(content),)),
        ],
    )
    return Session.deserialize(session.serialize())


def test_markdown_and_archive_export_the_saved_model_and_reasoning(tmp_path):
    """The exported preference identifies the next model alongside historical requests."""
    preference = ModelPreference(model="next-model")
    session = Session(model="used-model", model_preference=preference)
    markdown = tmp_path / "session.md"
    archive_path = tmp_path / "session.zip"
    store = MemorySessionStore()

    export_session(session, store, markdown)
    export_session(session, store, archive_path, format="archive")

    rendered = markdown.read_text(encoding="utf-8")
    assert "- Model: `used-model`" in rendered
    assert "- Preferred model: `next-model` · Reasoning: `default`" in rendered
    with ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["preferred_model"] == "next-model"
        assert manifest["reasoning_effort"] == "default"
        assert (
            Session.deserialize(archive.read("session.json").decode()).model_preference
            == preference
        )


def test_markdown_export_keeps_the_recall_marker_without_the_recalled_turn(tmp_path):
    """A rewind remains visible in the transcript without its removed prompt and response."""
    session = Session(
        messages=[
            Message(role="user", content="Earlier prompt"),
            Message(role="user", content="Discarded prompt"),
            Message(role="assistant", content="Discarded answer"),
        ],
    )
    event_id, _ = session.latest_user_message
    assert session.rewind_user_message(message_event_id=event_id) == "Discarded prompt"
    target = tmp_path / "recall.md"

    export_session(session, MemorySessionStore(), target)

    transcript = target.read_text()
    assert "Earlier prompt" in transcript
    assert "## User message recalled" in transcript
    assert "Discarded" not in transcript


def test_markdown_export_renders_timeline_and_omits_private_payloads(tmp_path):
    """Markdown prefers reasoning summaries and omits captured context and approval prompts."""
    session = Session(
        name="Transcript\nTitle",
        name_source="user",
        model="served-model",
        messages=[
            Message(
                role="user",
                content="Question",
                context=(_context_reference(b"captured file secret"),),
            ),
            Reasoning(content="private reasoning content", summary="Visible summary"),
            Message(role="assistant", content="Answer"),
            ToolCall(call_id="call-1", name="search", arguments='{"q":"```"}'),
            ToolResult(call_id="call-1", output="result ``` with details"),
        ],
    )
    item_events = {
        event.item_index: event
        for event in session.events
        if isinstance(event, ConversationItemEvent)
    }
    session.events = [
        item_events[0],
        CompactionEvent(
            id="compaction-event",
            created_at=datetime(2026, 8, 20, tzinfo=UTC),
            compaction_index=0,
        ),
        item_events[1],
        _permission_event(ApprovalChoice.SESSION),
        _permission_event(),
        item_events[2],
        item_events[3],
        ToolExecutionStartedEvent(
            id="tool-start",
            created_at=datetime(2026, 8, 20, tzinfo=UTC),
            call_id="call-1",
        ),
        ToolExecutionCompletedEvent(
            id="tool-end",
            created_at=datetime(2026, 8, 20, tzinfo=UTC),
            call_id="call-1",
            succeeded=True,
            duration_seconds=0.1,
        ),
        item_events[4],
        RunCompletedEvent(
            id="run-event",
            created_at=datetime(2026, 8, 20, tzinfo=UTC),
            stop_reason="completed",
            started_at=datetime(2026, 8, 20, tzinfo=UTC),
            metrics=RunMetrics(
                active_duration_seconds=1,
                model_duration_seconds=1,
                tool_duration_seconds=0,
                model_calls=(ModelCallMetrics(model="legacy-model", duration_seconds=1),),
                message_count=2,
                item_count=5,
            ),
        ),
    ]
    target = tmp_path / "transcript.md"

    export_session(session, MemorySessionStore(), target)

    transcript = target.read_text(encoding="utf-8")
    assert transcript.startswith("# Transcript Title\n")
    assert "## User\n\nQuestion" in transcript
    assert "## Assistant\n\nAnswer" in transcript
    assert "Visible summary" in transcript
    assert "### Reasoning summary\n\nVisible summary\n" in transcript
    assert "private reasoning content" not in transcript
    assert "captured file secret" not in transcript
    assert "Private prompt details" not in transcript
    assert "Outcome: allow (session)" in transcript
    assert "Outcome: allow\n" in transcript
    assert "Context compacted" in transcript
    assert "Stop reason: completed" in transcript
    assert "- Model: `legacy-model`" in transcript
    assert "- Time: Request 1.000s" in transcript
    assert "- Run: 1 model call" in transcript
    assert "- Time: Measured 1.00s" in transcript
    assert "- Tool execution `call-1`: 0.100s · succeeded" in transcript
    assert '````json\n{"q":"```"}\n````' in transcript
    assert "````text\nresult ``` with details\n````" in transcript
    assert transcript.index("## User") < transcript.index("Context compacted")
    assert transcript.index("Context compacted") < transcript.index("Visible summary")
    assert transcript.index("Visible summary") < transcript.index("Outcome: allow (session)")
    assert transcript.index("Outcome: allow (session)") < transcript.index("## Assistant")
    assert transcript.index("### Tool result") < transcript.index("Run completed")


@pytest.mark.parametrize("provider_metadata", [False, True])
def test_export_interleaves_legacy_request_metrics_with_assistant_and_tool_events(
    tmp_path,
    provider_metadata,
):
    """Run-summary metrics follow their response and precede tools from the same request."""
    when = datetime(2026, 8, 20, tzinfo=UTC)
    session = Session(messages=[Message(role="user", content="Run the three tools.")])
    session.events.append(
        RunStartedEvent(id="start", created_at=when, run_id="run", started_at=when),
    )
    metrics = tuple(
        ModelCallMetrics(duration_seconds=seconds, usage=Usage(total_tokens=count))
        for seconds, count in [(1, 100), (2, 200), (3, 300)]
    )

    def record_response(index, *items):
        """Preserve only the response content and metadata available in older sessions."""
        usage = metrics[index].usage
        metadata = ResponseMetadata(response_id=f"response-{index}", usage=usage)
        if provider_metadata:
            items = tuple(item.model_copy(update={"metadata": metadata}) for item in items)
        session.add_message(Response(answer="", reasoning="", items=items, usage=usage))

    def record_tool(call_id, *, permission=None):
        """Place a tool and its outcome at their actual execution positions."""
        session.add_tool_call_event(call_id)
        if permission is not None:
            session.events.append(permission)
        session.add_message(ToolResult(call_id=call_id, output=f"Result from {call_id}"))

    record_response(
        0,
        Reasoning(content="First reasoning."),
        ToolCall(call_id="first", name="tool_a", arguments="{}"),
        ToolCall(call_id="second", name="tool_b", arguments="{}"),
        Message(role="assistant", content="First assistant text."),
    )
    record_tool("first", permission=_permission_event(ApprovalChoice.ONCE))
    record_tool("second")
    record_response(1, ToolCall(call_id="third", name="tool_c", arguments="{}"))
    record_tool("third", permission=_permission_event(ApprovalChoice.SESSION))
    record_response(2, Message(role="assistant", content="Final answer."))
    session.events.append(
        RunCompletedEvent(
            id="end",
            created_at=when,
            run_id="run",
            stop_reason="completed",
            started_at=when,
            metrics=RunMetrics(
                active_duration_seconds=6,
                model_duration_seconds=6,
                tool_duration_seconds=0,
                model_calls=metrics,
                message_count=3,
                item_count=len(session.messages),
            ),
        ),
    )
    stored = json.loads(session.serialize())
    stored["version"] = 18
    target = tmp_path / "legacy.md"

    export_session(Session.deserialize(json.dumps(stored)), MemorySessionStore(), target)

    transcript = target.read_text()
    markers = (
        "First reasoning.",
        "First assistant text.",
        "- Tokens: 100 total",
        "### Tool call: `tool_a`",
        "Outcome: allow (once)",
        "Result from first",
        "### Tool call: `tool_b`",
        "Result from second",
        "- Tokens: 200 total",
        "### Tool call: `tool_c`",
        "Outcome: allow (session)",
        "Result from third",
        "Final answer.",
        "- Tokens: 300 total",
        "### Run completed",
    )
    positions = [transcript.index(marker) for marker in markers]
    assert positions == sorted(positions)
    assert transcript.count("### Model request\n") == 3


def test_export_keeps_consecutive_legacy_run_statistics_with_their_runs(tmp_path):
    """Run summaries bound legacy responses even without intervening user messages or IDs."""
    when = datetime(2026, 8, 20, tzinfo=UTC)
    session = Session(messages=[Message(role="user", content="Question")])
    for number in (1, 2):
        session.add_message(Message(role="assistant", content=f"Answer {number}."))
        session.events.append(
            RunCompletedEvent(
                id=f"summary-{number}",
                created_at=when,
                stop_reason="completed",
                started_at=when,
                metrics=RunMetrics(
                    active_duration_seconds=number,
                    model_duration_seconds=number,
                    tool_duration_seconds=0,
                    model_calls=(ModelCallMetrics(duration_seconds=number),),
                    message_count=len(session.messages),
                    item_count=len(session.messages),
                ),
            ),
        )
    target = tmp_path / "transcript.md"

    export_session(Session.deserialize(session.serialize()), MemorySessionStore(), target)

    transcript = target.read_text()
    for number in (1, 2):
        assert (
            f"Answer {number}.\n\n### Model request\n\n- Model: ?\n- Tokens: unavailable\n"
            f"- Time: Request {number}.000s\n"
            "- Speed: Prefill: unavailable · Decode: unavailable · E2E output n/a\n"
            "\n### Run completed\n"
        ) in transcript


@pytest.mark.parametrize("boundary", ["provider", "dispatch", "conflicting"])
def test_export_places_only_attributable_legacy_measurements(tmp_path, boundary):
    """A saved boundary can anchor adjacent responses, with ambiguous timing marked in the run."""
    when = datetime(2026, 8, 20, tzinfo=UTC)
    first = Usage(total_tokens=100)
    second = Usage(total_tokens=300)
    session = Session(messages=[Message(role="user", content="Question")])
    if boundary == "dispatch":
        session.windows.append(
            ModelWindow(
                id="window",
                route="route",
                model="model",
                layout="inline",
                settings=WindowSettings(agent_name="Loop"),
                baseline=InstructionsManager().prepare(Agent("Loop")),
                tools=(),
            ),
        )
    for position, (text, usage) in enumerate(
        [("First answer.", first), ("Second answer.", second)],
        1,
    ):
        if boundary == "dispatch":
            session.dispatches.append(
                ModelDispatch(id=f"request-{position}", window_id="window", position=position),
            )
        session.add_message(
            Message(
                role="assistant",
                content=text,
                metadata=ResponseMetadata(
                    response_id=None if boundary == "dispatch" else f"response-{position}",
                    usage=usage,
                ),
            ),
        )
    reported = (
        (second, Usage(total_tokens=200), first)
        if boundary == "conflicting"
        else (first, Usage(total_tokens=200), second)
    )
    session.events.append(
        RunCompletedEvent(
            id="legacy-end",
            created_at=when,
            stop_reason="completed",
            started_at=when,
            metrics=RunMetrics(
                active_duration_seconds=6,
                model_duration_seconds=6,
                tool_duration_seconds=0,
                model_calls=tuple(
                    ModelCallMetrics(duration_seconds=index, usage=usage)
                    for index, usage in enumerate(reported, 1)
                ),
                message_count=3,
                item_count=len(session.messages),
            ),
        ),
    )
    target = tmp_path / "legacy.md"

    export_session(Session.deserialize(session.serialize()), MemorySessionStore(), target)

    timeline, summary = target.read_text().split("### Run completed\n")
    assert "- Tokens: 200 total" not in timeline
    assert "#### Model request (position unavailable)" in summary
    assert "- Tokens: 200 total" in summary
    if boundary == "conflicting":
        assert "### Model request\n" not in timeline
        assert summary.count("#### Model request (position unavailable)") == 3
    else:
        assert "First answer.\n\n### Model request\n\n- Model: ?\n- Tokens: 100 total" in timeline
        assert "Second answer.\n\n### Model request\n\n- Model: ?\n- Tokens: 300 total" in timeline
        assert summary.count("#### Model request (position unavailable)") == 1


@pytest.mark.parametrize("finished", [False, True])
def test_export_writes_each_measured_request_in_timeline_order(tmp_path, finished):
    """Request measurements and settings survive archive round trips and export in order."""
    when = datetime(2026, 8, 20, tzinfo=UTC)
    run = RunStartedEvent(id="start", created_at=when, run_id="run-1", started_at=when)
    session = Session(events=[run])
    session.add_message(Message(role="user", content="Read the result."))
    call = ToolCall(call_id="call", name="inspect", arguments="{}")
    first_usage = Usage(
        input_tokens=1000,
        output_tokens=20,
        total_tokens=1020,
        cached_tokens=400,
        reasoning_tokens=5,
    )
    session.add_message(
        Response(
            answer="",
            reasoning="Looking it up.",
            items=(Reasoning(content="", summary="Looking it up."), call),
            model="first-model",
            usage=first_usage,
            metrics=ResponseMetrics(
                duration_seconds=2,
                time_to_first_chunk_seconds=0.25,
                stream_timing=TokenTiming(tokens=19, seconds=0.5),
            ),
            requested_settings=RequestedGenerationSettings(reasoning_effort="high", temperature=0),
            submitted_reasoning=ReasoningConfiguration(None),
        ),
    )
    session.add_tool_call_event("call")
    session.add_message(ToolResult(call_id="call", output="failure"))
    session.events.append(
        ToolExecutionCompletedEvent(
            id="tool-end",
            created_at=when,
            call_id="call",
            succeeded=False,
            duration_seconds=0.5,
        ),
    )
    answer = Message(role="assistant", content="Done.")
    session.add_message(
        Response(
            answer=answer.content,
            reasoning="",
            items=(answer,),
            usage=Usage(input_tokens=1200, cached_tokens=0),
            metrics=ResponseMetrics(duration_seconds=1),
        ),
    )
    calls = session.active_run_model_metrics()
    if finished:
        session.events.append(
            RunCompletedEvent(
                id="end",
                created_at=when,
                run_id=run.run_id,
                stop_reason="completed",
                started_at=when,
                metrics=RunMetrics(
                    active_duration_seconds=3.5,
                    model_duration_seconds=3,
                    tool_duration_seconds=0.5,
                    model_calls=calls,
                    message_count=2,
                    item_count=5,
                    usage=Usage(input_tokens=2200, cached_tokens=400),
                    model="first-model",
                    context_window=8192,
                ),
            ),
        )
    archive = tmp_path / "session.zip"
    markdown = tmp_path / "session.md"
    store = MemorySessionStore()
    export_session(session, store, archive, format="archive")
    with ZipFile(archive) as content:
        exported = Session.deserialize(content.read("session.json").decode())
        totals = json.loads(content.read("manifest.json"))["usage"]
    assert totals["runs"] == int(finished)
    assert totals["turns"] == 2
    assert totals["usage"]["input_tokens"] == 2200
    assert (
        tuple(
            event.metrics
            for event in exported.events
            if isinstance(event, ModelRequestCompletedEvent)
        )
        == calls
    )

    export_session(exported, store, markdown)

    transcript = markdown.read_text()
    assert transcript.count("### Model request\n") == 2
    assert "## Session usage" in transcript
    assert "- Reported tokens (partial): 2,200 input · 20 output · 400 cached" in transcript
    assert (
        "- Tokens: 1,000 input · 20 output · 400 cached · 5 reasoning · 1,020 total" in transcript
    )
    assert "- Time: Request 2.000s · First token 0.250s · Output stream 0.500s\n" in transcript
    assert (
        "- Speed: Prefill: ~2,400.0 tok/s (TTFT) · Decode: ~38.0 tok/s · E2E output 10.0 tok/s\n"
        in transcript
    )
    assert (
        "- Tokens: 1,200 input · 0 cached\n- Time: Request 1.000s\n"
        "- Speed: Prefill: unavailable · Decode: unavailable · E2E output ~2.0 tok/s\n"
        in transcript
    )
    first = transcript.index("### Model request")
    second = transcript.index("### Model request", first + 1)
    assert transcript.index("Looking it up.") < first < transcript.index("### Tool call")
    assert first < transcript.index("- Reasoning: high") < second
    assert first < transcript.index("- Submitted reasoning: default") < second
    assert first < transcript.index("- Requested temperature: 0.0") < second
    assert transcript.count("- Reasoning:") == 1
    assert transcript.index("- Tool execution `call`: 0.500s · failed") < transcript.index("Done.")
    assert transcript.index("Done.") < second
    assert ("### Run completed" in transcript) is finished
    if finished:
        summary = transcript.split("### Run completed", 1)[1]
        assert "Context: ? / 8,192 tokens" in summary
        assert "- Tokens: 2,200 input · 400 cached\n" in summary
        assert "- Time: Measured 3.50s · Average request 1.500s · First token 0.250s\n" in summary
        assert "- Stages: 3.00s model · 0.50s tools\n" in summary
        assert (
            "- Speed: Prefill: ~2,400.0 tok/s (TTFT) · Decode: ~38.0 tok/s · E2E output ~7.3 tok/s\n"
            in summary
        )


def test_export_compacts_blank_lines_in_prose_and_preserves_literal_content(tmp_path):
    """Repeated prose spacing collapses while Markdown and raw tool code remain literal."""
    session = Session(
        messages=[
            Message(role="user", content=" \r\n\r\nOne\r\n\t\r\n\r\nTwo  \r\n\r\n"),
            Reasoning(content="", summary="\n\nThought\n\n\n\nMore\n\n"),
            Message(
                role="assistant",
                content=(
                    "\n\nAnswer\n\n\n```text\nx\n\n\ny\n```\n\n\n"
                    "    i\n\n\n    j\n\n\n<pre>\np\n\n\nq\n</pre>\n\n\nEnd\n\n"
                ),
            ),
            ToolResult(call_id="raw", output="a\n\n\nb\n"),
            ToolResult(call_id="empty", output=""),
            Message(role="assistant", content="\n\t\n"),
            Message(role="user", content="Next"),
        ],
    )
    target = tmp_path / "transcript.md"

    export_session(session, MemorySessionStore(), target)

    transcript = target.read_text()
    assert "## User\n\nOne\n\nTwo  \n\n### Reasoning summary\n\nThought\n\nMore\n\n" in transcript
    assert "## Assistant\n\nAnswer\n\n```text\nx\n\n\ny\n```\n\n    i" in transcript
    assert "</pre>\n\nEnd\n\n### Tool result" in transcript
    assert (
        "### Tool result: `empty`\n\n```text\n```\n\n## Assistant\n\n## User\n\nNext\n"
        in transcript
    )
    literal_types = {"fence", "code_block", "html_block"}
    blocks = [
        token.content for token in MarkdownIt().parse(transcript) if token.type in literal_types
    ]
    assert blocks == ["x\n\n\ny\n", "i\n\n\nj\n", "<pre>\np\n\n\nq\n</pre>\n", "a\n\n\nb\n", ""]


@pytest.mark.parametrize(
    ("identifier", "rendered"),
    [
        ("`start", "`` `start ``"),
        ("end`", "`` end` ``"),
        ("ordinary", "`ordinary`"),
        ("provider\\id", "`provider\\id`"),
        (" id ", "`  id  `"),
        ("  ", "`  `"),
    ],
)
def test_export_preserves_code_span_boundaries(tmp_path, identifier, rendered):
    """Identifiers at either backtick boundary remain inside their code span."""
    session = Session(messages=[ToolResult(call_id=identifier, output="ok")])
    target = tmp_path / "transcript.md"
    export_session(session, MemorySessionStore(), target)
    transcript = target.read_text(encoding="utf-8")
    assert f"### Tool result: {rendered}" in transcript
    heading = next(line for line in transcript.splitlines() if line.startswith("### Tool result:"))
    tokens = MarkdownIt("commonmark").parseInline(heading)[0].children
    assert next(token.content for token in tokens if token.type == "code_inline") == identifier


def test_export_keeps_provider_identifiers_in_single_code_spans(tmp_path):
    """Provider IDs and names cannot introduce headings or escape their code spans."""
    identifier = "id``\n### forged"
    session = Session(
        messages=[
            ToolCall(call_id=identifier, name="tool`\n### fake", arguments="{}"),
            ToolResult(call_id=identifier, output="ok"),
        ],
    )
    session.events.append(
        InteractionRequestedEvent(
            id="event",
            created_at=datetime(2026, 8, 20, tzinfo=UTC),
            request_id="request",
            session_id=session.id,
            operation_id=identifier,
            kind="confirm",
        ),
    )
    target = tmp_path / "transcript.md"
    export_session(session, MemorySessionStore(), target)
    transcript = target.read_text(encoding="utf-8")
    assert 'Operation ID: JSON ```"id``\\n### forged"```' in transcript
    assert 'Call ID: JSON ```"id``\\n### forged"```' in transcript
    assert '### Tool result: JSON ```"id``\\n### forged"```' in transcript
    assert '### Tool call: JSON ``"tool`\\n### fake"``' in transcript
    line = next(line for line in transcript.splitlines() if line.startswith("Operation ID:"))
    tokens = MarkdownIt("commonmark").parseInline(line)[0].children
    encoded = next(token.content for token in tokens if token.type == "code_inline")
    assert line.startswith("Operation ID: JSON ")
    assert json.loads(encoded) == identifier
    assert "\n### forged" not in transcript
    assert "\n### fake" not in transcript


@pytest.mark.parametrize("identifier", ["", "first\rsecond", "first\r\nsecond\\tail", "a\x00b"])
def test_export_identifies_nonprintable_and_empty_ids_as_recoverable_json(tmp_path, identifier):
    """Empty and nonprintable IDs use a reversible, explicitly labelled JSON representation."""
    session = Session(messages=[ToolResult(call_id=identifier, output="ok")])
    target = tmp_path / "transcript.md"
    export_session(session, MemorySessionStore(), target)
    line = next(
        line
        for line in target.read_text(encoding="utf-8").splitlines()
        if line.startswith("### Tool result:")
    )
    tokens = MarkdownIt("commonmark").parseInline(line)[0].children
    encoded = next(token.content for token in tokens if token.type == "code_inline")
    assert line.startswith("### Tool result: JSON ")
    assert json.loads(encoded) == identifier


def test_export_distinguishes_json_labels_from_literal_identifiers(tmp_path):
    """A literal identifier resembling an encoded one remains distinguishable in Markdown."""
    session = Session(
        messages=[
            ToolResult(call_id="a\nb", output="first"),
            ToolResult(call_id='JSON "a\\nb"', output="second"),
        ],
    )
    target = tmp_path / "transcript.md"
    export_session(session, MemorySessionStore(), target)
    headings = [
        line
        for line in target.read_text(encoding="utf-8").splitlines()
        if line.startswith("### Tool result:")
    ]
    assert headings == ['### Tool result: JSON `"a\\nb"`', '### Tool result: `JSON "a\\nb"`']


def test_export_preserves_ordered_decisions_without_secret_answers(tmp_path):
    """Exports correlate finite choices with tool work and omit unrecorded private input."""
    created_at = datetime(2026, 8, 20, tzinfo=UTC)
    session = Session(
        messages=[
            ToolCall(call_id="call-1", name="run_command", arguments='{"command":"make test"}'),
            ToolResult(call_id="call-1", output='{"boundary":"sandbox"}'),
        ],
    )
    items = [event for event in session.events if isinstance(event, ConversationItemEvent)]
    session.events = [
        items[0],
        InteractionRequestedEvent(
            id="request-event",
            created_at=created_at,
            request_id="approval-1",
            session_id=session.id,
            operation_id="call-1",
            kind="prompt",
            question="Allow this command?\nScope: read /opt/runtime",
        ),
        InteractionSettledEvent(
            id="settled-event",
            created_at=created_at + timedelta(seconds=42.125),
            request_id="approval-1",
            outcome="answered",
            selection="(Y) Allow once",
        ),
        _permission_event(ApprovalChoice.ONCE),
        InteractionRequestedEvent(
            id="private-request",
            created_at=created_at,
            request_id="private-1",
            session_id=session.id,
            kind="prompt",
        ),
        InteractionSettledEvent(
            id="private-settlement",
            created_at=created_at,
            request_id="private-1",
            outcome="answered",
        ),
        InteractionRequestedEvent(
            id="revoked-request",
            created_at=created_at,
            request_id="revoked-1",
            session_id=session.id,
            kind="confirm",
            question="Continue?",
        ),
        InteractionSettledEvent(
            id="revoked-settlement",
            created_at=created_at,
            request_id="revoked-1",
            outcome="revoked",
        ),
        InteractionRequestedEvent(
            id="terminal-request",
            created_at=created_at,
            request_id="terminal-1",
            session_id=session.id,
            kind="terminal",
        ),
        InteractionSettledEvent(
            id="terminal-settlement",
            created_at=created_at,
            request_id="terminal-1",
            outcome="revoked",
        ),
        items[1],
    ]
    markdown = tmp_path / "decisions.md"
    archive = tmp_path / "decisions.zip"

    export_session(session, MemorySessionStore(), markdown)
    export_session(session, MemorySessionStore(), archive, format="archive")

    transcript = markdown.read_text(encoding="utf-8")
    assert "Allow this command?\nScope: read /opt/runtime" in transcript
    assert "Outcome: answered\nInteractive wait: 42.125s" in transcript
    assert "Selected:\n\n```text\n(Y) Allow once\n```" in transcript
    assert "Operation ID: `call-1`" in transcript
    assert "Policy: ask" in transcript
    assert "Source: user" in transcript
    assert "Reason:\n\n```text\nallowed\n```" in transcript
    assert "Question: not recorded" in transcript
    assert "Selection: not recorded" in transcript
    assert "Outcome: revoked" in transcript
    assert "terminal-1" not in transcript
    assert "Private prompt details" not in transcript
    assert transcript.index("Tool call: `run_command`") < transcript.index("approval-1")
    assert transcript.index("approval-1") < transcript.index("(Y) Allow once")
    assert transcript.index("(Y) Allow once") < transcript.index("Outcome: allow (once)")
    assert transcript.index("Outcome: allow (once)") < transcript.index("Tool result")
    with ZipFile(archive) as file:
        stored = json.loads(file.read("session.json"))
    assert any(event.get("selection") == "(Y) Allow once" for event in stored["events"])
    restored = Session.deserialize(json.dumps(stored))
    assert restored.events == session.events


@pytest.mark.parametrize("request_offset", [None, 1])
def test_export_omits_interactive_wait_without_ordered_timestamps(tmp_path, request_offset):
    """An incomplete history or a clock adjustment cannot produce a misleading wait."""
    created_at = datetime(2026, 8, 20, tzinfo=UTC)
    session = Session()
    if request_offset is not None:
        session.events.append(
            InteractionRequestedEvent(
                id="request-event",
                created_at=created_at + timedelta(seconds=request_offset),
                request_id="request",
                session_id=session.id,
                kind="prompt",
            ),
        )
    session.events.append(
        InteractionSettledEvent(
            id="response-event",
            created_at=created_at,
            request_id="request",
            outcome="failed",
        ),
    )
    target = tmp_path / "transcript.md"

    export_session(session, MemorySessionStore(), target)

    transcript = target.read_text(encoding="utf-8")
    assert "Outcome: failed" in transcript
    assert "Interactive wait:" not in transcript


def test_markdown_export_omits_empty_reasoning_and_marks_unplaced_calls(tmp_path):
    """Markdown omits empty reasoning and makes unplaced tool calls visible."""
    session = Session(
        messages=[
            Reasoning(content="", encrypted_content="private"),
            ToolCall(call_id="pending", name="inspect", arguments="{}"),
        ],
        events=[
            ToolExecutionStartedEvent(
                id="tool-start",
                created_at=datetime(2026, 8, 20, tzinfo=UTC),
                call_id="pending",
            ),
        ],
    )
    target = tmp_path / "pending.md"

    export_session(session, MemorySessionStore(), target)

    transcript = target.read_text(encoding="utf-8")
    assert "private" not in transcript
    assert "Pending tool call: `inspect`" in transcript


def test_export_places_unpresented_calls_before_their_saved_outcomes(tmp_path):
    """Tool-only request metrics and calls appear before their matching cancellation results."""
    when = datetime(2026, 8, 20, tzinfo=UTC)
    session = Session(messages=[Message(role="user", content="Start")])
    first = ToolCall(call_id="reused", name="first", arguments="{}")
    cancelled = ToolCall(call_id="reused", name="second", arguments="{}")
    session.add_messages((first, ToolResult(call_id="reused", output="First result.")))
    usage = Usage(total_tokens=123)
    session.add_message(Response(answer="", reasoning="", items=(cancelled,), usage=usage))
    session.add_message(Message(role="user", content="Steer to a new task."))
    session.add_message(ToolResult(call_id="reused", output="Second outcome."))
    session.events.append(
        RunCompletedEvent(
            id="end",
            created_at=when,
            stop_reason="cancelled",
            started_at=when,
            metrics=RunMetrics(
                active_duration_seconds=1,
                model_duration_seconds=1,
                tool_duration_seconds=0,
                model_calls=(
                    ModelCallMetrics(duration_seconds=0, usage=Usage()),
                    ModelCallMetrics(duration_seconds=1, usage=usage),
                ),
                message_count=2,
                item_count=len(session.messages),
            ),
        ),
    )
    target = tmp_path / "cancelled.md"

    export_session(Session.deserialize(session.serialize()), MemorySessionStore(), target)

    transcript = target.read_text()
    markers = [
        "### Tool call: `first`",
        "First result.",
        "- Tokens: 123 total",
        "Steer to a new task.",
        "### Tool call: `second`",
        "Second outcome.",
        "### Run completed",
    ]
    positions = [transcript.index(marker) for marker in markers]
    assert positions == sorted(positions)
    assert transcript.count("### Model request\n") == 2


@pytest.mark.parametrize("recorded", [True, False])
def test_markdown_export_includes_reasoning_text_without_a_summary(tmp_path, recorded):
    """Markdown preserves displayed reasoning from recorded and unplaced session items."""
    session = Session(
        messages=[Reasoning(content="Visible reasoning", encrypted_content="opaque-state")],
    )
    session = Session.deserialize(session.serialize())
    if not recorded:
        session.events = []
    target = tmp_path / "reasoning.md"

    export_session(session, MemorySessionStore(), target)

    transcript = target.read_text(encoding="utf-8")
    assert "### Reasoning\n\nVisible reasoning\n" in transcript
    assert "opaque-state" not in transcript


def test_markdown_export_formats_json_tool_results_for_readability(tmp_path):
    """Markdown pretty-prints structured tool results as syntax-highlighted JSON."""
    session = Session(
        messages=[
            ToolResult(
                call_id="structured-result",
                output='{"ok":true,"result":{"answer":42,"items":[1,2]}}',
            ),
        ],
    )
    target = tmp_path / "tool-result.md"

    export_session(session, MemorySessionStore(), target)

    transcript = target.read_text(encoding="utf-8")
    assert (
        '```json\n{\n  "ok": true,\n  "result": {\n    "answer": 42,\n'
        '    "items": [\n      1,\n      2\n    ]\n  }\n}\n```'
    ) in transcript


def test_markdown_export_uses_fallback_metadata_and_rejects_unknown_items(tmp_path):
    """Markdown supplies neutral metadata defaults and rejects unsupported item types."""
    target = tmp_path / "empty.md"
    export_session(Session(), MemorySessionStore(), target)
    assert "# Untitled session" in target.read_text(encoding="utf-8")
    assert "- Model: `unknown`" in target.read_text(encoding="utf-8")

    invalid = Session()
    invalid.messages.append(object())
    with pytest.raises(UnsupportedConversationItemError, match="Unsupported conversation item"):
        export_session(invalid, MemorySessionStore(), tmp_path / "invalid.md")


def test_export_rejects_metadata_from_a_different_workspace(tmp_path):
    """Reject workspace metadata that would misidentify the selected session."""
    session = Session(workspace_id="other")
    workspace = Workspace(tmp_path, tmp_path, "work-id", "Research", "user", 1, 1)
    target = tmp_path / "wrong.md"

    with pytest.raises(SessionWorkspaceMismatchError, match="does not own session"):
        export_session(session, MemorySessionStore(), target, workspace=workspace)

    assert not target.exists()


@pytest.mark.parametrize("format", ["markdown", "archive"])
def test_export_preserves_sessions_with_malformed_unicode_identifiers(tmp_path, format):
    """Export safely represents an identifier containing an unpaired surrogate."""
    session_id = chr(0xD800)
    session = Session(id=session_id)
    target = tmp_path / ("session.md" if format == "markdown" else "session.zip")

    export_session(session, MemorySessionStore(), target, format=format)

    if format == "markdown":
        assert "\\ud800" in target.read_text(encoding="utf-8")
    else:
        with ZipFile(target) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            serialized = json.loads(archive.read("session.json"))
        assert manifest["session_id"] == session_id
        assert serialized["id"] == session_id


def test_archive_export_contains_versioned_session_and_verified_artifacts(tmp_path):
    """Archive export includes the session snapshot, manifest, and transient reference bytes."""
    content = b"captured reference bytes"
    reference = _context_reference(content)
    session = Session(
        messages=[
            Message(role="user", content="Question", context=(reference,)),
            Reasoning(content="archive continuation state", encrypted_content="encrypted-state"),
        ],
    )
    target = tmp_path / "nested" / "session.zip"

    export_session(session, MemorySessionStore(), target, format="archive")

    with ZipFile(target) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        serialized = archive.read("session.json").decode("utf-8")
        assert manifest["format"] == "loop-session-archive"
        assert manifest["format_version"] == 1
        assert manifest["session_id"] == session.id
        assert json.loads(serialized)["id"] == session.id
        assert len(manifest["artifacts"]) == 1
        artifact = manifest["artifacts"][0]
        assert artifact["digest"] == reference.version
        assert artifact["size_bytes"] == len(content)
        assert archive.read(artifact["path"]) == content
        assert Session.deserialize(serialized).id == session.id
        assert "archive continuation state" in serialized
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_archive_export_loads_persisted_artifacts_by_digest(tmp_path):
    """Archive export resolves content omitted from the session payload through its store."""
    content = b"stored reference bytes"
    session = _external_reference_session(content)
    store = Mock(spec=SessionStore)
    store.load_reference.return_value = content
    target = tmp_path / "session.zip"

    export_session(session, store, target, format="archive")

    store.load_reference.assert_called_once_with(content_digest(content))
    with ZipFile(target) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert archive.read(manifest["artifacts"][0]["path"]) == content


def test_archive_export_preserves_empty_artifacts(tmp_path):
    """Archive export retains valid zero-byte references without requiring a store blob."""
    handle, digest = content_identity(b"")
    reference = ContextReference(
        kind="file",
        path="empty.txt",
        content="",
        size_bytes=0,
        included_bytes=0,
        truncated=False,
        handle=handle,
        version=digest,
    )
    session = Session(messages=[Message(role="user", content="Empty", context=(reference,))])
    store = Mock(spec=SessionStore)
    target = tmp_path / "empty.zip"

    export_session(session, store, target, format="archive")

    store.load_reference.assert_not_called()
    with ZipFile(target) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert archive.read(manifest["artifacts"][0]["path"]) == b""


def test_archive_export_includes_empty_references_without_a_store_blob(tmp_path, monkeypatch):
    """Archive export reconstructs a valid empty snapshot when no durable blob exists."""
    reference = _context_reference(b"")
    session = Session(messages=[Message(role="user", content="Empty", context=(reference,))])
    payload = session.serialize()
    monkeypatch.setattr(
        session,
        "persistence_snapshot",
        lambda: SessionPersistenceSnapshot(payload=payload, reference_artifacts=()),
    )
    store = Mock(spec=SessionStore)
    target = tmp_path / "empty-no-blob.zip"

    export_session(session, store, target, format="archive")

    store.load_reference.assert_not_called()
    with ZipFile(target) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert archive.read(manifest["artifacts"][0]["path"]) == b""


def test_archive_export_writes_a_manifest_without_referenced_artifacts(tmp_path):
    """Keep an empty artifact catalog and export only available workspace and date fields."""
    target = tmp_path / "plain.zip"

    export_session(
        Session(),
        MemorySessionStore(),
        target,
        format="archive",
        workspace=Workspace(tmp_path, tmp_path),
    )

    with ZipFile(target) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["artifacts"] == []
        assert "created_at" in manifest
        assert "updated_at" not in manifest
        assert manifest["workspace_path"] == str(tmp_path.resolve())
        assert "workspace_name" not in manifest
        assert archive.namelist() == ["manifest.json", "session.json"]


@pytest.mark.parametrize(
    ("stored", "message"),
    [
        (None, "is unavailable"),
        ("not bytes", "integrity check"),
        (b"different bytes", "integrity check"),
    ],
)
def test_archive_export_rejects_unavailable_or_corrupt_references(
    tmp_path,
    stored,
    message,
):
    """Archive export fails instead of silently omitting missing or corrupt reference bytes."""
    content = b"expected bytes"
    session = _external_reference_session(content)
    store = Mock(spec=SessionStore)
    store.load_reference.return_value = stored

    with pytest.raises(ValueError, match=message):
        export_session(session, store, tmp_path / "invalid.zip", format="archive")

    assert not (tmp_path / "invalid.zip").exists()


def test_archive_export_rejects_artifact_size_mismatch(tmp_path):
    """Archive export validates stored content size even when its digest is correct."""
    content = b"full bytes"
    handle, digest = content_identity(content)
    reference = ContextReference(
        kind="file",
        path="truncated.txt",
        content="",
        size_bytes=len(content) + 1,
        included_bytes=0,
        truncated=True,
        handle=handle,
        next_cursor=encode_content_cursor(handle, 0),
        version=digest,
    )
    session = Session.deserialize(
        Session(
            messages=[Message(role="user", content="Question", context=(reference,))],
        ).serialize(),
    )
    store = Mock(spec=SessionStore)
    store.load_reference.return_value = content

    with pytest.raises(ValueError, match="integrity check"):
        export_session(session, store, tmp_path / "mismatch.zip", format="archive")


def test_archive_export_rejects_incomplete_artifact_identity(tmp_path, monkeypatch):
    """Archive export reports missing digest identity instead of inventing a blob name."""
    session = Session(
        messages=[
            Message(
                role="user",
                content="Question",
                context=(
                    ContextReference(
                        kind="file",
                        path="source.txt",
                        content="",
                        size_bytes=0,
                        included_bytes=0,
                        truncated=False,
                        handle="0" * 32,
                        version=None,
                    ),
                ),
            ),
        ],
    )
    monkeypatch.setattr(
        session,
        "persistence_snapshot",
        lambda: SessionPersistenceSnapshot(payload="{}", reference_artifacts=()),
    )

    with pytest.raises(ValueError, match="incomplete identity"):
        export_session(session, MemorySessionStore(), tmp_path / "incomplete.zip", format="archive")


@pytest.mark.parametrize("at_name_limit", [False, True])
def test_export_refuses_overwrite_by_default_and_replaces_when_authorized(tmp_path, at_name_limit):
    """Export files are private, exclusive by default, and replaced only by explicit choice."""
    stem = (
        "x" * (os.pathconf(tmp_path, "PC_NAME_MAX") - len(".md")) if at_name_limit else "existing"
    )
    target = tmp_path / f"{stem}.md"
    target.write_text("preserve", encoding="utf-8")
    session = Session(messages=[Message(role="user", content="Updated")])

    with pytest.raises(FileExistsError, match="already exists"):
        export_session(session, MemorySessionStore(), target)
    assert target.read_text(encoding="utf-8") == "preserve"

    export_session(session, MemorySessionStore(), target, overwrite=True)
    assert "Updated" in target.read_text(encoding="utf-8")
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert list(tmp_path.iterdir()) == [target]


def test_export_publishes_to_the_selected_name_when_it_is_a_symbolic_link(tmp_path):
    """Exclusive export treats a dangling link as occupied and replacement stays at that entry."""
    linked = tmp_path / "missing.md"
    target = tmp_path / "existing.md"
    target.symlink_to(linked)
    store = MemorySessionStore()

    with pytest.raises(FileExistsError, match="already exists"):
        export_session(Session(), store, target)
    assert target.is_symlink()
    assert not linked.exists()

    export_session(Session(), store, target, overwrite=True)

    assert target.is_file()
    assert not target.is_symlink()
    assert not linked.exists()


def test_export_rejects_invalid_format_and_session_database_destination(tmp_path):
    """Export rejects unknown formats and protects the backing session database."""
    store = Mock(spec=SessionStore)
    database = tmp_path / "sessions.sqlite"
    database.write_text("database", encoding="utf-8")
    store.path = database

    with pytest.raises(ValueError, match="Unsupported session export format"):
        export_session(Session(), store, tmp_path / "bad", format="pdf")
    with pytest.raises(ValueError, match="must not be the session database"):
        export_session(Session(), store, database)
    with pytest.raises(ValueError, match="must be a file"):
        export_session(Session(), MemorySessionStore(), tmp_path)
    assert database.read_text(encoding="utf-8") == "database"


@pytest.mark.parametrize("sidecar", [False, True])
def test_export_protects_session_database_aliases_and_sidecars(tmp_path, monkeypatch, sidecar):
    """Reject managed SQLite storage even when the user allows export replacement."""
    store = Mock(spec=SessionStore)
    database = tmp_path / "sessions.sqlite"
    database.write_text("database", encoding="utf-8")
    store.path = database
    target = tmp_path / ("sessions.sqlite-wal" if sidecar else "database-alias.md")
    if not sidecar:
        target.hardlink_to(database)
    publish = Mock()
    monkeypatch.setattr(exporter_module.os, "replace", publish)

    with pytest.raises(ValueError, match="must not be the session database"):
        export_session(Session(), store, target, overwrite=True)

    publish.assert_not_called()
    assert database.read_text(encoding="utf-8") == "database"


def test_export_allows_a_destination_separate_from_the_session_database(tmp_path):
    """Export protects the backing database while allowing another path beside it."""
    store = Mock(spec=SessionStore)
    store.path = tmp_path / "sessions.sqlite"

    export_session(Session(), store, tmp_path / "session.md")

    assert (tmp_path / "session.md").is_file()


def test_export_cleans_up_when_private_file_permissions_cannot_be_set(tmp_path, monkeypatch):
    """Export removes its temporary file if private permissions cannot be applied."""

    def fail_to_set_permissions(*args, **kwargs):
        """Simulate a permissions failure after the temporary export has been created."""
        raise OSError("private file permissions are unavailable")

    monkeypatch.setattr(exporter_module.os, "chmod", fail_to_set_permissions)
    target = tmp_path / "unwritable.md"

    with pytest.raises(OSError, match="private file permissions are unavailable"):
        export_session(Session(), MemorySessionStore(), target)

    assert not target.exists()
    assert list(tmp_path.glob(".unwritable.md.*")) == []
