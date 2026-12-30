"""Tests for session-owned user commands."""

import asyncio
import json
import os
import shlex
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from threading import Event, get_ident
from unittest.mock import Mock, call
from zipfile import ZipFile

import pytest
from prompt_toolkit.document import Document

from loop import (
    Agent,
    CommandArgumentError,
    CommandCapability,
    CommandCompletionAdapter,
    CommandContext,
    CommandManager,
    CompletionManager,
    InstructionsManager,
    MemorySessionStore,
    Message,
    Session,
    SessionManager,
)
from loop.interaction import ConsoleInteraction
from loop.models import (
    AgentRunStopReason,
    ModelAssignment,
    ModelPreference,
    RequestedGenerationSettings,
    Response,
    ResponseMetadata,
    ResponseMetrics,
    RunMetrics,
    RunTiming,
    TokenTiming,
    Usage,
)
from loop.session import SessionCommands
from loop.session import commands as session_commands_module
from loop.session.store import SQLiteSessionStore
from loop.session.store import memory as memory_store_module
from loop.session.store import sqlite as sqlite_store_module
from loop.session.window import ModelWindow, WindowSettings
from loop.workspace import Workspace


@pytest.mark.parametrize(
    ("command", "headings"),
    [
        ("/usage", ("Session usage",)),
        ("/usage scope=session", ("Session usage",)),
        ("/usage overall", ("Workspace usage",)),
        ("/usage last", ("Last completed run", "Last model request")),
        (
            "/usage all",
            ("Session usage", "Workspace usage", "Last completed run"),
        ),
    ],
)
def test_usage_command_selects_read_only_report_scopes(command, headings):
    """Workspace usage includes saved sessions once and last usage shows the exact last request."""
    interaction = Mock(spec=ConsoleInteraction)
    store = MemorySessionStore()
    manager = SessionManager(interaction=interaction, session_store=store)
    manager.add_response(
        Response(
            answer="old",
            reasoning="",
            metrics=ResponseMetrics(duration_seconds=3),
            usage=Usage(output_tokens=30),
        ),
    )
    manager.new_session()
    run = manager.begin_run()
    manager.add_response(
        Response(
            answer="new",
            reasoning="",
            metrics=ResponseMetrics(
                duration_seconds=2,
                time_to_first_chunk_seconds=0.25,
                stream_timing=TokenTiming(tokens=30, seconds=0.5),
            ),
            usage=Usage(input_tokens=400, cached_tokens=300, output_tokens=40),
            assignment=ModelAssignment(model="current", context_window=32768),
        ),
    )
    manager.record_run(
        AgentRunStopReason.COMPLETED,
        run.started_at,
        RunMetrics(
            active_duration_seconds=2.1,
            model_duration_seconds=2,
            tool_duration_seconds=0,
            message_count=0,
            item_count=0,
            turn_count=1,
            usage=Usage(input_tokens=400, cached_tokens=300, output_tokens=40),
            model="current",
            context_tokens=440,
            context_window=32768,
            model_calls=manager.session.active_run_model_metrics(),
            timing=RunTiming(
                model=2,
                tools=0,
                compaction=0,
                sizing=0,
                retry_wait=0,
                overhead=0.1,
                user_wait=10,
            ),
        ),
    )
    before = manager.session.serialize(), manager.session.revision
    command_manager = CommandManager(interaction=interaction)
    command_manager.register_provider(SessionCommands(manager, Mock()))

    assert command_manager.handle_user_command(command)

    sections = interaction.info.call_args.args[0].split("\n\n")
    assert tuple(section.splitlines()[0] for section in sections) == headings
    for heading, section in zip(headings, sections, strict=True):
        if heading == "Workspace usage":
            assert "Totals: 2 sessions · 1 completed run · 2 model turns" in section
            assert "Reported tokens (partial): 400 input · 70 output · 300 cached" in section
            assert "Context:" not in section
        elif heading == "Session usage":
            assert "Totals: 1 session · 1 completed run · 1 model turn" in section
            assert "Reported tokens: 400 input · 40 output · 300 cached" in section
            assert "Model: current · Context: 440 / 32,768 tokens" in section
            assert (
                "Stages: 2.00s model · 0.10s Loop overhead · 10.00s user wait (excluded)" in section
            )
        elif heading == "Last completed run":
            assert ("Context: 440 / 32,768 tokens" in section) == (command != "/usage all")
            assert "Request 2.000s · First token 0.250s" in section
        elif heading == "Last model request":
            assert "Time: Request 2.000s · First token 0.250s" in section
            assert "Decode: ~60.0 tok/s" in section
    assert (manager.session.serialize(), manager.session.revision) == before


def test_usage_last_reuses_the_saved_calibration_in_both_reports():
    """Show the same automatic Prefill in the latest run and its request."""
    interaction = Mock(spec=ConsoleInteraction)
    window = ModelWindow(
        id="primary",
        route="provider:primary",
        model="fixture",
        layout="inline",
        settings=WindowSettings(agent_name="Loop"),
        baseline=InstructionsManager().prepare(Agent("Loop")),
        tools=(),
    )
    manager = SessionManager(interaction=interaction, session=Session(windows=[window]))
    for uncached, ttft in ((5, 0.038), (5, 0.042), (105, 0.138)):
        if uncached == 105:
            run = manager.begin_run()
        manager.add_response(
            Response(
                answer="OK",
                reasoning="",
                model="fixture",
                requested_settings=RequestedGenerationSettings(),
                metrics=ResponseMetrics(
                    duration_seconds=0.5,
                    time_to_first_chunk_seconds=ttft,
                    stream_timing=TokenTiming(tokens=30, seconds=0.1),
                ),
                usage=Usage(input_tokens=1200 + uncached, cached_tokens=1200, output_tokens=31),
            ),
        )
    calls = manager.session.active_run_model_metrics()
    manager.record_run(
        AgentRunStopReason.COMPLETED,
        run.started_at,
        RunMetrics(
            active_duration_seconds=0.5,
            model_duration_seconds=0.5,
            tool_duration_seconds=0,
            message_count=0,
            item_count=0,
            model_calls=calls,
        ),
    )
    before = manager.session.serialize(), manager.session.revision
    commands = CommandManager(interaction=interaction)
    commands.register_provider(SessionCommands(manager, Mock()))

    assert commands.handle_user_command("/usage last")

    report = interaction.info.call_args.args[0]
    assert "Time: Request 0.500s · First token 0.138s" in report
    assert report.count("Speed: Prefill: ~1,000.0 tok/s · Decode: ~300.0 tok/s") == 2
    assert (manager.session.serialize(), manager.session.revision) == before


def test_usage_all_reports_legacy_throughput_from_aggregate_counts():
    """Use legacy output counts that follow from a run's saved input and total counts."""
    interaction = Mock(spec=ConsoleInteraction)
    manager = SessionManager(interaction=interaction)
    manager.record_run(
        AgentRunStopReason.COMPLETED,
        datetime(2026, 1, 1, tzinfo=UTC),
        RunMetrics(
            active_duration_seconds=3,
            model_duration_seconds=2,
            tool_duration_seconds=0,
            message_count=0,
            item_count=0,
            usage=Usage(input_tokens=400, total_tokens=480),
        ),
    )
    commands = CommandManager(interaction=interaction)
    commands.register_provider(SessionCommands(manager, Mock()))

    assert commands.handle_user_command("/usage all")

    report = interaction.info.call_args.args[0]
    assert report.count("400 input · 80 output · 480 total") == 2
    assert report.count("E2E output 40.0 tok/s") == 2


@pytest.mark.parametrize("scope", ["overall", "all"])
def test_usage_workspace_filters_unreadable_snapshots_without_rewriting_them(tmp_path, scope):
    """Include version 19 usage and skip legacy content the decoder cannot validate."""
    database = tmp_path / "sessions.db"
    store = SQLiteSessionStore(database, workspace_id="workspace")
    snapshots = {}
    for session_id, version, output in (
        ("compatible-v19", 19, 10),
        ("compatible-v16", 16, 20),
        ("unsupported-version", 99, 900),
        ("unknown-item-type", 21, 1000),
        ("invalid-legacy", 6, 2000),
        ("invalid-legacy-prompt", 6, 2000),
        ("invalid-legacy-duration", 5, 2000),
        ("invalid-json", 21, 3000),
        ("invalid-name-source", 21, 4000),
        ("foreign-workspace", 21, 5000),
    ):
        session = Session(id=session_id, workspace_id="workspace")
        session.add_message(Message(role="user", content="Example."))
        if version == 16:
            session.add_message(
                Message(
                    role="assistant",
                    content="Example answer.",
                    metadata=ResponseMetadata(
                        response_id="legacy",
                        usage=Usage(input_tokens=200, output_tokens=output),
                    ),
                ),
            )
        else:
            session.add_message(
                Response(
                    answer="example",
                    reasoning="",
                    usage=Usage(output_tokens=output, total_tokens=100 + output),
                    metrics=ResponseMetrics(duration_seconds=1),
                ),
            )
        store.save(session)
        payload = json.loads(session.serialize())
        payload["version"] = version
        if session_id == "unknown-item-type":
            payload["messages"][0]["type"] = "future_item"
        if session_id == "invalid-legacy":
            payload["events"][0]["type"] = "permission"
        if session_id == "invalid-legacy-prompt":
            payload["messages"][0]["data"]["content"] = 42
        if session_id == "invalid-legacy-duration":
            payload["events"].append(
                {
                    "type": "run_completed",
                    "model_duration_seconds": 10**400,
                    "tool_duration_seconds": 0.5,
                },
            )
        if session_id == "invalid-name-source":
            payload["name_source"] = "unknown"
        if session_id == "foreign-workspace":
            payload["workspace_id"] = "other"
        snapshots[session_id] = "{" if session_id == "invalid-json" else json.dumps(payload)
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.executemany(
            "UPDATE sessions SET session = ? WHERE id = ?",
            [(payload, session_id) for session_id, payload in snapshots.items()],
        )
    manager = SessionManager(session_store=store, workspace_id="workspace")
    interaction = Mock(spec=ConsoleInteraction)
    commands = SessionCommands(manager, Mock())

    commands.usage(CommandContext("usage", interaction), scope)

    report = interaction.info.call_args.args[0]
    assert "Reported tokens: 300 input · 30 output · 330 total\n" in report
    assert "2 sessions · 0 completed runs · 2 model turns" in report
    assert "Skipped 8 unreadable saved sessions." in report
    with closing(sqlite3.connect(database)) as connection:
        assert dict(connection.execute("SELECT id, session FROM sessions")) == snapshots


def test_usage_all_reports_identical_workspace_and_session_totals_once():
    """A workspace with only the active conversation shows its totals once."""
    interaction = Mock(spec=ConsoleInteraction)
    sessions = SessionManager()
    sessions.add_user_message("Show my usage.")
    commands = SessionCommands(sessions, Mock())

    commands.usage(CommandContext("usage", interaction), "all")

    report = interaction.info.call_args.args[0]
    assert "Workspace usage\nSame totals as the current session." in report
    assert report.count("Totals:") == 1
    assert "No completed run recorded." in report


def test_usage_session_completes_saved_ids_and_reads_without_resuming():
    """Select a saved session by its completion and leave the active session selected."""
    interaction = Mock(spec=ConsoleInteraction)
    store = MemorySessionStore()
    session = Session(
        name="Prior topic",
        model="saved-model",
        tokens=110,
        context_window=512,
        messages=[Message(role="user", content="Earlier question")],
    )
    saved_id = store.save(session)
    sessions = SessionManager(session_store=store)
    active = sessions.session.id
    provider = SessionCommands(sessions, Mock())
    manager = CommandManager(interaction=interaction)
    manager.register_provider(provider)
    completer = CompletionManager(
        (CommandCompletionAdapter(lambda: manager.commands, providers=(provider,)),),
    )

    completions = list(completer.get_completions(Document("/usage session "), Mock()))
    manager.call("usage", f"session {saved_id}")

    assert [item.text for item in completions] == [saved_id]
    assert "Prior topic" in completions[0].display_text
    assert "Session usage · Prior topic" in interaction.info.call_args.args[0]
    assert "Model: saved-model · Context: 110 / 512 tokens" in interaction.info.call_args.args[0]
    assert sessions.session.id == active

    manager.call("usage", f"session {active}")
    assert "Session usage · " in interaction.info.call_args.args[0]
    manager.call("usage", f"overall {saved_id}")
    assert "requires the session scope" in interaction.report.call_args.args[0].detail
    manager.call("usage", "session missing")
    assert "not found" in interaction.report.call_args.args[0].detail


def test_usage_command_shows_an_empty_turn_and_offers_scope_completion():
    """An empty session has no last turn and completion offers the supported scopes."""
    interaction = Mock(spec=ConsoleInteraction)
    provider = SessionCommands(SessionManager(), Mock())
    manager = CommandManager(interaction=interaction)
    manager.register_provider(provider)
    completer = CompletionManager(
        (CommandCompletionAdapter(lambda: manager.commands, providers=(provider,)),),
    )

    manager.call("usage", "last")

    assert "No completed run recorded." in interaction.info.call_args.args[0]
    assert "No model request recorded." in interaction.info.call_args.args[0]
    assert {item.text for item in completer.get_completions(Document("/usage "), Mock())} >= {
        "session",
        "overall",
        "last",
        "all",
    }


def test_usage_command_respects_workspace_ownership():
    """Exclude foreign snapshots from totals and deny explicit access to them."""
    store = MemorySessionStore()
    foreign_id = store.save(
        Session(workspace_id="other", messages=[Message(role="user", content="secret")]),
    )
    manager = SessionManager(session_store=store, workspace_id="owner")
    interaction = Mock(spec=ConsoleInteraction)
    commands = SessionCommands(manager, Mock())

    with pytest.raises(CommandArgumentError, match="belongs to workspace"):
        commands.usage(CommandContext("usage", interaction), "session", session_id=foreign_id)
    commands.usage(CommandContext("usage", interaction), "overall")

    report = interaction.info.call_args.args[0]
    assert "0 sessions" in report
    assert "Skipped 1 unreadable saved session." in report
    assert "other" not in report


def test_session_commands_list_resume_rename_and_reset_sessions():
    """Use a listed ID to restore the selected prompts, then clear them for a fresh session."""
    interaction = Mock(spec=ConsoleInteraction)
    store = MemorySessionStore()
    first = Session(name="First topic", name_source="user", model="served-model", tokens=1234)
    first.add_message(Message(role="user", content="Prior question"))
    first_id = store.save(first)
    second_id = store.save(
        Session(
            name="Second topic",
            name_source="user",
            messages=[Message(role="user", content="Second question")],
        ),
    )
    sessions = SessionManager(session_store=store)
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(sessions, Mock()))

    manager.call("sessions")
    listed = list(interaction.table.call_args.args[0])
    manager.call("resume", listed[0].id)
    assert sessions.session.model == "served-model"
    manager.call("rename", '"Renamed topic"')
    manager.call("new")

    assert interaction.table.call_args.kwargs["columns"] == (
        "id",
        "name",
        "updated_at",
        "message_count",
    )
    assert interaction.table.call_args.kwargs["no_wrap_columns"] == ("id",)
    assert interaction.table.call_args.kwargs["wrap"] is False
    assert interaction.table.call_args.kwargs["max_width"] is None
    assert [(session.id, session.name) for session in listed] == [
        (first_id, "First topic"),
        (second_id, "Second topic"),
    ]
    interaction.user.assert_called_once_with("Prior question")
    assert interaction.replace_input_history.call_args_list == [call(("Prior question",)), call(())]
    assert store.load(first_id).name == "Renamed topic"
    assert sessions.session.model is None
    assert sessions.session.messages == []
    assert sessions.session.tokens == 0


@pytest.mark.parametrize("command", ["/resume ", "/sessions resume "])
def test_resume_completion_excludes_the_active_session(command):
    """Resume offers saved conversations other than the one currently open."""
    interaction = Mock(spec=ConsoleInteraction)
    store = MemorySessionStore()
    first = Session(id="first", messages=[Message(role="user", content="First topic")])
    second = Session(id="second", messages=[Message(role="user", content="Second topic")])
    store.save(first)
    store.save(second)
    sessions = SessionManager(session_store=store)
    provider = SessionCommands(sessions, Mock())
    manager = CommandManager(interaction=interaction)
    manager.register_provider(provider)
    completer = CompletionManager(
        (CommandCompletionAdapter(lambda: manager.commands, providers=(provider,)),),
    )

    manager.call("rename", '"A draft name"')
    assert {item.text for item in completer.get_completions(Document(command), Mock())} == {
        first.id,
        second.id,
    }

    manager.call("resume", first.id)
    assert [item.text for item in completer.get_completions(Document(command), Mock())] == [
        second.id,
    ]
    assert first.id in {
        item.text for item in completer.get_completions(Document("/export "), Mock())
    }


@pytest.mark.parametrize("command", ["/resume ", "/sessions resume "])
def test_resume_completion_browses_and_filters_the_full_saved_history(command):
    """Browsing and title searches reach older sessions beyond the normal completion limit."""
    interaction = Mock(spec=ConsoleInteraction)
    store = MemorySessionStore()
    oldest = Session(
        id="oldest-session",
        name="Original plan",
        name_source="user",
        messages=[Message(role="user", content="Make a plan")],
    )
    store.save(oldest)
    for number in range(102):
        store.save(
            Session(
                id=f"review-{number:03}",
                name="Design review",
                name_source="user",
                messages=[Message(role="user", content="Review the design")],
            ),
        )
    sessions = SessionManager(session="review-025", session_store=store)
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(sessions, Mock()))
    completer = CompletionManager((manager.completion_adapter,))

    manager.call("sessions")
    listed = interaction.table.call_args.args[0]
    expected = [entry.id for entry in reversed(list(listed)) if entry.id != sessions.session.id]

    def complete(fragment=""):
        """Read the IDs offered by the real command completer."""
        return [
            item.text for item in completer.get_completions(Document(command + fragment), Mock())
        ]

    assert complete() == expected
    assert expected[-1] == oldest.id
    assert complete("dEsIgN") == expected[:-1]
    assert complete("original") == [oldest.id]
    assert complete("oldest-session") == [oldest.id]


def test_sessions_namespace_matches_shortcuts_and_renames_stored_sessions():
    """The session namespace exposes lifecycle commands and the current-session export shortcut."""
    interaction = Mock(spec=ConsoleInteraction)
    store = MemorySessionStore()
    active = Session(name="Active", name_source="user", model="served-model")
    stored = Session(name="Stored", name_source="user", model="resumed-model")
    active.add_message(Message(role="user", content="Current question"))
    stored.add_message(Message(role="user", content="Prior question"))
    active_id = store.save(active)
    stored_id = store.save(stored)
    sessions = SessionManager(session=active, session_store=store)
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(sessions, Mock()))

    manager.call("sessions")
    manager.call("sessions", f'rename {stored_id} "Renamed stored"')
    manager.call("sessions", f"resume {stored_id}")
    assert sessions.session.model == "resumed-model"
    manager.call("sessions", "new")

    assert interaction.table.call_args.kwargs["columns"] == (
        "id",
        "name",
        "updated_at",
        "message_count",
    )
    assert store.load(stored_id).name == "Renamed stored"
    assert active_id != sessions.session.id
    assert sessions.session.model is None
    commands = {command.name: command for command in manager.commands}
    assert "session" in commands
    assert "sessions" in commands
    assert "export" in commands


def test_active_run_rejects_commands_that_replace_or_rename_its_session():
    """Active runs keep session replacement and active-session rename at a safe boundary."""
    interaction = Mock(spec=ConsoleInteraction)
    store = MemorySessionStore()
    active = Session(id="active-session", name="Active", name_source="user")
    active.add_message(Message(role="user", content="Current question"))
    store.save(active)
    other = Session(id="other-session", name="Other", name_source="user")
    other.add_message(Message(role="user", content="Prior question"))
    other_id = store.save(other)
    sessions = SessionManager(session=active, session_store=store)
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(sessions, Mock()))
    manager.set_capability_provider(lambda: frozenset({CommandCapability.RUN_ACTIVE}))

    manager.call("new")
    manager.call("rename", '"Changed name"')
    manager.call("resume", other_id)
    manager.call("sessions", "new")
    manager.call("sessions", f"resume {other_id}")
    manager.call("session", 'rename "Changed name"')
    manager.call("sessions", f'rename {active.id} "Changed name"')

    assert sessions.session is active
    assert sessions.session.name == "Active"
    assert store.load(active.id).name == "Active"
    assert store.load(other_id).name == "Other"
    assert {"session", "sessions", "new", "rename", "resume"}.isdisjoint(
        command.name for command in manager.active_commands
    )


def test_sessions_export_completes_persisted_ids_after_the_export_action():
    """Session completion defers export arguments until an export action is selected."""
    interaction = Mock(spec=ConsoleInteraction)
    store = MemorySessionStore()
    store.save(Session(id="saved-session", messages=[Message(role="user", content="Saved")]))
    provider = SessionCommands(SessionManager(session_store=store), Mock())
    manager = CommandManager(interaction=interaction)
    manager.register_provider(provider)
    completer = CompletionManager(
        (CommandCompletionAdapter(lambda: manager.commands, providers=(provider,)),),
    )

    completions = list(completer.get_completions(Document("/sessions export saved"), Mock()))
    session_operations = list(completer.get_completions(Document("/session "), Mock()))
    sessions_operations = list(completer.get_completions(Document("/sessions "), Mock()))
    session_actions = list(completer.get_completions(Document("/session ex"), Mock()))
    sessions_actions = list(completer.get_completions(Document("/sessions ex"), Mock()))
    session_parameters = list(completer.get_completions(Document("/session export "), Mock()))
    session_positional_formats = list(
        completer.get_completions(Document("/session export output.md "), Mock()),
    )
    session_formats = list(completer.get_completions(Document("/session export format="), Mock()))
    export_session_ids = list(completer.get_completions(Document("/export "), Mock()))
    export_parameters = list(completer.get_completions(Document("/export saved-session "), Mock()))
    export_formats = list(
        completer.get_completions(Document("/export saved-session format="), Mock()),
    )
    sessions_start = list(completer.get_completions(Document("/sessions export "), Mock()))
    sessions_parameters = list(
        completer.get_completions(Document("/sessions export saved-session "), Mock()),
    )
    sessions_positional_formats = list(
        completer.get_completions(Document("/sessions export saved-session output.md "), Mock()),
    )
    sessions_formats = list(
        completer.get_completions(Document("/sessions export saved-session format="), Mock()),
    )

    assert [completion.text for completion in completions] == ["saved-session"]
    assert {completion.text for completion in session_operations} == {"rename", "export"}
    assert {completion.text for completion in sessions_operations} == {
        "new",
        "resume",
        "rename",
        "show",
        "export",
    }
    assert [completion.text for completion in session_actions] == ["export"]
    assert [completion.text for completion in sessions_actions] == ["export"]
    assert {completion.text for completion in session_parameters} == {"destination=", "format="}
    assert {completion.text for completion in session_formats} == {
        "format=archive",
        "format=markdown",
    }
    assert {completion.text for completion in session_positional_formats} == {
        "archive",
        "markdown",
    }
    assert {completion.text for completion in export_session_ids} == {
        "saved-session",
        "destination=",
        "format=",
    }
    assert {completion.text for completion in export_parameters} == {"destination=", "format="}
    assert {completion.text for completion in export_formats} == {
        "format=archive",
        "format=markdown",
    }
    assert {completion.text for completion in sessions_start} == {
        "saved-session",
        "destination=",
        "format=",
    }
    assert {completion.text for completion in sessions_parameters} == {"destination=", "format="}
    assert {completion.text for completion in sessions_positional_formats} == {
        "archive",
        "markdown",
    }
    assert {completion.text for completion in sessions_formats} == {
        "format=archive",
        "format=markdown",
    }


@pytest.mark.parametrize("report_effort", [False, True])
def test_session_command_and_sessions_show_display_current_operational_state(report_effort):
    """Current-session commands display live state without persisting or restoring history."""
    interaction = Mock(spec=ConsoleInteraction)
    active = Session(
        name="Active topic",
        name_source="user",
        model="served-model",
        tokens=1234,
        context_window=8192,
        workspace_id="workspace",
        instruction_working_directory="/project",
        active_skills=[("review", "/skills/review")],
        revision=2,
    )
    active.add_message(Message(role="user", content="Continue the work."))
    sessions = SessionManager(session=active)
    manager = CommandManager(interaction=interaction)
    preference = Mock(return_value=ModelPreference(model="next-model", reasoning_effort="deep-v2"))
    manager.register_provider(
        SessionCommands(sessions, Mock(), model_preference=preference if report_effort else None),
    )

    manager.call("session")
    manager.call("sessions", "show")
    sessions.new_session()
    preference.return_value = None
    manager.call("session")

    shown = interaction.table.call_args_list
    assert shown[0].kwargs == {
        "title": "Current session:",
        "columns": ("field", "value"),
    }
    assert {row["field"]: row["value"] for row in shown[0].args[0]} == {
        "ID": active.id,
        "Name": "Active topic",
        "Model": "next-model" if report_effort else "served-model",
        "Context": "1,234 / 8,192 tokens (15.1%)",
        **({"Reasoning": "deep-v2"} if report_effort else {}),
        "Conversation items": 1,
        "Compactions": 0,
        "Recovery": "Recovery required: query_model",
        "Active skills": "review",
        "Workspace": "workspace",
        "Instruction directory": "/project",
        "Persistence": "Persisted",
    }
    assert shown[1] == shown[0]
    assert {row["field"]: row["value"] for row in shown[2].args[0]} == {
        "ID": sessions.session.id,
        "Name": "Untitled",
        "Model": "Backend default",
        "Context": "0 tokens (capacity unknown)",
        **({"Reasoning": "default"} if report_effort else {}),
        "Conversation items": 0,
        "Compactions": 0,
        "Recovery": "Ready",
        "Active skills": "None",
        "Workspace": "Unassigned",
        "Instruction directory": "Not recorded",
        "Persistence": "Unpersisted",
    }


def test_sessions_namespace_validates_action_arguments():
    """Namespaced session operations reject incomplete and incompatible arguments."""
    interaction = Mock(spec=ConsoleInteraction)
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(SessionManager(), Mock()))

    manager.call("sessions", "new unexpected")
    assert "new operation does not accept arguments" in interaction.report.call_args.args[0].detail
    manager.call("sessions", "resume")
    assert "resume operation requires a session ID" in interaction.report.call_args.args[0].detail
    manager.call("sessions", "resume session-id unexpected")
    assert (
        "resume operation does not accept a destination"
        in interaction.report.call_args.args[0].detail
    )
    manager.call("sessions", "rename session-id")
    assert "rename operation requires a new name" in interaction.report.call_args.args[0].detail
    manager.call("sessions", 'rename missing-session "Renamed"')
    assert "Session 'missing-session' was not found" in interaction.report.call_args.args[0].detail
    manager.call("sessions", "show unexpected")
    assert "show operation does not accept arguments" in interaction.report.call_args.args[0].detail
    manager.call("session", "name=unexpected")
    assert (
        "session status view does not accept arguments"
        in interaction.report.call_args.args[0].detail
    )
    manager.call("session", "export session_id=saved")
    assert "Unknown parameter 'session_id'" in interaction.report.call_args.args[0].detail
    manager.call("session", "rename destination=first name=second")
    assert "rename operation accepts only one session name" in (
        interaction.report.call_args.args[0].detail
    )
    manager.call("session", "export name=unexpected")
    assert "export operation accepts a destination, not a name" in (
        interaction.report.call_args.args[0].detail
    )
    manager.call("sessions", "export saved-session name=unexpected")
    assert "export operation accepts a destination, not a name" in (
        interaction.report.call_args.args[0].detail
    )
    manager.call("sessions", "rename session-id destination=first name=second")
    assert "rename operation accepts only one session name" in (
        interaction.report.call_args.args[0].detail
    )
    manager.call("sessions", "format=archive")
    assert "sessions list does not accept arguments" in interaction.report.call_args.args[0].detail
    manager.call("sessions", "export")
    assert "export operation requires a session ID" in interaction.report.call_args.args[0].detail
    manager.call("sessions", 'rename session-id "Renamed" format=archive')
    assert "rename operation does not accept an export format" in (
        interaction.report.call_args.args[0].detail
    )
    manager.call("session", 'rename "Renamed" format=archive')
    assert "rename operation does not accept an export format" in (
        interaction.report.call_args.args[0].detail
    )


def test_session_rename_alias_matches_explicit_and_generated_rename_commands():
    """The singular session namespace preserves explicit and generated renaming behavior."""
    interaction = Mock(spec=ConsoleInteraction)
    generator = Mock()
    generator.generate.return_value = "Generated topic"
    sessions = SessionManager(interaction=interaction)
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(sessions, generator))

    manager.call("session", 'rename "Renamed topic"')
    sessions.add_user_message("Describe this repository")
    sessions.add_message(Message(role="assistant", content="It is a conversation loop."))
    manager.call("session", "rename")

    assert generator.generate.call_args.args == (
        "Describe this repository",
        "It is a conversation loop.",
        None,
    )
    assert sessions.session.name == "Generated topic"
    assert interaction.info.call_args_list[0] == (("Renamed session to 'Renamed topic'.",), {})


def test_resume_reports_unknown_session_ids():
    """Invalid resumes report argument warnings and leave the editor's history alone."""
    interaction = Mock(spec=ConsoleInteraction)
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(SessionManager(), Mock()))

    manager.call("resume")
    assert "Field required" in interaction.report.call_args.args[0].detail
    manager.call("resume", "missing-id")

    assert "Session 'missing-id' was not found" in interaction.report.call_args.args[0].detail
    interaction.replace_input_history.assert_not_called()


def test_export_command_writes_a_markdown_transcript_for_the_active_session(tmp_path):
    """Export includes the owning workspace and known timestamps for the active session."""
    interaction = Mock(spec=ConsoleInteraction)
    workspace = Workspace(tmp_path, tmp_path, "work-id", "Research\n# Notes", "user", 1, 1)
    active = Session(
        name="Current session",
        name_source="user",
        workspace_id=workspace.id,
        created_at=datetime(2026, 8, 20, tzinfo=UTC),
        messages=[Message(role="user", content="Export this conversation.")],
    )
    manager = CommandManager(interaction=interaction)
    manager.register_provider(
        SessionCommands(SessionManager(session=active), Mock(), export_workspace=lambda: workspace),
    )
    target = tmp_path / "current.md"

    manager.call("session", f"export {shlex.quote(str(target))}")

    transcript = target.read_text(encoding="utf-8")
    assert "Export this conversation." in transcript
    assert '- Workspace: JSON `"Research\\n# Notes"`' in transcript
    assert f"- Workspace path: `{workspace.root}`" in transcript
    assert "- Created at: 2026-08-20T00:00:00+00:00" in transcript
    assert "- Last updated at:" not in transcript
    interaction.info.assert_called_once_with(
        f"Exported session 'Current session' to {target.resolve()}.",
    )
    interaction.prompt.assert_not_called()


def test_active_export_keeps_metadata_and_conversation_from_one_revision(tmp_path, monkeypatch):
    """Keep the selected snapshot consistent when a session update lands during export."""
    interaction = Mock(spec=ConsoleInteraction)
    active_at = datetime(2026, 8, 20, tzinfo=UTC)
    renamed_at = active_at + timedelta(seconds=1)
    monkeypatch.setattr(memory_store_module, "utc_now", Mock(side_effect=(active_at, renamed_at)))
    workspace = Workspace(tmp_path, tmp_path, "work-id", "Research", "user", 1, 1)
    sessions = SessionManager(
        session=Session(name="Original", name_source="user", created_at=active_at),
        workspace_id=workspace.id,
    )
    sessions.add_user_message("Original conversation.")

    def export_workspace():
        """Settle a pending name update while workspace metadata is being read."""
        sessions.rename_session("New session name")
        return workspace

    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(sessions, Mock(), export_workspace=export_workspace))
    target = tmp_path / "session.zip"

    manager.call("session", f'export "{target}" format=archive')

    with ZipFile(target) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        serialized = json.loads(archive.read("session.json"))
    assert serialized["name"] == "Original"
    assert manifest["updated_at"] == active_at.isoformat()
    assert sessions.session.name == "New session name"
    assert sessions.session.updated_at == renamed_at


def test_export_command_generates_a_markdown_filename_when_destination_is_omitted(
    tmp_path,
    monkeypatch,
):
    """An omitted destination writes a deterministic session-named file in the current folder."""
    interaction = Mock(spec=ConsoleInteraction)
    active = Session(
        id="active_session-id",
        name="Current session",
        name_source="user",
        messages=[Message(role="user", content="Export to the generated filename.")],
    )
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(SessionManager(session=active), Mock()))
    monkeypatch.chdir(tmp_path)

    manager.call("session", "export")

    target = tmp_path / "loop-session-active_session-id.md"
    assert "Export to the generated filename." in target.read_text(encoding="utf-8")
    interaction.info.assert_called_once_with(f"Exported session 'Current session' to {target}.")


def test_export_alias_writes_the_current_session_transcript(tmp_path):
    """The root export command accepts a named destination for the active session."""
    interaction = Mock(spec=ConsoleInteraction)
    active = Session(
        id="active",
        name="Current session",
        name_source="user",
        messages=[Message(role="user", content="Export this conversation.")],
    )
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(SessionManager(session=active), Mock()))
    target = tmp_path / "current session.md"

    manager.call("export", f'destination="{target}"')

    assert "Export this conversation." in target.read_text(encoding="utf-8")
    interaction.info.assert_called_once_with(
        f"Exported session 'Current session' to {target.resolve()}.",
    )


def test_export_command_selects_a_persisted_session_without_resuming_it(tmp_path):
    """The root export accepts positional and named options for a saved session."""
    interaction = Mock(spec=ConsoleInteraction)
    store = MemorySessionStore()
    active = Session(id="active", name="Active", name_source="user")
    saved = Session(
        id="saved",
        name="Saved",
        name_source="user",
        messages=[Message(role="user", content="Export the selected conversation.")],
    )
    store.save(saved)
    sessions = SessionManager(session=active, session_store=store)
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(sessions, Mock()))
    positional_target = tmp_path / "selected-positional.zip"
    named_target = tmp_path / "selected-named.zip"

    manager.call("export", f"saved {shlex.quote(str(positional_target))} archive")
    manager.call("export", f'saved destination="{named_target}" format=archive')

    assert sessions.session is active
    for target in (positional_target, named_target):
        with ZipFile(target) as archive:
            serialized = json.loads(archive.read("session.json"))
        assert serialized["messages"][0]["data"]["content"] == ("Export the selected conversation.")
    assert interaction.info.call_count == 2


@pytest.mark.parametrize("session_id", ["../escape", "é", chr(0xD800), "x" * 101])
def test_export_command_keeps_generated_filename_safe_for_unusual_session_ids(
    tmp_path,
    monkeypatch,
    session_id,
):
    """Generated filenames remain local when a session ID is unsafe or unusually long."""
    interaction = Mock(spec=ConsoleInteraction)
    manager = CommandManager(interaction=interaction)
    manager.register_provider(
        SessionCommands(SessionManager(session=Session(id=session_id)), Mock()),
    )
    monkeypatch.chdir(tmp_path)

    manager.call("session", "export")

    exports = list(tmp_path.glob("loop-session-*.md"))
    assert len(exports) == 1
    assert exports[0].parent == tmp_path
    assert len(exports[0].stem.removeprefix("loop-session-")) == 64


def test_export_command_prompts_before_replacing_generated_destination(tmp_path, monkeypatch):
    """A collision on the generated filename offers destination choices and defaults to cancel."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt.return_value = "cancel"
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(SessionManager(session=Session(id="active")), Mock()))
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "loop-session-active.md"
    target.write_text("Keep this file.", encoding="utf-8")

    manager.call("session", "export")

    assert target.read_text(encoding="utf-8") == "Keep this file."
    interaction.prompt.assert_called_once_with(
        "Replace the existing file?",
        exit_commands=None,
        choices={
            "cancel": "No",
            "replace": "Yes",
            "numbered": "Save a numbered copy",
            "path": "Choose a different path",
        },
        index={"cancel": "N", "replace": "Y", "numbered": "A", "path": "P"},
        default="cancel",
    )


@pytest.mark.parametrize("use_sqlite", [False, True])
def test_export_command_reads_saved_session_without_resuming_and_writes_archive(
    tmp_path,
    monkeypatch,
    use_sqlite,
):
    """Archive a saved session with its owning workspace and durable activity timestamps."""
    interaction = Mock(spec=ConsoleInteraction)
    workspace = Workspace(tmp_path, tmp_path, "work-id", "Research", "user", 1, 1)
    if use_sqlite:
        store = SQLiteSessionStore(tmp_path / "store" / "sessions.db", workspace_id=workspace.id)
        store_module = sqlite_store_module
    else:
        store = MemorySessionStore()
        store_module = memory_store_module
    created = datetime(2026, 8, 20, tzinfo=UTC)
    first_save = created + timedelta(hours=1)
    activity = created + timedelta(days=1)
    bookkeeping = activity + timedelta(days=1)
    active = Session(id="active", name="Active", name_source="user")
    saved = Session(
        id="saved",
        name="Saved",
        name_source="user",
        workspace_id=workspace.id,
        created_at=created,
        messages=[Message(role="user", content="Saved conversation.")],
    )
    clock = Mock(side_effect=(first_save, activity, bookkeeping))
    monkeypatch.setattr(store_module, "utc_now", clock)
    store.save(saved)
    saved.add_message(Message(role="assistant", content="Saved response."))
    store.save(saved)
    saved.rename("Updated name")
    store.save(saved, preserve_updated_at=True)
    sessions = SessionManager(session=active, session_store=store, workspace_id=workspace.id)
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(sessions, Mock(), export_workspace=lambda: workspace))
    monkeypatch.chdir(tmp_path)

    manager.call("sessions", "export saved format=archive")

    target = tmp_path / "loop-session-saved.zip"
    assert sessions.session is active
    with ZipFile(target) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        serialized = json.loads(archive.read("session.json"))
    assert manifest["session_id"] == "saved"
    assert manifest["workspace_name"] == workspace.name
    assert manifest["workspace_path"] == str(workspace.root)
    assert manifest["created_at"] == saved.created_at.isoformat() == created.isoformat()
    assert manifest["updated_at"] == saved.updated_at.isoformat() == activity.isoformat()
    assert serialized["id"] == "saved"
    interaction.info.assert_called_once_with(
        f"Exported session 'Updated name' to {target.resolve()}.",
    )


def test_sessions_export_writes_a_saved_session_to_a_quoted_destination(tmp_path):
    """The plural command exports a selected session to a path containing spaces."""
    interaction = Mock(spec=ConsoleInteraction)
    store = MemorySessionStore()
    active = Session(id="active", name="Active", name_source="user")
    store.save(
        Session(
            id="saved",
            name="Saved",
            name_source="user",
            messages=[Message(role="user", content="Export the saved session.")],
        ),
    )
    sessions = SessionManager(session=active, session_store=store)
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(sessions, Mock()))
    target = tmp_path / "saved sessions.md"

    manager.call("sessions", f'export saved "{target}"')

    assert "Export the saved session." in target.read_text(encoding="utf-8")
    assert sessions.session is active


@pytest.mark.parametrize("response", [False, object()])
def test_export_command_preserves_existing_destination_when_replacement_is_declined(
    tmp_path,
    response,
):
    """Only an explicit approval permits replacing an existing export."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt.return_value = response
    manager = CommandManager(interaction=interaction)
    export_workspace = Mock()
    manager.register_provider(
        SessionCommands(SessionManager(), Mock(), export_workspace=export_workspace),
    )
    target = tmp_path / "existing.md"
    target.write_text("Keep this file.", encoding="utf-8")

    manager.call("session", f"export {shlex.quote(str(target))}")

    assert target.read_text(encoding="utf-8") == "Keep this file."
    interaction.prompt.assert_called_once()
    interaction.info.assert_called_with("Session export stopped.")
    export_workspace.assert_not_called()


def test_async_export_dispatch_keeps_file_work_off_the_event_loop(tmp_path, monkeypatch):
    """A sync export command runs in a worker while the async owner continues scheduling."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.worker_calls_routed = True
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(SessionManager(), Mock()))
    target = tmp_path / "async-export.md"
    started, release = Event(), Event()
    export_threads = []
    loop_released_worker = []
    original_export = session_commands_module.export_session

    def wait_then_export(session, store, destination, **kwargs):
        """Pause the file operation until the async owner gets a scheduling turn."""
        export_threads.append(get_ident())
        started.set()
        loop_released_worker.append(release.wait(timeout=5))
        return original_export(session, store, destination, **kwargs)

    monkeypatch.setattr(session_commands_module, "export_session", wait_then_export)

    async def dispatch():
        """Let the event loop release the simulated blocking export operation."""
        owner_thread = get_ident()
        pending = asyncio.create_task(
            manager.call_async(
                "session",
                f"export {shlex.quote(str(target))}",
                interaction=interaction,
            ),
        )
        try:
            assert await asyncio.to_thread(started.wait, 5)
            assert not pending.done()
            release.set()
            await pending
        finally:
            release.set()
        assert export_threads[0] != owner_thread

    asyncio.run(dispatch())

    assert loop_released_worker == [True]
    assert target.is_file()


def test_export_command_replaces_existing_destination_after_confirmation(tmp_path):
    """A yes response authorizes replacing the destination and reports completion."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt.return_value = "replace"
    session = Session(name="Replace session", name_source="user")
    sessions = SessionManager(session=session)
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(sessions, Mock()))
    target = tmp_path / "existing.md"
    target.write_text("Old contents.", encoding="utf-8")

    manager.call("session", f"export {shlex.quote(str(target))}")

    assert "Old contents." not in target.read_text(encoding="utf-8")
    interaction.prompt.assert_called_once()
    interaction.info.assert_called_with(
        f"Exported session 'Replace session' to {target.resolve()}.",
    )


def test_export_command_numbered_copy_keeps_occupied_and_concurrent_entries(tmp_path, monkeypatch):
    """Keep both files, skip occupied names, and retry an exclusive publication collision."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt.return_value = "numbered"
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(SessionManager(), Mock()))
    target = tmp_path / "session.zip"
    target.write_bytes(b"original")
    (tmp_path / "session-1.zip").mkdir()
    (tmp_path / "session-2.zip").symlink_to(tmp_path / "missing.zip")
    concurrent = tmp_path / "session-3.zip"
    original_link = os.link

    def occupy_at_publish(source, destination, **kwargs):
        """Create a file between the free-name check and publication."""
        if destination == concurrent:
            concurrent.write_bytes(b"concurrent")
        original_link(source, destination, **kwargs)

    monkeypatch.setattr(os, "link", occupy_at_publish)

    manager.call("session", f"export {shlex.quote(str(target))} format=archive")

    interaction.prompt.assert_called_once()
    assert target.read_bytes() == b"original"
    assert concurrent.read_bytes() == b"concurrent"
    assert (tmp_path / "session-2.zip").is_symlink()
    assert not (tmp_path / "missing.zip").exists()
    with ZipFile(tmp_path / "session-4.zip") as archive:
        assert "manifest.json" in archive.namelist()


@pytest.mark.parametrize("replacement", ["another.md", ""])
def test_export_command_offers_another_path_after_exhausting_numbered_copies(
    tmp_path,
    monkeypatch,
    replacement,
):
    """A full numbered namespace leaves the user a way to finish or cancel the write."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt.side_effect = ["numbered", replacement]
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(SessionManager(), Mock()))
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "session.md"
    target.write_bytes(b"original")
    occupied = [tmp_path / f"session-{number}.md" for number in range(1, 101)]
    for path in occupied:
        path.write_bytes(b"occupied")

    try:
        manager.call("session", "export session.md")
    finally:
        manager.close()

    interaction.report.assert_not_called()
    assert interaction.prompt.call_count == 2
    assert interaction.prompt.call_args.args[0] == "New output path:"
    assert target.read_bytes() == b"original"
    assert all(path.read_bytes() == b"occupied" for path in occupied)
    assert (tmp_path / "another.md").is_file() is bool(replacement)


def test_export_command_offers_another_path_if_the_numbered_name_is_too_long(tmp_path):
    """A filename at the filesystem limit still allows saving under a shorter name."""
    limit = os.pathconf(tmp_path, "PC_NAME_MAX")
    target = tmp_path / ("x" * (limit - len(".md")) + ".md")
    target.write_bytes(b"original")
    alternative = tmp_path / "copy.md"
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt.side_effect = ["numbered", str(alternative)]
    manager = CommandManager(
        providers=(SessionCommands(SessionManager(), Mock()),),
        interaction=interaction,
    )
    try:
        manager.call("session", f"export {shlex.quote(str(target))}")
    finally:
        manager.close()

    interaction.report.assert_not_called()
    assert interaction.prompt.call_args.args[0] == "New output path:"
    assert target.read_bytes() == b"original"
    assert alternative.is_file()


@pytest.mark.parametrize("submitted", ["new export.md", "", False])
def test_export_command_accepts_or_cancels_a_custom_path(tmp_path, monkeypatch, submitted):
    """A custom filename with spaces is literal and cancelling preserves the original."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt.side_effect = ["path", submitted]
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(SessionManager(), Mock()))
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "session.md"
    target.write_bytes(b"original")

    manager.call("session", "export session.md")

    assert target.read_bytes() == b"original"
    assert (tmp_path / "new export.md").exists() is bool(submitted)
    assert interaction.prompt.call_args == call(
        "New output path:",
        exit_commands=None,
        choices=None,
        index=None,
        default="",
    )


def test_export_command_requires_a_fresh_choice_for_an_occupied_custom_path(tmp_path, monkeypatch):
    """Choosing a different path does not authorize replacing it if it also exists."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt.side_effect = ["path", "other.md", "cancel"]
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(SessionManager(), Mock()))
    monkeypatch.chdir(tmp_path)
    target, other = tmp_path / "session.md", tmp_path / "other.md"
    target.write_bytes(b"original")
    other.write_bytes(b"other")

    manager.call("session", "export session.md")

    assert interaction.prompt.call_count == 3
    assert target.read_bytes() == b"original"
    assert other.read_bytes() == b"other"


def test_export_command_prompts_if_the_destination_appears_during_export(tmp_path, monkeypatch):
    """A raced export collision still requires a destination choice."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt.return_value = "replace"
    sessions = SessionManager(session=Session(name="Racing session", name_source="user"))
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(sessions, Mock()))
    target = tmp_path / "racing.md"
    original_export = session_commands_module.export_session
    attempts = 0

    def race_once(session, store, destination, **kwargs):
        """Create one concurrent destination before allowing the next export attempt."""
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            target.write_text("Concurrent file.", encoding="utf-8")
            raise FileExistsError(target)
        return original_export(session, store, destination, **kwargs)

    monkeypatch.setattr(session_commands_module, "export_session", race_once)

    manager.call("session", f"export {shlex.quote(str(target))}")

    assert attempts == 2
    interaction.prompt.assert_called_once()
    assert "Concurrent file." not in target.read_text(encoding="utf-8")


def test_export_command_rechecks_a_file_replaced_while_the_user_decides(tmp_path):
    """Approval for the displayed output cannot replace a different file installed during review."""
    target = tmp_path / "existing.md"
    target.write_text("First file.")
    replacement = tmp_path / "concurrent.md"
    replacement.write_text("Concurrent file.")
    interaction = Mock(spec=ConsoleInteraction)

    def answer(*_args, **_kwargs):
        """Install the new entry before returning the original choice."""
        if replacement.exists():
            replacement.replace(target)
            return "replace"
        return "cancel"

    interaction.prompt.side_effect = answer
    manager = CommandManager(
        providers=(SessionCommands(SessionManager(), Mock()),),
        interaction=interaction,
    )
    try:
        manager.call("session", f"export {shlex.quote(str(target))}")
    finally:
        manager.close()

    assert target.read_text() == "Concurrent file."
    assert interaction.prompt.call_count == 2
    interaction.warning.assert_called_once()
    interaction.info.assert_called_with("Session export stopped.")


@pytest.mark.parametrize("existing", [False, True])
def test_export_command_reports_unresolved_write_collisions(
    tmp_path,
    monkeypatch,
    existing,
):
    """Report unrelated and authorized-replace write collisions without repeating a prompt."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt.return_value = "replace"
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(SessionManager(), Mock()))
    target = tmp_path / "collision.md"
    if existing:
        target.write_text("Preserve this file.", encoding="utf-8")

    def fail_after_confirmation(*args, **kwargs):
        """Simulate a write collision that remains after replacement was authorized."""
        raise FileExistsError(target)

    monkeypatch.setattr(
        session_commands_module,
        "export_session",
        fail_after_confirmation,
    )

    manager.call("session", f"export {shlex.quote(str(target))}")

    assert target.name in interaction.report.call_args.args[0].detail
    if existing:
        assert target.read_text(encoding="utf-8") == "Preserve this file."
        interaction.prompt.assert_called_once()
    else:
        assert not target.exists()
        interaction.prompt.assert_not_called()


def test_export_command_reports_workspace_lookup_conflicts_without_retrying(tmp_path):
    """Treat a metadata lookup failure separately from an output file collision."""
    interaction = Mock(spec=ConsoleInteraction)
    manager = CommandManager(interaction=interaction)
    workspace = Workspace(tmp_path, tmp_path, "work-id", "Research", "user", 1, 1)
    export_workspace = Mock(side_effect=(FileExistsError("Workspace metadata conflict"), workspace))
    manager.register_provider(
        SessionCommands(SessionManager(), Mock(), export_workspace=export_workspace),
    )
    target = tmp_path / "session.md"

    manager.call("session", f"export {shlex.quote(str(target))}")

    export_workspace.assert_called_once_with()
    assert "Workspace metadata conflict" in interaction.report.call_args.args[0].detail
    assert not target.exists()


def test_export_command_rejects_directories_and_the_session_database(tmp_path):
    """Export validates file destinations and refuses to replace its session database."""
    interaction = Mock(spec=ConsoleInteraction)
    database = tmp_path / "sessions.sqlite"
    store = SQLiteSessionStore(database, workspace_id="workspace")
    manager = CommandManager(interaction=interaction)
    sessions = SessionManager(session_store=store)
    sessions.rename_session("Protect this session")
    sessions.add_user_message("Keep the stored conversation.")
    manager.register_provider(SessionCommands(sessions, Mock()))
    directory = tmp_path / "directory"
    directory.mkdir()

    manager.call("session", f"export {shlex.quote(str(directory))}")
    assert "destination must be a file" in interaction.report.call_args.args[0].detail
    manager.call("session", f"export {shlex.quote(str(database))}")
    assert "must not be the session database" in interaction.report.call_args.args[0].detail
    with closing(sqlite3.connect(database)) as connection:
        assert connection.execute("SELECT name FROM sessions").fetchone() == (
            "Protect this session",
        )
    interaction.prompt.assert_not_called()
    interaction.confirm.assert_not_called()


def test_export_command_reports_missing_saved_sessions_and_invalid_formats(tmp_path):
    """Export reports unavailable session IDs and unsupported direct-call formats."""
    interaction = Mock(spec=ConsoleInteraction)
    sessions = SessionManager()
    commands = SessionCommands(sessions, Mock())
    manager = CommandManager(interaction=interaction)
    manager.register_provider(commands)

    manager.call("sessions", "export missing")
    assert "Session 'missing' was not found" in interaction.report.call_args.args[0].detail
    manager.call("export", "missing")
    assert "Session 'missing' was not found" in interaction.report.call_args.args[0].detail

    with pytest.raises(CommandArgumentError, match="Unsupported session export format"):
        asyncio.run(
            commands.export_async(
                CommandContext(name="export", interaction=interaction),
                destination=str(tmp_path / "invalid.md"),
                format="pdf",
            ),
        )


def test_rename_reports_invalid_session_names():
    """Rename translates invalid domain values into standard command argument feedback."""
    interaction = Mock(spec=ConsoleInteraction)
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(SessionManager(), Mock()))

    manager.call("rename", "''")

    assert "Session name cannot be empty" in interaction.report.call_args.args[0].detail


def test_rename_without_a_name_generates_a_session_name():
    """Rename without arguments requests an explicit generated title."""
    interaction = Mock(spec=ConsoleInteraction)
    generator = Mock()
    generator.generate.return_value = "Generated topic"
    sessions = SessionManager(interaction=interaction)
    sessions.add_user_message("Describe this repository")
    sessions.add_message(Message(role="assistant", content="It is a conversation loop."))
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(sessions, generator))

    manager.call("rename")

    generator.generate.assert_called_once_with(
        "Describe this repository",
        "It is a conversation loop.",
        None,
        automatic=False,
    )
    assert sessions.session.name == "Generated topic"
    assert sessions.session.name_source == "generated"
    assert interaction.info.call_args_list == [
        (("Generating a session name...",), {}),
        (("Session name: Generated topic",), {}),
    ]


def test_rename_without_a_name_reports_a_problem_when_generation_fails():
    """Rename reports automatic naming failures without rejecting the command arguments."""
    interaction = Mock(spec=ConsoleInteraction)
    generator = Mock()
    generator.generate.side_effect = RuntimeError("Generator is unavailable")
    sessions = SessionManager(interaction=interaction)
    sessions.add_user_message("Describe this repository")
    sessions.add_message(Message(role="assistant", content="It is a conversation loop."))
    manager = CommandManager(interaction=interaction)
    manager.register_provider(SessionCommands(sessions, generator))

    manager.call("rename")

    problem = interaction.report.call_args.args[0]
    assert problem.code == "session.name_generation_failed"
    assert problem.title == "Could not generate session name"
    assert problem.detail == "Could not generate the session name."
    assert problem.severity == "warning"
    assert problem.retryable is True
    assert problem.operation == "generate_session_name"
    interaction.warning.assert_not_called()
