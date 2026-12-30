"""Verify application directory reporting and operational exports."""

import asyncio
import json
import shlex
from contextlib import closing
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from prompt_toolkit.document import Document
from rich.text import Text

from loop import CommandCompletionAdapter, CompletionManager
from loop.application import ApplicationPaths
from loop.application.commands import ApplicationCommands
from loop.application.doctor import Doctor
from loop.application.maintenance import ApplicationMaintenanceRequested
from loop.commands import Command, CommandArgumentError, CommandContext
from loop.conversation.interaction import ApprovalInteraction
from loop.execution.sandbox import SandboxHealth
from loop.interaction import ConsoleInteraction
from loop.permissions import PermissionManager, SQLitePermissionAudit
from loop.telemetry import get_telemetry, set_telemetry
from loop.workspace import Workspace


@pytest.fixture
def application(tmp_path):
    """Return application commands with bound isolated path references."""
    project = tmp_path / "project"
    project.mkdir()
    paths = ApplicationPaths(tmp_path / "config", tmp_path / "data", tmp_path / "state")
    workspace_paths = paths.for_workspace("workspace-id", project)
    workspace = Workspace(project, project, "workspace-id", "project", "directory", 1, 1)
    doctor = Mock(spec=Doctor, show_async=AsyncMock())
    health = Mock(return_value=SandboxHealth("ready", "Built-in sandbox."))
    return ApplicationCommands(
        paths,
        workspace_paths,
        workspace,
        doctor,
        health,
        main_app=True,
    ), paths


def _call_app(commands, context, *tokens, **options):
    """Invoke the registered async application command using shell-like argument text."""
    registration = commands.get_commands()[0]
    command = Command(registration.function).registered(name=registration.name)
    arguments = shlex.join(
        [*map(str, tokens), *(f"{key}={value}" for key, value in options.items())],
    )
    asyncio.run(command.call_async(arguments, context))


def test_dirs_prints_only_existing_global_and_workspace_paths(application):
    """Directory reporting omits paths that have not been created yet."""
    commands, paths = application
    interaction = Mock()
    paths.configuration_root.mkdir()
    paths.operational_log.parent.mkdir(parents=True)
    paths.operational_log.write_text("record\n", encoding="utf-8")

    _call_app(commands, CommandContext("app", interaction))

    rows = interaction.table.call_args.args[0]
    assert {row["name"] for row in rows} == {
        "Configuration",
        "State",
        "Operational log",
        "Active workspace ID",
    }
    title = interaction.table.call_args.kwargs["title"]
    assert isinstance(title, Text)
    assert title.plain == "Application directories for project:"
    assert len(title.spans) == 1
    span = title.spans[0]
    assert title.plain[span.start : span.end] == "project"
    assert str(span.style) == "bold"
    assert str(paths.configuration_root) == next(
        row["path"] for row in rows if row["name"] == "Configuration"
    )
    assert "workspace-id" == next(
        row["path"] for row in rows if row["name"] == "Active workspace ID"
    )
    assert all(Path(row["path"]).exists() for row in rows if row["name"] != "Active workspace ID")
    assert interaction.table.call_args.kwargs["columns"] == ("name", "path")
    assert commands.get_commands()[0].name == "app"


def test_logs_and_audit_export_create_files_and_filter_workspace(application, tmp_path):
    """Exports create new files and audit output is active-workspace scoped."""
    commands, paths = application
    interaction = Mock()
    context = CommandContext("app", interaction)
    log = paths.operational_log
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("record\n", encoding="utf-8")
    SQLitePermissionAudit(paths.permissions_audit).append(
        "workspace-id",
        "permission.decided",
        {"ok": True},
    )
    SQLitePermissionAudit(paths.permissions_audit).append(
        "other-workspace",
        "permission.decided",
        {"ok": False},
    )
    log_export = tmp_path / "exports" / "log.jsonl"
    audit_export = tmp_path / "exports" / "audit.jsonl"

    _call_app(commands, context, "logs", str(log_export))
    _call_app(commands, context, "audit", str(audit_export))

    exported_log = json.loads(log_export.read_text(encoding="utf-8"))
    assert exported_log["message"] == "record"
    assert exported_log["level"] == "UNKNOWN"
    audit_records = audit_export.read_text(encoding="utf-8").splitlines()
    assert len(audit_records) == 1
    assert "workspace-id" in audit_records[0]
    assert "other-workspace" not in audit_records[0]


@pytest.mark.parametrize("action", ["logs", "audit"])
@pytest.mark.parametrize("choice", ["replace", "numbered", "path", "cancel"])
def test_operational_export_resolves_an_existing_file(
    application,
    tmp_path,
    monkeypatch,
    action,
    choice,
):
    """Both operational exports respect the user's destination decision after a collision."""
    commands, _ = application
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "export.jsonl"
    target.write_text("original")
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt_async.side_effect = (
        [choice, "new export.jsonl"] if choice == "path" else [choice]
    )

    _call_app(commands, CommandContext("app", interaction), action, target)

    assert target.read_text() == ("" if choice == "replace" else "original")
    assert (tmp_path / "export-1.jsonl").is_file() is (choice == "numbered")
    assert (tmp_path / "new export.jsonl").is_file() is (choice == "path")
    assert interaction.prompt_async.await_count == (2 if choice == "path" else 1)


@pytest.mark.parametrize("action", ["logs", "audit"])
def test_operational_export_rejects_directory_destinations(application, tmp_path, action):
    """A directory is invalid even with explicit replacement authorization."""
    commands, _ = application
    interaction = Mock(spec=ConsoleInteraction)
    with pytest.raises(CommandArgumentError, match="destination must be a file"):
        _call_app(commands, CommandContext("app", interaction), action, tmp_path, force=True)
    interaction.prompt_async.assert_not_awaited()


def test_audit_export_creates_empty_file_when_no_records(application, tmp_path):
    """Audit export succeeds with nested destinations when no records exist."""
    commands, _ = application
    context = CommandContext("app", Mock())
    target = tmp_path / "nested" / "audit.jsonl"

    _call_app(commands, context, "audit", str(target))

    assert target.read_text(encoding="utf-8") == ""


@pytest.mark.parametrize("flushed", [True, False])
def test_audit_export_drains_queued_usage_and_preserves_saved_records(
    application,
    tmp_path,
    flushed,
):
    """Audit export attempts to drain queued usage, and warns if only persisted rows are available."""
    commands, paths = application
    store = SQLitePermissionAudit(paths.permissions_audit)
    store.append("workspace-id", "usage.run_completed", {"session_id": "s", "turns": 2})
    target = tmp_path / "audit.jsonl"
    interaction = Mock()
    telemetry = Mock()
    telemetry.flush.return_value = flushed
    previous = get_telemetry()
    set_telemetry(telemetry)
    try:
        _call_app(
            commands,
            CommandContext("app", interaction),
            "audit",
            str(target),
            session_id="s",
        )
    finally:
        set_telemetry(previous)

    telemetry.flush.assert_called_once()
    assert json.loads(target.read_text())["payload"]["turns"] == 2
    assert interaction.warning.called is not flushed


def test_audit_export_cannot_replace_the_live_telemetry_database(application):
    """Force applies to export destinations and preserves the active telemetry database."""
    commands, paths = application
    paths.telemetry.parent.mkdir(parents=True)
    paths.telemetry.write_bytes(b"telemetry")

    with pytest.raises(CommandArgumentError, match="must not be the telemetry database"):
        _call_app(
            commands,
            CommandContext("app", Mock()),
            "audit",
            str(paths.telemetry),
            force=True,
        )

    assert paths.telemetry.read_bytes() == b"telemetry"


def test_audit_export_rejects_an_existing_alias_of_the_telemetry_database(
    application,
    tmp_path,
    monkeypatch,
):
    """Protect the managed telemetry file before passing an export to storage."""
    commands, paths = application
    paths.telemetry.parent.mkdir(parents=True)
    paths.telemetry.write_bytes(b"telemetry")
    alias = tmp_path / "telemetry-alias.jsonl"
    alias.hardlink_to(paths.telemetry)
    export = Mock()
    monkeypatch.setattr(SQLitePermissionAudit, "export_jsonl", export)

    with pytest.raises(CommandArgumentError, match="must not be the telemetry database"):
        _call_app(commands, CommandContext("app", Mock()), "audit", str(alias), force=True)

    export.assert_not_called()
    assert paths.telemetry.read_bytes() == b"telemetry"


def test_application_commands_validate_arguments_and_empty_log(application, tmp_path):
    """Operations reject invalid destinations and create an empty export for a missing log."""
    commands, _ = application
    context = CommandContext("app", Mock())

    with pytest.raises(CommandArgumentError, match="does not accept"):
        _call_app(commands, context, "dirs", "unused")
    with pytest.raises(CommandArgumentError, match="requires"):
        _call_app(commands, context, "audit")
    target = tmp_path / "empty.log"
    _call_app(commands, context, "logs", str(target))
    assert target.read_bytes() == b""


def test_application_completion_lists_operations_and_selected_arguments(application):
    """Application completion lists operations and each operation's supported arguments."""
    commands, _ = application
    completion = CompletionManager(
        (
            CommandCompletionAdapter(
                lambda: commands.get_commands(),
                providers=(commands,),
            ),
        ),
    )

    actions = completion.get_completions(Document("/app "), Mock())
    directories = completion.get_completions(Document("/app dirs "), Mock())
    logs = completion.get_completions(Document("/app logs "), Mock())
    log_force = completion.get_completions(Document("/app logs force="), Mock())
    audit = completion.get_completions(Document("/app audit "), Mock())
    doctor = completion.get_completions(Document("/app doctor "), Mock())
    cleanup = completion.get_completions(Document("/app cleanup "), Mock())

    assert {value.text for value in actions} == {
        "dirs",
        "status",
        "doctor",
        "audit",
        "logs",
        "cleanup",
        "reset",
        "install",
        "uninstall",
        "recover",
    }
    assert list(directories) == []
    assert {value.text for value in doctor} == {"true", "false", "fix="}
    assert {value.text for value in cleanup} == {"workspace", "user", "keep_sandbox="}
    assert {value.text for value in logs} == {
        "destination=",
        "workspace_id=",
        "start_ns=",
        "end_ns=",
        "severity=",
        "event_name=",
        "force=",
    }
    assert {value.text for value in log_force} == {"force=true", "force=false"}
    assert {value.text for value in audit} == {
        "destination=",
        "workspace_id=",
        "start_ns=",
        "end_ns=",
        "event_name=",
        "session_id=",
        "decision=",
        "force=",
    }


def test_app_runs_diagnostics_and_status_inside_the_current_runtime(application):
    """Route diagnostics and measured storage status through one application command."""
    commands, paths = application
    interaction = Mock()
    context = CommandContext("app", interaction)

    asyncio.run(commands.app_async(context, "doctor", ("offline=true", "fix=false")))
    asyncio.run(commands.app_async(context, "status"))

    messages = [call.args[0] for call in interaction.info.call_args_list]
    assert f"Data  {str(paths.data_root)!r}" in messages
    assert "Sandbox [ready] Built-in sandbox." in messages
    assert "Workspace storage  0 bytes" in messages


@pytest.mark.parametrize(
    ("action", "options", "expected"),
    [
        (
            "cleanup",
            ("scope=user", "keep_sandbox=true"),
            ("clean", "--scope=user", "--keep-sandbox"),
        ),
        ("reset", ("purge=true",), ("reset", "--purge")),
        ("install", ("skip_sandbox=true",), ("install", "--skip-sandbox")),
        ("uninstall", (), ("uninstall",)),
        ("recover", ("session=--yes",), ("recover", "--session=--yes")),
    ],
)
def test_app_requests_maintenance_with_validated_options(application, action, options, expected):
    """Capture only the active profile and validated options after explicit consent to exit."""
    commands, paths = application
    interaction = Mock(
        supports_fresh_host_approval=True,
        confirm_host_async=AsyncMock(return_value=True),
    )

    with pytest.raises(ApplicationMaintenanceRequested) as result:
        asyncio.run(commands.app_async(CommandContext("app", interaction), action, options))

    assert result.value.arguments == expected
    assert result.value.paths is paths
    assert result.value.root.name == "project"
    interaction.confirm_host_async.assert_awaited_once_with(
        f"Close this Loop session and open terminal maintenance for {action}?",
    )


@pytest.mark.parametrize("terminal", [True, False])
def test_app_keeps_the_session_when_maintenance_cannot_handoff(application, terminal):
    """Require a direct terminal and consent to leave the current conversation."""
    commands, _ = application
    interaction = Mock(
        supports_fresh_host_approval=terminal,
        confirm_host_async=AsyncMock(return_value=False),
    )

    asyncio.run(commands.app_async(CommandContext("app", interaction), "cleanup"))

    if terminal:
        interaction.confirm_host_async.assert_awaited_once()
        interaction.info.assert_called_once_with("Continuing the current Loop session.")
    else:
        interaction.confirm_host_async.assert_not_awaited()
        assert "Run loop clean" in interaction.warning.call_args.args[0]


def test_app_handoff_requires_human_consent_in_yolo_mode(application, monkeypatch):
    """An active automatic policy cannot supply consent to close the session."""
    commands, paths = application
    console = ConsoleInteraction()
    decline = AsyncMock(return_value=False)
    monkeypatch.setattr(ConsoleInteraction, "supports_fresh_host_approval", True)
    monkeypatch.setattr(console, "confirm_async", decline)
    with closing(PermissionManager(paths.data_root.parent, yolo=True)) as permissions:
        interaction = ApprovalInteraction(console, permissions)

        asyncio.run(commands.app_async(CommandContext("app", interaction), "cleanup"))

    decline.assert_awaited_once_with(
        "Close this Loop session and open terminal maintenance for cleanup?",
        default=False,
    )


@pytest.mark.parametrize(
    ("action", "options", "error"),
    [
        ("unknown", (), "Unknown application operation"),
        ("status", ("extra",), "does not accept arguments"),
        ("cleanup", ("yes=true",), "Unknown parameter 'yes'"),
    ],
)
def test_app_rejects_invalid_actions_and_approval_bypasses(application, action, options, error):
    """Reject unsupported operations and offline approval switches before prompting."""
    commands, _ = application
    interaction = Mock(confirm_host_async=AsyncMock())

    with pytest.raises(CommandArgumentError, match=error):
        asyncio.run(commands.app_async(CommandContext("app", interaction), action, options))

    interaction.confirm_host_async.assert_not_awaited()


def test_log_export_streams_archives_with_filters_and_force(application, tmp_path):
    """Rotated JSON logs export oldest-first across boundaries with exact filters."""
    commands, paths = application
    paths.operational_log.parent.mkdir(parents=True, exist_ok=True)
    (paths.operational_log.parent / "app.log.2").write_text(
        '{"timestamp_ns":1,"level":"INFO","workspace_id":"workspace-id","event.name":"keep"}\n',
        encoding="utf-8",
    )
    (paths.operational_log.parent / "app.log.1").write_text(
        "malformed\n"
        '{"timestamp_ns":2,"level":"ERROR","workspace_id":"workspace-id","event.name":"skip"}\n',
        encoding="utf-8",
    )
    paths.operational_log.write_text(
        '{"timestamp_ns":3,"level":"INFO","workspace_id":"workspace-id","event.name":"keep"}\n'
        '{"timestamp_ns":4,"level":"INFO","workspace_id":"other","event.name":"keep"}\n'
        '{"timestamp_ns":"unknown","level":"INFO",'
        '"workspace_id":"workspace-id","event.name":"keep"}\n',
        encoding="utf-8",
    )
    target = tmp_path / "application logs.jsonl"
    context = CommandContext("app", Mock())

    _call_app(commands, context, "logs", str(target), "workspace-id", 1, 3, "info", "keep")
    assert [json.loads(line)["timestamp_ns"] for line in target.read_text().splitlines()] == [1, 3]
    _call_app(commands, context, "logs", str(target), force=True)
    assert any(
        json.loads(line).get("message") == "malformed" for line in target.read_text().splitlines()
    )
    with pytest.raises(CommandArgumentError, match="session_id"):
        _call_app(commands, context, "logs", str(tmp_path / "bad"), session_id="session")
    empty = tmp_path / "empty-filtered"
    _call_app(commands, context, "logs", str(empty), "workspace-id", 5, 6, "warning", "missing")
    assert empty.read_text(encoding="utf-8") == ""
    wrong_workspace = tmp_path / "wrong-workspace"
    _call_app(commands, context, "logs", str(wrong_workspace), "absent")
    assert wrong_workspace.read_text(encoding="utf-8") == ""
    wrong_event = tmp_path / "wrong-event"
    _call_app(commands, context, "logs", str(wrong_event), event_name="absent")
    assert wrong_event.read_text(encoding="utf-8") == ""


@pytest.mark.parametrize("alias", [False, True])
def test_log_export_filters_iso_timestamps_and_rejects_source_overwrite(
    application,
    tmp_path,
    alias,
):
    """Older ISO timestamps remain filterable and exports cannot replace their own input."""
    commands, paths = application
    paths.operational_log.parent.mkdir(parents=True, exist_ok=True)
    paths.operational_log.write_text(
        '{"timestamp":"1970-01-01T00:00:01+00:00","level":"INFO"}\n'
        '{"timestamp":"invalid","level":"INFO"}\n',
        encoding="utf-8",
    )
    target = tmp_path / "filtered.jsonl"
    _call_app(commands, CommandContext("app", Mock()), "logs", str(target), start_ns=1_000_000_000)
    assert json.loads(target.read_text())["timestamp_ns"] == 1_000_000_000
    source_path = paths.operational_log
    if alias:
        source_path = tmp_path / "source alias.jsonl"
        source_path.hardlink_to(paths.operational_log)
    with pytest.raises(CommandArgumentError, match="must not be"):
        _call_app(
            commands,
            CommandContext("app", Mock()),
            "logs",
            str(source_path),
            force=True,
        )


def test_audit_export_supports_all_filters_and_force(application, tmp_path):
    """Audit exports filter workspace, session, time, event, and decision without buffering."""
    commands, paths = application
    audit = SQLitePermissionAudit(paths.permissions_audit)
    audit.append("workspace-id", "permission.decided", {"session_id": "s", "decision": "allow"})
    target = tmp_path / "audit.jsonl"
    _call_app(
        commands,
        CommandContext("app", Mock()),
        "audit",
        str(target),
        "workspace-id",
        0,
        2**63 - 1,
        event_name="permission.decided",
        session_id="s",
        decision="allow",
    )
    assert len(target.read_text(encoding="utf-8").splitlines()) == 1
    filtered = tmp_path / "filtered.jsonl"
    _call_app(
        commands,
        CommandContext("app", Mock()),
        "audit",
        str(filtered),
        session_id="other",
        decision="deny",
    )
    assert filtered.read_text(encoding="utf-8") == ""
    decision_filtered = tmp_path / "decision-filtered.jsonl"
    _call_app(
        commands,
        CommandContext("app", Mock()),
        "audit",
        str(decision_filtered),
        session_id="s",
        decision="deny",
    )
    assert decision_filtered.read_text(encoding="utf-8") == ""
    _call_app(commands, CommandContext("app", Mock()), "audit", str(target), force=True)
    with pytest.raises(CommandArgumentError, match="severity"):
        _call_app(
            commands,
            CommandContext("app", Mock()),
            "audit",
            str(tmp_path / "bad"),
            severity="info",
        )
    with pytest.raises(CommandArgumentError, match="does not accept arguments"):
        _call_app(commands, CommandContext("app", Mock()), "dirs", force=True)
