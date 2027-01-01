"""Verify application runtime composition and shutdown."""

import asyncio
import gc
import json
import logging
import warnings
from contextlib import closing
from dataclasses import replace
from sqlite3 import OperationalError, connect
from threading import Event, get_ident
from types import MappingProxyType
from unittest.mock import AsyncMock, MagicMock, Mock, call

import pytest

import loop.application.runtime as runtime_module
from loop import ConsoleInteraction
from loop.application import ApplicationPaths
from loop.application.benchmark import BenchmarkCommands
from loop.application.commands import ApplicationCommands
from loop.application.runtime import ApplicationRuntime
from loop.application.verification import VerificationCommands
from loop.configuration import ApplicationSettings, ConfigurationCommands, ToolSettings
from loop.conversation import ConversationCommands, ConversationRecoveryCommands
from loop.models import ModelPreference
from loop.permissions import PermissionNamespaceError, SQLitePermissionAudit
from loop.telemetry import (
    SQLiteTelemetryAdapter,
    Telemetry,
    TelemetryRecord,
    configure_operational_logging,
)
from loop.workspace import Workspace, WorkspaceCommands
from tests.scheduling import deliver_callbacks


@pytest.fixture
def assembled(tmp_path):
    """Return initialized workspace, immutable paths, and settings."""
    project = tmp_path / "project"
    project.mkdir()
    workspace = Workspace(project, project, "workspace-id", "project", "directory", 1, 1)
    paths = ApplicationPaths(tmp_path / "config", tmp_path / "data", tmp_path / "state")
    workspace_paths = paths.for_workspace(workspace.id, project)
    settings = ApplicationSettings()
    return workspace, paths, workspace_paths, settings


@pytest.fixture
def dependencies(monkeypatch):
    """Replace runtime collaborators with composition-boundary doubles."""
    names = (
        "OpenAIBackend",
        "SQLiteTelemetryAdapter",
        "Telemetry",
        "create_default_tool_registry",
        "SQLiteSessionStore",
        "SessionManager",
        "PermissionManager",
        "CommandExecutionService",
    )
    result = {name: Mock(return_value=Mock()) for name in names}
    loop = Mock()
    active_loop = Mock()
    loop.create_default.return_value = active_loop
    result["Loop"] = loop
    for name in (
        "configure_operational_logging",
        "get_telemetry",
        "set_telemetry",
        "telemetry_activity",
    ):
        result[name] = Mock()
    active_telemetry = {"value": None}
    result["get_telemetry"].side_effect = lambda: active_telemetry["value"]
    result["set_telemetry"].side_effect = lambda value: active_telemetry.__setitem__("value", value)
    for name, replacement in result.items():
        monkeypatch.setattr(runtime_module, name, replacement)
    return result


def test_create_composes_runtime_from_bound_references(dependencies, assembled):
    """One settings snapshot and reference graph configures every runtime component."""
    workspace, paths, workspace_paths, settings = assembled
    wait_cap = 20.0
    settings = settings.model_copy(
        update={
            "app": settings.app.model_copy(
                update={"temperature": 0.2, "reasoning_effort": "medium"},
            ),
            "tools": ToolSettings(command_max_wait_seconds=wait_cap),
        },
    )
    configuration = Mock()
    repository = Mock()
    interaction = Mock()

    runtime = ApplicationRuntime.create(
        workspace,
        paths,
        workspace_paths,
        settings,
        configuration,
        repository,
        interaction,
    )

    active_loop = dependencies["Loop"].create_default.return_value
    active_loop.configure_context.assert_not_called()
    assert [
        type(item.args[0]) for item in active_loop.register_command_provider.call_args_list
    ] == [
        ConfigurationCommands,
        BenchmarkCommands,
        ApplicationCommands,
        WorkspaceCommands,
        VerificationCommands,
    ]
    logging_path = dependencies["configure_operational_logging"].call_args.args[0]
    assert logging_path == paths.operational_log
    telemetry_path = dependencies["SQLiteTelemetryAdapter"].call_args.args[0]
    session_path = dependencies["SQLiteSessionStore"].call_args.args[0]
    assert telemetry_path == paths.telemetry
    relay = dependencies["SQLiteTelemetryAdapter"].call_args.kwargs["audit_writer"]
    record = TelemetryRecord(
        record_id="one",
        timestamp_ns=10,
        observed_timestamp_ns=20,
        event_sequence=1,
        signal="audit",
        event_name="usage.run_completed",
        workspace_id=workspace.id,
    )
    relay((replace(record, event_name="permission.decided"),))
    relay((record,))
    audit_export = SQLitePermissionAudit(paths.permissions_audit).export_jsonl(
        paths.state_root / "audit.jsonl",
        workspace_id=workspace.id,
        start_ns=record.timestamp_ns,
        end_ns=record.timestamp_ns,
    )
    exported_record = json.loads(audit_export.read_text())
    assert exported_record["event_name"] == "usage.run_completed"
    assert exported_record["timestamp_ns"] == record.timestamp_ns
    assert session_path == workspace_paths.sessions
    assert dependencies["SQLiteSessionStore"].call_args.kwargs["scratch_roots"] == (
        workspace_paths.scratch_roots
    )
    assert (
        paths.session_scratch
        in dependencies["PermissionManager"].call_args.kwargs["protected_host_roots"]
    )
    assert dependencies["PermissionManager"].call_args.kwargs["user_configuration_path"] == (
        paths.user_permissions
    )
    assert dependencies["PermissionManager"].call_args.kwargs["bootstrap_pristine_policy"]
    loop_kwargs = dependencies["Loop"].create_default.call_args.kwargs
    assert loop_kwargs["context_settings"] == settings.context
    renamed = replace(workspace, name="Renamed workspace", name_source="user")
    relocated = replace(workspace, root=workspace.root.parent)
    repository.list_by_path.side_effect = (
        renamed,
        None,
        replace(workspace, id="different"),
        relocated,
    )
    assert loop_kwargs["export_workspace"]() == renamed
    assert loop_kwargs["export_workspace"]() is workspace
    assert loop_kwargs["export_workspace"]() is workspace
    assert loop_kwargs["export_workspace"]() is workspace
    assert repository.list_by_path.call_args_list == [call(workspace.root)] * 4
    tool_kwargs = dependencies["create_default_tool_registry"].call_args.kwargs
    assert tool_kwargs["settings"].user_agent == settings.web.user_agent
    assert tool_kwargs["settings"].command_default_initial_wait_seconds == wait_cap
    assert (
        tool_kwargs["settings"].command_job_runtime_limit_seconds
        == settings.tools.command_job_runtime_limit_seconds
    )
    assert tool_kwargs["settings"].command_default_poll_wait_seconds == wait_cap
    assert tool_kwargs["settings"].command_max_wait_seconds == wait_cap
    assert tool_kwargs["permission_manager"] is dependencies["PermissionManager"].return_value
    assert loop_kwargs["permission_manager"] is tool_kwargs["permission_manager"]
    assert loop_kwargs["refresh_sandbox_backend"] == (
        dependencies["CommandExecutionService"].for_host.return_value.refresh_backend
    )
    assert loop_kwargs["working_directory"] is workspace.working_directory
    assert loop_kwargs["stream"] is settings.app.stream
    assert loop_kwargs["temperature"] == 0.2
    assert loop_kwargs["reasoning_effort"] == "medium"
    assert loop_kwargs["compaction_mode"] == settings.app.compaction_mode
    assert loop_kwargs["compaction_reserve_tokens"] == settings.app.compaction_reserve_tokens
    choice = ModelPreference(model="selected", reasoning_effort="high")
    loop_kwargs["on_model_select"](choice)
    configuration.set_model_preference.assert_called_once_with(choice)
    dependencies["set_telemetry"].assert_called_once_with(dependencies["Telemetry"].return_value)

    runtime.run()
    runtime.stop()
    runtime.close()

    dependencies["Loop"].create_default.return_value.run.assert_called_once_with()
    dependencies["telemetry_activity"].assert_has_calls(
        [
            call("application.stopping", severity="info", reason="interrupted"),
            call("application.stopped", severity="info", component="main"),
        ],
    )
    dependencies["set_telemetry"].assert_called_with(None)


def test_usage_audit_failure_preserves_telemetry_and_later_audit_copies(
    dependencies,
    assembled,
    monkeypatch,
    caplog,
):
    """Keep committed receipts and report copy failures independently of telemetry health."""
    workspace, paths, workspace_paths, settings = assembled
    monkeypatch.setattr(runtime_module, "SQLiteTelemetryAdapter", SQLiteTelemetryAdapter)
    monkeypatch.setattr(runtime_module, "Telemetry", Telemetry)
    with ApplicationRuntime.create(
        workspace,
        paths,
        workspace_paths,
        settings,
        Mock(),
        Mock(),
        Mock(),
    ):
        telemetry = dependencies["set_telemetry"].call_args.args[0]
        with monkeypatch.context() as failing:
            failing.setattr(
                SQLitePermissionAudit,
                "append_batch",
                Mock(side_effect=OperationalError("private database path")),
            )
            telemetry.audit("usage.run_completed")
            flushed = telemetry.flush(2)
        telemetry.audit("usage.model_request_completed")
        resumed = telemetry.flush(2)

    assert flushed and resumed
    with closing(connect(paths.telemetry)) as database:
        receipts = database.execute(
            "SELECT event_name FROM telemetry_records WHERE signal = 'audit' ORDER BY event_sequence",
        ).fetchall()
    assert receipts == [("usage.run_completed",), ("usage.model_request_completed",)]
    mirrored = SQLitePermissionAudit(paths.permissions_audit).export_jsonl(
        paths.state_root / "audit.jsonl",
        workspace_id=workspace.id,
    )
    assert json.loads(mirrored.read_text())["event_name"] == "usage.model_request_completed"
    assert [
        record.__dict__["error.type"]
        for record in caplog.records
        if "error.type" in record.__dict__
    ] == ["usage.audit_copy_failed"]
    assert "private database path" not in caplog.text


def test_command_audit_copy_preserves_correlation_without_repeating_host_audit(
    dependencies,
    assembled,
):
    """Copy minimized activity events while leaving host outcomes to their durable writer."""
    workspace, paths, workspace_paths, settings = assembled
    with ApplicationRuntime.create(
        workspace,
        paths,
        workspace_paths,
        settings,
        Mock(),
        Mock(),
        Mock(),
    ):
        relay = dependencies["SQLiteTelemetryAdapter"].call_args.kwargs["audit_writer"]
        record = TelemetryRecord(
            record_id="one",
            timestamp_ns=10,
            observed_timestamp_ns=20,
            event_sequence=1,
            signal="audit",
            event_name="sandbox.started",
            workspace_id=workspace.id,
            session_id="session",
            attributes=MappingProxyType({"workspace_id": workspace.id, "tool_name": "run_command"}),
        )
        relay(
            (
                record,
                replace(record, event_name="host_command.executed"),
                replace(record, event_name="host_command.execution_failed"),
                replace(record, signal="trace"),
            ),
        )

    audit = SQLitePermissionAudit(paths.permissions_audit)
    target = audit.export_jsonl(paths.state_root / "all.jsonl", workspace_id=workspace.id)
    filtered = audit.export_jsonl(
        paths.state_root / "session.jsonl",
        workspace_id=workspace.id,
        session_id="session",
    )
    records = [json.loads(line) for line in target.read_text().splitlines()]
    assert [row["event_name"] for row in records] == ["sandbox.started"]
    assert filtered.read_text() == target.read_text()
    copied = records[0]
    assert copied["timestamp_ns"] == record.timestamp_ns
    assert copied["payload"] == {"session_id": "session", "tool_name": "run_command"}


@pytest.mark.parametrize("automatic_fallback", [False, True])
def test_trusted_persistent_yolo_is_announced_before_runtime_use(
    dependencies,
    assembled,
    automatic_fallback,
):
    """Startup activates trusted no-prompt policy and visibly names its configuration source."""
    workspace, paths, workspace_paths, settings = assembled
    settings = settings.model_copy(
        update={
            "app": settings.app.model_copy(
                update={"yolo": True, "yolo_auto_approve_host_fallback": automatic_fallback},
            ),
        },
    )
    permissions = dependencies["PermissionManager"]
    permissions.return_value.yolo_auto_approve_host_fallback_enabled = automatic_fallback
    configuration = Mock()
    configuration.source_for.return_value = "user"
    interaction = Mock()

    runtime = ApplicationRuntime.create(
        workspace,
        paths,
        workspace_paths,
        settings,
        configuration,
        Mock(),
        interaction,
    )

    assert permissions.call_args.kwargs["yolo"] is True
    assert permissions.call_args.kwargs["yolo_auto_approve_host_fallback"] is automatic_fallback
    warnings = [call.args[0] for call in interaction.warning.call_args_list]
    assert any("YOLO mode is active (source: user)" in warning for warning in warnings)
    assert (
        any("Automatic YOLO host fallback is active" in w for w in warnings) is automatic_fallback
    )
    runtime.close()


@pytest.mark.parametrize(
    "lookup_error",
    [OperationalError("locked catalog"), PermissionError("restricted catalog")],
)
def test_export_workspace_uses_bound_metadata_if_the_catalog_is_unavailable(
    dependencies,
    assembled,
    caplog,
    lookup_error,
):
    """Keep exporting from the bound workspace and report a failed metadata refresh safely."""
    workspace, paths, workspace_paths, settings = assembled
    repository = Mock()
    repository.list_by_path.side_effect = lookup_error
    runtime = ApplicationRuntime.create(
        workspace,
        paths,
        workspace_paths,
        settings,
        Mock(),
        repository,
        Mock(),
    )
    export_workspace = dependencies["Loop"].create_default.call_args.kwargs["export_workspace"]

    try:
        with caplog.at_level(logging.WARNING):
            exported = export_workspace()

        assert exported is workspace
        assert [record.__dict__["error.type"] for record in caplog.records] == [
            "workspace.export_metadata_unavailable",
        ]
        assert str(lookup_error) not in caplog.text
    finally:
        runtime.close()


def test_managed_yolo_suppression_is_announced_at_startup(dependencies, assembled):
    """A saved activation is reported inactive when administrator policy forbids it."""
    workspace, paths, workspace_paths, settings = assembled
    settings = settings.model_copy(update={"app": settings.app.model_copy(update={"yolo": True})})
    dependencies["PermissionManager"].return_value.yolo = False
    interaction = Mock()
    runtime = ApplicationRuntime.create(
        workspace,
        paths,
        workspace_paths,
        settings,
        Mock(),
        Mock(),
        interaction,
    )
    assert "saved YOLO setting is inactive" in interaction.warning.call_args.args[0]
    runtime.close()


def test_policy_recovery_stops_runtime_before_model_composition(dependencies, assembled):
    """A durable policy error closes owned services before any model can run."""
    workspace, paths, workspace_paths, settings = assembled
    failure = PermissionNamespaceError(workspace_paths.permissions, "Restore the policy.")
    dependencies["PermissionManager"].return_value.require_policy_ready.side_effect = failure

    with pytest.raises(PermissionNamespaceError, match="Restore the policy"):
        ApplicationRuntime.create(
            workspace,
            paths,
            workspace_paths,
            settings,
            Mock(),
            Mock(),
            Mock(),
        )

    dependencies["Loop"].create_default.assert_not_called()
    dependencies["PermissionManager"].return_value.close.assert_called_once_with()


def test_async_runtime_registers_and_binds_the_session_command_provider(
    dependencies,
    assembled,
    monkeypatch,
):
    """Async runtimes share the loop command manager with the registered controller."""
    workspace, paths, workspace_paths, settings = assembled
    interaction = Mock(spec=ConsoleInteraction)
    controller = Mock()
    controller_class = Mock(return_value=controller)
    monkeypatch.setattr(runtime_module, "SessionController", controller_class)

    runtime = ApplicationRuntime.create(
        workspace,
        paths,
        workspace_paths,
        settings,
        Mock(),
        Mock(),
        interaction,
    )

    active_loop = dependencies["Loop"].create_default.return_value
    controller_class.assert_called_once_with(
        interaction,
        input_mode=settings.conversation.input_mode,
    )
    assert isinstance(
        active_loop.register_command_provider.call_args_list[0].args[0],
        ConversationCommands,
    )
    assert isinstance(
        active_loop.register_command_provider.call_args_list[1].args[0],
        ConversationRecoveryCommands,
    )
    session_manager = dependencies["Loop"].create_default.call_args.kwargs["session_manager"]
    controller.bind_session_manager.assert_called_once_with(session_manager)
    controller.bind_command_manager.assert_called_once_with(active_loop.command_manager)
    controller.running = False
    runtime.close()


@pytest.mark.parametrize("enabled", [True, False])
def test_main_runtime_runs_startup_diagnostics_once_before_input(
    dependencies,
    assembled,
    monkeypatch,
    enabled,
):
    """The startup setting gates the pre-input health check for the interactive app."""
    workspace, paths, workspace_paths, settings = assembled
    settings = settings.model_copy(
        update={"app": settings.app.model_copy(update={"startup_diagnostics": enabled})},
    )
    events = []
    doctor = Mock(startup_async=AsyncMock(side_effect=lambda _: events.append("doctor")))
    monkeypatch.setattr(runtime_module, "Doctor", Mock(return_value=doctor))
    active_loop = dependencies["Loop"].create_default.return_value
    active_loop.run_async = AsyncMock(side_effect=lambda: events.append("run"))
    interaction = Mock()
    runtime = ApplicationRuntime.create(
        workspace,
        paths,
        workspace_paths,
        settings,
        Mock(),
        Mock(),
        interaction,
        main_app=True,
    )

    asyncio.run(runtime.run_async())
    asyncio.run(runtime.run_async())
    runtime.close()

    assert events == (["doctor"] if enabled else []) + ["run", "run"]
    if enabled:
        doctor.startup_async.assert_awaited_once_with(interaction)


def test_runtime_async_path_without_controller_awaits_loop_directly():
    """Legacy interaction compositions can use the runtime async facade directly."""
    loop = Mock()
    loop.run_async = AsyncMock()
    runtime = ApplicationRuntime(loop, Mock(), 1, cleanup_callbacks=[])

    result = asyncio.run(runtime.run_async())

    loop.run_async.assert_awaited_once_with()
    assert result is None
    runtime.close()


def test_runtime_returns_only_after_the_conversation_owner_exits():
    """The runtime reports exit only after its persistent conversation owner returns."""
    loop = Mock()
    controller = Mock(running=False)
    controller.run_async = AsyncMock()
    runtime = ApplicationRuntime(
        loop,
        Mock(),
        1,
        cleanup_callbacks=[],
        session_controller=controller,
    )

    result = asyncio.run(runtime.run_async())

    assert result is None
    controller.run_async.assert_awaited_once()
    runtime.close()


def test_create_requires_workspace_identity(dependencies, assembled):
    """Runtime assembly requires a resolved workspace identity."""
    workspace, paths, workspace_paths, settings = assembled
    configuration = Mock()
    repository = Mock()

    with pytest.raises(ValueError, match="initialized"):
        ApplicationRuntime.create(
            Workspace(workspace.root, workspace.working_directory),
            paths,
            workspace_paths,
            settings,
            configuration,
            repository,
            Mock(),
        )


def test_create_accepts_execution_service_without_close_hook(dependencies, assembled, monkeypatch):
    """Composition leaves ownership with the registry when a service has no close hook."""
    workspace, paths, workspace_paths, settings = assembled
    service = object()
    monkeypatch.setattr(
        runtime_module,
        "CommandExecutionService",
        Mock(for_host=Mock(return_value=service)),
    )

    runtime = ApplicationRuntime.create(
        workspace,
        paths,
        workspace_paths,
        settings,
        Mock(),
        Mock(),
        Mock(),
    )

    assert (
        dependencies["create_default_tool_registry"].call_args.kwargs["execution_service"]
        is service
    )
    runtime.close()


def test_apply_configuration_routes_aggregate_domain_and_scalar_changes(dependencies):
    """Backend and model operations remain explicit while scalar references update directly."""
    active_loop = Mock()
    settings = ApplicationSettings.model_validate({"app": {"debug": True, "model": "model"}})
    active_loop.apply_runtime_settings.return_value = "applied now"
    telemetry = Mock()
    runtime = ApplicationRuntime(active_loop, telemetry, 2.0)

    assert runtime.apply_configuration("backend.default_model", settings) == "applied now"
    assert runtime.apply_configuration("app.temperature", settings) == "applied now"
    assert runtime.apply_configuration("app.model", settings) == "applied now"
    assert runtime.apply_configuration("app.debug", settings) == "applied now"
    assert runtime.apply_configuration("telemetry.batch_size", settings) == "applied now"

    active_loop.replace_backend.assert_called_once_with(dependencies["OpenAIBackend"].return_value)
    assert active_loop.apply_runtime_settings.call_count == 3
    telemetry.configure.assert_called_once()


def test_apply_configuration_async_uses_async_loop_and_backend_paths(dependencies):
    """Live async updates use async model metadata and replace backend only once."""
    active_loop = Mock()
    active_loop.apply_runtime_settings_async = AsyncMock(return_value="applied now")
    active_loop.replace_backend_async = AsyncMock()
    settings = ApplicationSettings.model_validate({"app": {"model": "selected"}})
    telemetry = Mock()
    runtime = ApplicationRuntime(active_loop, telemetry, 2.0)

    async def dispatch():
        """Apply model, backend, and local telemetry settings on their actual owners."""
        assert await runtime.apply_configuration_async("app.model", settings) == "applied now"
        assert (
            await runtime.apply_configuration_async("backend.base_url", settings) == "applied now"
        )
        assert (
            await runtime.apply_configuration_async("telemetry.batch_size", settings)
            == "applied now"
        )

    asyncio.run(dispatch())

    active_loop.apply_runtime_settings_async.assert_awaited_once_with("app.model", settings)
    active_loop.replace_backend_async.assert_awaited_once_with(
        dependencies["OpenAIBackend"].return_value,
    )
    active_loop.replace_backend.assert_not_called()
    telemetry.configure.assert_called_once()


def test_apply_configuration_changes_async_batches_backend_and_model_updates(dependencies):
    """Async reload replaces one backend before applying its remaining changed paths."""
    active_loop = Mock()
    active_loop.apply_runtime_settings_async = AsyncMock(return_value="applied now")
    active_loop.replace_backend_async = AsyncMock()
    telemetry = Mock()
    runtime = ApplicationRuntime(active_loop, telemetry, 2.0)
    settings = ApplicationSettings.model_validate({"app": {"model": "selected"}})

    async def dispatch():
        """Apply mixed, scalar-only, and empty reload change sets."""
        mixed = await runtime.apply_configuration_changes_async(
            ("backend.default_model", "app.model", "telemetry.batch_size"),
            settings,
        )
        scalar = await runtime.apply_configuration_changes_async(("app.debug",), settings)
        empty = await runtime.apply_configuration_changes_async((), settings)
        return mixed, scalar, empty

    mixed, scalar, empty = asyncio.run(dispatch())

    assert mixed == {
        "backend.default_model": "applied now",
        "app.model": "applied now",
        "telemetry.batch_size": "applied now",
    }
    assert scalar == {"app.debug": "applied now"}
    assert empty == {}
    assert active_loop.replace_backend_async.await_count == 1
    assert active_loop.apply_runtime_settings_async.await_args_list == [
        call("app.model", settings),
        call("app.debug", settings),
    ]
    telemetry.configure.assert_called_once()


def test_apply_configuration_reconfigures_logging_and_retains_telemetry_owners(tmp_path):
    """Change logging and telemetry together, retaining the existing handler and writer."""
    root = logging.getLogger()
    initial_level = root.level
    path = tmp_path / "app.log"
    handler = configure_operational_logging(path, level="WARNING")
    assert handler is not None
    telemetry = Mock()
    adapter = Mock(spec=SQLiteTelemetryAdapter)
    runtime = ApplicationRuntime(
        Mock(),
        telemetry,
        2.0,
        logging_handler=handler,
        telemetry_adapter=adapter,
    )
    settings = ApplicationSettings.model_validate(
        {
            "logging": {"level": "INFO", "max_bytes": 1, "backup_count": 1},
            "telemetry": {
                "queue_capacity": 7,
                "batch_size": 3,
                "flush_seconds": 2.0,
                "sqlite_busy_timeout_ms": 19,
                "shutdown_timeout": 5.0,
            },
        },
    )
    logger = logging.getLogger("loop.test.runtime")
    paths = (
        "logging.level",
        "logging.max_bytes",
        "telemetry.batch_size",
        "telemetry.sqlite_busy_timeout_ms",
    )

    try:
        logger.warning("previous record")
        assert runtime.apply_configuration_changes(paths, settings) == dict.fromkeys(
            paths,
            "applied now",
        )
        assert handler in root.handlers
        logger.info("reconfigured record")
        assert "reconfigured record" in path.read_text(encoding="utf-8")
        assert "previous record" in path.with_suffix(".log.1").read_text(encoding="utf-8")
    finally:
        runtime.close()
        root.setLevel(initial_level)

    telemetry.configure.assert_called_once_with(queue_capacity=7, batch_size=3, flush_seconds=2.0)
    adapter.set_busy_timeout.assert_called_once_with(19)
    telemetry.close.assert_called_once_with(timeout=5.0)


def test_apply_configuration_reports_unavailable_or_startup_owned_settings():
    """Report settings whose service is absent or whose use is confined to startup."""
    runtime = ApplicationRuntime(Mock(), Mock(), 2.0)
    settings = ApplicationSettings()
    paths = ("app.startup_diagnostics", "logging.level", "telemetry.sqlite_busy_timeout_ms")
    assert runtime.apply_configuration_changes(paths, settings) == {
        "app.startup_diagnostics": "saved; applies at startup",
        "logging.level": "saved; operational logging unavailable",
        "telemetry.sqlite_busy_timeout_ms": "saved; SQLite telemetry unavailable",
    }
    runtime.close()


def test_apply_configuration_reports_saved_telemetry_after_writer_shutdown():
    """A retired telemetry owner does not turn a saved settings change into an error."""
    telemetry = Telemetry()
    adapter = Mock(spec=SQLiteTelemetryAdapter)
    runtime = ApplicationRuntime(Mock(), telemetry, 2.0, telemetry_adapter=adapter)
    assert telemetry.close()

    paths = ("telemetry.batch_size", "telemetry.sqlite_busy_timeout_ms", "app.startup_diagnostics")
    statuses = runtime.apply_configuration_changes(paths, ApplicationSettings())

    assert statuses == {
        "telemetry.batch_size": "saved; telemetry unavailable",
        "telemetry.sqlite_busy_timeout_ms": "saved; telemetry unavailable",
        "app.startup_diagnostics": "saved; applies at startup",
    }
    adapter.set_busy_timeout.assert_not_called()
    runtime.close()


def test_apply_configuration_changes_replaces_the_backend_once(dependencies):
    """Reload batches backend changes while retaining per-path runtime statuses."""
    active_loop = Mock()
    active_loop.apply_runtime_settings.return_value = "applied now"
    runtime = ApplicationRuntime(active_loop, Mock(), 2.0)

    statuses = runtime.apply_configuration_changes(
        ("backend.base_url", "backend.default_model", "app.debug"),
        ApplicationSettings(),
    )

    assert statuses == {
        "backend.base_url": "applied now",
        "backend.default_model": "applied now",
        "app.debug": "applied now",
    }
    active_loop.replace_backend.assert_called_once_with(dependencies["OpenAIBackend"].return_value)
    active_loop.apply_runtime_settings.assert_called_once_with("app.debug", ApplicationSettings())


def test_apply_configuration_changes_skips_backend_replacement_without_backend_changes(
    dependencies,
):
    """Reload applies scalar-only changes without reconstructing the backend."""
    active_loop = Mock()
    active_loop.apply_runtime_settings.return_value = "applied now"
    runtime = ApplicationRuntime(active_loop, Mock(), 2.0)

    statuses = runtime.apply_configuration_changes(("app.debug",), ApplicationSettings())

    assert statuses == {"app.debug": "applied now"}
    active_loop.replace_backend.assert_not_called()


def test_conversation_input_mode_updates_the_active_controller():
    """Configuration changes update the live controller's active-run text route."""
    controller = Mock()
    runtime = ApplicationRuntime(Mock(), Mock(), 2.0, session_controller=controller)
    settings = ApplicationSettings.model_validate({"conversation": {"input_mode": "steer"}})

    assert runtime.apply_configuration("conversation.input_mode", settings) == "applied now"
    assert controller.input_mode == "steer"


def test_conversation_input_mode_without_controller_is_saved_until_restart():
    """Input-mode changes report restart when no conversation controller exists yet."""
    runtime = ApplicationRuntime(Mock(), Mock(), 2.0)
    settings = ApplicationSettings.model_validate({"conversation": {"input_mode": "steer"}})

    assert runtime.apply_configuration("conversation.input_mode", settings) == (
        "saved; restart required"
    )
    assert asyncio.run(runtime.apply_configuration_async("conversation.input_mode", settings)) == (
        "saved; restart required"
    )
    assert runtime.apply_configuration_changes(("conversation.input_mode",), settings) == {
        "conversation.input_mode": "saved; restart required",
    }
    assert asyncio.run(
        runtime.apply_configuration_changes_async(("conversation.input_mode",), settings),
    ) == {"conversation.input_mode": "saved; restart required"}


@pytest.mark.parametrize("mode", ["sync", "async", "reload", "async_reload"])
def test_choice_display_changes_apply_to_the_active_console(dependencies, assembled, mode):
    """Apply the startup preference and update the same console through live settings."""
    workspace, paths, workspace_paths, defaults = assembled
    settings = ApplicationSettings.model_validate({"app": {"compact_choices": False}})
    console = Mock(spec=ConsoleInteraction, compact_choices=True)
    dependencies["SessionManager"].return_value.session.events = ()
    path = "app.compact_choices"

    with ApplicationRuntime.create(
        workspace,
        paths,
        workspace_paths,
        settings,
        Mock(),
        Mock(),
        console,
    ) as runtime:
        assert console.compact_choices is False
        if mode == "sync":
            status = runtime.apply_configuration(path, defaults)
        elif mode == "async":
            status = asyncio.run(runtime.apply_configuration_async(path, defaults))
        elif mode == "reload":
            status = runtime.apply_configuration_changes((path,), defaults)[path]
        else:
            status = asyncio.run(runtime.apply_configuration_changes_async((path,), defaults))[path]

    assert status == "applied now"
    assert console.compact_choices is True
    active_loop = dependencies["Loop"].create_default.return_value
    active_loop.apply_runtime_settings.assert_not_called()
    active_loop.apply_runtime_settings_async.assert_not_called()


@pytest.mark.parametrize("after_telemetry", [False, True])
def test_create_closes_only_successfully_created_telemetry(
    dependencies,
    assembled,
    after_telemetry,
):
    """Failed composition closes telemetry only after telemetry construction succeeded."""
    workspace, paths, workspace_paths, settings = assembled
    error = RuntimeError("composition failed")
    if after_telemetry:
        dependencies["Loop"].create_default.side_effect = error
    else:
        dependencies["OpenAIBackend"].side_effect = error

    with pytest.raises(RuntimeError, match="composition failed"):
        ApplicationRuntime.create(
            workspace,
            paths,
            workspace_paths,
            settings,
            Mock(),
            Mock(),
            Mock(),
        )

    if after_telemetry:
        dependencies["Telemetry"].return_value.close.assert_called_once_with(
            timeout=settings.telemetry.shutdown_timeout,
        )
    else:
        dependencies["Telemetry"].return_value.close.assert_not_called()
    dependencies["configure_operational_logging"].return_value.close.assert_called_once_with()


def test_close_without_owned_log_handler_remains_safe():
    """Injected runtimes can close telemetry without owning process logging."""
    telemetry = Mock()
    runtime = ApplicationRuntime(Mock(), telemetry, 1.0)

    runtime.close()

    telemetry.close.assert_called_once_with(timeout=1.0)


def test_failed_create_without_logging_or_telemetry_owners_is_safe(dependencies, assembled):
    """Early composition failure needs no cleanup when global owners were unavailable."""
    workspace, paths, workspace_paths, settings = assembled
    dependencies["configure_operational_logging"].return_value = None
    dependencies["OpenAIBackend"].side_effect = RuntimeError("failed")

    with pytest.raises(RuntimeError, match="failed"):
        ApplicationRuntime.create(
            workspace,
            paths,
            workspace_paths,
            settings,
            Mock(),
            Mock(),
            Mock(),
        )


def test_backend_failure_rolls_back_only_owned_logging(dependencies, assembled):
    """A backend failure removes and closes the handler acquired for the attempt."""
    workspace, paths, workspace_paths, settings = assembled
    handler = dependencies["configure_operational_logging"].return_value
    dependencies["OpenAIBackend"].side_effect = RuntimeError("backend failed")

    with pytest.raises(RuntimeError, match="backend failed"):
        ApplicationRuntime.create(
            workspace,
            paths,
            workspace_paths,
            settings,
            Mock(),
            Mock(),
            Mock(),
        )

    handler.close.assert_called_once_with()
    dependencies["set_telemetry"].assert_not_called()


def test_backend_failure_restores_owned_root_logging_state(dependencies, assembled):
    """Rollback removes the installed handler and restores the prior root level."""
    workspace, paths, workspace_paths, settings = assembled
    root = logging.getLogger()
    previous_level = root.level
    installed_level = logging.ERROR if previous_level != logging.ERROR else logging.DEBUG
    handler = Mock(spec=logging.Handler)

    def install_logging(*args, **kwargs):
        root.addHandler(handler)
        root.setLevel(installed_level)
        return handler

    dependencies["configure_operational_logging"].side_effect = install_logging
    dependencies["OpenAIBackend"].side_effect = RuntimeError("backend failed")

    try:
        with pytest.raises(RuntimeError, match="backend failed"):
            ApplicationRuntime.create(
                workspace,
                paths,
                workspace_paths,
                settings,
                Mock(),
                Mock(),
                Mock(),
            )

        assert handler not in root.handlers
        assert root.level == previous_level
        handler.close.assert_called_once_with()
    finally:
        root.removeHandler(handler)
        root.setLevel(previous_level)


def test_command_failure_closes_all_acquired_resources(dependencies, assembled):
    """Command-registration failure closes sessions, telemetry, backend, and logging."""
    workspace, paths, workspace_paths, settings = assembled
    active_loop = dependencies["Loop"].create_default.return_value
    active_loop.register_command_provider.side_effect = RuntimeError("commands failed")

    with pytest.raises(RuntimeError, match="commands failed"):
        ApplicationRuntime.create(
            workspace,
            paths,
            workspace_paths,
            settings,
            Mock(),
            Mock(),
            Mock(),
        )

    dependencies["SQLiteSessionStore"].return_value.close.assert_called_once_with()
    dependencies["Telemetry"].return_value.close.assert_called_once_with(
        timeout=settings.telemetry.shutdown_timeout,
    )
    dependencies["OpenAIBackend"].return_value.close.assert_called_once_with()
    dependencies["configure_operational_logging"].return_value.close.assert_called_once_with()
    dependencies["set_telemetry"].assert_not_called()


def test_late_startup_failure_unpublishes_before_rollback(dependencies, assembled):
    """A failure after publication restores the facade and shuts telemetry down."""
    workspace, paths, workspace_paths, settings = assembled
    prior = Mock()
    dependencies["set_telemetry"](prior)
    dependencies["set_telemetry"].reset_mock()
    dependencies["telemetry_activity"].side_effect = RuntimeError("start event failed")

    with pytest.raises(RuntimeError, match="start event failed"):
        ApplicationRuntime.create(
            workspace,
            paths,
            workspace_paths,
            settings,
            Mock(),
            Mock(),
            Mock(),
        )

    assert dependencies["set_telemetry"].call_args_list == [
        call(dependencies["Telemetry"].return_value),
        call(prior),
    ]
    dependencies["Telemetry"].return_value.close.assert_called_once_with(
        timeout=settings.telemetry.shutdown_timeout,
    )


def test_runtime_restores_prior_telemetry_owner(dependencies, assembled):
    """Shutdown restores a pre-existing facade without overwriting a later owner."""
    workspace, paths, workspace_paths, settings = assembled
    prior = Mock()
    later = Mock()
    dependencies["set_telemetry"](prior)

    runtime = ApplicationRuntime.create(
        workspace,
        paths,
        workspace_paths,
        settings,
        Mock(),
        Mock(),
        Mock(),
    )
    runtime.close()
    assert dependencies["get_telemetry"]() is prior

    dependencies["set_telemetry"](prior)
    runtime = ApplicationRuntime.create(
        workspace,
        paths,
        workspace_paths,
        settings,
        Mock(),
        Mock(),
        Mock(),
    )
    dependencies["set_telemetry"](later)
    runtime.close()
    assert dependencies["get_telemetry"]() is later


def test_publication_follows_complete_command_registration(dependencies, assembled):
    """Telemetry becomes global only after every command group is registered."""
    workspace, paths, workspace_paths, settings = assembled
    events = []
    dependencies["Loop"].create_default.return_value.register_command_provider.side_effect = (
        lambda provider: events.append(("register", provider))
    )
    dependencies["set_telemetry"].side_effect = lambda value: events.append(("publish", value))

    runtime = ApplicationRuntime.create(
        workspace,
        paths,
        workspace_paths,
        settings,
        Mock(),
        Mock(),
        Mock(),
    )

    assert [name for name, _value in events] == ["register"] * 5 + ["publish"]
    runtime.close()


@pytest.mark.parametrize("asynchronous", [False, True])
def test_shutdown_keeps_command_settlement_auditable(
    dependencies,
    assembled,
    monkeypatch,
    asynchronous,
):
    """Keep the runtime's telemetry live until its command workers settle."""
    workspace, paths, workspace_paths, settings = assembled
    monkeypatch.setattr(runtime_module, "SQLiteTelemetryAdapter", SQLiteTelemetryAdapter)
    monkeypatch.setattr(runtime_module, "Telemetry", Telemetry)

    def close_registry():
        """Publish the outcome a command produces during owned shutdown."""
        telemetry = dependencies["get_telemetry"]()
        if telemetry is not None:
            telemetry.audit("sandbox.completed", attempt_id="closing-command", outcome="cancelled")

    dependencies["create_default_tool_registry"].return_value.close = close_registry
    runtime = ApplicationRuntime.create(
        workspace,
        paths,
        workspace_paths,
        settings,
        Mock(),
        Mock(),
        Mock(),
    )
    if asynchronous:
        asyncio.run(runtime.close_async())
    else:
        runtime.close()

    audit = SQLitePermissionAudit(paths.permissions_audit)
    exported = audit.export_jsonl(paths.state_root / "shutdown.jsonl", workspace_id=workspace.id)
    records = [json.loads(line) for line in exported.read_text().splitlines()]
    assert [record["event_name"] for record in records] == ["sandbox.completed"]
    assert records[0]["payload"] == {"attempt_id": "closing-command", "outcome": "cancelled"}
    assert dependencies["get_telemetry"]() is None


def test_close_is_idempotent_and_context_exit_closes_resources():
    """Explicit and context-managed shutdown close each owned resource exactly once."""
    telemetry = Mock()
    handler = Mock(spec=logging.Handler)

    with ApplicationRuntime(Mock(), telemetry, 1.0, logging_handler=handler) as runtime:
        assert runtime is not None
    runtime.close()

    telemetry.close.assert_called_once_with(timeout=1.0)
    handler.close.assert_called_once_with()


def test_async_close_uses_async_resource_cleanup_and_is_idempotent():
    """Async shutdown closes loop-affine resources through their async lifecycle once."""

    class Resource:
        """Represent a resource whose initialized state requires async shutdown."""

        def __init__(self):
            self.sync_closes = 0
            self.async_closes = 0

        @property
        def async_close_required(self):
            """Report whether the resource needs its owner event loop for cleanup."""
            return True

        def close(self):
            """Record an invalid synchronous cleanup attempt."""
            self.sync_closes += 1

        async def close_async(self):
            """Record async cleanup on the runtime's active event loop."""
            self.async_closes += 1

    resource = Resource()
    runtime = ApplicationRuntime(Mock(), Mock(), 1.0, cleanup_callbacks=[resource.close])

    with pytest.raises(RuntimeError, match="close_async"):
        runtime.close()

    async def close_twice():
        """Close the resource and verify a repeated request is a no-op."""
        await runtime.close_async()
        await runtime.close_async()

    asyncio.run(close_twice())

    assert resource.sync_closes == 0
    assert resource.async_closes == 1


def test_async_close_runs_sync_cleanup_off_the_event_loop():
    """Synchronous resource cleanup cannot block the runtime's owner loop."""
    cleanup_threads = []
    runtime = ApplicationRuntime(
        Mock(),
        Mock(),
        1.0,
        cleanup_callbacks=[lambda: cleanup_threads.append(get_ident())],
    )

    async def close_runtime():
        """Return the event-loop thread after runtime cleanup settles."""
        owner_thread = get_ident()
        await runtime.close_async()
        return owner_thread

    owner_thread = asyncio.run(close_runtime())

    assert len(cleanup_threads) == 1
    assert cleanup_threads[0] != owner_thread


@pytest.mark.parametrize("asynchronous", [False, True])
def test_shutdown_runs_the_registered_bound_callback(asynchronous):
    """An owner's async close only substitutes for its registered close method."""
    calls = []

    class Resource:
        """Expose a separate callback alongside a loop-affine close lifecycle."""

        async_close_required = True

        def finish(self):
            """Record the selected callback."""
            calls.append("finish")

        def close(self):
            """Record an unrequested synchronous close."""
            calls.append("close")

        async def close_async(self):
            """Record an unrequested async close."""
            calls.append("close_async")

    runtime = ApplicationRuntime(Mock(), Mock(), 1.0, cleanup_callbacks=[Resource().finish])

    if asynchronous:
        asyncio.run(runtime.close_async())
    else:
        runtime.close()

    assert calls == ["finish"]


def test_async_close_awaits_async_cleanup_callback_on_the_owner_loop():
    """Standalone async cleanup callbacks run on the active event loop."""
    cleanup_threads = []

    async def cleanup():
        """Record the thread that runs asynchronous cleanup."""
        cleanup_threads.append(get_ident())

    runtime = ApplicationRuntime(Mock(), Mock(), 1.0, cleanup_callbacks=[cleanup])

    async def close_runtime():
        """Close the runtime and return its event-loop thread."""
        owner_thread = get_ident()
        await runtime.close_async()
        return owner_thread

    owner_thread = asyncio.run(close_runtime())

    assert cleanup_threads == [owner_thread]


def test_async_close_settles_sync_cleanup_after_cancellation():
    """Cancellation waits until synchronous cleanup has released its worker."""
    started, release, settled = Event(), Event(), Event()

    def cleanup():
        """Hold cleanup until the async shutdown receives cancellation."""
        started.set()
        assert release.wait(timeout=5)
        settled.set()

    runtime = ApplicationRuntime(Mock(), Mock(), 1.0, cleanup_callbacks=[cleanup])

    async def scenario():
        """Cancel shutdown while cleanup is active, then verify it settles."""
        closing = asyncio.create_task(runtime.close_async())
        assert await asyncio.wait_for(asyncio.to_thread(started.wait, 1.0), timeout=2.0)
        closing.cancel()
        await deliver_callbacks()
        assert not closing.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await closing
        assert settled.is_set()

    asyncio.run(scenario())


def test_async_close_rejects_a_different_resource_loop_before_cleanup(dependencies):
    """Wrong-loop shutdown leaves every resource available for its owner to close."""

    class Resource:
        """Represent an async resource that reports its owning event loop."""

        async_close_loop: asyncio.AbstractEventLoop
        async_closes: int

        def __init__(self, owner_loop):
            self.async_close_loop = owner_loop
            self.async_closes = 0

        def close(self):
            """Provide the synchronous cleanup handle registered by the runtime."""

        async def close_async(self):
            """Count an async close on the resource owner loop."""
            self.async_closes += 1

    owner_loop = asyncio.new_event_loop()
    resource = Resource(owner_loop)
    runtime = ApplicationRuntime(Mock(), Mock(), 1.0, cleanup_callbacks=[resource.close])

    try:
        with pytest.raises(RuntimeError, match="owning loop"):
            asyncio.run(runtime.close_async())

        assert resource.async_closes == 0

        owner_loop.run_until_complete(runtime.close_async())
        assert resource.async_closes == 1
    finally:
        owner_loop.close()


def test_async_close_settles_cleanup_after_cancellation():
    """Cancellation cannot abandon a loop-affine resource close."""

    class Resource:
        """Hold async cleanup until the test releases its owner task."""

        def __init__(self, started, release, settled):
            self._started = started
            self._release = release
            self._settled = settled

        @property
        def async_close_required(self):
            """Require async cleanup for this resource."""
            return True

        def close(self):
            """Reject synchronous cleanup for this resource."""
            raise RuntimeError("Synchronous cleanup is unsafe.")

        async def close_async(self):
            """Signal when cleanup starts and settle after the release event."""
            self._started.set()
            await self._release.wait()
            self._settled.set()
            raise OSError("resource failed after cancellation")

    async def scenario():
        """Cancel shutdown while cleanup is active, then let the owned close finish."""
        started, release, settled = asyncio.Event(), asyncio.Event(), asyncio.Event()
        runtime = ApplicationRuntime(
            Mock(),
            Mock(),
            1.0,
            cleanup_callbacks=[Resource(started, release, settled).close],
        )
        closing = asyncio.create_task(runtime.close_async())
        await started.wait()
        closing.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError) as raised:
            await closing
        assert settled.is_set()
        assert raised.value.__notes__ == [
            "Runtime cleanup also failed: OSError: resource failed after cancellation",
        ]

    asyncio.run(scenario())


def test_async_close_tries_remaining_resources_after_cleanup_failure():
    """Async shutdown reports its first resource failure after trying every owner."""
    synchronous = Mock(return_value=None)
    first = Mock(side_effect=OSError("first close failed"))
    second = Mock(side_effect=RuntimeError("second close failed"))
    runtime = ApplicationRuntime(
        Mock(),
        Mock(),
        1.0,
        cleanup_callbacks=[synchronous, second, first],
    )

    with pytest.raises(OSError, match="first close failed") as raised:
        asyncio.run(runtime.close_async())

    assert raised.value.__notes__ == [
        "Additional runtime cleanup failed: RuntimeError: second close failed",
    ]
    first.assert_called_once_with()
    second.assert_called_once_with()
    synchronous.assert_called_once_with()


def test_async_close_preserves_shutdown_event_failure_during_cleanup(dependencies):
    """A stopped-event failure stays primary while asynchronous cleanup still runs."""
    dependencies["telemetry_activity"].side_effect = RuntimeError("event failed")

    class Resource:
        """Hold cleanup until shutdown has recorded cancellation."""

        def __init__(self, started, release):
            self.started = started
            self.release = release

        @property
        def async_close_required(self):
            """Require cleanup on the active event loop."""
            return True

        def close(self):
            """Provide the runtime's synchronous cleanup handle."""

        async def close_async(self):
            """Wait for cancellation, then report the resource close failure."""
            self.started.set()
            await self.release.wait()
            raise OSError("resource failed")

    async def scenario():
        """Cancel async shutdown and preserve its original telemetry failure."""
        started, release = asyncio.Event(), asyncio.Event()
        runtime = ApplicationRuntime(
            Mock(),
            Mock(),
            1.0,
            cleanup_callbacks=[Resource(started, release).close],
        )
        closing = asyncio.create_task(runtime.close_async())
        await started.wait()
        closing.cancel()
        release.set()
        with pytest.raises(RuntimeError, match="event failed") as raised:
            await closing
        assert raised.value.__notes__ == [
            "Runtime rollback also failed: OSError: resource failed",
            "Runtime cleanup completed after cancellation was requested.",
        ]

    asyncio.run(scenario())


def test_async_close_preserves_shutdown_event_failure_without_cancellation(dependencies):
    """A stopped-event failure remains primary after successful async cleanup."""
    dependencies["telemetry_activity"].side_effect = RuntimeError("event failed")
    cleanup = Mock(return_value=None)
    runtime = ApplicationRuntime(Mock(), Mock(), 1.0, cleanup_callbacks=[cleanup])

    with pytest.raises(RuntimeError, match="event failed") as raised:
        asyncio.run(runtime.close_async())

    cleanup.assert_called_once_with()
    assert getattr(raised.value, "__notes__", []) == []


def test_backend_replacements_remain_owned_until_runtime_shutdown(dependencies):
    """Every live backend replacement is closed when its runtime is released."""
    active_loop = Mock()
    first, second = Mock(), Mock()
    dependencies["OpenAIBackend"].side_effect = [first, second]
    runtime = ApplicationRuntime(active_loop, Mock(), 1.0, cleanup_callbacks=[])

    runtime.apply_configuration("backend.base_url", ApplicationSettings())
    runtime.apply_configuration_changes(("backend.default_model",), ApplicationSettings())
    runtime.close()

    first.close.assert_called_once_with()
    second.close.assert_called_once_with()
    assert active_loop.replace_backend.call_count == 2


def test_close_reports_telemetry_shutdown_timeout():
    """Runtime shutdown exposes telemetry flush or adapter failure to its caller."""
    telemetry = Mock()
    telemetry.close.return_value = False
    runtime = ApplicationRuntime(Mock(), telemetry, 1.0)

    with pytest.raises(TimeoutError, match="1.0 seconds"):
        runtime.close()

    runtime.close()


def test_close_cleans_up_when_shutdown_activity_fails(dependencies):
    """A stopped-event failure remains primary while owned resources still close."""
    telemetry = Mock()
    dependencies["telemetry_activity"].side_effect = RuntimeError("event failed")
    runtime = ApplicationRuntime(Mock(), telemetry, 1.0)

    with pytest.raises(RuntimeError, match="event failed"):
        runtime.close()

    telemetry.close.assert_called_once_with(timeout=1.0)


def test_runtime_accepts_resources_without_close_contract(dependencies, assembled):
    """Composition tracks only resources that advertise deterministic cleanup."""
    workspace, paths, workspace_paths, settings = assembled
    dependencies["SQLiteTelemetryAdapter"].return_value = object()
    dependencies["SQLiteSessionStore"].return_value = object()

    runtime = ApplicationRuntime.create(
        workspace,
        paths,
        workspace_paths,
        settings,
        Mock(),
        Mock(),
        Mock(),
    )
    runtime.close()

    dependencies["Telemetry"].return_value.close.assert_called_once_with(
        timeout=settings.telemetry.shutdown_timeout,
    )


def test_rollback_reports_incomplete_cleanup_without_losing_the_primary_error(
    dependencies,
    assembled,
):
    """An incomplete rollback prevents another runtime from being composed."""
    workspace, paths, workspace_paths, settings = assembled
    dependencies["Loop"].create_default.side_effect = RuntimeError("startup failed")
    dependencies["Telemetry"].return_value.close.side_effect = OSError("close failed")

    with pytest.raises(RuntimeError, match="Runtime rollback failed") as raised:
        ApplicationRuntime.create(
            workspace,
            paths,
            workspace_paths,
            settings,
            Mock(),
            Mock(),
            Mock(),
        )

    assert str(raised.value.__cause__) == "startup failed"
    assert raised.value.__cause__.__notes__ == [
        "Runtime rollback also failed: OSError: close failed",
    ]


def test_close_reports_first_cleanup_error_and_notes_additional_failures():
    """Normal shutdown attempts every callback and reports all cleanup failures."""
    first = Mock(side_effect=OSError("first"))
    second = Mock(side_effect=RuntimeError("second"))
    runtime = ApplicationRuntime(Mock(), Mock(), 1.0, cleanup_callbacks=[second, first])

    with pytest.raises(OSError, match="first") as raised:
        runtime.close()

    assert raised.value.__notes__ == ["Additional runtime cleanup failed: RuntimeError: second"]
    first.assert_called_once_with()
    second.assert_called_once_with()


def test_context_close_releases_real_sqlite_connection_without_resource_warning(tmp_path):
    """Context shutdown explicitly closes the runtime-owned SQLite telemetry connection."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        adapter = SQLiteTelemetryAdapter(tmp_path / "telemetry.sqlite3", workspace_id="workspace")
        telemetry = Telemetry(adapter, workspace_id="workspace")
        with ApplicationRuntime(Mock(), telemetry, 1.0):
            telemetry.activity("runtime.test")
        del telemetry
        del adapter
        gc.collect()

    assert not [warning for warning in caught if warning.category is ResourceWarning]


def test_async_runtime_binds_all_services_to_its_controller(dependencies, assembled, monkeypatch):
    """The async runtime uses one mailbox and stop control across the complete service graph."""
    workspace, paths, workspace_paths, settings = assembled
    source = MagicMock(spec=ConsoleInteraction)
    controller = Mock()
    controller.running = False
    receive = Mock()

    async def run_async(conversation, *, route_idle_commands):
        """Execute the runtime callback through its supplied awaitable input reader."""
        await conversation(receive)
        assert route_idle_commands is True

    controller.run_async = AsyncMock(side_effect=run_async)
    create = Mock(return_value=controller)
    monkeypatch.setattr(runtime_module, "SessionController", create)
    runtime = ApplicationRuntime.create(
        workspace,
        paths,
        workspace_paths,
        settings,
        Mock(),
        Mock(),
        source,
    )
    active = dependencies["Loop"].create_default.return_value
    active.run_async = AsyncMock()
    try:
        asyncio.run(runtime.run_async())
        runtime.stop()
    finally:
        runtime.close()

    create.assert_called_once_with(source, input_mode=settings.conversation.input_mode)
    assert (
        dependencies["PermissionManager"].call_args.kwargs["interaction"] is controller.interaction
    )
    active_interaction = dependencies["Loop"].create_default.call_args.kwargs["interaction"]
    for dependency in ("SessionManager", "create_default_tool_registry"):
        assert dependencies[dependency].call_args.kwargs["interaction"] is active_interaction
    assert active_interaction.supports_fresh_host_approval is False
    assert dependencies["Loop"].create_default.call_args.kwargs["run_control"] is controller.control
    active.run_async.assert_awaited_once_with(input_source=receive)
    controller.stop.assert_called_once_with()
    controller.run_async.assert_awaited_once()


def test_runtime_refuses_to_close_services_while_execution_is_active():
    """Owned resources stay live until conversation execution has settled."""
    controller = Mock(running=True)
    resource = Mock()
    runtime = ApplicationRuntime(
        Mock(),
        Mock(),
        1,
        cleanup_callbacks=[resource],
        session_controller=controller,
    )

    with pytest.raises(RuntimeError, match="settle before closing"):
        runtime.close()
    with pytest.raises(RuntimeError, match="settle before closing"):
        asyncio.run(runtime.close_async())
    resource.assert_not_called()
    controller.running = False
    runtime.close()
    resource.assert_called_once_with()


def test_sync_runtime_keeps_its_native_path_when_a_controller_is_bound():
    """The synchronous runtime never routes the loop through its async controller."""
    loop = Mock()
    controller = Mock(running=False)
    runtime = ApplicationRuntime(
        loop,
        Mock(),
        1,
        cleanup_callbacks=[],
        session_controller=controller,
    )

    runtime.run()

    runtime.close()
    loop.run.assert_called_once_with()
    controller.run_async.assert_not_called()


@pytest.mark.parametrize("choice", ["continue", "reset"])
@pytest.mark.parametrize("scope", ["workspace", "user"])
def test_startup_recovery_passes_explicit_defaults_choice(assembled, monkeypatch, choice, scope):
    """Startup retries with exactly the user-selected policy override and reset intent."""
    workspace, paths, workspace_paths, settings = assembled
    path = workspace_paths.permissions if scope == "workspace" else paths.user_permissions
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt_async = AsyncMock(return_value=choice)
    runtime = Mock()
    create = Mock(side_effect=[PermissionNamespaceError(path, "Invalid policy."), runtime])
    monkeypatch.setattr(ApplicationRuntime, "create", create)
    result = asyncio.run(
        ApplicationRuntime.create_interactively_async(
            workspace,
            paths,
            workspace_paths,
            settings,
            Mock(),
            Mock(),
            interaction,
        ),
    )
    assert result is runtime
    assert create.call_args.kwargs["recovery_defaults"] == {path: choice}
    assert set(interaction.prompt_async.call_args.kwargs["choices"]) == {
        "retry",
        "continue",
        "reset",
        "exit",
    }


@pytest.mark.parametrize("original_exists", [False, True])
def test_create_saves_only_explicitly_selected_recovery_reset(
    dependencies,
    assembled,
    original_exists,
):
    """An explicit reset persists defaults while a temporary user override remains in memory."""
    workspace, paths, workspace_paths, settings = assembled
    interaction = Mock()
    manager = dependencies["PermissionManager"].return_value
    backup = (
        workspace_paths.permissions.with_name("permissions.yaml.previous.bak")
        if original_exists
        else None
    )
    manager.save_recovery_defaults.return_value = backup
    choices = {
        workspace_paths.permissions: "reset",
        paths.user_permissions: "continue",
    }
    runtime = ApplicationRuntime.create(
        workspace,
        paths,
        workspace_paths,
        settings,
        Mock(),
        Mock(),
        interaction,
        recovery_defaults=choices,
    )
    assert dependencies["PermissionManager"].call_args.kwargs["recovery_defaults"] == choices
    manager.save_recovery_defaults.assert_called_once_with("workspace")
    expected = f"Saved default permission policy at {workspace_paths.permissions}."
    if original_exists:
        expected += f" Original archived at {backup}."
    interaction.info.assert_called_once_with(expected)
    runtime.close()


def test_create_reports_failed_recovery_save_as_another_recovery_choice(dependencies, assembled):
    """A failed archive/reset returns to policy recovery instead of an unhandled I/O exit."""
    workspace, paths, workspace_paths, settings = assembled
    dependencies["PermissionManager"].return_value.save_recovery_defaults.side_effect = OSError(
        "fixture full disk",
    )
    with pytest.raises(PermissionNamespaceError, match="choose temporary defaults"):
        ApplicationRuntime.create(
            workspace,
            paths,
            workspace_paths,
            settings,
            Mock(),
            Mock(),
            Mock(),
            recovery_defaults={workspace_paths.permissions: "reset"},
        )


def test_mixed_reload_refreshes_the_client_and_defers_the_file_projection(dependencies):
    """Client refresh uses saved options while the request owner keeps the file mode pending."""
    active_loop = Mock()
    active_loop.apply_runtime_settings.return_value = "pending until the next rebuild"
    runtime = ApplicationRuntime(active_loop, Mock(), 2.0)
    saved = ApplicationSettings.model_validate(
        {
            "backend": {"file_input_mode": "native", "request_timeout_seconds": 3},
        },
    )
    statuses = runtime.apply_configuration_changes(
        ("backend.file_input_mode", "backend.request_timeout_seconds"),
        saved,
    )
    assert statuses == {
        "backend.file_input_mode": "pending until the next rebuild",
        "backend.request_timeout_seconds": "applied now",
    }
    backend = dependencies["OpenAIBackend"].call_args.kwargs
    assert backend["file_input_mode"] == "native"
    assert backend["request_timeout_seconds"] == 3
    active_loop.configure_context.assert_called_once_with(saved)
    active_loop.replace_backend.reset_mock()
    assert runtime.apply_configuration("backend.file_input_mode", saved).startswith("pending")
    active_loop.replace_backend.assert_not_called()


def test_create_accepts_a_bound_instruction_scope_and_observed_backend(dependencies, assembled):
    """A disposable caller can bind its own instruction manager and SDK boundary."""
    workspace, paths, workspace_paths, settings = assembled
    instructions = Mock()
    factory = Mock()

    runtime = ApplicationRuntime.create(
        workspace,
        paths,
        workspace_paths,
        settings,
        Mock(),
        Mock(),
        Mock(),
        instructions=instructions,
        async_client_factory=factory,
    )

    assert runtime.loop is dependencies["Loop"].create_default.return_value
    assert (
        dependencies["Loop"].create_default.call_args.kwargs["instructions_manager"] is instructions
    )
    assert dependencies["OpenAIBackend"].call_args.kwargs["async_client_factory"] is factory
    runtime.close()
