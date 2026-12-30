"""Verify the application command-line composition root."""

import asyncio
import os
import runpy
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, Mock, call

import pytest

from loop import ShutdownRequested
from loop import main as application
from loop.application.maintenance import ApplicationMaintenanceRequested
from loop.application.runtime import ApplicationRuntime as RealApplicationRuntime
from loop.configuration import ApplicationSettings
from loop.configuration.manager import ConfigurationManager as RealConfigurationManager
from loop.interaction import ConsoleInteraction
from loop.permissions import PermissionNamespaceError
from loop.workspace import Workspace, WorkspaceSwitchRequested


def runtime_factory(create):
    """Compose test runtimes through the real recovery coordinator."""
    runtime = Mock(create=create)

    async def create_interactively(*args):
        return await RealApplicationRuntime.create_interactively_async.__func__(runtime, *args)

    runtime.create_interactively_async = AsyncMock(side_effect=create_interactively)
    return runtime


@pytest.fixture(autouse=True)
def isolate_main(monkeypatch, tmp_path):
    """Replace filesystem discovery and composition with isolated doubles."""
    monkeypatch.setattr(application.sys, "argv", ["loop"])
    monkeypatch.setattr(application, "load_dotenv", Mock())
    workspace = Workspace(Path("/project"), Path("/project"))
    initialized = Workspace(Path("/project"), Path("/project"), "id", "project", "directory", 1, 1)
    monkeypatch.setattr(application, "Workspace", Mock(discover=Mock(return_value=workspace)))
    paths = Mock()
    paths.user_configuration = Path("/config/config.toml")
    paths.workspace_catalog = Path("/data/workspaces.db")
    paths.workspace_storage_conflict.return_value = None
    paths.for_workspace.return_value = Mock()
    monkeypatch.setattr(application, "ApplicationPaths", Mock(discover=Mock(return_value=paths)))
    configuration = Mock()
    configuration.path = tmp_path / "config.toml"
    configuration.path.write_text("# existing fixture")
    configuration.load.return_value = ApplicationSettings()

    async def load_interactively(interaction):
        return await RealConfigurationManager.load_interactively_async(configuration, interaction)

    configuration.load_interactively_async = AsyncMock(side_effect=load_interactively)
    monkeypatch.setattr(application, "ConfigurationManager", Mock(return_value=configuration))
    repository = Mock()
    repository.initialize.return_value = initialized
    monkeypatch.setattr(application, "WorkspaceRepository", Mock(return_value=repository))
    monkeypatch.setattr(application, "ApplicationMigration", Mock())
    monkeypatch.setattr(application, "set_telemetry", Mock())


def test_maintenance_dispatches_without_interactive_startup(monkeypatch):
    """Explicit CLI commands run outside conversation startup."""
    monkeypatch.setattr(application.sys, "argv", ["loop", "doctor", "--offline"])
    maintenance = Mock(return_value=1)
    monkeypatch.setattr(application, "run_maintenance", maintenance)

    with pytest.raises(SystemExit) as result:
        application.run_application()

    assert result.value.code == 1
    arguments, load_environment = maintenance.call_args.args
    assert arguments == ["doctor", "--offline"]
    assert load_environment() == frozenset()
    application.WorkspaceRepository.assert_not_called()


@pytest.mark.parametrize("exit_code", [0, 2])
def test_app_handoff_releases_the_runtime_and_profile_lease_before_maintenance(
    monkeypatch,
    exit_code,
):
    """Release the live runtime and lease before returning the offline command's result."""
    events = []
    selection = (application.ApplicationPaths.discover(), Path("/active"))
    request = ApplicationMaintenanceRequested(("clean",), *selection)
    monkeypatch.delenv("UV_CONFIG_FILE", raising=False)

    @contextmanager
    def lease():
        """Record lease release before maintenance can take exclusive ownership."""
        try:
            yield
        finally:
            events.append("released")

    def maintain(arguments, _environment, *, selection):
        """Record the exact active profile and workspace handed to the offline command."""
        assert "UV_CONFIG_FILE" not in os.environ
        events.append((arguments, selection))
        return exit_code

    async def request_maintenance():
        """Simulate dotenv changes during the closed runtime's conversation."""
        monkeypatch.setenv("UV_CONFIG_FILE", "/workspace/uv.toml")
        raise request

    runtime = Mock(
        run_async=request_maintenance,
        close_async=AsyncMock(side_effect=lambda: events.append("closed")),
    )
    monkeypatch.setattr(application, "application_lease", lease)
    monkeypatch.setattr(application, "ConsoleInteraction", Mock())
    monkeypatch.setattr(application, "register_shutdown_signals", Mock())
    monkeypatch.setattr(
        application,
        "ApplicationRuntime",
        runtime_factory(Mock(return_value=runtime)),
    )
    monkeypatch.setattr(application, "run_maintenance", maintain)

    with pytest.raises(SystemExit) as result:
        application.run_application()

    assert result.value.code == exit_code
    assert events == ["closed", "released", (("clean",), selection)]


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("SSL_CERT_FILE", "/workspace/cert"),
        ("OPENAI_CUSTOM_HEADERS", "X-Profile: local"),
        ("OPENAI_ORG_ID", "workspace-organization"),
        ("OPENAI_PROJECT_ID", "workspace-project"),
    ],
)
def test_dotenv_routes_are_identified_without_replacing_exported_values(monkeypatch, name, value):
    """Project dotenv settings carry routing provenance through interactive composition."""
    monkeypatch.setenv("BASE_URL", "http://exported.invalid")
    monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        application,
        "load_dotenv",
        Mock(side_effect=lambda *_: monkeypatch.setenv(name, value)),
    )
    run = AsyncMock()
    runtime = Mock(run_async=run, close_async=AsyncMock())
    monkeypatch.setattr(application, "ConsoleInteraction", Mock())
    monkeypatch.setattr(
        application,
        "ApplicationRuntime",
        runtime_factory(Mock(return_value=runtime)),
    )
    monkeypatch.setattr(application, "register_shutdown_signals", Mock())

    asyncio.run(application.run_application_async())

    assert application.ConfigurationManager.call_args.kwargs["dotenv_routing"] == {name}


def test_session_refuses_to_start_during_exclusive_maintenance(monkeypatch, capsys):
    """A conflicting lease reports failure before workspace state is touched."""
    monkeypatch.setattr(application, "application_lease", Mock(side_effect=BlockingIOError))

    with pytest.raises(SystemExit) as result:
        application.run_application()

    assert result.value.code == 1
    assert "maintenance is active" in capsys.readouterr().err
    application.WorkspaceRepository.assert_not_called()


def test_session_reports_storage_overlap_before_preparing_workspace(monkeypatch):
    """An unsafe layout produces guidance before settings, migration, or a catalog write."""
    interaction = Mock(spec=ConsoleInteraction)
    monkeypatch.setattr(application, "ConsoleInteraction", Mock(return_value=interaction))
    paths = application.ApplicationPaths.discover()
    paths.workspace_storage_conflict.return_value = "Move the profile storage outside the checkout."

    assert asyncio.run(application.run_application_async()) == 1

    assert "Move the profile storage" in interaction.report.call_args.args[0].detail
    application.WorkspaceRepository.assert_not_called()
    application.ConfigurationManager.assert_not_called()
    application.ApplicationMigration.assert_not_called()


@pytest.mark.parametrize("compact_choices", [False, True])
def test_run_application_async_passes_settings_and_closes_runtime(monkeypatch, compact_choices):
    """The entry point passes the loaded settings and terminal to the runtime owner."""
    interaction = Mock(spec=ConsoleInteraction)
    settings = ApplicationSettings.model_validate({"app": {"compact_choices": compact_choices}})
    application.ConfigurationManager.return_value.load.return_value = settings
    runtime = Mock()
    runtime.run_async = AsyncMock()
    runtime.close_async = AsyncMock()
    monkeypatch.setattr(application, "ConsoleInteraction", Mock(return_value=interaction))
    monkeypatch.setattr(
        application,
        "ApplicationRuntime",
        runtime_factory(Mock(return_value=runtime)),
    )
    monkeypatch.setattr(application, "register_shutdown_signals", Mock())

    assert asyncio.run(application.run_application_async()) == 0

    arguments = application.ApplicationRuntime.create.call_args.args
    assert arguments[3] is settings
    assert arguments[6] is interaction
    interaction.info.assert_called_once_with("Hello from loop!")
    runtime.run_async.assert_awaited_once_with()
    runtime.close_async.assert_awaited_once_with()


@pytest.mark.parametrize("choice", ["retry", "continue", "exit"])
def test_startup_configuration_recovery_requires_explicit_selection(monkeypatch, choice):
    """Startup reports bad settings and only proceeds after the selected recovery action."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt_async = AsyncMock(return_value=choice)
    runtime = Mock()
    runtime.run_async = AsyncMock()
    runtime.close_async = AsyncMock()
    configuration = application.ConfigurationManager.return_value
    settings = ApplicationSettings()
    configuration.load.side_effect = [ValueError("private value"), settings]
    configuration.use_defaults.return_value = settings
    monkeypatch.setattr(application, "ConsoleInteraction", Mock(return_value=interaction))
    monkeypatch.setattr(
        application,
        "ApplicationRuntime",
        runtime_factory(Mock(return_value=runtime)),
    )
    monkeypatch.setattr(application, "register_shutdown_signals", Mock())
    monkeypatch.setattr(application, "_LOGGER", Mock())

    application.run_application()

    problem = interaction.report.call_args.args[0]
    assert problem.code == "configuration.startup_failed"
    assert "private value" not in problem.detail
    interaction.prompt_async.assert_awaited_once()
    if choice == "exit":
        runtime.run_async.assert_not_awaited()
    else:
        runtime.run_async.assert_awaited_once()
    assert configuration.use_defaults.call_count == (choice == "continue")


@pytest.mark.parametrize("interruption", [EOFError, KeyboardInterrupt, ShutdownRequested])
def test_run_application_gracefully_handles_shutdown(monkeypatch, interruption):
    """Interruptions stop and close a constructed runtime with a friendly message."""
    interaction = Mock(spec=ConsoleInteraction)
    runtime = Mock()
    runtime.run_async = AsyncMock(side_effect=interruption)
    runtime.close_async = AsyncMock()
    monkeypatch.setattr(application, "ConsoleInteraction", Mock(return_value=interaction))
    monkeypatch.setattr(
        application,
        "ApplicationRuntime",
        runtime_factory(Mock(return_value=runtime)),
    )
    signals = Mock()
    monkeypatch.setattr(application, "register_shutdown_signals", signals)

    application.run_application()

    signals.assert_called_once_with()
    runtime.run.assert_not_called()
    runtime.stop.assert_called_once_with()
    runtime.close_async.assert_awaited_once_with()
    assert interaction.info.call_args_list == [
        call("Hello from loop!"),
        call("\nStopping loop. Goodbye!"),
    ]


def test_run_application_reports_runtime_failure_and_closes(monkeypatch):
    """Unexpected runtime failures become fatal problems before close."""
    interaction = Mock(spec=ConsoleInteraction)
    runtime = Mock()
    runtime.run_async = AsyncMock(side_effect=RuntimeError("private"))
    runtime.close_async = AsyncMock()
    logger = Mock()
    monkeypatch.setattr(application, "ConsoleInteraction", Mock(return_value=interaction))
    monkeypatch.setattr(
        application,
        "ApplicationRuntime",
        runtime_factory(Mock(return_value=runtime)),
    )
    monkeypatch.setattr(application, "register_shutdown_signals", Mock())
    monkeypatch.setattr(application, "_LOGGER", logger)

    with pytest.raises(SystemExit) as result:
        application.run_application()

    assert result.value.code == 1
    logger.log.assert_called_once()
    interaction.report.assert_called_once()
    assert interaction.report.call_args.args[0].severity == "fatal"
    runtime.close_async.assert_awaited_once_with()


def test_policy_recovery_reports_repair_path_without_starting_model(monkeypatch):
    """CLI startup reports a policy failure and halts when the user declines retry."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt_async = AsyncMock(return_value="exit")
    error = PermissionNamespaceError(Path("/policy"), "Restore or repair the policy.")
    monkeypatch.setattr(application, "ConsoleInteraction", Mock(return_value=interaction))
    runtime = runtime_factory(Mock(side_effect=error))
    monkeypatch.setattr(application, "ApplicationRuntime", runtime)
    monkeypatch.setattr(application, "register_shutdown_signals", Mock())
    monkeypatch.setattr(application, "_LOGGER", Mock())

    application.run_application()

    problem = interaction.report.call_args.args[0]
    assert problem.code == "permission.policy_recovery_required"
    assert problem.severity == "error"
    assert "/policy" in problem.detail
    assert "Restore or repair" in problem.detail
    runtime.create.assert_called_once()


def test_policy_recovery_retries_after_repair(monkeypatch):
    """Startup retries protected policy loading after the user chooses reload."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt_async = AsyncMock(return_value="retry")
    error = PermissionNamespaceError(Path("/policy"), "Restore or repair the policy.")
    runtime = Mock()
    runtime.run_async = AsyncMock()
    runtime.close_async = AsyncMock()
    create = Mock(side_effect=[error, runtime])
    monkeypatch.setattr(application, "ConsoleInteraction", Mock(return_value=interaction))
    monkeypatch.setattr(application, "ApplicationRuntime", runtime_factory(create))
    monkeypatch.setattr(application, "register_shutdown_signals", Mock())
    monkeypatch.setattr(application, "_LOGGER", Mock())

    application.run_application()

    assert create.call_count == 2
    interaction.prompt_async.assert_awaited_once()
    runtime.run_async.assert_awaited_once()


def test_policy_recovery_before_console_setup_still_closes_cleanly(monkeypatch):
    """An early policy failure needs no console to release process telemetry."""
    error = PermissionNamespaceError(Path("/policy"), "Restore the policy.")
    monkeypatch.setattr(application, "ConsoleInteraction", Mock(side_effect=error))
    monkeypatch.setattr(application, "_LOGGER", Mock())

    with pytest.raises(SystemExit) as result:
        application.run_application()

    assert result.value.code == 1
    application.set_telemetry.assert_called_once_with(None)


def test_run_application_clears_telemetry_when_failure_prevents_runtime(monkeypatch):
    """Failure before runtime ownership clears any process telemetry facade."""
    monkeypatch.setattr(
        application,
        "ConsoleInteraction",
        Mock(side_effect=RuntimeError("terminal")),
    )
    monkeypatch.setattr(application, "_LOGGER", Mock())

    with pytest.raises(SystemExit) as result:
        application.run_application()

    assert result.value.code == 1
    application.set_telemetry.assert_called_once_with(None)


def test_run_application_rejects_an_active_event_loop():
    """The CLI root does not create a nested event loop or an unawaited coroutine."""

    async def scenario():
        """Attempt to start the synchronous CLI entry point from async code."""
        with pytest.raises(RuntimeError, match=r"await run_application_async\(\) instead"):
            application.run_application()

    asyncio.run(scenario())


@pytest.mark.parametrize("with_interaction", [False, True])
def test_run_application_handles_shutdown_before_runtime_ownership(monkeypatch, with_interaction):
    """Early shutdown needs neither a runtime nor an initialized interaction."""
    if with_interaction:
        interaction = Mock(spec=ConsoleInteraction)
        monkeypatch.setattr(application, "ConsoleInteraction", Mock(return_value=interaction))
        monkeypatch.setattr(
            application,
            "register_shutdown_signals",
            Mock(side_effect=ShutdownRequested),
        )
    else:
        monkeypatch.setattr(application, "ConsoleInteraction", Mock(side_effect=ShutdownRequested))

    application.run_application()

    application.set_telemetry.assert_called_once_with(None)
    if with_interaction:
        interaction.info.assert_called_once_with("\nStopping loop. Goodbye!")


def test_module_runs_application_entry_point(monkeypatch):
    """Executing the source module as a script invokes its entry point."""
    monkeypatch.setattr("loop.interaction.ConsoleInteraction", Mock(return_value=Mock()))
    runtime = Mock()
    runtime.run_async = AsyncMock()
    runtime.close_async = AsyncMock()
    monkeypatch.setattr(
        "loop.application.ApplicationRuntime.create_interactively_async",
        AsyncMock(return_value=runtime),
    )
    monkeypatch.setattr("loop.utils.find_project_root", Mock(return_value=Path.cwd()))
    monkeypatch.setattr("loop.utils.register_shutdown_signals", Mock())
    configuration = Mock()
    configuration.load_interactively_async = AsyncMock(return_value=ApplicationSettings())
    monkeypatch.setattr("loop.configuration.ConfigurationManager", Mock(return_value=configuration))
    monkeypatch.setattr("loop.telemetry.set_telemetry", Mock())

    with pytest.warns(RuntimeWarning, match="'loop.main' found in sys.modules"):
        runpy.run_module("loop.main", run_name="__main__")


def test_run_application_closes_runtime_before_workspace_switch(monkeypatch):
    """A switch signal tears down global owners before composing the target runtime."""
    target = Workspace(Path("/target"), Path("/target"), "target", "target", "directory", 2, 2)
    first = Mock()
    first.run_async = AsyncMock(side_effect=WorkspaceSwitchRequested(target))
    first.close_async = AsyncMock()
    second = Mock()
    second.run_async = AsyncMock()
    second.close_async = AsyncMock()
    factory = Mock(side_effect=[first, second])
    monkeypatch.setattr(application, "ConsoleInteraction", Mock(return_value=Mock()))
    monkeypatch.setattr(application, "ApplicationRuntime", runtime_factory(factory))
    monkeypatch.setattr(application, "register_shutdown_signals", Mock())

    application.run_application()

    first.close_async.assert_awaited_once_with()
    assert factory.call_args_list[1].args[0] is target
    second.run_async.assert_awaited_once_with()
    second.close_async.assert_awaited_once_with()


def test_run_application_restores_workspace_when_switch_rebuild_fails(monkeypatch):
    """A failed target composition rebuilds and continues the previous workspace."""
    target = Workspace(Path("/target"), Path("/target"), "target", "target", "directory", 2, 2)
    first = Mock()
    first.run_async = AsyncMock(side_effect=WorkspaceSwitchRequested(target))
    first.close_async = AsyncMock()
    restored = Mock()
    restored.run_async = AsyncMock()
    restored.close_async = AsyncMock()
    factory = Mock(side_effect=[first, RuntimeError("target failed"), restored])
    interaction = Mock(spec=ConsoleInteraction)
    monkeypatch.setattr(application, "ConsoleInteraction", Mock(return_value=interaction))
    monkeypatch.setattr(application, "ApplicationRuntime", runtime_factory(factory))
    monkeypatch.setattr(application, "register_shutdown_signals", Mock())

    application.run_application()

    assert factory.call_args_list[1].args[0] is target
    assert factory.call_args_list[2].args[0].id == "id"
    assert "restored workspace id" in interaction.warning.call_args.args[0]
    restored.run_async.assert_awaited_once_with()
    restored.close_async.assert_awaited_once_with()


@pytest.mark.parametrize("failure", ["rollback", "halt"])
def test_workspace_switch_does_not_rebuild_after_unsafe_or_declined_recovery(monkeypatch, failure):
    """A failed rollback or an explicit halt cannot trigger another runtime construction."""
    target = Workspace(Path("/target"), Path("/target"), "target", "target", "directory", 2, 2)
    first = Mock()
    first.run_async = AsyncMock(side_effect=WorkspaceSwitchRequested(target))
    first.close_async = AsyncMock()
    error = (
        application.RuntimeRollbackError("rollback failed")
        if failure == "rollback"
        else PermissionNamespaceError(Path("/policy"), "Restore the policy.")
    )
    create = Mock(side_effect=[first, error])
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt_async = AsyncMock(return_value="exit")
    monkeypatch.setattr(application, "ConsoleInteraction", Mock(return_value=interaction))
    monkeypatch.setattr(application, "ApplicationRuntime", runtime_factory(create))
    monkeypatch.setattr(application, "register_shutdown_signals", Mock())
    monkeypatch.setattr(application, "_LOGGER", Mock())

    result = asyncio.run(application.run_application_async())

    assert result == (1 if failure == "rollback" else 0)
    assert create.call_count == 2
    first.close_async.assert_awaited_once()


@pytest.mark.parametrize("choice", ["retry", "continue", "exit"])
def test_startup_recovers_invalid_preset_catalog(monkeypatch, choice):
    """Startup reports every preset failure before retrying, excluding, or stopping."""
    from loop.permissions import PermissionLoadFailure, PermissionPresetError

    failure = PermissionLoadFailure(source="preset", path="presets/bad.yaml", message="bad field")
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt_async = AsyncMock(return_value=choice)
    runtime = Mock()
    runtime.run_async = AsyncMock()
    runtime.close_async = AsyncMock()
    create = Mock(side_effect=[PermissionPresetError((failure,)), runtime])
    monkeypatch.setattr(application, "ConsoleInteraction", Mock(return_value=interaction))
    monkeypatch.setattr(application, "ApplicationRuntime", runtime_factory(create))
    monkeypatch.setattr(application, "register_shutdown_signals", Mock())

    application.run_application()

    assert "presets/bad.yaml: bad field" in interaction.report.call_args.args[0].detail
    if choice == "exit":
        assert create.call_count == 1
    else:
        assert create.call_count == 2
        assert create.call_args.kwargs["accepted_preset_failures"] == (
            (failure,) if choice == "continue" else ()
        )


def test_startup_reports_a_namespace_failure_before_runtime(monkeypatch, caplog):
    """A policy namespace failure before runtime composition receives a fatal diagnostic."""
    interaction = Mock(spec=ConsoleInteraction)
    monkeypatch.setattr(application, "ConsoleInteraction", Mock(return_value=interaction))
    application.WorkspaceRepository.return_value.initialize.side_effect = PermissionNamespaceError(
        "/policy",
        "invalid registry",
    )
    assert asyncio.run(application.run_application_async()) == 1
    problem = interaction.report.call_args.args[0]
    assert problem.code == "permission.policy_recovery_required"
    assert "invalid registry" in problem.detail
    assert "Permission policy recovery required" in caplog.text


def test_namespace_failure_during_runtime_is_reported_and_closed(monkeypatch):
    """An unexpected namespace failure is reported after the runtime has started."""
    interaction = Mock(spec=ConsoleInteraction)
    runtime = Mock()
    runtime.run_async = AsyncMock(side_effect=PermissionNamespaceError("/policy", "invalid"))
    runtime.close_async = AsyncMock()
    monkeypatch.setattr(application, "ConsoleInteraction", Mock(return_value=interaction))
    monkeypatch.setattr(
        application,
        "ApplicationRuntime",
        runtime_factory(Mock(return_value=runtime)),
    )
    monkeypatch.setattr(application, "register_shutdown_signals", Mock())
    assert asyncio.run(application.run_application_async()) == 1
    assert interaction.report.call_args.args[0].code == "permission.policy_recovery_required"
    runtime.close_async.assert_awaited_once()
