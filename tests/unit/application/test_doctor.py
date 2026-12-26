"""Verify actionable diagnostics remain independent of model work and native authorization."""

import asyncio
import signal
from threading import current_thread
from unittest.mock import AsyncMock, Mock

import pytest

from loop.application import doctor as module
from loop.application.doctor import Diagnostic, Doctor, permission_diagnostic
from loop.backend import BackendConnectionError, BackendError
from loop.configuration import ConfigurationManager
from loop.errors import Problem, ProblemException
from loop.execution.sandbox import SandboxCommands, SandboxHealth
from loop.interaction import Interaction
from loop.permissions import PermissionPolicyStatus
from loop.utils import ShutdownRequested

_READY = SandboxHealth("ready", "Current")
_MISSING = SandboxHealth("missing", "Setup is absent.", "install")
_POLICY = Diagnostic("Permissions", "ready", "Policy is ready.")


@pytest.fixture
def doctor_fixture(tmp_path, monkeypatch):
    """Provide real configuration and independent native and network boundaries."""
    config = ConfigurationManager(tmp_path / "config.toml")
    config.load({})
    sandbox = Mock(spec=SandboxCommands)
    sandbox.health.return_value = _READY
    backend = Mock(probe_health_async=AsyncMock(), close_async=AsyncMock())
    monkeypatch.setattr(module, "OpenAIBackend", Mock(return_value=backend))
    permissions = Mock(return_value=_POLICY)
    interaction = Mock(spec=Interaction, supports_fresh_host_approval=True)
    return config, sandbox, backend, permissions, interaction


@pytest.mark.parametrize(
    ("policy", "state", "text"),
    [
        ({"ready": False}, "error", "recovery"),
        ({"sandbox_option_blocks": {"option": "blocked"}}, "warning", "blocked"),
        ({"temporary_default_scopes": ("workspace",)}, "warning", "workspace"),
        (
            {
                "temporary_default_scopes": ("user", "workspace"),
                "sandbox_option_blocks": {"a": "b"},
            },
            "warning",
            "blocked",
        ),
        ({"managed": object(), "yolo": True, "host_eligible": True}, "ready", "direct host"),
        ({}, "ready", "Policy is ready."),
    ],
)
def test_permission_diagnostic_reports_live_policy_without_rules(policy, state, text):
    """Policy health reports operational facts without exposing saved approval contents."""
    status = Mock(spec=PermissionPolicyStatus)
    for field, value in {
        "ready": True,
        "sandbox_option_blocks": {},
        "temporary_default_scopes": (),
        "managed": None,
        "yolo": False,
        "host_eligible": False,
        **policy,
    }.items():
        setattr(status, field, value)

    finding = permission_diagnostic(status)

    assert finding.state == state
    assert text in finding.detail
    if policy.get("temporary_default_scopes"):
        assert "temporary defaults" in finding.detail
        assert "/permissions reload" in finding.detail


def test_doctor_checks_the_active_policy_and_endpoint(doctor_fixture):
    """Doctor presents local checks and probes the provider once."""
    config, sandbox, backend, permissions, interaction = doctor_fixture
    doctor = Doctor(config, sandbox, permissions, qualified=lambda: True)
    asyncio.run(doctor.show_async(interaction))

    sandbox.health.assert_called_once_with(qualified=True, qualify=True)
    permissions.assert_called_once_with()
    backend.probe_health_async.assert_awaited_once_with()
    backend.close_async.assert_awaited_once_with()
    assert any(
        "model catalog is reachable" in call.args[0] for call in interaction.info.call_args_list
    )


def test_doctor_reports_settings_saved_recovery_state_until_reload(doctor_fixture):
    """Temporary settings are usable, and doctor distinguishes them from a repaired file."""
    config, sandbox, backend, permissions, interaction = doctor_fixture
    original = "invalid: [private-settings-marker"
    config.path.write_text(original)
    config.use_defaults()
    doctor = Doctor(config, sandbox, permissions)

    assert asyncio.run(doctor.show_async(interaction, offline=True))

    reports = [call.args[0] for call in interaction.warning.call_args_list]
    assert any("Configuration [warning]" in item and "/config reload" in item for item in reports)
    assert all("private-settings-marker" not in item for item in reports)
    assert config.path.read_text() == original
    backend.probe_health_async.assert_not_awaited()

    config.path.write_text("[app]\ndebug = false\n")
    config.load({})
    findings, _health = asyncio.run(doctor.inspect_async(offline=True))
    assert findings[0].state == "ready"


@pytest.mark.parametrize(("offline", "invalid"), [(True, False), (False, True)])
def test_doctor_skips_network_when_offline_or_settings_are_invalid(
    doctor_fixture,
    offline,
    invalid,
):
    """Local diagnostics remain available without a usable provider configuration."""
    config, sandbox, backend, permissions, _interaction = doctor_fixture

    findings, health = asyncio.run(
        Doctor(None if invalid else config, sandbox, permissions).inspect_async(offline=offline),
    )

    assert findings[-1].state == "skipped"
    assert findings[0].state == ("error" if invalid else "ready")
    assert health == _READY
    backend.probe_health_async.assert_not_awaited()


def test_doctor_reports_untrusted_routing_without_contacting_it(doctor_fixture, monkeypatch):
    """An unattended diagnostic never sends credentials using an untrusted route."""
    config, sandbox, backend, permissions, _interaction = doctor_fixture
    monkeypatch.setattr(config, "backend_probe_allowed", Mock(return_value=False))

    findings, _health = asyncio.run(Doctor(config, sandbox, permissions).inspect_async())

    assert findings[-1].state == "warning"
    assert "routing needs review" in findings[-1].detail
    backend.probe_health_async.assert_not_awaited()


@pytest.mark.parametrize(
    ("error", "state", "signal"),
    [
        (
            BackendConnectionError("private", provider="test", operation="health"),
            "error",
            "unreachable",
        ),
        (TimeoutError("private"), "error", "timed out"),
        (ValueError("private"), "error", "invalid"),
        (
            BackendError("private", provider="test", operation="health", status_code=401),
            "error",
            "authentication",
        ),
        (
            BackendError("private", provider="test", operation="health", status_code=404),
            "warning",
            "discovery",
        ),
        (
            BackendError("private", provider="test", operation="health", status_code=503),
            "error",
            "catalog",
        ),
    ],
)
def test_doctor_reports_typed_backend_failures_without_raw_payload(
    doctor_fixture,
    error,
    state,
    signal,
):
    """Backend failure guidance handles transport, authentication and route outcomes safely."""
    config, sandbox, backend, permissions, interaction = doctor_fixture
    backend.probe_health_async.side_effect = error

    result = asyncio.run(Doctor(config, sandbox, permissions).show_async(interaction, startup=True))

    assert result is (state != "error")
    interaction.info.assert_not_called()
    assert signal in interaction.warning.call_args.args[0]
    assert "private" not in interaction.warning.call_args.args[0]
    permissions.assert_not_called()
    backend.close_async.assert_awaited_once_with()


@pytest.mark.parametrize(
    ("interactive", "completed", "after", "result"),
    [
        (False, False, _MISSING, False),
        (True, False, _MISSING, False),
        (True, True, _MISSING, False),
        (True, True, _READY, True),
    ],
)
def test_startup_offers_only_native_review_and_verifies_accepted_repairs(
    doctor_fixture,
    interactive,
    completed,
    after,
    result,
):
    """Repair requires direct review and reports the observed replacement state."""
    config, sandbox, _backend, permissions, interaction = doctor_fixture
    sandbox.health.side_effect = [_MISSING, after]
    sandbox.manage.return_value = completed
    interaction.supports_fresh_host_approval = interactive

    healthy = asyncio.run(
        Doctor(config, sandbox, permissions).show_async(interaction, startup=True, fix=True),
    )

    assert healthy is result
    if interactive:
        sandbox.manage.assert_called_once_with("install", interaction)
    else:
        sandbox.manage.assert_not_called()
    assert sandbox.health.call_count == (2 if completed else 1)


def test_doctor_can_offer_a_missing_sandbox_repair_in_an_active_session(doctor_fixture):
    """A full check can offer directly reviewed repair."""
    config, sandbox, _backend, permissions, interaction = doctor_fixture
    sandbox.health.return_value = _MISSING
    sandbox.manage.return_value = False
    doctor = Doctor(config, sandbox, permissions)

    asyncio.run(doctor.show_async(interaction, fix=True, offline=True))

    sandbox.manage.assert_called_once_with("install", interaction)
    assert interaction.info.call_args.args[0] == "Continuing with the current sandbox availability."


def test_startup_native_review_can_be_interrupted_on_the_terminal_owner(doctor_fixture):
    """Ctrl-C interrupts direct review and restores the previous handler on exit."""
    config, sandbox, _backend, permissions, interaction = doctor_fixture
    sandbox.health.return_value = _MISSING
    owner = current_thread()
    previous = signal.getsignal(signal.SIGINT)

    def interrupt_review(*_):
        """Deliver Ctrl-C only once the direct host prompt would be waiting for input."""
        assert current_thread() is owner
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
        signal.raise_signal(signal.SIGINT)

    sandbox.manage.side_effect = interrupt_review

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(Doctor(config, sandbox, permissions).startup_async(interaction))

    assert signal.getsignal(signal.SIGINT) is previous
    sandbox.health.assert_called_once()
    interaction.report.assert_not_called()


def test_startup_diagnostic_failure_allows_the_conversation(doctor_fixture):
    """An advisory check reports its failure without turning startup into a fatal error."""
    config, sandbox, _backend, permissions, interaction = doctor_fixture
    sandbox.health.side_effect = TypeError("private diagnostic detail")
    doctor = Doctor(config, sandbox, permissions)

    asyncio.run(doctor.startup_async(interaction))

    problem = interaction.report.call_args.args[0]
    assert problem.code == "diagnostic.startup_incomplete"
    assert "private diagnostic detail" not in problem.detail
    sandbox.manage.assert_not_called()


def test_startup_diagnostics_preserve_requested_shutdown(doctor_fixture):
    """An explicit application shutdown is kept separate from advisory diagnostic failure."""
    config, sandbox, _backend, permissions, interaction = doctor_fixture
    sandbox.health.side_effect = ShutdownRequested
    doctor = Doctor(config, sandbox, permissions)

    with pytest.raises(ShutdownRequested):
        asyncio.run(doctor.startup_async(interaction))

    interaction.report.assert_not_called()


def test_repair_failure_preserves_the_reported_problem(doctor_fixture):
    """A failed checked operation leaves the application available to the user."""
    config, sandbox, _backend, permissions, interaction = doctor_fixture
    problem = Problem(code="sandbox.test_error", title="Install incomplete", detail="Review setup.")
    sandbox.manage.side_effect = ProblemException(problem)
    doctor = Doctor(config, sandbox, permissions)

    assert doctor.repair(_MISSING, interaction) is False
    assert doctor.repair(_READY, interaction) is True
    interaction.report.assert_called_once_with(problem)
