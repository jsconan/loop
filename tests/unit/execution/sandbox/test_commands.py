"""Verify generic sandbox management registration follows the selected backend."""

import platform
from unittest.mock import Mock

import pytest

from loop.execution.sandbox import SandboxCommands, SandboxHealth, UnavailableSandboxBackend
from loop.execution.sandbox import commands as sandbox_commands


def test_unsupported_host_registers_no_native_management(monkeypatch):
    """An unsupported host exposes no native management commands."""
    monkeypatch.setattr(platform, "system", lambda: "Windows")

    assert SandboxCommands().get_commands() == ()


@pytest.mark.parametrize(
    ("native", "qualified", "probe", "available", "state"),
    [
        (None, None, False, False, "unsupported"),
        (SandboxHealth("missing", "Setup absent.", "install"), None, True, False, "missing"),
        (SandboxHealth("ready", "Current"), True, True, False, "ready"),
        (SandboxHealth("ready", "Current"), None, True, True, "ready"),
        (SandboxHealth("ready", "Current"), None, True, False, "unavailable"),
        (SandboxHealth("ready", "Current"), False, False, True, "unavailable"),
    ],
)
def test_sandbox_health_uses_installed_state_and_existing_qualification(
    monkeypatch,
    native,
    qualified,
    probe,
    available,
    state,
):
    """Health avoids redundant probes and closes any independently qualified backend."""
    host = Mock(installation_health=Mock(return_value=native)) if native is not None else None
    backend = Mock() if available else Mock(spec=UnavailableSandboxBackend)
    select_backend = Mock(return_value=backend)
    monkeypatch.setattr(sandbox_commands, "selected_backend_module", lambda: host)
    monkeypatch.setattr(sandbox_commands, "select_sandbox_backend", select_backend)

    observation = SandboxCommands.health(qualified=qualified, qualify=probe)

    assert observation.state == state
    if native is not None and native.state == "ready" and qualified is None and probe:
        backend.close.assert_called_once_with()
    else:
        select_backend.assert_not_called()


def test_reviewed_management_is_unavailable_without_a_platform_manager(monkeypatch):
    """Unsupported hosts and built-in sandboxes offer no privileged setup operation."""
    selection = Mock(side_effect=[None, Mock(management=Mock(return_value=None))])
    monkeypatch.setattr(sandbox_commands, "selected_backend_module", selection)

    assert SandboxCommands(main_app=True).manage("install", Mock()) is False
    assert SandboxCommands(main_app=True).manage("uninstall", Mock()) is False


def test_macos_backend_registers_no_installation_management(monkeypatch):
    """The unprivileged macOS backend exposes no host installation command."""
    monkeypatch.setattr(platform, "system", lambda: "Darwin")

    assert SandboxCommands().get_commands() == ()
