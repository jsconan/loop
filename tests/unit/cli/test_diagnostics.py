"""Verify host status output and the standalone doctor's read-only checks."""

import json
from pathlib import Path
from threading import current_thread
from unittest.mock import Mock

import pytest

from loop.application import ApplicationPaths
from loop.application.maintenance import StoragePlan
from loop.cli import diagnostics, run_maintenance
from loop.cli import maintenance as cli
from loop.execution.sandbox import SandboxHealth
from loop.workspace import Workspace, WorkspaceRepository

_READY = SandboxHealth("ready", "Sandbox ready.")
_MISSING = SandboxHealth("missing", "Sandbox is absent.", "install")


def test_doctor_refuses_permissions_at_a_replaced_workspace_location(application_cli, monkeypatch):
    """A copied workspace path must not make an unrelated policy appear ready."""
    _, _sandbox, _terminal, _interaction, output = application_cli
    root = Path.cwd()
    paths = ApplicationPaths.discover()
    WorkspaceRepository(paths.workspace_catalog).initialize(Workspace.discover(root))
    root.rename(root.with_name("previous"))
    root.mkdir()
    monkeypatch.chdir(root)

    result = run_maintenance(["doctor", "--offline"], frozenset)

    assert result == 1
    assert "Permissions [error] Saved permissions cannot be verified." in output.readouterr().out


@pytest.mark.parametrize("policy_source", ["pending", "imported", "central"])
def test_doctor_checks_the_workspace_policy_that_startup_will_use(application_cli, policy_source):
    """Diagnose a pending malformed import and ignore obsolete copies."""
    _, _sandbox, _terminal, _interaction, output = application_cli
    root = Path.cwd()
    paths = ApplicationPaths.discover()
    workspace = WorkspaceRepository(paths.workspace_catalog).initialize(Workspace.discover(root))
    central = paths.for_workspace(workspace.id, root).permissions
    legacy = root / ".loop" / "permissions.yaml"
    legacy.parent.mkdir()
    revision = "invalid: [private-marker"
    legacy.write_text(revision)
    if policy_source == "imported":
        (legacy.parent / ".central-storage-v1").touch()
    elif policy_source == "central":
        central.parent.mkdir(parents=True)
        central.write_text("version: 2\n")

    result = run_maintenance(["doctor", "--offline"], frozenset)

    rendered = output.readouterr().out
    if policy_source == "pending":
        assert result == 1
        assert "Permissions [error] Policy content is invalid" in rendered
        assert str(legacy) in rendered
    else:
        assert result == 0
        assert "Permissions [ready]" in rendered
    assert "private-marker" not in rendered
    assert legacy.read_text() == revision
    assert central.exists() == (policy_source == "central")
    assert (legacy.parent / ".central-storage-v1").exists() == (policy_source == "imported")


@pytest.mark.parametrize("storage_is_ancestor", [False, True])
def test_doctor_reports_profile_storage_overlap(application_cli, monkeypatch, storage_is_ancestor):
    """Doctor gives the same layout guidance as startup without modifying saved policy."""
    _, _sandbox, _terminal, _interaction, output = application_cli
    root = Path.cwd()
    local = root.parent if storage_is_ancestor else root / ".loop"
    local.mkdir(mode=0o700, exist_ok=True)
    monkeypatch.setenv("LOOP_CONFIG_HOME", str(local))
    policy = local / "permissions.yaml"
    revision = "version: 2\ntrusted_host_command_rules: []\n"
    policy.write_text(revision)
    existing = set(local.iterdir())

    assert run_maintenance(["doctor", "--offline"], frozenset) == 1

    rendered = output.readouterr().out
    assert "Permissions [error] The workspace overlaps protected Loop storage" in rendered
    assert str(local) in rendered and "Move the profile storage" in rendered
    assert policy.read_text() == revision
    assert set(local.iterdir()) == existing


@pytest.mark.parametrize("as_json", [True, False])
def test_status_is_read_only_and_reports_owned_storage(application_cli, as_json):
    """Status works before installation creates settings, catalogs or sessions."""
    root, sandbox, _terminal, _interaction, output = application_cli
    arguments = ["status", *(["--json"] if as_json else [])]

    result = run_maintenance(arguments, frozenset)

    assert result == 0
    assert not (root / "data").exists()
    assert not (root / "config").exists()
    sandbox.health.assert_called_once_with()
    rendered = output.readouterr().out
    if as_json:
        assert json.loads(rendered)["storage"]["workspace"] == {
            "allocated_bytes": 0,
            "complete": True,
        }
    else:
        assert "Workspace storage" in rendered


@pytest.mark.parametrize("as_json", [True, False])
def test_status_preserves_installation_and_workspace_output_when_user_usage_is_partial(
    application_cli,
    monkeypatch,
    as_json,
):
    """Both status formats keep independent scopes and render diagnostics for their audience."""
    _root, _sandbox, _terminal, _interaction, output = application_cli
    warnings = ("Session storage identity changed at old\rscratch.", "Second", "Third", "Fourth")
    report = Mock(side_effect=[(4096, False, warnings), (2048, True, ())])
    monkeypatch.setattr(StoragePlan, "report_usage", report)

    result = run_maintenance(["status", *(["--json"] if as_json else [])], frozenset)

    assert result == 0
    rendered = output.readouterr().out
    if as_json:
        status = json.loads(rendered)
        assert status["sandbox"]["state"] == "ready"
        assert status["storage"]["user"] == {
            "allocated_bytes": 4096,
            "complete": False,
            "warnings": list(warnings),
        }
        assert status["storage"]["workspace"]["complete"] is True
    else:
        assert "Sandbox [ready]" in rendered
        assert "User storage  at least 4,096 bytes" in rendered
        assert "Workspace storage  2,048 bytes" in rendered
        assert "Session storage identity changed at old␍scratch." in rendered
        assert "\r" not in rendered
        assert "available with loop status --json" in rendered


@pytest.mark.parametrize(
    ("flags", "native", "interactive", "invalid_config", "expected"),
    [
        (["--offline"], _READY, False, False, 0),
        (["--offline"], _READY, False, True, 1),
        (["--offline", "--fix"], _MISSING, False, False, 1),
        (["--offline", "--fix"], _MISSING, True, False, 0),
    ],
)
def test_doctor_checks_state_without_entering_the_application(
    application_cli,
    flags,
    native,
    interactive,
    invalid_config,
    expected,
):
    """The CLI diagnoses before startup, including settings that prevent normal admission."""
    root, sandbox, terminal, _interaction, output = application_cli
    sandbox.health.return_value = native
    if interactive:
        sandbox.health.side_effect = [native, _READY]
    if invalid_config:
        config = root / "config" / "config.toml"
        config.parent.mkdir()
        config.write_text('broken = "private')
    terminal.return_value = interactive

    result = run_maintenance(["doctor", *flags], frozenset)

    assert result == expected
    rendered = output.readouterr().out
    assert "Backend [skipped]" in rendered
    assert "private" not in rendered
    assert not (root / "data").exists()


def test_doctor_interrupts_direct_review_and_releases_the_lease(application_cli):
    """The process terminal owner can interrupt a standalone native repair prompt."""
    _root, sandbox, terminal, _interaction, _output = application_cli
    sandbox.health.return_value = _MISSING
    terminal.return_value = True
    owner = current_thread()

    def interrupt_review(*_):
        """Simulate a Ctrl-C delivered while the terminal owner is reading approval."""
        assert current_thread() is owner
        raise KeyboardInterrupt

    sandbox.manage.side_effect = interrupt_review

    result = run_maintenance(["doctor", "--offline", "--fix"], frozenset)

    assert result == 130
    assert "Maintenance interrupted." in cli.sys.stderr.getvalue()
    assert run_maintenance(["status"], frozenset) == 0


@pytest.mark.parametrize("policy", ["broken", "unreadable", "managed", "managed-error"])
def test_doctor_reports_policy_disclosure_safely(application_cli, policy, monkeypatch):
    """Standalone policy diagnostics report the relevant authority without changing storage."""
    root, _sandbox, _terminal, _interaction, output = application_cli
    path = root / "config" / "permissions.yaml"
    path.parent.mkdir()
    manager = Mock()
    if policy == "managed":
        manager.load.return_value = object()
    elif policy == "managed-error":
        manager.load.side_effect = diagnostics.ManagedPolicyError("POLICY_PAYLOAD_MARKER")
    if policy == "broken":
        path.write_text("invalid: [POLICY_PAYLOAD_MARKER")
    elif policy == "unreadable":
        monkeypatch.setattr(
            diagnostics.PermissionManager,
            "verify_saved_policy",
            Mock(side_effect=OSError),
        )
    monkeypatch.setattr(diagnostics, "ManagedPolicyStore", Mock(return_value=manager))

    result = run_maintenance(["doctor", "--offline"], frozenset)

    assert result == (0 if policy == "managed" else 1)
    assert "POLICY_PAYLOAD_MARKER" not in output.readouterr().out
