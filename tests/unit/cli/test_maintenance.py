"""Verify session-free CLI maintenance and user review at its host entry point."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from loop.application.maintenance import StoragePlan
from loop.application.scratch_recovery import ScratchRecovery
from loop.cli import maintenance as cli
from loop.cli import run_maintenance
from loop.errors import Problem, ProblemException
from loop.execution.sandbox import SandboxHealth
from loop.permissions import PermissionNamespaceError, SQLitePermissionAudit
from loop.workspace import Workspace, WorkspaceRepository

_READY = SandboxHealth("ready", "Sandbox ready.")
_MISSING = SandboxHealth("missing", "Sandbox is absent.", "install")
_STALE = SandboxHealth("stale", "Sandbox needs refresh.", "refresh", removable=True)


def test_headless_policy_initialization_uses_explicit_host_cli(application_cli, monkeypatch):
    """The host CLI provisions a named namespace without a sandbox or model prompt."""
    _root, sandbox, _terminal, interaction, _output = application_cli
    manager = Mock()
    monkeypatch.setattr(cli, "PermissionManager", Mock(return_value=manager))

    result = run_maintenance(["--initialize-policy", "workspace", "id"], frozenset)

    assert result == 0
    manager.initialize_policy_namespace.assert_called_once_with("workspace", "id", authorized=True)
    manager.close.assert_called_once_with()
    sandbox.health.assert_not_called()
    interaction.confirm.assert_not_called()


@pytest.mark.parametrize("arguments", [["--initialize-policy"], ["--initialize-policy", "user"]])
def test_headless_policy_initialization_requires_scope_and_identity(application_cli, arguments):
    """Incomplete provisioning fails with an actionable syntax message."""
    with pytest.raises(SystemExit, match="Usage: loop --initialize-policy"):
        run_maintenance(arguments, frozenset)


def test_headless_policy_initialization_rejects_namespace_errors(application_cli, monkeypatch):
    """A policy owner can reject an unexpected namespace identity."""
    manager = Mock()
    manager.initialize_policy_namespace.side_effect = PermissionNamespaceError(
        Path("/policy"),
        "Identity mismatch.",
    )
    monkeypatch.setattr(cli, "PermissionManager", Mock(return_value=manager))

    with pytest.raises(SystemExit, match="Identity mismatch"):
        run_maintenance(["--initialize-policy", "user", "wrong"], frozenset)

    manager.close.assert_called_once_with()


def test_headless_policy_initialization_requires_workspace_identity(application_cli, monkeypatch):
    """Provisioning cannot authorize policy without a registered workspace UUID."""
    repository = Mock()
    repository.initialize.return_value.id = None
    monkeypatch.setattr(cli, "WorkspaceRepository", Mock(return_value=repository))

    with pytest.raises(SystemExit, match="Workspace identity is unavailable"):
        run_maintenance(["--initialize-policy", "workspace", "id"], frozenset)


@pytest.mark.parametrize("arguments", [["clean", "--y"], ["reset", "--pur", "--yes"]])
def test_maintenance_requires_full_names_for_approval_and_purge(application_cli, arguments):
    """An incomplete option cannot authorize removal or widen a reset to deleting data."""
    _root, sandbox, _terminal, interaction, output = application_cli
    settings = Path(".loop/config.toml")
    settings.parent.mkdir()
    settings.write_text("config_version = 1")
    history = settings.with_name("sessions.db")
    history.write_bytes(b"saved session data")

    with pytest.raises(SystemExit) as failure:
        run_maintenance(arguments, frozenset)

    assert failure.value.code == 2
    assert f"unrecognized arguments: {arguments[1]}" in output.readouterr().err
    assert settings.read_text() == "config_version = 1"
    assert history.read_bytes() == b"saved session data"
    interaction.confirm.assert_not_called()
    sandbox.manage.assert_not_called()


@pytest.mark.parametrize(("extra", "returncode"), [(["--dry-run"], 0), ([], 2), (["--yes"], 0)])
def test_workspace_cleanup_needs_review_and_never_opens_a_session(
    application_cli,
    extra,
    returncode,
):
    """Only confirmed headless cleanup removes settings and reports progress to stderr."""
    _root, sandbox, _terminal, _interaction, output = application_cli
    local = Path(".loop/config.toml")
    local.parent.mkdir()
    local.write_text("config_version = 1")
    project = Path("keep.txt")
    project.write_text("keep")

    result = run_maintenance(["clean", *extra], frozenset)

    assert result == returncode
    assert local.exists() is ("--yes" not in extra)
    assert project.read_text() == "keep"
    assert "Remove" in output.readouterr().out
    steps = cli.sys.stderr.getvalue().splitlines()
    if "--yes" in extra:
        assert steps == [
            f"Removing storage 1/2 {str(local.resolve())!r}",
            f"Removing storage 2/2 {str(local.parent.resolve())!r}",
        ]
    else:
        assert steps == []
    sandbox.manage.assert_not_called()


def test_workspace_cleanup_preview_explains_shared_data_removal(application_cli):
    """Dry-run names the registry and shared audit operations before local cleanup."""
    root, _sandbox, _terminal, _interaction, output = application_cli
    workspace = WorkspaceRepository(root / "data" / "workspaces.db").initialize(
        Workspace.discover(Path.cwd()),
    )
    audit = SQLitePermissionAudit(root / "state" / "audit.db")
    audit.append(workspace.id, "retained", {})

    result = run_maintenance(["clean", "--dry-run"], frozenset)

    assert result == 0
    rendered = output.readouterr().out
    assert "Remove 1 workspace registration" in rendered
    assert "Remove selected workspace records" in rendered
    assert audit.path.is_file()


def test_reset_preview_shows_permission_registration_changes(application_cli):
    """The reset preview includes permission registrations and preserves selected state."""
    root, _sandbox, _terminal, interaction, output = application_cli
    catalog = root / "data" / "workspaces.db"
    workspace = WorkspaceRepository(catalog).initialize(Workspace.discover(Path.cwd()))
    settings = Path(".loop/config.toml")
    settings.parent.mkdir()
    settings.write_text("config_version = 1")

    result = run_maintenance(["reset", "--dry-run"], frozenset)

    assert result == 0
    assert "Clear the selected permission registrations" in output.readouterr().out
    assert settings.read_text() == "config_version = 1"
    assert WorkspaceRepository(catalog).list_by_path(Path.cwd()).id == workspace.id
    interaction.confirm.assert_not_called()


def test_cleanup_failure_renders_control_characters_in_paths(application_cli):
    """An unverified storage name remains readable without changing terminal output."""
    local = Path(".loop")
    local.mkdir()
    backup = local / ".config.toml.backup-previous\rsettings"
    backup.write_text("retained")

    result = run_maintenance(["clean", "--yes"], frozenset)

    assert result == 1
    error = cli.sys.stderr.getvalue()
    assert "Unverified Loop storage entry" in error
    assert "backup-previous␍settings" in error
    assert "\r" not in error
    assert backup.read_text() == "retained"


def test_approved_cleanup_reports_progress_before_removing_storage(application_cli, monkeypatch):
    """A directly reviewed cleanup shows the active target before filesystem work."""
    root, _sandbox, terminal, interaction, output = application_cli
    terminal.return_value = True
    config = root / "checkout" / ".loop" / "config.toml"
    config.parent.mkdir()
    config.touch()
    display = MagicMock()
    status = display.status.return_value.__enter__.return_value

    observed = []

    def observe(step):
        """Record which reviewed target is present before each removal step."""
        observed.append((step.plain, config.exists(), config.parent.exists()))

    status.update.side_effect = observe
    monkeypatch.setattr(cli, "Console", Mock(return_value=display))

    result = run_maintenance(["clean"], frozenset)

    assert result == 0
    interaction.confirm.assert_called_once_with("Apply these changes?", default=False)
    assert observed == [
        (f"Removing storage 1/2 {str(config)!r}", True, True),
        (f"Removing storage 2/2 {str(config.parent)!r}", False, True),
    ]
    assert not config.exists()
    assert not config.parent.exists()
    rendered = output.readouterr().out
    assert rendered.index("Removing Loop storage.") < rendered.index("Loop maintenance completed.")


def test_interrupted_cleanup_exits_and_releases_the_maintenance_lease(application_cli, monkeypatch):
    """An interrupted operation reports failure and a subsequent cleanup can acquire the lease."""
    _root, _sandbox, _terminal, _interaction, _output = application_cli
    remove = Mock(side_effect=(KeyboardInterrupt(), None))
    monkeypatch.setattr(StoragePlan, "remove", remove)

    first = run_maintenance(["clean", "--yes"], frozenset)
    second = run_maintenance(["clean", "--yes"], frozenset)

    assert first == 130 and second == 0
    assert "Maintenance interrupted." in cli.sys.stderr.getvalue()


def test_closed_review_input_preserves_data_and_releases_the_lease(application_cli):
    """EOF at the offline confirmation ends maintenance without authorizing removal."""
    root, sandbox, terminal, interaction, output = application_cli
    terminal.return_value = True
    interaction.confirm.side_effect = EOFError
    config = root / "checkout" / ".loop" / "config.toml"
    config.parent.mkdir()
    config.write_text("config_version = 1")

    result = run_maintenance(["clean"], frozenset)

    assert result == 130
    assert "Maintenance interrupted." in cli.sys.stderr.getvalue()
    assert "Removing Loop storage." not in output.readouterr().out
    assert config.read_text() == "config_version = 1"
    assert run_maintenance(["clean", "--yes"], frozenset) == 0
    sandbox.manage.assert_not_called()


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("empty", 0),
        ("preview", 0),
        ("redirected", 2),
        ("declined", 2),
        ("approved", 0),
        ("partial", 1),
    ],
)
def test_scratch_recovery_needs_direct_review(application_cli, monkeypatch, mode, expected):
    """Preview is read-only and approval covers the displayed sources with independent results."""
    root, sandbox, terminal, interaction, output = application_cli
    terminal.return_value = mode != "redirected"
    interaction.confirm.return_value = mode != "declined"
    first = SimpleNamespace(session_id="first", workspace=root, source=root / "first", apply=Mock())
    second = SimpleNamespace(
        session_id="second",
        workspace=root,
        source=root / "second",
        apply=Mock(),
    )
    if mode == "partial":
        first.apply.side_effect = OSError("copy interrupted")
    discover = Mock(return_value=() if mode == "empty" else (first, second))
    display = MagicMock()
    monkeypatch.setattr(ScratchRecovery, "discover", discover)
    monkeypatch.setattr(cli, "Console", Mock(return_value=display))
    options = ["--dry-run"] if mode == "preview" else []

    result = run_maintenance(
        ["recover", "--scope", "user", "--session", "first", *options],
        frozenset,
    )

    assert result == expected
    assert discover.call_args.kwargs == {"scope": "user", "session_id": "first"}
    assert sandbox.manage.call_count == 0
    rendered = output.readouterr().out
    if mode != "empty":
        assert str(first.source) in rendered
    if mode in {"approved", "partial"}:
        interaction.confirm.assert_called_once_with("Copy these working files?", default=False)
        first.apply.assert_called_once_with()
        second.apply.assert_called_once_with()
        assert "Copying reviewed working files." in rendered
        assert f"Recovered working files for {1 if mode == 'partial' else 2} of 2" in rendered
    else:
        first.apply.assert_not_called()
        second.apply.assert_not_called()


@pytest.mark.parametrize(
    ("native", "interactive", "confirmed", "managed", "expected"),
    [
        (_STALE, False, True, True, 1),
        (_STALE, True, True, False, 2),
        (_STALE, True, True, True, 0),
        (_MISSING, True, False, True, 2),
        (SandboxHealth("unavailable", "Another account owns setup."), False, True, True, 1),
    ],
)
def test_user_cleanup_checks_native_removal_before_state(
    application_cli,
    native,
    interactive,
    confirmed,
    managed,
    expected,
):
    """Data is retained if checked native removal is unavailable or declined."""
    root, sandbox, terminal, interaction, _output = application_cli
    path = root / "config" / "config.toml"
    path.parent.mkdir()
    path.touch()
    sandbox.health.return_value = native
    sandbox.manage.return_value = managed
    terminal.return_value = interactive
    interaction.confirm.return_value = confirmed

    result = run_maintenance(
        ["clean", "--scope", "user", *([] if interactive else ["--yes"])],
        frozenset,
    )

    assert result == expected
    assert path.exists() is (result != 0)
    if native.removable and interactive:
        sandbox.manage.assert_called_once_with("uninstall", interaction)
    else:
        sandbox.manage.assert_not_called()


@pytest.mark.parametrize(
    ("flags", "native", "interactive", "managed", "expected"),
    [
        (["--skip-sandbox"], _MISSING, False, True, 0),
        ([], _READY, False, True, 0),
        ([], SandboxHealth("unsupported", "No sandbox."), False, True, 1),
        ([], _MISSING, False, True, 1),
        ([], _MISSING, True, True, 0),
        ([], _STALE, True, False, 2),
    ],
)
def test_install_provisions_configuration_and_routes_native_setup(
    application_cli,
    flags,
    native,
    interactive,
    managed,
    expected,
):
    """Install leaves configuration untouched when native setup does not complete."""
    root, sandbox, terminal, interaction, _output = application_cli
    sandbox.health.return_value = native
    sandbox.manage.return_value = managed
    terminal.return_value = interactive

    result = run_maintenance(["install", *flags], frozenset)

    assert result == expected
    assert (root / "config").exists() is (result == 0)
    assert (root / "config" / "config.toml").is_file() is (result == 0)
    if interactive:
        sandbox.manage.assert_called_once_with(native.repair, interaction)
    else:
        sandbox.manage.assert_not_called()


@pytest.mark.parametrize("flags", [[], ["--skip-sandbox"]])
def test_install_rejects_settings_collision_before_setup(application_cli, flags):
    """A settings collision stops install before any native repair or profile writes."""
    root, sandbox, terminal, _interaction, _output = application_cli
    sandbox.health.return_value = _MISSING
    terminal.return_value = True
    collision = root / "config" / "config.toml"
    collision.mkdir(parents=True)
    original = collision / "keep.txt"
    original.write_text("existing data")

    result = run_maintenance(["install", *flags], frozenset)

    assert result == 1
    assert "Configuration path is not a regular file" in cli.sys.stderr.getvalue()
    sandbox.manage.assert_not_called()
    assert original.read_text() == "existing data"
    assert list(collision.parent.iterdir()) == [collision]


@pytest.mark.parametrize(
    "error",
    [
        BlockingIOError("storage temporarily busy"),
        OSError("storage failure"),
        ProblemException(
            Problem(
                code="sandbox.test_error",
                title="Sandbox incomplete",
                detail="Repair sandbox.\nCheck /sandbox\tstatus.",
            ),
        ),
    ],
)
def test_maintenance_reports_failure_and_leaves_existing_state(application_cli, error):
    """Host conflicts and checked native failures end without pretending removal succeeded."""
    root, sandbox, _terminal, _interaction, _output = application_cli
    sandbox.health.side_effect = error

    result = run_maintenance(["clean", "--scope", "user", "--yes"], frozenset)

    assert result == 1
    rendered = cli.sys.stderr.getvalue()
    assert rendered
    assert "Close other Loop sessions" not in rendered
    if isinstance(error, ProblemException):
        assert "Repair sandbox.\nCheck /sandbox␉status." in rendered
    assert not (root / "data").exists()


def test_held_maintenance_lease_reports_conflict_before_dispatch(application_cli, monkeypatch):
    """Only conflicts while acquiring the lease report that another Loop process is active."""
    root, sandbox, _terminal, _interaction, _output = application_cli
    monkeypatch.setattr(cli, "application_lease", Mock(side_effect=BlockingIOError))

    result = run_maintenance(["clean", "--scope", "user", "--yes"], frozenset)

    assert result == 1
    assert "Close other Loop sessions" in cli.sys.stderr.getvalue()
    sandbox.health.assert_not_called()
    assert not (root / "data").exists()


@pytest.mark.parametrize(
    ("options", "approve", "native", "expected", "purged"),
    [
        (["--purge", "--dry-run"], False, _READY, 0, False),
        (["--purge"], False, _READY, 2, False),
        (["--keep-sandbox", "--yes"], True, _READY, 0, False),
        (["--keep-sandbox", "--purge", "--yes"], True, _READY, 0, True),
        (["--purge", "--yes"], False, _STALE, 2, False),
        (["--purge", "--yes"], True, _STALE, 0, True),
        (["--yes"], True, _MISSING, 0, False),
        (["--purge", "--yes"], True, SandboxHealth("unavailable", "Cannot verify."), 1, False),
    ],
)
def test_uninstall_leaves_the_package_to_its_installer(
    application_cli,
    monkeypatch,
    options,
    approve,
    native,
    expected,
    purged,
):
    """Only approved Loop-owned state is removed before the package-removal handoff."""
    root, sandbox, terminal, interaction, output = application_cli
    terminal.return_value = True
    interaction.confirm.return_value = approve
    sandbox.health.return_value = native
    sandbox.manage.return_value = approve
    config = root / "config" / "config.toml"
    config.parent.mkdir()
    config.write_text("config_version = 1")
    launcher = root / "bin" / "loop"
    launcher.parent.mkdir()
    launcher.write_text("installer-owned launcher")
    monkeypatch.setenv("PATH", str(launcher.parent))

    result = run_maintenance(["uninstall", *options], frozenset)

    assert result == expected
    assert config.exists() is (not purged)
    assert launcher.read_text() == "installer-owned launcher"
    if native.removable:
        sandbox.manage.assert_called_once_with("uninstall", interaction)
    else:
        sandbox.manage.assert_not_called()
    rendered = output.readouterr().out
    assert "The original installer handles package removal." in rendered
    completed = expected == 0 and "--dry-run" not in options
    assert ("Loop-managed uninstall steps completed." in rendered) is completed


@pytest.mark.parametrize("formats", [[], ["--format", "json"], ["--format", "markdown"]])
def test_benchmark_cli_dispatches_model_and_new_output_path(application_cli, monkeypatch, formats):
    """The benchmark is visible to the host parser and skips native maintenance."""
    _root, sandbox, _terminal, _interaction, _output = application_cli
    runner = Mock(return_value=1)
    monkeypatch.setattr(cli, "run_benchmark", runner)
    routing = frozenset({"BASE_URL"})

    result = run_maintenance(
        [
            "benchmark",
            "--model",
            "alternate",
            "--output",
            "new report",
            "--repeats",
            "10",
            "--no-export",
            "--details",
            *formats,
        ],
        lambda: routing,
    )

    assert result == 1
    assert runner.call_args.kwargs == {
        "model": "alternate",
        "output": Path("new report"),
        "repeats": 10,
        "export": False,
        "details": True,
        "format": formats[-1] if formats else None,
        "dotenv_routing": routing,
    }
    sandbox.health.assert_not_called()


@pytest.mark.parametrize(
    ("option", "value"),
    [("--repeats", "0"), ("--repeats", "11"), ("--repeats", "1.5"), ("--format", "html")],
)
def test_benchmark_cli_rejects_invalid_options(application_cli, monkeypatch, option, value):
    """Unsupported formats and repeat counts exit before launching the benchmark."""
    runner = Mock()
    monkeypatch.setattr(cli, "run_benchmark", runner)

    with pytest.raises(SystemExit) as failure:
        run_maintenance(["benchmark", option, value], frozenset)

    assert failure.value.code == 2
    runner.assert_not_called()


@pytest.mark.parametrize(("error", "status"), [(KeyboardInterrupt(), 130), (OSError("full"), 1)])
def test_benchmark_cli_handles_interruptions_and_unavailable_output(
    application_cli,
    monkeypatch,
    error,
    status,
):
    """An incomplete run is reported as an assessment instead of maintenance."""
    _root, _sandbox, _terminal, _interaction, _output = application_cli
    monkeypatch.setattr(cli, "run_benchmark", Mock(side_effect=error))

    result = run_maintenance(["benchmark"], frozenset)

    assert result == status
    expected = (
        "Model assessment interrupted" if status == 130 else "model assessment could not complete"
    )
    assert expected in cli.sys.stderr.getvalue()
