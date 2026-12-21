"""Isolate host CLI state and stub direct terminal review."""

from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from loop.application import maintenance as storage
from loop.cli import maintenance as cli
from loop.execution.sandbox import SandboxCommands, SandboxHealth


@pytest.fixture
def application_cli(tmp_path, monkeypatch, capsys):
    """Run each command with isolated storage, account lease, and native platform doubles."""
    monkeypatch.setattr(storage.pwd, "getpwuid", lambda _: SimpleNamespace(pw_dir=tmp_path))
    for name in ("config", "data", "state"):
        monkeypatch.setenv(f"LOOP_{name.upper()}_HOME", str(tmp_path / name))
    project = tmp_path / "checkout"
    project.mkdir()
    monkeypatch.chdir(project)
    sandbox = Mock(spec=SandboxCommands)
    sandbox.health.return_value = SandboxHealth("ready", "Sandbox ready.")
    sandbox.manage.return_value = True
    monkeypatch.setattr(cli, "SandboxCommands", Mock(return_value=sandbox))
    terminal = Mock(return_value=False)
    streams = SimpleNamespace(
        stdin=Mock(isatty=terminal),
        stdout=Mock(isatty=terminal),
        stderr=StringIO(),
    )
    monkeypatch.setattr(cli, "sys", streams)
    interaction = Mock()
    interaction.confirm.return_value = True
    monkeypatch.setattr(cli, "ConsoleInteraction", Mock(return_value=interaction))
    return tmp_path, sandbox, terminal, interaction, capsys
