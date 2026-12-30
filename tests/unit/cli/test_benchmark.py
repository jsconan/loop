"""Verify session-free CLI assessment configuration, status, and interruption."""

import asyncio
import signal
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from loop.application import ApplicationPaths
from loop.cli import benchmark
from loop.cli.benchmark import run_benchmark
from loop.utils import signals


@pytest.mark.parametrize(("passed", "terminal"), [(True, False), (False, False), (True, True)])
def test_cli_benchmark_uses_effective_selection_and_returns_assessment_status(
    tmp_path,
    monkeypatch,
    passed,
    terminal,
):
    """The user profile and workspace resolve normally and are left intact."""
    paths = ApplicationPaths(tmp_path / "config", tmp_path / "data", tmp_path / "state")
    workspace = tmp_path / "project"
    config = workspace / ".loop" / "config.toml"
    config.parent.mkdir(parents=True)
    source = '[app]\nmodel = "local-selected"\ncompact_choices = false\n'
    config.write_text(source)
    current = workspace / "nested"
    current.mkdir()
    monkeypatch.chdir(current)
    runner = AsyncMock(return_value=passed)
    monkeypatch.setattr(benchmark, "run_benchmark_async", runner)
    stream = Mock(isatty=Mock(return_value=terminal))
    monkeypatch.setattr(benchmark, "sys", SimpleNamespace(stdin=stream, stdout=stream))
    console = Mock()
    monkeypatch.setattr(benchmark, "ConsoleInteraction", console)

    code = run_benchmark(
        paths,
        workspace,
        model="override",
        output=tmp_path / "report",
        repeats=1,
        export=False,
        details=True,
        format="json",
        dotenv_routing=frozenset(),
    )

    assert code == (0 if passed else 1)
    args = runner.await_args
    assert args.args[0].app.model == "local-selected"
    assert args.args[1] is console.return_value
    assert console.return_value.compact_choices is False
    assert bool(console.call_args.kwargs) is not terminal
    assert args.kwargs == {
        "working_directory": current,
        "model": "override",
        "output": tmp_path / "report",
        "repeats": 1,
        "export": False,
        "details": True,
        "format": "json",
    }
    assert config.read_text() == source


@pytest.mark.parametrize("interrupt", [False, True])
def test_cli_benchmark_keeps_terminal_interrupts_cooperative_until_cleanup(
    tmp_path,
    monkeypatch,
    interrupt,
):
    """Deliver repeated signals to the active task and restore terminal ownership."""
    handler = signal.default_int_handler
    expected = handler
    cleanup = []

    def install(_number, replacement):
        """Track signal ownership without altering the test process."""
        nonlocal handler
        previous, handler = handler, replacement
        return previous

    async def assess(*args, **kwargs):
        """Complete cleanup even if more terminal interrupts arrive while awaiting it."""
        assert handler is not expected
        if not interrupt:
            raise asyncio.CancelledError
        loop = asyncio.get_running_loop()
        handler(signal.SIGINT, None)
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            handler(signal.SIGINT, None)
            handler(signal.SIGINT, None)
            checkpoint = loop.create_future()
            loop.call_soon(checkpoint.set_result, None)
            await checkpoint
            cleanup.append("settled")
            raise

    terminal = SimpleNamespace(
        SIGINT=signal.SIGINT,
        SIG_IGN=signal.SIG_IGN,
        default_int_handler=expected,
        getsignal=lambda _: handler,
        signal=install,
    )
    monkeypatch.setattr(benchmark, "signal", terminal)
    monkeypatch.setattr(signals, "signal", terminal)
    monkeypatch.setattr(benchmark, "run_benchmark_async", assess)
    paths = ApplicationPaths(tmp_path / "config", tmp_path / "data", tmp_path / "state")

    with pytest.raises(KeyboardInterrupt if interrupt else asyncio.CancelledError):
        run_benchmark(
            paths,
            tmp_path,
            model=None,
            output=None,
            repeats=1,
            export=False,
            details=False,
            format=None,
            dotenv_routing=frozenset(),
        )

    assert cleanup == (["settled"] if interrupt else [])
    assert handler is expected


@pytest.mark.parametrize("main", [False, True])
def test_cli_benchmark_leaves_existing_signal_ownership_intact(tmp_path, monkeypatch, main):
    """Run normally with a custom signal handler or from a background thread."""
    signals = SimpleNamespace(
        SIGINT=signal.SIGINT,
        default_int_handler=signal.default_int_handler,
        getsignal=lambda _: signal.SIG_IGN,
        signal=Mock(),
    )
    monkeypatch.setattr(benchmark, "signal", signals)
    if not main:
        monkeypatch.setattr(benchmark, "current_thread", Mock(return_value=object()))
    assess = AsyncMock(return_value=True)
    monkeypatch.setattr(benchmark, "run_benchmark_async", assess)
    paths = ApplicationPaths(tmp_path / "config", tmp_path / "data", tmp_path / "state")

    code = run_benchmark(
        paths,
        tmp_path,
        model=None,
        output=None,
        repeats=1,
        export=False,
        details=False,
        format=None,
        dotenv_routing=frozenset(),
    )

    assert code == 0
    assess.assert_awaited_once()
    signals.signal.assert_not_called()
