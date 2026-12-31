"""Verify the model assessment can run from an idle conversation command."""

import asyncio
import signal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document

from loop.application import benchmark
from loop.application.benchmark import BenchmarkCommands
from loop.commands import CommandCapability, CommandContext, CommandManager
from loop.completion import CompletionManager
from loop.configuration import ApplicationSettings, AppSettings
from loop.errors import ProblemException
from loop.model_selection import ModelCommands, ModelSelection
from loop.models import ModelInfo, ModelPreference
from loop.utils import signals


@pytest.mark.parametrize(
    ("line", "completed_line"),
    [
        ("/benchmark alt", "/benchmark alternate"),
        ("/benchmark model=alt", "/benchmark model=alternate"),
        (
            '/benchmark output="test results" format=json model=alt',
            '/benchmark output="test results" format=json model=alternate',
        ),
    ],
)
def test_benchmark_command_completes_model_names_from_the_active_catalog(line, completed_line):
    """Offer live model IDs for the benchmark's positional and named model argument."""
    selection = Mock(spec=ModelSelection)
    selection.available.return_value = [ModelInfo(id="active"), ModelInfo(id="alternate")]
    provider = BenchmarkCommands(
        Mock(effective=ApplicationSettings()),
        lambda: None,
        lambda: Path.cwd(),
    )
    manager = CommandManager(providers=(ModelCommands(selection), provider))
    completer = CompletionManager((manager.completion_adapter,))

    try:
        choices = list(completer.get_completions(Document(line), CompleteEvent()))
    finally:
        manager.close()

    assert [line[: len(line) + choice.start_position] + choice.text for choice in choices] == [
        completed_line,
    ]


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ("mo", ["model="]),
        ("fo", ["format="]),
        ("repeats=", [f"repeats={count}" for count in range(1, 11)]),
        ("format=", ["format=json", "format=markdown"]),
        ("export=f", ["export=false"]),
        ("export=false details=t", ["details=true"]),
        ("repeats=3 repeats=", []),
    ],
)
def test_benchmark_command_completes_options_with_allowed_values(arguments, expected):
    """Offer named fields and accepted values while skipping already bound fields."""
    selection = Mock(spec=ModelSelection)
    selection.available.return_value = [ModelInfo(id="alternate")]
    provider = BenchmarkCommands(Mock(), lambda: None, Path.cwd)
    manager = CommandManager(providers=(ModelCommands(selection), provider))
    completer = CompletionManager((manager.completion_adapter,))

    try:
        choices = list(
            completer.get_completions(Document(f"/benchmark {arguments}"), CompleteEvent()),
        )
    finally:
        manager.close()

    assert [choice.text for choice in choices] == expected


def test_benchmark_command_completes_quoted_report_paths_from_the_active_directory(
    tmp_path,
    monkeypatch,
):
    """A completed path with spaces can be used as the named destination."""
    startup = tmp_path / "startup"
    startup.mkdir()
    current = tmp_path / "current"
    folder = current / "test reports"
    folder.mkdir(parents=True)
    (folder / "release.JSON").touch()
    (folder / "README.txt").touch()
    working_directory = Mock(return_value=startup)
    provider = BenchmarkCommands(
        Mock(effective=ApplicationSettings()),
        lambda: None,
        working_directory,
    )
    manager = CommandManager(providers=(provider,))
    completer = CompletionManager((manager.completion_adapter,))
    runner = AsyncMock(return_value=True)
    monkeypatch.setattr(benchmark, "run_benchmark_async", runner)

    try:
        working_directory.return_value = current
        line = '/benchmark output="test re'
        [directory] = completer.get_completions(Document(line), CompleteEvent())
        line = line[: len(line) + directory.start_position] + directory.text
        assert line == "/benchmark output='test reports/'"
        [file] = completer.get_completions(Document(line), CompleteEvent())
        line = line[: len(line) + file.start_position] + file.text
        assert line == "/benchmark output='test reports/release.JSON'"
        asyncio.run(manager.handle_user_command_async(line, Mock()))
    finally:
        manager.close()

    assert runner.await_args.kwargs["output"] == Path("test reports/release.JSON")
    assert runner.await_args.kwargs["working_directory"] == current


@pytest.mark.parametrize("prefix", ["", "output="])
def test_benchmark_path_completion_preserves_filenames_with_an_equals_sign(
    tmp_path,
    monkeypatch,
    prefix,
):
    """A completed filename stays a path in both positional and named arguments."""
    target = tmp_path / "nightly=latest.json"
    target.touch()
    runner = AsyncMock(return_value=True)
    monkeypatch.setattr(benchmark, "run_benchmark_async", runner)
    provider = BenchmarkCommands(
        Mock(effective=ApplicationSettings()),
        lambda: None,
        lambda: tmp_path,
    )
    manager = CommandManager(providers=(provider,))
    completer = CompletionManager((manager.completion_adapter,))

    try:
        line = f"/benchmark model=alternate {prefix}nightly"
        [choice] = completer.get_completions(Document(line), CompleteEvent())
        line = line[: len(line) + choice.start_position] + choice.text
        asyncio.run(manager.handle_user_command_async(line, Mock()))
    finally:
        manager.close()

    assert runner.await_args is not None
    assert runner.await_args.kwargs["output"] == Path(target.name)


@pytest.mark.parametrize("format", [None, "markdown", "json"])
def test_benchmark_command_dispatches_user_arguments_and_active_selection(monkeypatch, format):
    """Dispatch the exact completed model ID as a run-only override of the live preference."""
    settings = ApplicationSettings(app=AppSettings(model="saved"))
    configuration = Mock(effective=settings)
    preference = ModelPreference(model="active", reasoning_effort="low")
    interaction = Mock()
    runner = AsyncMock(return_value=False)
    monkeypatch.setattr(benchmark, "run_benchmark_async", runner)
    working_directory = Path("startup")
    provider = BenchmarkCommands(configuration, lambda: preference, lambda: working_directory)
    [registration] = provider.get_commands()
    selection = Mock(spec=ModelSelection)
    selection.available.return_value = [ModelInfo(id="active"), ModelInfo(id="team/alternate.v2")]
    manager = CommandManager(providers=(ModelCommands(selection), provider))
    completer = CompletionManager((manager.completion_adapter,))

    async def invoke():
        """Resolve the command through the same parser as terminal input."""
        command = '/benchmark output="test results" export=false details=true repeats=10'
        if format is not None:
            command += f" format={format}"
        command += " model=team/alt"
        [choice] = completer.get_completions(Document(command), CompleteEvent())
        submitted = command[: len(command) + choice.start_position] + choice.text
        await manager.handle_user_command_async(submitted, interaction)

    try:
        working_directory = Path("current")
        asyncio.run(invoke())
    finally:
        manager.close()

    assert CommandCapability.SESSION_IDLE in registration.capabilities
    runner.assert_awaited_once_with(
        settings,
        interaction,
        working_directory=Path("current"),
        preference=preference,
        model="team/alternate.v2",
        output=Path("test results"),
        repeats=10,
        export=False,
        details=True,
        format=format,
    )
    assert configuration.effective.app.model == "saved"


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("repeats", "0"),
        ("repeats", "11"),
        ("repeats", "1.5"),
        ("repeats", "true"),
        ("format", "html"),
    ],
)
def test_benchmark_command_rejects_invalid_options(monkeypatch, option, value):
    """Unsupported formats and repeat counts are rejected by the command parser."""
    runner = AsyncMock()
    monkeypatch.setattr(benchmark, "run_benchmark_async", runner)
    provider = BenchmarkCommands(
        Mock(effective=ApplicationSettings()),
        lambda: None,
        lambda: Path.cwd(),
    )
    manager = CommandManager(providers=(provider,))
    interaction = Mock()
    try:
        asyncio.run(manager.handle_user_command_async(f"/benchmark {option}={value}", interaction))
    finally:
        manager.close()

    runner.assert_not_awaited()


@pytest.mark.parametrize(
    "error",
    [OSError("cannot write"), ValueError("invalid"), RuntimeError("exited")],
)
def test_benchmark_command_surfaces_infrastructure_error_in_interaction(monkeypatch, error):
    """Worker and output failures are local command problems with useful detail."""
    runner = AsyncMock(side_effect=error)
    monkeypatch.setattr(benchmark, "run_benchmark_async", runner)
    provider = BenchmarkCommands(
        Mock(effective=ApplicationSettings()),
        lambda: None,
        lambda: Path.cwd(),
    )
    context = CommandContext(name="benchmark", interaction=Mock())

    with pytest.raises(ProblemException, match=str(error)):
        asyncio.run(provider.benchmark_async(context))

    runner.assert_awaited_once()


def test_benchmark_command_interrupts_the_assessment_and_keeps_dispatch_available(monkeypatch):
    """Wait for assessment cleanup and leave the conversation ready for its next command."""
    interaction = Mock()
    previous = Mock()
    handler = previous
    lifecycle = []

    def install(_number, replacement):
        """Borrow the foreground signal and expose restoration of its original owner."""
        nonlocal handler
        outgoing, handler = handler, replacement
        return outgoing

    async def assess(*args, **kwargs):
        """Cancel the first assessment and allow the next invocation to complete."""
        if not lifecycle:
            try:
                handler(signal.SIGINT, None)
                await asyncio.Future()
            finally:
                lifecycle.append("cleaned")
        else:
            lifecycle.append("next assessment")

    terminal = SimpleNamespace(
        SIGINT=signal.SIGINT,
        SIG_IGN=signal.SIG_IGN,
        getsignal=lambda _: handler,
        signal=install,
    )
    monkeypatch.setattr(signals, "signal", terminal)
    monkeypatch.setattr(benchmark, "run_benchmark_async", assess)
    interaction.info.side_effect = lifecycle.append
    provider = BenchmarkCommands(Mock(effective=ApplicationSettings()), lambda: None, Path.cwd)
    manager = CommandManager(providers=(provider,))

    async def invoke():
        """Use one conversation task for both command invocations."""
        assert await manager.handle_user_command_async("/benchmark", interaction)
        assert handler is previous
        assert asyncio.current_task().cancelling() == 0
        assert await manager.handle_user_command_async("/benchmark", interaction)

    try:
        asyncio.run(invoke())
    finally:
        manager.close()

    assert lifecycle == ["cleaned", "Model assessment interrupted.", "next assessment"]
    assert handler is previous


def test_benchmark_command_propagates_external_cancellation(monkeypatch):
    """Leave caller-driven cancellation visible after the assessment has cleaned up."""
    started = asyncio.Event()
    cleaned = asyncio.Event()

    async def assess(*args, **kwargs):
        """Hold an assessment until its owner cancels the command."""
        try:
            started.set()
            await asyncio.Future()
        finally:
            cleaned.set()

    monkeypatch.setattr(benchmark, "run_benchmark_async", assess)
    provider = BenchmarkCommands(Mock(effective=ApplicationSettings()), lambda: None, Path.cwd)
    context = CommandContext(name="benchmark", interaction=Mock())

    async def invoke():
        """Exercise cancellation from the async command caller."""
        command = asyncio.create_task(provider.benchmark_async(context))
        await started.wait()
        command.cancel("external shutdown")
        with pytest.raises(asyncio.CancelledError, match="external shutdown"):
            await command

    asyncio.run(invoke())

    assert cleaned.is_set()
    context.interaction.info.assert_not_called()
