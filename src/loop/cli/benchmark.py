"""Run the opt-in model benchmark as a host CLI command."""

import asyncio
import signal
import sys
from collections.abc import Coroutine
from pathlib import Path
from threading import current_thread, main_thread

from prompt_toolkit import PromptSession
from prompt_toolkit.input import DummyInput
from prompt_toolkit.output import DummyOutput

from .. import constants
from ..application.paths import ApplicationPaths
from ..benchmark import BenchmarkFormat, BenchmarkRepeats, run_benchmark_async
from ..configuration import ConfigurationManager
from ..interaction import ConsoleInteraction
from ..utils import interrupt_task_on_sigint


def run_benchmark(
    paths: ApplicationPaths,
    root: Path,
    *,
    model: str | None,
    output: Path | None,
    repeats: BenchmarkRepeats | None,
    export: bool,
    details: bool,
    format: BenchmarkFormat | None,
    dotenv_routing: frozenset[str],
) -> int:
    """Load the selected profile and render the assessment without a conversation editor.

    Args:
        paths (ApplicationPaths): Effective user profile paths.
        root (Path): Workspace whose configuration overrides apply to the model selection.
        model (str | None): Model override for this run.
        output (Path | None): Override directory or exact Markdown or JSON report path.
        repeats (BenchmarkRepeats | None): Occurrences of each case for this run.
        export (bool): Save the report.
        details (bool): Display individual trial results.
        format (BenchmarkFormat | None): Select the export format when specified.
        dotenv_routing (frozenset[str]): Backend routing variables supplied by dotenv.

    Returns:
        int: Zero when all critical trials passed and no infrastructure errors occurred.

    Raises:
        OSError: If the assessment cannot access its inputs or output.
        ValueError: If effective configuration or the model selection is invalid.
        RuntimeError: If assessment infrastructure fails before reporting the cases.
        KeyboardInterrupt: After a terminal interruption has settled the assessment.
    """
    settings = ConfigurationManager(
        paths.user_configuration,
        root / constants.APP_DIRECTORY / constants.APP_CONFIGURATION_FILENAME,
        dotenv_routing=dotenv_routing,
    ).load()
    if sys.stdin.isatty() and sys.stdout.isatty():
        interaction = ConsoleInteraction()
    else:
        session = PromptSession(input=DummyInput(), output=DummyOutput())
        interaction = ConsoleInteraction(session=session, choices_session=session)
    interaction.compact_choices = settings.app.compact_choices
    passed = _run_assessment(
        run_benchmark_async(
            settings,
            interaction,
            working_directory=Path.cwd(),
            model=model,
            output=output,
            repeats=repeats,
            export=export,
            details=details,
            format=format,
        ),
    )
    return 0 if passed else 1


def _run_assessment(assessment: Coroutine[object, object, bool]) -> bool:
    """Keep terminal interrupts cooperative while the benchmark owns a worker."""
    if (
        current_thread() is not main_thread()
        or signal.getsignal(signal.SIGINT) is not signal.default_int_handler
    ):
        return asyncio.run(assessment)

    with asyncio.Runner() as runner:
        task = runner.get_loop().create_task(assessment)
        with interrupt_task_on_sigint(task):
            return runner.run(task)
