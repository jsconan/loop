"""Run a model benchmark from an idle conversation."""

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

from prompt_toolkit.completion import PathCompleter
from pydantic import Field

from ..benchmark import (
    REPEAT_COUNTS,
    REPORT_EXTENSIONS,
    BenchmarkFormat,
    BenchmarkRepeats,
    run_benchmark_async,
)
from ..commands import CommandCapability, CommandContext, CommandRegistration
from ..completion import CommandCompletion, CompletionProviderRegistration, CompletionValue
from ..configuration import ConfigurationManager
from ..errors import Problem, ProblemException
from ..models import ModelPreference
from ..utils import TerminalInterrupted, interrupt_task_on_sigint


class BenchmarkCommands:
    """Expose the assessment as a conversation command.

    Args:
        configuration (ConfigurationManager): Source of the current provider configuration.
        preference (Callable[[], ModelPreference | None]): Read the active model and effort
            when the user invokes the command.
        working_directory (Callable[[], Path]): Read the conversation's current directory.
    """

    _configuration: ConfigurationManager
    _preference: Callable[[], ModelPreference | None]
    _working_directory: Callable[[], Path]

    def __init__(
        self,
        configuration: ConfigurationManager,
        preference: Callable[[], ModelPreference | None],
        working_directory: Callable[[], Path],
    ) -> None:
        self._configuration = configuration
        self._preference = preference
        self._working_directory = working_directory

    def get_commands(self) -> tuple[CommandRegistration, ...]:
        """Register the benchmark when the conversation is idle.

        Returns:
            tuple[CommandRegistration, ...]: Registration for the benchmark command.
        """
        return (
            CommandRegistration(
                self.benchmark_async,
                name="benchmark",
                capabilities=frozenset({CommandCapability.SESSION_IDLE}),
            ),
        )

    def get_completion_providers(self) -> tuple[CompletionProviderRegistration, ...]:
        """Complete report destinations relative to the live conversation directory.

        Returns:
            tuple[CompletionProviderRegistration, ...]: Completion source for report paths.
        """
        return (
            CompletionProviderRegistration(
                "benchmark_output",
                PathCompleter(
                    expanduser=True,
                    get_paths=lambda: [str(self._working_directory())],
                    file_filter=lambda path: (
                        Path(path).suffix.casefold() in REPORT_EXTENSIONS or Path(path).is_dir()
                    ),
                ),
            ),
        )

    async def benchmark_async(
        self,
        context: CommandContext,
        model: Annotated[
            str | None,
            Field(description="Model for this run only."),
            CommandCompletion(provider="models"),
        ] = None,
        output: Annotated[
            str | None,
            Field(description="Report directory or filename (.md, .markdown, .json)."),
            CommandCompletion(provider="benchmark_output"),
        ] = None,
        export: Annotated[bool, Field(description="Save the report.")] = True,
        details: Annotated[bool, Field(description="Show individual trial results.")] = False,
        repeats: Annotated[
            BenchmarkRepeats | None,
            Field(description="Occurrences per case (1 to 10, default 3)."),
            CommandCompletion(
                values=tuple(
                    CompletionValue(str(count), sort_order=count) for count in REPEAT_COUNTS
                ),
            ),
        ] = None,
        format: Annotated[
            BenchmarkFormat | None,
            Field(description="Export as Markdown or JSON. Defaults to Markdown or the filename."),
        ] = None,
    ) -> None:
        """Run Loop's model benchmark and show its score.

        Args:
            context (CommandContext): Command-owned terminal interaction.
            model (str | None): Use this model for the benchmark only.
            output (str | None): Override directory or exact Markdown or JSON report path.
            export (bool): Save the report.
            details (bool): Display individual trial results.
            repeats (BenchmarkRepeats | None): Occurrences of each case for this run.
            format (BenchmarkFormat | None): Select the export format when specified.

        Raises:
            ProblemException: If the assessment cannot start, finish, or write its report.
        """
        try:
            assessment = asyncio.create_task(
                run_benchmark_async(
                    self._configuration.effective,
                    context.interaction,
                    working_directory=self._working_directory(),
                    preference=self._preference(),
                    model=model,
                    output=Path(output) if output is not None else None,
                    repeats=repeats,
                    export=export,
                    details=details,
                    format=format,
                ),
            )
            # The idle command owns the terminal until the next conversation prompt.
            with interrupt_task_on_sigint(assessment):
                await assessment
        except TerminalInterrupted:
            context.interaction.info("Model assessment interrupted.")
        except (OSError, ValueError, RuntimeError) as error:
            raise ProblemException(
                Problem(
                    code="benchmark.incomplete",
                    title="Model assessment could not complete",
                    detail=str(error),
                    severity="error",
                    operation="benchmark",
                ),
            ) from error
