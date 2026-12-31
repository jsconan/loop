"""Isolate an assessment run from the caller's application state."""

import asyncio
import json
import os
import re
import sys
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory, mkstemp
from typing import TextIO

from ..backend import BackendError, OpenAIBackend
from ..configuration import ApplicationSettings, AppSettings, BackendSettings
from ..interaction import Interaction, write_user_file_async
from ..models import ModelPreference
from ..utils import (
    base64_encode,
    render_terminal_text,
    run_in_worker_async,
    settle_future_async,
    utc_now,
)
from .models import (
    REPORT_EXTENSIONS,
    BenchmarkFormat,
    BenchmarkRepeats,
    BenchmarkRequest,
    report_model_label,
)
from .render import render_markdown, show_report

_WORKER = """
import sys
sys.path.insert(0, sys.argv[1])
from loop.benchmark.worker import run_worker
run_worker()
"""


async def run_benchmark_async(
    settings: ApplicationSettings,
    interaction: Interaction,
    *,
    working_directory: Path,
    preference: ModelPreference | None = None,
    model: str | None = None,
    output: Path | None = None,
    repeats: BenchmarkRepeats | None = None,
    export: bool = True,
    details: bool = False,
    format: BenchmarkFormat | None = None,
) -> bool:
    """Run the model assessment and display a concise score.

    Announce an explicit choice at startup. Consult the catalog for an implicit choice.

    Args:
        settings (ApplicationSettings): Effective provider and conversation settings.
        interaction (Interaction): Terminal output for progress and the report.
        working_directory (Path): Current directory for default and relative export paths.
        preference (ModelPreference | None): The conversation's active model and effort, when
            launched from a conversation. Otherwise use the configured selection.
        model (str | None): Temporary model override for this assessment.
        output (Path | None): Override directory or exact Markdown or JSON report path.
        repeats (BenchmarkRepeats | None): Occurrences of each case for this run.
        export (bool): Save a report, including on an incomplete run.
        details (bool): Display individual trial results. Defaults to false.
        format (BenchmarkFormat | None): Select the export format. Infer it from an explicit
            filename when omitted, with Markdown as the default.

    Returns:
        bool: Whether every critical trial passed and there were no infrastructure errors.

    Raises:
        OSError: If worker launch, report publication, or scratch cleanup fails.
        ValueError: If the model, repeat count, report, or destination format is invalid.
        RuntimeError: If the worker, its cleanup, or publication of a partial report fails.
        asyncio.CancelledError: If the invoking task cancels the assessment.
    """
    selected = (
        model
        if model is not None
        else (
            preference.model if preference else settings.app.model or settings.backend.default_model
        )
    )
    if not selected or not selected.strip():
        raise ValueError("A model identifier is required for the benchmark.")
    started_at = utc_now()
    target = _report_target(working_directory, output, format) if export else None
    announced = (
        model if model is not None else await _catalog_model_async(settings.backend, selected)
    )
    if announced is not None:
        selected = announced
        label = render_terminal_text(" ".join(selected.splitlines()))
        interaction.info(f"Running Loop's model assessment with {label}.")
    await interaction.flush_output_async()
    request = BenchmarkRequest(
        settings=ApplicationSettings(
            backend=settings.backend,
            app=AppSettings(
                model=selected,
                stream=settings.app.stream,
                reasoning_effort=preference.reasoning_effort
                if preference
                else settings.app.reasoning_effort,
            ),
            context=settings.context,
        ),
        repeats=repeats,
        started_at=started_at,
    )
    scratch = TemporaryDirectory(prefix="loop-benchmark-")
    with _cleanup_after(scratch.cleanup, "Could not remove benchmark scratch files."):
        root = Path(scratch.name)
        report_dir = root / "report"
        failure = None
        try:
            await _run_worker_async(root, request)
            report = await run_in_worker_async(
                lambda: json.loads((report_dir / "report.json").read_bytes()),
            )
        except (OSError, ValueError, RuntimeError) as error:
            failure = error
            report = {
                **request.report_header(),
                "requested_repeats": request.repeats,
                "infrastructure_error": str(error),
            }
        published = None
        if target is not None:
            directory, filename, selected_format = target
            if filename is None:
                filename = _report_filename(
                    report_model_label(report),
                    request.started_at,
                    selected_format,
                )

            async def write_async(destination: Path, overwrite: bool) -> None:
                """Settle a partial report write without shielding the destination prompt."""
                publication = run_in_worker_async(
                    _export,
                    report,
                    report_dir,
                    destination,
                    selected_format,
                    overwrite,
                )
                if failure is None:
                    await publication
                else:
                    partial = asyncio.create_task(publication)
                    await settle_future_async(partial)
                    partial.result()

            try:
                published = await write_user_file_async(
                    interaction,
                    directory / filename,
                    write_async,
                    directory=working_directory,
                )
            except (OSError, ValueError, RuntimeError) as error:
                if failure is not None:
                    _report_secondary_failure(
                        failure,
                        f"Could not save the partial report. {error}",
                        error,
                    )
                raise
        if failure is None:
            show_report(report, interaction, details=details)
        if published is not None:
            label = "Report" if failure is None else "Partial report"
            interaction.info(f"{label} saved to {render_terminal_text(str(published[0]))}")
        elif target is not None:
            interaction.info("Benchmark report not saved.")
        if failure is not None:
            raise failure
    return (
        report["critical_passing"] == report["critical_total"]
        and not report["infrastructure_errors"]
    )


async def _catalog_model_async(backend: BackendSettings, selected: str) -> str | None:
    """Confirm an advertised model or use a sole advertised replacement for a stale preference."""
    discovery = OpenAIBackend(
        base_url=backend.base_url,
        api_key=backend.api_key.get_secret_value(),
        max_retries=0,
    )
    try:
        models = {model.id for model in await discovery.get_models_async() if model.id.strip()}
    except BackendError:
        return None
    finally:
        await discovery.close_async()
    if selected in models:
        return selected
    if len(models) == 1:
        [model] = models
        return model
    return None


def _report_secondary_failure(failure: BaseException, detail: str, error: Exception) -> None:
    """Keep a later diagnostic with the original error or interruption."""
    if isinstance(failure, asyncio.CancelledError):
        outcome = "Model assessment interrupted."
    elif isinstance(failure, Exception):
        outcome = str(failure)
    else:
        failure.add_note(detail)
        return
    raise RuntimeError(f"{outcome}\n{detail}") from error


@contextmanager
def _cleanup_after(cleanup: Callable[[], None], description: str) -> Generator[None]:
    """Release owned files without obscuring a failure in the work that produced them."""
    try:
        yield
    except BaseException as failure:
        try:
            cleanup()
        except (OSError, ValueError, RuntimeError) as error:
            _report_secondary_failure(failure, f"{description} {error}", error)
        raise
    else:
        cleanup()


def _report_target(
    directory: Path,
    output: Path | None,
    format: BenchmarkFormat | None,
) -> tuple[Path, str | None, BenchmarkFormat]:
    """Resolve the destination directory, explicit filename, and report format."""
    if output is not None:
        directory /= output.expanduser()
        inferred = REPORT_EXTENSIONS.get(directory.suffix.casefold())
        if inferred is not None and not directory.is_dir():
            if format is not None and format != inferred:
                raise ValueError(f"Report extension {directory.suffix!r} does not match {format}.")
            return directory.parent.absolute(), directory.name, inferred
    return directory.absolute(), None, format or "markdown"


def _report_filename(model: str, started_at: datetime, format: BenchmarkFormat) -> str:
    """Build the automatic filename from the benchmark's model label."""
    extension = ".md" if format == "markdown" else ".json"
    stamp = started_at.strftime("%Y%m%dT%H%M%SZ")
    suffix = f"-{stamp}{extension}"
    # Fit the model label within the filesystem's portable filename byte limit.
    budget = 255 - len("benchmark-") - len(suffix)
    safe_model = re.sub(r"[^\w.-]+", "-", model).strip(".-")
    name = safe_model.encode()[:budget].decode("utf-8", errors="ignore") or "model"
    return f"benchmark-{name}{suffix}"


def _export(
    report: dict,
    source: Path,
    destination: Path,
    format: BenchmarkFormat,
    overwrite: bool,
) -> None:
    """Atomically publish a private report in the selected format."""
    if destination.is_dir(follow_symlinks=False):
        raise ValueError("Benchmark report destination must be a file.")
    if not overwrite and destination.exists(follow_symlinks=False):
        raise FileExistsError(f"Benchmark report already exists: {destination}")
    if format == "markdown" and "infrastructure_error" in report:
        diagnostic = source / "worker-error.txt"
        with suppress(OSError, UnicodeError):
            if not diagnostic.is_symlink():
                report = {**report, "worker_diagnostic": diagnostic.read_text(encoding="utf-8")}
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor, temporary = mkstemp(prefix=".benchmark-", suffix=".tmp", dir=destination.parent)
    staged = Path(temporary)
    with _cleanup_after(
        lambda: staged.unlink(missing_ok=True),
        "Could not remove the temporary report.",
    ):
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            if format == "markdown":
                file.write(render_markdown(report))
            else:
                _write_json(file, report, source)
            file.flush()
            os.fsync(file.fileno())
        if overwrite:
            staged.replace(destination)
        else:
            os.link(staged, destination)


def _write_json(file: TextIO, report: dict, source: Path) -> None:
    """Write a readable JSON summary and stream its original evidence files."""
    file.write(json.dumps(report, ensure_ascii=False, indent=2)[:-1].rstrip())
    file.write("," if report else "")
    file.write('\n  "artifacts": {')
    separator = "\n"
    for entry in sorted(source.rglob("*")):
        if entry.is_symlink() or not entry.is_file():
            continue
        relative = entry.relative_to(source).as_posix()
        if relative == "report.json" and "infrastructure_error" not in report:
            continue
        data = entry.read_bytes()
        try:
            content = data.decode("utf-8")
            encoding = "utf-8"
        except UnicodeDecodeError:
            content = base64_encode(data)
            encoding = "base64"
        file.write(f"{separator}    {json.dumps(relative)}: ")
        json.dump({"encoding": encoding, "content": content}, file, ensure_ascii=False)
        separator = ",\n"
    file.write("\n  }\n}\n")


async def _run_worker_async(root: Path, request: BenchmarkRequest) -> None:
    """Send secrets through a private pipe and run in a separate application process."""
    data = request.model_dump(mode="json")
    data["settings"]["backend"]["api_key"] = request.settings.backend.api_key.get_secret_value()
    payload = json.dumps(data).encode()
    launch = asyncio.create_task(
        asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-B",
            "-c",
            _WORKER,
            str(Path(__file__).resolve().parents[2]),
            cwd=root,
            env={**os.environ, "TMPDIR": str(root)},
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        ),
    )
    try:
        process = await asyncio.shield(launch)
        await process.communicate(payload)
    except BaseException as failure:
        # Keep the temporary directory alive until any child produced by launch has exited.
        await settle_future_async(launch)
        if not launch.cancelled() and launch.exception() is None:
            cleanup_failures = await _reap_worker_async(launch.result())
            if cleanup_failures:
                errors = ExceptionGroup(
                    "Benchmark worker cleanup failed.",
                    [error for _, error in cleanup_failures],
                )
                details = "\n".join(f"{step} {error}" for step, error in cleanup_failures)
                _report_secondary_failure(failure, f"{errors.message}\n{details}", errors)
        raise
    if process.returncode:
        raise RuntimeError(
            "The model assessment worker could not complete its report "
            f"(status {process.returncode}).",
        )


async def _reap_worker_async(process: asyncio.subprocess.Process) -> list[tuple[str, Exception]]:
    """Settle the worker and its pipe and retain failures in the order they occurred."""
    failures: list[tuple[str, Exception]] = []

    @contextmanager
    def attempt(step: str) -> Generator[None]:
        """Record a cleanup failure so the remaining operations can finish."""
        try:
            yield
        except (OSError, ValueError, RuntimeError) as error:
            failures.append((step, error))

    stdin = process.stdin
    try:
        try:
            with attempt("Could not terminate the worker."):
                if process.returncode is None:
                    with suppress(ProcessLookupError):
                        process.kill()
        finally:
            with attempt("Could not abort worker stdin."):
                if stdin is not None and not stdin.is_closing():
                    stdin.transport.abort()
    finally:
        try:
            # Runner shutdown can cancel every task, including a separate reaper.
            with attempt("Could not reap the worker."):
                while True:
                    try:
                        await process.wait()
                        break
                    except asyncio.CancelledError:
                        continue
        finally:
            # Worker exit and pipe teardown are separate notifications.
            if stdin is not None:
                with attempt("Could not close worker stdin."):
                    closed = asyncio.create_task(stdin.wait_closed())
                    await settle_future_async(closed)
                    with suppress(asyncio.CancelledError, BrokenPipeError, ConnectionResetError):
                        closed.result()
    return failures
