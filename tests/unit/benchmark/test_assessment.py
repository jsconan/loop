"""Verify assessment isolation, model choice, and reporting through its public facade."""

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import SecretStr

from loop.backend import BackendConnectionError
from loop.benchmark import assessment, run_benchmark_async
from loop.benchmark.metrics import summarize_assessment, summarize_cases, task_token_counts
from loop.configuration import ApplicationSettings, AppSettings, BackendSettings
from loop.models import ModelInfo, ModelPreference


@pytest.fixture(autouse=True)
def catalog(monkeypatch):
    """Keep every assessment's model discovery on a disposable provider boundary."""
    discovery = Mock(get_models_async=AsyncMock(return_value=[]), close_async=AsyncMock())
    monkeypatch.setattr(assessment, "OpenAIBackend", Mock(return_value=discovery))
    return discovery


@pytest.mark.parametrize(
    (
        "preference",
        "override",
        "model",
        "effort",
        "output",
        "format",
        "reported",
        "filename",
        "passed",
    ),
    [
        (
            None,
            None,
            "saved",
            "medium",
            None,
            None,
            ["team/live-model.v2"],
            "benchmark-team-live-model.v2-20260101T000000Z.md",
            True,
        ),
        (
            ModelPreference(model="active", reasoning_effort="low"),
            None,
            "active",
            "low",
            None,
            "json",
            ["deployed-a", "deployed-b"],
            "benchmark-multiple-models-20260101T000000Z.json",
            True,
        ),
        (
            ModelPreference(model="active"),
            "alternate",
            "alternate",
            None,
            None,
            None,
            [],
            None,
            False,
        ),
        (
            None,
            "Report",
            "Report",
            "medium",
            Path("result.json"),
            None,
            ["deployed"],
            "result.json",
            True,
        ),
        (
            None,
            "Report",
            "Report",
            "medium",
            Path("report.MARKDOWN"),
            "markdown",
            ["Report"],
            "report.MARKDOWN",
            True,
        ),
        (
            None,
            "team/model.v1",
            "team/model.v1",
            "medium",
            Path("results.json"),
            None,
            [],
            "results.json/benchmark-model-unreported-20260101T000000Z.md",
            True,
        ),
        (
            None,
            "...",
            "...",
            "medium",
            None,
            "json",
            ["..."],
            "benchmark-model-20260101T000000Z.json",
            True,
        ),
    ],
)
def test_assessment_isolates_settings_and_keeps_model_override_local(
    tmp_path,
    monkeypatch,
    preference,
    override,
    model,
    effort,
    output,
    format,
    reported,
    filename,
    passed,
):
    """Scope settings and apply observed model names to automatic report destinations."""
    settings = ApplicationSettings(
        app=AppSettings(model="saved", reasoning_effort="medium", yolo=True),
        backend=BackendSettings(api_key=SecretStr("private-key")),
    )
    interaction = Mock(
        flush_output_async=AsyncMock(),
        prompt_async=AsyncMock(return_value="replace"),
    )
    render = Mock()
    monkeypatch.setattr(assessment, "show_report", render)
    monkeypatch.setattr(assessment, "utc_now", lambda: datetime(2026, 1, 1, tzinfo=UTC))
    trials = [
        {
            "case": {"id": "fixture", "compact": None},
            "critical": True,
            "repeat": 1,
            "passed": passed,
            "completion_seconds": 1,
            "actions": [],
            "errors": [],
            "tokens": task_token_counts([]),
        },
    ]
    report = {
        "model": model,
        "endpoint": "https://example.test/v1",
        "started_at": "2026-01-01T00:00:00+00:00",
        "temperature": 0.7,
        "streaming": True,
        "reasoning_effort": effort,
        "repeats": 10,
        "cache_conditions": "Inherited cache state",
        "model_identity": {
            "reported_models": reported,
            "tested_models": reported,
            "deployment_fingerprints": [],
        },
        "critical_passing": int(passed),
        "critical_total": 1,
        "passing": int(passed),
        "total": 1,
        "score": float(passed),
        "infrastructure_errors": 0,
        "elapsed_seconds": 1,
        "summary": summarize_assessment(trials),
        "cases": summarize_cases(trials),
        "trials": trials,
    }
    called = []

    async def create(*arguments, **options):
        """Accept only a scoped worker and return its bounded synthetic report."""
        root = Path(options["cwd"])
        assert options["env"]["TMPDIR"] == str(root)
        process = Mock(returncode=0)

        async def communicate(payload):
            """Read the isolated settings and create the result for this invocation."""
            called.append((arguments, root, json.loads(payload)))
            result = root / "report"
            result.mkdir()
            (result / "report.json").write_text(json.dumps(report), encoding="utf-8")
            (result / "trial").mkdir()
            (result / "trial/trace").write_bytes(b"fixture")
            (result / "trial/raw").write_bytes(b"\x00\xff")
            (result / "credentials").symlink_to(tmp_path / "secret.txt")
            (result / "result.json").write_text('{"trials": 1}', encoding="utf-8")

        process.communicate = communicate
        return process

    monkeypatch.setattr(assessment.asyncio, "create_subprocess_exec", create)
    work = tmp_path / "current"
    work.mkdir()
    (tmp_path / "secret.txt").write_text("outside report")
    if output is not None and filename == str(output):
        (work / output).write_text("previous report", encoding="utf-8")
    if output == Path("results.json"):
        (work / output).mkdir()

    result = asyncio.run(
        run_benchmark_async(
            settings,
            interaction,
            working_directory=work,
            preference=preference,
            model=override,
            output=output,
            repeats=10,
            export=passed,
            details=True,
            format=format,
        ),
    )

    assert result is passed
    [(arguments, root, submitted)] = called
    assert "private-key" not in repr(arguments)
    assert not root.exists()
    assert submitted["repeats"] == 10
    selected = submitted["settings"]
    assert selected["backend"]["api_key"] == "private-key"
    assert selected["app"]["model"] == model
    assert selected["app"]["reasoning_effort"] == effort
    assert selected["app"]["yolo"] is False
    assert settings.app.model == "saved" and settings.app.yolo is True
    render.assert_called_once_with(report, interaction, details=True)
    if filename is not None:
        [file] = [entry for entry in work.rglob("*") if entry.is_file()]
        assert file == work / filename
        assert file.stat().st_mode & 0o777 == 0o600
        contents = file.read_text(encoding="utf-8")
        if file.suffix == ".json":
            assert json.loads(contents) == {
                **report,
                "artifacts": {
                    "result.json": {"content": '{"trials": 1}', "encoding": "utf-8"},
                    "trial/trace": {"content": "fixture", "encoding": "utf-8"},
                    "trial/raw": {"content": "AP8=", "encoding": "base64"},
                },
            }
        else:
            assert contents.startswith("# Loop benchmark\n")
            assert "| fixture (critical) | 1/1 |" in contents
            assert "trial/raw" not in contents and "previous report" not in contents
        interaction.info.assert_any_call(f"Report saved to {file}")
    else:
        assert not list(work.iterdir())


@pytest.mark.parametrize(
    ("listed", "override", "target", "announcement"),
    [
        (
            ["currently-loaded"],
            None,
            "currently-loaded",
            "Running Loop's model assessment with currently-loaded.",
        ),
        (["saved", "other"], None, "saved", "Running Loop's model assessment with saved."),
        (
            ["saved", "team/alternate.v2"],
            "team/alternate.v2",
            "team/alternate.v2",
            "Running Loop's model assessment with team/alternate.v2.",
        ),
        (["currently-loaded"], "alias", "alias", "Running Loop's model assessment with alias."),
        (None, "explicit", "explicit", "Running Loop's model assessment with explicit."),
        (["one", "two"], None, "saved", None),
        (None, None, "saved", None),
    ],
)
def test_assessment_announces_the_catalog_target_before_launch(
    monkeypatch,
    tmp_path,
    catalog,
    listed,
    override,
    target,
    announcement,
):
    """Announce explicit choices immediately and resolve implicit choices from the catalog."""
    settings = ApplicationSettings(app=AppSettings(model="saved"))
    interaction = Mock(flush_output_async=AsyncMock())
    if listed is None:
        catalog.get_models_async.side_effect = BackendConnectionError(
            "Catalog unavailable",
            provider="fixture",
            operation="list_models",
        )
    else:
        catalog.get_models_async.return_value = [ModelInfo(id=model) for model in listed]
    worker = Mock(returncode=1, communicate=AsyncMock())

    async def launch(*args, **kwargs):
        """Check that discovery is settled and the startup model is visible before spawning."""
        if override is None:
            catalog.get_models_async.assert_awaited_once_with()
            catalog.close_async.assert_awaited_once_with()
        else:
            catalog.get_models_async.assert_not_awaited()
            catalog.close_async.assert_not_awaited()
        interaction.flush_output_async.assert_awaited_once_with()
        if announcement is None:
            interaction.info.assert_not_called()
        else:
            interaction.info.assert_called_once_with(announcement)
        return worker

    monkeypatch.setattr(assessment.asyncio, "create_subprocess_exec", launch)

    with pytest.raises(RuntimeError, match=r"worker could not complete its report \(status 1\)"):
        asyncio.run(
            run_benchmark_async(
                settings,
                interaction,
                working_directory=tmp_path,
                model=override,
                export=False,
            ),
        )

    request = json.loads(worker.communicate.await_args.args[0])
    assert request["settings"]["app"]["model"] == target
    assert settings.app.model == "saved"


def test_assessment_falls_back_to_backend_default_and_reports_worker_failure(monkeypatch, tmp_path):
    """A missing explicit selection uses the endpoint default and errors remain visible."""
    settings = ApplicationSettings(backend=BackendSettings(default_model="endpoint-default"))
    interaction = Mock(flush_output_async=AsyncMock())
    worker = Mock(returncode=1, communicate=AsyncMock())
    monkeypatch.setattr(
        assessment.asyncio,
        "create_subprocess_exec",
        AsyncMock(return_value=worker),
    )

    with pytest.raises(RuntimeError, match=r"worker could not complete its report \(status 1\)"):
        asyncio.run(
            run_benchmark_async(settings, interaction, working_directory=tmp_path),
        )

    submitted = json.loads(worker.communicate.await_args.args[0])
    assert submitted["settings"]["app"]["model"] == "endpoint-default"
    assert submitted["repeats"] is None
    [partial] = tmp_path.glob("benchmark-*.md")
    assert partial.name.startswith("benchmark-model-unreported-")
    document = partial.read_text(encoding="utf-8")
    assert "## Assessment incomplete" in document
    assert "worker could not complete its report (status 1)." in document
    assert "## Score" not in document
    interaction.info.assert_any_call(f"Partial report saved to {partial}")


@pytest.mark.parametrize(
    ("extension", "export", "link"),
    [
        (".json", True, False),
        (".md", False, False),
        (".md", True, False),
        (".md", True, True),
    ],
)
def test_worker_failure_retains_available_diagnostics_when_export_is_enabled(
    monkeypatch,
    tmp_path,
    extension,
    export,
    link,
):
    """Both formats explain a worker failure using only the applicable local diagnostic."""
    interaction = Mock(flush_output_async=AsyncMock())
    render = Mock()
    monkeypatch.setattr(assessment, "show_report", render)

    async def create(*arguments, **options):
        """Return a worker that stopped after recording one trial diagnostic."""

        async def communicate(payload):
            """Record a partial assessment before the worker exits unsuccessfully."""
            result = Path(options["cwd"]) / "report"
            trial = result / "first-task"
            trial.mkdir(parents=True)
            (trial / "exception.log").write_text("Fixture input was unavailable.", encoding="utf-8")
            diagnostic = result / "worker-error.txt"
            if link:
                outside = tmp_path / "outside.txt"
                outside.write_text("Outside file contents.", encoding="utf-8")
                diagnostic.symlink_to(outside)
            else:
                diagnostic.write_text(
                    "Assessment failed while loading the benchmark suite.\n",
                    encoding="utf-8",
                )

        return Mock(returncode=1, communicate=communicate)

    monkeypatch.setattr(assessment.asyncio, "create_subprocess_exec", create)
    destination = tmp_path / "export" / f"report{extension}"
    settings = ApplicationSettings(
        backend=BackendSettings(base_url="https://user:password@example.test/v1?token=hidden"),
    )

    with pytest.raises(RuntimeError, match="worker could not complete its report"):
        asyncio.run(
            run_benchmark_async(
                settings,
                interaction,
                working_directory=tmp_path,
                output=destination,
                export=export,
            ),
        )

    render.assert_not_called()
    if export:
        contents = destination.read_text(encoding="utf-8")
        if extension == ".json":
            report = json.loads(contents)
            assert report["model"] == settings.backend.default_model
            assert report["endpoint"] == "https://example.test/v1"
            assert report["artifacts"]["first-task/exception.log"] == {
                "content": "Fixture input was unavailable.",
                "encoding": "utf-8",
            }
            assert report["infrastructure_error"]
        else:
            assert "## Assessment incomplete" in contents
            assert "## Score" not in contents and "Fixture input was unavailable." not in contents
            assert "Outside file contents." not in contents
        assert ("Assessment failed while loading the benchmark suite." in contents) is not link
        assert "password" not in contents and "token=hidden" not in contents
        interaction.info.assert_any_call(f"Partial report saved to {destination}")
    else:
        assert not destination.exists()


@pytest.mark.parametrize("choice", ["numbered", "cancel", "directory"])
def test_benchmark_report_respects_collision_choice(monkeypatch, tmp_path, choice):
    """An occupied report is preserved when the user selects a sibling or cancels publication."""
    destination = tmp_path / "assessment.json"
    if choice != "directory":
        destination.write_text("previous report", encoding="utf-8")
    interaction = Mock(flush_output_async=AsyncMock(), prompt_async=AsyncMock(return_value=choice))

    async def worker(root, _request):
        """Record one completed score in the assessment scratch directory."""
        if choice == "directory":
            destination.mkdir()
        source = root / "report"
        source.mkdir()
        (source / "report.json").write_text(
            json.dumps({"critical_passing": 1, "critical_total": 1, "infrastructure_errors": 0}),
        )

    show = Mock()
    monkeypatch.setattr(assessment, "_run_worker_async", worker)
    monkeypatch.setattr(assessment, "show_report", show)

    assessment_run = run_benchmark_async(
        ApplicationSettings(),
        interaction,
        working_directory=tmp_path,
        output=destination,
    )
    if choice == "directory":
        with pytest.raises(ValueError, match="destination must be a file"):
            asyncio.run(assessment_run)
        interaction.prompt_async.assert_not_awaited()
        assert not list(destination.iterdir())
        return
    assert asyncio.run(assessment_run)

    assert destination.read_text() == "previous report"
    assert (tmp_path / "assessment-1.json").is_file() is (choice == "numbered")
    interaction.prompt_async.assert_awaited_once()
    show.assert_called_once()


def test_export_failure_preserves_a_previous_report(monkeypatch, tmp_path):
    """A failed write leaves the existing report intact and removes temporary output."""
    destination = tmp_path / "assessment.json"
    destination.write_text("previous report", encoding="utf-8")
    interaction = Mock(
        flush_output_async=AsyncMock(),
        prompt_async=AsyncMock(return_value="replace"),
    )

    async def create(*arguments, **options):
        """Supply a completed worker report with one unreadable artifact."""
        result = Path(options["cwd"]) / "report"

        async def communicate(payload):
            """Record a summary and its evidence."""
            result.mkdir()
            (result / "report.json").write_text('{"score": 1}', encoding="utf-8")
            (result / "artifact").touch()

        return Mock(returncode=0, communicate=communicate)

    read_bytes = Path.read_bytes

    def read_evidence(path):
        """Simulate a failure after the new report has begun writing."""
        if path.name == "artifact":
            raise OSError("could not read evidence")
        return read_bytes(path)

    monkeypatch.setattr(assessment.asyncio, "create_subprocess_exec", create)
    monkeypatch.setattr(Path, "read_bytes", read_evidence)
    with pytest.raises(OSError, match="could not read evidence"):
        asyncio.run(
            run_benchmark_async(
                ApplicationSettings(),
                interaction,
                working_directory=tmp_path,
                output=destination,
            ),
        )

    assert destination.read_text(encoding="utf-8") == "previous report"
    assert set(tmp_path.iterdir()) == {destination}


def test_assessment_rejects_empty_model(tmp_path, monkeypatch):
    """Invalid options fail before worker launch or output replacement."""
    launch = AsyncMock()
    monkeypatch.setattr(assessment.asyncio, "create_subprocess_exec", launch)

    with pytest.raises(ValueError, match="model identifier"):
        asyncio.run(
            run_benchmark_async(
                ApplicationSettings(),
                Mock(),
                working_directory=tmp_path,
                model="  ",
            ),
        )

    launch.assert_not_awaited()


def test_assessment_rejects_mismatched_format_before_replacing_report(tmp_path, monkeypatch):
    """A format typo cannot replace a report whose extension selects the other format."""
    destination = tmp_path / "report.json"
    destination.write_text("previous report", encoding="utf-8")
    launch = AsyncMock()
    monkeypatch.setattr(assessment.asyncio, "create_subprocess_exec", launch)

    with pytest.raises(ValueError, match=r"extension '\.json' does not match markdown"):
        asyncio.run(
            run_benchmark_async(
                ApplicationSettings(),
                Mock(),
                working_directory=tmp_path,
                output=destination,
                format="markdown",
            ),
        )

    launch.assert_not_awaited()
    assert destination.read_text(encoding="utf-8") == "previous report"


@pytest.mark.parametrize(
    ("error", "returncode"),
    [
        (asyncio.CancelledError(), None),
        (asyncio.CancelledError(), -2),
        (asyncio.CancelledError(), "gone"),
        (OSError("benchmark pipe failed"), None),
    ],
)
def test_assessment_settles_its_worker_after_an_interrupted_transfer(
    monkeypatch,
    error,
    returncode,
    tmp_path,
):
    """Reap the worker after a pipe failure or cancellation, including exit races."""
    interaction = Mock(flush_output_async=AsyncMock())
    stdin = Mock(
        is_closing=Mock(return_value=True),
        wait_closed=AsyncMock(side_effect=BrokenPipeError),
    )
    worker = Mock(
        communicate=AsyncMock(side_effect=error),
        wait=AsyncMock(),
        returncode=None if returncode == "gone" else returncode,
        stdin=stdin,
    )
    if returncode == "gone":
        worker.kill.side_effect = ProcessLookupError
    monkeypatch.setattr(
        assessment.asyncio,
        "create_subprocess_exec",
        AsyncMock(return_value=worker),
    )

    with pytest.raises(type(error)) as raised:
        asyncio.run(
            run_benchmark_async(ApplicationSettings(), interaction, working_directory=tmp_path),
        )

    assert raised.value is error
    assert worker.kill.call_count == (0 if returncode == -2 else 1)
    worker.wait.assert_awaited_once()
    stdin.transport.abort.assert_not_called()
    stdin.wait_closed.assert_awaited_once_with()


@pytest.mark.parametrize("error", [OSError("could not spawn"), asyncio.CancelledError()])
def test_assessment_releases_storage_when_launch_itself_fails(monkeypatch, tmp_path, error):
    """A failed launcher leaves no worker or temporary assessment directory."""
    roots = []

    async def launch(*args, **kwargs):
        """Fail to transfer ownership of a child process."""
        roots.append(kwargs["cwd"])
        raise error

    monkeypatch.setattr(assessment.asyncio, "create_subprocess_exec", launch)
    interaction = Mock(flush_output_async=AsyncMock())

    with pytest.raises(type(error)):
        asyncio.run(
            run_benchmark_async(
                ApplicationSettings(),
                interaction,
                working_directory=tmp_path,
                export=False,
            ),
        )

    [root] = roots
    assert not root.exists()


def test_assessment_cancellation_during_launch_reaps_the_new_worker(monkeypatch, tmp_path):
    """Wait for the worker and its pipe after interruption during launch and pipe closure."""
    roots = []
    stdin = Mock(is_closing=Mock(return_value=False), wait_closed=AsyncMock())
    worker = Mock(communicate=AsyncMock(), wait=AsyncMock(), returncode=None, stdin=stdin)

    async def scenario():
        """Cancel the assessment during process creation and again during pipe closure."""
        spawning = asyncio.Event()
        spawned = asyncio.Event()

        async def wait_closed():
            """Keep the cleanup pending across repeated cancellation of its owner."""
            loop = asyncio.get_running_loop()
            for _ in range(2):
                run.cancel()
                checkpoint = loop.create_future()
                loop.call_soon(checkpoint.set_result, None)
                await checkpoint
                assert roots[0].is_dir() and not run.done()

        async def launch(*args, **kwargs):
            """Pause at the boundary before the child handle reaches its owner."""
            roots.append(kwargs["cwd"])
            spawning.set()
            await spawned.wait()
            return worker

        monkeypatch.setattr(assessment.asyncio, "create_subprocess_exec", launch)
        stdin.wait_closed.side_effect = wait_closed
        interaction = Mock(flush_output_async=AsyncMock())
        run = asyncio.create_task(
            run_benchmark_async(
                ApplicationSettings(),
                interaction,
                working_directory=tmp_path,
                export=False,
            ),
        )
        await spawning.wait()
        run.cancel()
        spawned.set()
        with pytest.raises(asyncio.CancelledError):
            await run

    asyncio.run(scenario())

    worker.communicate.assert_not_awaited()
    worker.kill.assert_called_once()
    worker.wait.assert_awaited_once()
    stdin.transport.abort.assert_called_once_with()
    stdin.wait_closed.assert_awaited_once_with()
    assert not roots[0].exists()


@pytest.mark.parametrize(
    ("cleanup_operations", "primary"),
    [
        (("kill",), OSError("worker pipe failed")),
        (("abort",), OSError("worker pipe failed")),
        (("wait",), OSError("worker pipe failed")),
        (("wait_closed",), OSError("worker pipe failed")),
        (("kill", "abort", "wait", "wait_closed"), OSError("worker pipe failed")),
        (("abort", "wait_closed"), asyncio.CancelledError("internal reason")),
        (("abort", "wait_closed"), KeyboardInterrupt()),
    ],
)
def test_assessment_finishes_worker_cleanup_and_reports_both_failures(
    monkeypatch,
    tmp_path,
    cleanup_operations,
    primary,
):
    """Attempt independent cleanup and retain the original outcome and every cleanup error."""
    interaction = Mock(flush_output_async=AsyncMock())
    stdin = Mock(is_closing=Mock(return_value=False), wait_closed=AsyncMock())
    worker = Mock(
        communicate=AsyncMock(side_effect=primary),
        wait=AsyncMock(),
        stdin=stdin,
        returncode=None,
    )
    operations = {
        "kill": worker.kill,
        "abort": stdin.transport.abort,
        "wait": worker.wait,
        "wait_closed": stdin.wait_closed,
    }
    cleanup_errors = [OSError(f"injected {operation} failure") for operation in cleanup_operations]
    for operation, error in zip(cleanup_operations, cleanup_errors, strict=True):
        operations[operation].side_effect = error
    roots = []

    async def launch(*args, **kwargs):
        """Record where the assessment keeps temporary files until cleanup settles."""
        roots.append(kwargs["cwd"])
        return worker

    monkeypatch.setattr(assessment.asyncio, "create_subprocess_exec", launch)
    destination = tmp_path / "partial.json"
    run = run_benchmark_async(
        ApplicationSettings(),
        interaction,
        working_directory=tmp_path,
        output=destination,
    )

    if isinstance(primary, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt) as raised:
            asyncio.run(run)
        assert raised.value is primary
        details = "\n".join(raised.value.__notes__)
        assert not destination.exists()
    else:
        detail = (
            "Model assessment interrupted."
            if isinstance(primary, asyncio.CancelledError)
            else str(primary)
        )
        with pytest.raises(RuntimeError, match="Benchmark worker cleanup failed") as raised:
            asyncio.run(run)
        details = str(raised.value)
        assert details.startswith(f"{detail}\n")
        assert json.loads(destination.read_text())["infrastructure_error"] == details
        cause = raised.value.__cause__
        assert cause.exceptions == tuple(cleanup_errors)

    positions = [details.index(str(error)) for error in cleanup_errors]
    assert positions == sorted(positions)

    worker.kill.assert_called_once_with()
    stdin.transport.abort.assert_called_once_with()
    worker.wait.assert_awaited_once_with()
    stdin.wait_closed.assert_awaited_once_with()
    assert not roots[0].exists()


@pytest.mark.parametrize(
    ("shutdown", "transfer_error"),
    [(False, None), (True, None), (True, OSError("benchmark pipe failed"))],
)
def test_assessment_repeated_cancellation_keeps_storage_until_worker_exit(
    monkeypatch,
    tmp_path,
    shutdown,
    transfer_error,
):
    """Caller and event-loop cancellation keep the directory owned until the child exits."""
    roots = []

    async def scenario():
        """Interrupt both the transfer and the pending cleanup."""
        transferring = asyncio.Event()
        failed = asyncio.Event()
        reaping = asyncio.Event()
        exited = asyncio.Event()
        reaped = asyncio.Event()

        async def communicate(payload):
            """Pause the transfer until the caller cancels or the pipe fails."""
            transferring.set()
            await failed.wait()
            assert transfer_error is not None
            raise transfer_error

        async def wait():
            """Hold the child open until the test releases cleanup."""
            reaping.set()
            await exited.wait()
            reaped.set()

        async def launch(*args, **kwargs):
            """Transfer a child with independently controlled I/O and exit."""
            roots.append(kwargs["cwd"])
            return Mock(communicate=communicate, wait=wait, returncode=None, stdin=None)

        monkeypatch.setattr(assessment.asyncio, "create_subprocess_exec", launch)
        interaction = Mock(flush_output_async=AsyncMock())
        run = asyncio.create_task(
            run_benchmark_async(
                ApplicationSettings(),
                interaction,
                working_directory=tmp_path,
                export=False,
            ),
        )
        await transferring.wait()
        if transfer_error is None:
            run.cancel()
        else:
            failed.set()
        await reaping.wait()
        run.cancel()
        if shutdown:
            # A second terminal interrupt asks the asyncio runner to cancel all tasks.
            for task in asyncio.all_tasks() - {asyncio.current_task(), run}:
                task.cancel()
        loop = asyncio.get_running_loop()
        checkpoint = loop.create_future()
        loop.call_soon(checkpoint.set_result, None)
        await checkpoint
        storage_retained = roots[0].is_dir() and not run.done()
        exited.set()
        error_type = asyncio.CancelledError if transfer_error is None else type(transfer_error)
        with pytest.raises(error_type):
            await run
        assert storage_retained
        assert reaped.is_set()

    asyncio.run(scenario())

    assert not roots[0].exists()


@pytest.mark.parametrize(
    ("publication_fails", "cleanup_fails"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_assessment_preserves_the_pipe_diagnostic_during_partial_export(
    monkeypatch,
    tmp_path,
    publication_fails,
    cleanup_fails,
):
    """Cancellation preserves the pipe diagnostic and an existing report if publication fails."""
    interaction = Mock(
        flush_output_async=AsyncMock(),
        prompt_async=AsyncMock(return_value="replace"),
    )
    failure = OSError("benchmark pipe failed")
    worker = Mock(
        communicate=AsyncMock(side_effect=failure),
        wait=AsyncMock(),
        returncode=1,
        stdin=None,
    )
    monkeypatch.setattr(
        assessment.asyncio,
        "create_subprocess_exec",
        AsyncMock(return_value=worker),
    )
    target = tmp_path / "partial.json"
    target.write_text("previous report", encoding="utf-8")
    if publication_fails:
        monkeypatch.setattr(
            assessment.os,
            "fsync",
            Mock(side_effect=OSError("could not sync report")),
        )
    if cleanup_fails:

        class FailingDirectoryCleanup(assessment.TemporaryDirectory):
            """Release the real scratch directory before exposing a filesystem error."""

            def cleanup(self):
                """Exercise the error path without leaking a test-owned directory."""
                super().cleanup()
                raise OSError("could not clean scratch directory")

        monkeypatch.setattr(assessment, "TemporaryDirectory", FailingDirectoryCleanup)
        if publication_fails:
            remove = Path.unlink

            def fail_staged_cleanup(path, **kwargs):
                """Report a cleanup error after removing the temporary export."""
                remove(path, **kwargs)
                if path.parent == tmp_path and path.name.startswith(".benchmark-"):
                    raise OSError("could not clean the staged report")

            monkeypatch.setattr(Path, "unlink", fail_staged_cleanup)

    async def scenario():
        """Cancel the caller twice while the requested report is waiting to publish."""
        exporting = asyncio.Event()
        release = asyncio.Event()

        async def export(function, *args):
            """Hold the file publication behind a controlled I/O boundary."""
            exporting.set()
            await release.wait()
            return function(*args)

        monkeypatch.setattr(assessment, "run_in_worker_async", export)
        run = asyncio.create_task(
            run_benchmark_async(
                ApplicationSettings(),
                interaction,
                working_directory=tmp_path,
                output=target,
            ),
        )
        await exporting.wait()
        for _ in range(2):
            run.cancel()
            checkpoint = asyncio.get_running_loop().create_future()
            asyncio.get_running_loop().call_soon(checkpoint.set_result, None)
            await checkpoint
        release.set()
        if publication_fails or cleanup_fails:
            with pytest.raises(RuntimeError, match=str(failure)) as error:
                await run
            diagnostic = str(error.value)
            if publication_fails:
                assert "could not sync report" in diagnostic
            if cleanup_fails:
                assert "could not clean scratch directory" in diagnostic
            if publication_fails and cleanup_fails:
                assert "could not clean the staged report" in diagnostic
        else:
            with pytest.raises(OSError, match=str(failure)) as error:
                await run
            assert error.value is failure

    asyncio.run(scenario())

    document = target.read_text(encoding="utf-8")
    assert set(tmp_path.iterdir()) == {target}
    if publication_fails:
        assert document == "previous report"
        assert all("report saved" not in call.args[0] for call in interaction.info.call_args_list)
    else:
        assert json.loads(document)["infrastructure_error"] == str(failure)
        interaction.info.assert_any_call(f"Partial report saved to {target}")
