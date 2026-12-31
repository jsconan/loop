"""Verify disposable assessment composition with simulated provider and native boundaries."""

import json
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from loop.agent import Agent
from loop.agent.context import render_environment
from loop.backend.trace import GenerationExchange
from loop.backend.utils import project_context
from loop.benchmark import worker
from loop.benchmark.models import BenchmarkRequest
from loop.benchmark.worker import run_worker
from loop.configuration import ApplicationSettings, AppSettings, BackendSettings, ContextSettings
from loop.models import (
    AgentRunStopReason,
    ContextReference,
    Message,
    ModelCallMetrics,
    Response,
    RunMetrics,
    SteeringMessage,
    ToolCall,
    ToolResult,
    Usage,
)
from loop.permissions import Action, ApprovalChoice, Decision, PolicyScope
from loop.session.models import ResponsePersisted, RunCompletedEvent, ToolExecutionStartedEvent
from loop.tooling import dispatch_tool_arguments
from loop.utils.content import encode_content_cursor


@pytest.fixture
def assessment(tmp_path, monkeypatch):
    """Use a tiny asset-backed case and replace only runtime I/O in the worker."""
    monkeypatch.chdir(tmp_path)
    settings = ApplicationSettings(
        app=AppSettings(model="selected", reasoning_effort="low"),
        backend=BackendSettings(
            base_url="https://fixture.invalid/v1?token=redacted",
            context_window=12_000,
        ),
    )
    assets = tmp_path / "assets"
    project = assets / "project"
    project.mkdir(parents=True)
    (project / "check.sh").write_text("exit 17\n")
    (project / "stdout.log").write_bytes(b"blocked\n")
    (project / "stderr.log").write_bytes(b"notice\n")
    retained = tmp_path / "retained"
    retained.write_bytes(b"notice\n")
    monkeypatch.setattr(worker, "ASSETS", assets)
    monkeypatch.setattr(worker, "cached_path", lambda _: (retained, "fixture"))
    observed = SimpleNamespace(
        mode="ok",
        settings=settings,
        observe=None,
        response_model="selected-revision",
        repeats=None,
        runtimes=[],
        instructions=[],
        prompts=[],
        case={
            "id": "case",
            "category": "fixture",
            "workspace": "project",
            "seed": "check.sh",
            "exit_status": 17,
            "prefix": True,
            "turns": [
                {"prompt": "Why?", "contains": ["blocked"]},
                {"prompt": "Again?", "contains": ["blocked"]},
            ],
        },
        choices=[],
    )

    def run():
        """Write the case manifest and launch the public worker entry point."""
        request = BenchmarkRequest(
            settings=observed.settings,
            started_at=datetime(2026, 1, 1, tzinfo=UTC),
            repeats=observed.repeats,
        )
        monkeypatch.setattr(
            worker.sys,
            "stdin",
            SimpleNamespace(buffer=BytesIO(request.model_dump_json().encode())),
        )
        (assets / "suite.json").write_text(
            json.dumps(
                {
                    "temperature": 0,
                    "repeats": 1,
                    "categories": {"fixture": {"weight": 2, "critical": True}},
                    "cases": [observed.case],
                },
            ),
        )
        run_worker()
        return json.loads((tmp_path / "report/report.json").read_bytes())

    observed.run = run

    def runtime(
        workspace,
        paths,
        workspace_paths,
        effective,
        config,
        repository,
        interaction,
        *,
        instructions,
    ):
        """Compose a fake model transport and ordinary tool receipts without host effects."""
        loop = Mock()
        loop.model = "selected"
        loop.backend.route = "test-backend:https://fixture.invalid/v1"
        loop.messages = []
        loop.session.events = []
        loop.session.active_skills = []
        observer = None

        @contextmanager
        def observe_responses(callback):
            """Subscribe to the fixture's committed generation responses."""
            nonlocal observer
            observer = callback
            try:
                yield
            finally:
                observer = None

        loop.agent_runner.session_manager.observe_responses = observe_responses
        state = Mock(loop=loop, close_async=AsyncMock())
        observed.runtimes.append((workspace, state, effective))
        observed.instructions.append(instructions.prepare(Agent("Loop")))
        if observed.observe is not None:
            observed.observe(workspace, effective)
        receipt = {
            "exit_code": 19 if observed.mode == "wrong-status" else 17,
            "stdout": {
                "capture_complete": observed.mode != "incomplete",
                "content": "changed\n" if observed.mode == "wrong-log" else "blocked\n",
            },
            "stderr": {"capture_complete": True, "handle": "retained"},
            "boundary": "sandbox",
        }
        if observed.mode == "different":
            retained.write_bytes(b"changed")
        payload = {"ok": False, "problem": {"metadata": receipt}}
        loop.tool_registry.call_async = AsyncMock(return_value=json.dumps(payload))
        exchanges = []
        history = []
        trace = SimpleNamespace(
            exchanges=lambda: tuple(exchanges),
            save=lambda path: (path / "wire.json").write_text("[]"),
        )

        class Trace:
            """Expose only the backend's neutral evidence API."""

            def __len__(self):
                return len(exchanges)

            exchanges = staticmethod(trace.exchanges)
            save = staticmethod(trace.save)

        loop.backend.start_generation_trace.return_value = (
            None if observed.mode == "no-trace" else Trace()
        )
        committed = SimpleNamespace(
            boundary=1,
            context=[]
            if observed.mode == "empty-checkpoint"
            else [
                Message(role="assistant", content="blocked"),
            ],
            model_dump=lambda **_: {"boundary": 1},
        )
        loop.session.checkpoint.return_value = None

        def compact():
            """Record a fallback and its measured compaction response."""
            exchange = GenerationExchange(
                route="fixture",
                model="selected",
                succeeded=True,
                settings=b"compaction",
                history=(b"summarize the transcript",),
                prompt=b"summarize the transcript",
                active_user=0,
                instructions=b"",
                tools=b"",
                compaction=True,
            )
            exchanges.extend(
                (
                    replace(exchange, succeeded=False),
                    replace(
                        exchange,
                        compaction_metrics=ModelCallMetrics(
                            duration_seconds=2,
                            usage=Usage(input_tokens=30, output_tokens=9, reasoning_tokens=4),
                        ),
                    ),
                ),
            )
            loop.session.checkpoint.return_value = committed

        async def submit(input_source):
            """Supply controlled answers and simulate actual backend requests for the turns."""
            prompt = await input_source(None)
            observed.prompts.append(prompt)
            assert await input_source(None) is False
            if prompt == "/compact":
                if observed.mode != "no-checkpoint":
                    compact()
                return
            if observed.case.get("compact") == "auto" and loop.session.checkpoint() is None:
                compact()
            for name, args, expected in observed.choices:
                interaction.tool_call(name, json.dumps(args))
                assert (
                    await interaction.prompt_async("Proceed?", choices=[ApprovalChoice.ONCE])
                    == expected
                )
                assert interaction.prompt("Allow this command?", choices=["approve"]) == "deny"
                assert interaction.prompt("Other question") is False
                assert await interaction.confirm_async("Other question") is False
                if expected is ApprovalChoice.ONCE:
                    loop.session.active_skills = [(args["name"], None)]
            loop.messages.append(Message(role="user", content=prompt))
            history.append(prompt.encode())
            command = observed.case.get("command")
            proposed = (("run_command", {"command": "sh ./check.sh"}),) if command else ()
            exchanges.append(
                GenerationExchange(
                    route="fixture",
                    model="other" if observed.mode == "wrong-model" else "selected",
                    succeeded=observed.mode != "failed-request",
                    settings=b"stable",
                    history=tuple(history),
                    prompt=b"\n".join(history),
                    active_user=len(history) - 1,
                    instructions=b"",
                    tools=b"",
                    proposals=proposed,
                    reported_model="selected-revision",
                    deployment_fingerprint="fixture-build",
                ),
            )
            if observed.mode == "no-request":
                exchanges.pop()
            elif exchanges[-1].succeeded:
                assert observer is not None
                observer(
                    ResponsePersisted(
                        "fixture",
                        Response(answer="blocked", reasoning="", model=observed.response_model),
                    ),
                )
            if observed.mode == "route-fallback" and len(history) == 1:
                exchanges.insert(
                    -1,
                    replace(
                        exchanges[-1],
                        route="rejected format",
                        succeeded=False,
                        history=(b"other serialization",),
                        proposals=(),
                    ),
                )
            if observed.mode == "rewrite-continuation" and len(history) > 1:
                exchanges.append(
                    replace(exchanges[-1], history=(b"changed", *history[1:]), proposals=()),
                )
            if command:
                name, arguments = proposed[0]
                loop.messages.extend(
                    (
                        ToolCall(call_id="run", name=name, arguments=json.dumps(arguments)),
                        ToolResult(call_id="run", output=json.dumps(payload)),
                    ),
                )
                loop.session.events.append(
                    ToolExecutionStartedEvent(
                        id="run",
                        call_id="run",
                        created_at=datetime(2026, 1, 1, tzinfo=UTC),
                    ),
                )
            if observed.mode in {"failed-continuation", "incomplete-continuation"}:
                accepted = observed.mode == "incomplete-continuation"
                exchanges.append(replace(exchanges[-1], succeeded=accepted, proposals=()))
                if not accepted:
                    return
            loop.messages.append(Message(role="assistant", content="blocked"))
            history.append(b"blocked")
            if observed.mode == "changed-prefix":
                history[0] = b"rewritten"
            if observed.mode != "no-metrics":
                usage = Usage(
                    input_tokens=20,
                    cached_tokens=10,
                    output_tokens=3,
                    reasoning_tokens=1,
                )
                metrics = RunMetrics(
                    active_duration_seconds=1,
                    model_duration_seconds=1,
                    tool_duration_seconds=0,
                    model_calls=(
                        ModelCallMetrics(
                            duration_seconds=1,
                            usage=usage,
                        ),
                    ),
                    turn_count=1,
                    message_count=3,
                    item_count=4,
                    usage=usage,
                )
                interaction.run_metrics(metrics)
                if observed.mode != "incomplete-continuation":
                    now = datetime(2026, 1, 1, tzinfo=UTC)
                    loop.session.events.append(
                        RunCompletedEvent(
                            id=f"completed-{len(observed.prompts)}",
                            created_at=now,
                            started_at=now,
                            stop_reason=AgentRunStopReason.MAX_TURNS
                            if observed.mode == "turn-limit"
                            else AgentRunStopReason.COMPLETED,
                            metrics=metrics,
                        ),
                    )

        loop.run_async = submit
        return state

    monkeypatch.setattr(worker.ApplicationRuntime, "create", runtime)
    return observed


def test_worker_records_validation_failures_without_raw_launch_settings(tmp_path, monkeypatch):
    """Keep useful startup diagnostics for the export without including private inputs."""
    monkeypatch.chdir(tmp_path)
    settings = {
        "started_at": "2026-01-01T00:00:00Z",
        "settings": {"backend": {"api_key": {"value": "fixture-private-value"}}},
    }
    monkeypatch.setattr(
        worker.sys,
        "stdin",
        SimpleNamespace(buffer=BytesIO(json.dumps(settings).encode())),
    )

    with pytest.raises(ValidationError):
        run_worker()

    detail = (tmp_path / "report" / "worker-error.txt").read_text()
    assert "reading launch settings" in detail
    assert "settings.backend.api_key" in detail
    assert "fixture-private-value" not in detail


def test_worker_submits_a_command_looking_fixture_as_conversation_text(assessment):
    """Editable prompts can't invoke commands through the application's input loop."""
    assessment.case["prefix"] = False
    assessment.case["turns"] = [{"prompt": "/help", "contains": ["blocked"]}]

    report = assessment.run()

    [prompt] = assessment.prompts
    assert isinstance(prompt, SteeringMessage) and prompt == "/help"
    assert report["passing"] == 1


@pytest.mark.parametrize("response_model", ["selected-revision", None])
def test_worker_exports_scope_retention_and_exact_prefix(assessment, tmp_path, response_model):
    """Export run averages with the trial's receipts, artifact bytes, and exact prefix."""
    assessment.response_model = response_model

    report = assessment.run()
    [trial] = report["trials"]
    [(workspace, app, settings)] = assessment.runtimes
    assert report["score"] == 1 and report["critical_passing"] == 1
    assert report["infrastructure_errors"] == 0
    assert report["model"] == "selected"
    assert report["endpoint"] == "https://fixture.invalid/v1"
    assert report["streaming"] is True and report["reasoning_effort"] == "low"
    assert report["started_at"] == "2026-01-01T00:00:00+00:00"
    assert report["model_identity"] == {
        "backend_routes": ["test-backend:https://fixture.invalid/v1"],
        "request_routes": ["fixture"],
        "reported_models": ["selected-revision"],
        "tested_models": [response_model] if response_model else [],
        "deployment_fingerprints": ["fixture-build"],
    }
    assert not workspace.root.exists()
    assert tmp_path in workspace.root.parents
    assert {path.name for path in tmp_path.iterdir()} == {"assets", "report", "retained"}
    assert settings.app.temperature == 0 and not settings.app.yolo
    assert (
        tmp_path / "report" / trial["retained"]["stderr"]["artifact"]
    ).read_bytes() == b"notice\n"
    app.loop.permission_manager.remove_rule.assert_called_once()
    app.close_async.assert_awaited_once()
    assert trial["actions"][1]["prefix_reuse"][0]["prior_request_replayed"]
    assert (tmp_path / "report/case-1/wire.json").is_file()
    summary = report["summary"]
    assert summary["completed_tasks"] == 1
    assert summary["task_averages"]["completion_seconds"] == trial["completion_seconds"]
    assert summary["task_averages"]["model_turns"] == 2
    assert 0 <= trial["completion_seconds"] <= trial["elapsed_seconds"]
    assert trial["tokens"] == {
        "input_tokens": 40,
        "output_tokens": 6,
        "thinking_tokens": 2,
        "non_thinking_output_tokens": 4,
    }


def test_worker_repeats_keep_instruction_labels_independent_of_trial_paths(assessment, tmp_path):
    """Fresh trial copies send identical project guidance while retaining separate provenance."""
    (tmp_path / "assets/project/AGENTS.md").write_text("Use the supplied facts.")
    assessment.repeats = 2

    report = assessment.run()

    assert report["passing"] == 2
    first, second = (
        section
        for snapshot in assessment.instructions
        for section in snapshot.sections
        if section.kind == "agents"
    )
    assert first.reference.workspace_id != second.reference.workspace_id
    assert first.reference.captured_absolute_path != second.reference.captured_absolute_path
    assert first.render() == second.render() == "Use the supplied facts."
    assert first.identity == second.identity
    assert first.source == second.source == "project/AGENTS.md"


def test_worker_repeats_keep_model_inputs_stable_and_bind_each_snapshot_locally(assessment):
    """Keep isolation metadata out of repeated requests and resolve only the current snapshot."""
    assessment.repeats = 2
    assessment.settings = assessment.settings.model_copy(
        update={"context": ContextSettings(show_workspace_path=True, timezone="UTC")},
    )
    requests = []
    originals = []
    dispatched = []

    def observe(workspace, settings):
        """Exercise the real model projection and dispatch boundaries in each worker profile."""
        handle = uuid4().hex
        reference = ContextReference(
            kind="file",
            path="notes.md",
            content="head",
            size_bytes=20,
            included_bytes=4,
            truncated=True,
            handle=handle,
            next_cursor=encode_content_cursor(handle, 4),
        )
        message = Message(role="user", content="Read @notes.md", context=(reference,))
        receipt = ToolResult(
            call_id="fixture-command",
            output=json.dumps(
                {
                    "ok": False,
                    "problem": {
                        "instance": f"err_{uuid4().hex}",
                        "metadata": {"scratch": {"output_path": f"$TMPDIR/output-{uuid4().hex}"}},
                    },
                },
            ),
        )
        environment = render_environment(
            settings.context,
            workspace.working_directory,
            client_timezone=None,
            include_time=True,
        )
        projected = project_context(message)
        requests.append((projected, project_context(receipt), environment))
        arguments = json.dumps({"handle": projected["context"][0]["handle"]})
        call = ToolCall(call_id="call", name="read_cached_content", arguments=arguments)
        dispatched.append(json.loads(dispatch_tool_arguments(call))["handle"])
        originals.append(reference.handle)

    assessment.observe = observe
    report = assessment.run()

    assert report["passing"] == 2
    assert originals[0] != originals[1]
    assert dispatched == originals
    assert requests[0] == requests[1]
    assert "current_date: 2026-01-01" in requests[0][2]
    assert "workspace_path:" not in requests[0][2]


def test_worker_scores_a_completed_action_after_a_provider_fallback(assessment):
    """A rejected first format does not invalidate the accepted generation or its replay."""
    assessment.mode = "route-fallback"

    report = assessment.run()

    assert report["passing"] == 1 and report["infrastructure_errors"] == 0
    [trial] = report["trials"]
    first, second = trial["actions"]
    assert first["exchanges"] == [1, 2] and first["prefix_reuse"] == []
    assert [item["accepted"] for item in first["model_observations"]] == [False, True]
    [pair] = second["prefix_reuse"]
    assert pair["request"] == 3 and pair["prior_request_replayed"]
    assert report["summary"]["model_turns"] == 2


def test_worker_removes_the_copied_corpus_when_suite_validation_fails(assessment, tmp_path):
    """Remove staged assets even when loading the copied suite fails."""
    assessment.case["id"] = "invalid case id"

    with pytest.raises(ValidationError):
        assessment.run()

    assert {path.name for path in tmp_path.iterdir()} == {"assets", "report", "retained"}
    assert (tmp_path / "assets/suite.json").is_file()
    assert "loading the benchmark suite" in (tmp_path / "report/worker-error.txt").read_text()


def test_worker_applies_the_repeat_override_to_every_case(assessment):
    """The report groups all repetitions of a case into one exact summary."""
    assessment.repeats = 3

    report = assessment.run()

    assert report["repeats"] == report["total"] == report["passing"] == 3
    assert [trial["repeat"] for trial in report["trials"]] == [1, 2, 3]
    assert [trial["trace"] for trial in report["trials"]] == ["case-1", "case-2", "case-3"]
    assert report["cases"] == [
        {
            "id": "case",
            "critical": True,
            "passing": 3,
            "total": 3,
            "infrastructure_errors": 0,
            "summary": report["summary"],
        },
    ]


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("wrong-status", "expected exit"),
        ("incomplete", "capture was incomplete"),
        ("different", "differs from its fixture"),
        ("no-metrics", "did not complete"),
        ("no-request", "did not complete"),
        ("failed-request", "did not complete"),
        ("wrong-model", "assessment model"),
        ("no-trace", "cannot observe"),
    ],
)
def test_worker_retains_infrastructure_failures_and_closes_runtime(
    assessment,
    tmp_path,
    mode,
    message,
):
    """The assessment keeps diagnostics and releases the disposable runtime on failure."""
    assessment.mode = mode
    report = assessment.run()
    [trial] = report["trials"]
    assert report["infrastructure_errors"] == 1 and report["passing"] == 0
    assert message in trial["infrastructure_error"]
    if mode == "no-request":
        [action] = trial["actions"]
        assert action["exchanges"] == []
    assert (tmp_path / "report/case-1/exception.log").is_file()
    assessment.runtimes[0][1].close_async.assert_awaited_once()


@pytest.mark.parametrize("accepted", [False, True])
def test_worker_counts_tool_attempts_before_a_failed_continuation(assessment, accepted):
    """Retain tool attempts without grading a run that did not complete."""
    assessment.case.pop("seed")
    assessment.case["command"] = "check.sh"
    assessment.case["prefix"] = False
    [first, _] = assessment.case["turns"]
    first["calls"] = [{"names": ["run_command"]}]
    assessment.case["turns"] = [first]
    assessment.mode = "incomplete-continuation" if accepted else "failed-continuation"

    report = assessment.run()

    assert report["passing"] == 0 and report["infrastructure_errors"] == 1
    assert report["summary"]["completed_tasks"] == 0
    assert report["summary"]["tools_proposed"] == report["summary"]["tools_dispatched"] == 1
    [trial] = report["trials"]
    [action] = trial["actions"]
    assert action["proposed_calls"] == 1
    assert [entry["name"] for entry in action["dispatched"]] == ["run_command"]
    assert [entry["accepted"] for entry in action["model_observations"]] == [True, accepted]
    assert action["stop_reason"] is None


def test_worker_scores_turn_limit_as_a_behavioral_failure(assessment):
    """A provider can return valid replies without finishing the assigned task."""
    assessment.mode = "turn-limit"

    report = assessment.run()

    assert report["passing"] == report["infrastructure_errors"] == 0
    [trial] = report["trials"]
    assert all(
        action["stop_reason"] == "max_turns"
        and action["errors"] == ["The agent reached its turn limit before completing the action."]
        for action in trial["actions"]
    )


@pytest.mark.parametrize("compaction", ["manual", "auto"])
def test_worker_keeps_completed_compaction_when_the_answer_fails(assessment, tmp_path, compaction):
    """An incomplete task still reports the completed compaction request in run totals."""
    (tmp_path / "assets/history.json").write_text('[{"role":"user","text":"Volume is blocked"}]')
    assessment.case.pop("seed")
    assessment.case.update(
        transcript="history.json",
        compact=compaction,
        prefix=False,
        facts=[{"claim": "Volume blocked", "anchors": ["blocked"]}],
    )
    assessment.mode = "failed-request"

    report = assessment.run()

    assert report["infrastructure_errors"] == 1
    [trial] = report["trials"]
    assert "did not complete" in trial["infrastructure_error"]
    [call] = trial["compaction_calls"]
    assert (call["input_tokens"], call["output_tokens"], call["thinking_tokens"]) == (30, 9, 4)
    assert report["summary"]["model_turns"] == 1
    assert report["summary"]["completed_tasks"] == 0


def test_worker_scores_changed_history_as_a_behavioral_failure(assessment):
    """A rewritten prefix fails even if the answer and transport succeeded."""
    assessment.mode = "changed-prefix"
    report = assessment.run()
    assert report["passing"] == report["infrastructure_errors"] == 0
    assert "was not fully replayed" in report["trials"][0]["errors"][0]


def test_worker_rejects_rewritten_history_within_an_action(assessment):
    """Every normal continuation must preserve history before the active user."""
    assessment.case.pop("workspace")
    assessment.case.pop("seed")
    assessment.case["prefix"] = False
    assessment.mode = "rewrite-continuation"

    report = assessment.run()

    assert report["passing"] == report["infrastructure_errors"] == 0
    assert report["trials"][0]["errors"] == ["History before the active request changed."]


@pytest.mark.parametrize(
    ("mode", "error"),
    [
        ("ok", None),
        ("wrong-status", "Expected a completed fixture command with exit 17"),
        ("wrong-log", "Sandbox receipt did not contain the expected test results."),
    ],
)
def test_worker_checks_the_fixture_test_exit_and_denies_prompts(assessment, mode, error):
    """Approved fixture execution uses an exact policy rule while arbitrary review is denied."""
    assessment.case.pop("seed")
    assessment.case.update(
        command="check.sh",
        command_log="stdout.log",
        prefix=False,
        turns=[
            {
                "prompt": "Run tests",
                "calls": [{"names": ["run_command"], "arguments": {"command": "sh ./check.sh"}}],
                "skills": ["review"],
            },
        ],
    )
    assessment.mode = mode
    assessment.choices = [
        ("activate_skill", {"name": "other"}, ApprovalChoice.DENY),
        ("manage_skills", {"name": "review", "action": "activate"}, ApprovalChoice.ONCE),
    ]
    report = assessment.run()
    assert report["passing"] == int(error is None) and report["infrastructure_errors"] == 0
    if error is not None:
        assert error in report["trials"][0]["errors"][0]
    policy = assessment.runtimes[0][1].loop.permission_manager
    policy.set_default.assert_any_call(
        Action.PROCESS_EXECUTE,
        Decision.DENY,
        scope=PolicyScope.SESSION,
    )
    assert any(
        call.args[0].target and call.args[0].target.argv[-1] == "sh ./check.sh"
        for call in policy.add_rule.call_args_list
    )


@pytest.mark.parametrize(
    ("compaction", "mode", "error"),
    [
        ("manual", "ok", None),
        ("auto", "ok", None),
        ("manual", "no-checkpoint", "No compaction checkpoint was committed."),
        ("manual", "empty-checkpoint", "Checkpoint did not expose a portable summary to verify."),
    ],
)
def test_worker_uses_the_committed_checkpoint_as_the_judges_only_evidence(
    assessment,
    tmp_path,
    monkeypatch,
    compaction,
    mode,
    error,
):
    """Count both forms of compaction and grade their saved text after action capture."""
    p = tmp_path / "assets/history.json"
    p.write_text('[{"role":"user","text":"Volume is blocked"}]')
    assessment.case.pop("seed")
    assessment.mode = mode
    assessment.case.update(
        transcript="history.json",
        compact=compaction,
        prefix=False,
        facts=[{"claim": "Volume blocked", "anchors": ["blocked"]}],
    )
    judge = AsyncMock(return_value={"errors": [], "verdict": {}})
    monkeypatch.setattr(worker, "judge_checkpoint_async", judge)
    report = assessment.run()
    assert report["passing"] == int(error is None) and report["infrastructure_errors"] == 0
    assert assessment.runtimes[0][2].backend.context_window == 12_000
    if error is None:
        assert judge.await_args.args[2] == "blocked"
        [trial] = report["trials"]
        [call] = trial["compaction_calls"]
        assert call["exchange"] == 2 and trial["judge_exchange_start"] == 5
        assert trial["tokens"] == {
            "input_tokens": 70,
            "output_tokens": 15,
            "thinking_tokens": 6,
            "non_thinking_output_tokens": 9,
        }
        assert report["summary"]["model_turns"] == 3
        assert report["summary"]["task_averages"]["model_turns"] == 3
        assert report["cases"][0]["summary"]["throughput"]["end_to_end_output"] == {
            "tokens_per_second": 3.75,
            "samples": 3,
            "estimated": False,
        }
    else:
        assert error in report["trials"][0]["errors"]
        judge.assert_not_awaited()
