"""Exercise ordinary Loop turns against isolated, inspectable workspaces."""

import asyncio
import json
import shutil
import sys
import traceback
from collections.abc import Callable
from contextlib import suppress
from dataclasses import replace
from glob import escape
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from prompt_toolkit import PromptSession
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from .. import constants
from ..application import ApplicationPaths, ApplicationRuntime
from ..backend.trace import GenerationExchange, GenerationTrace
from ..configuration import ApplicationSettings, ConfigurationManager
from ..errors import safe_error_detail
from ..instructions import InstructionsManager, SkillManager
from ..interaction import ConsoleInteraction
from ..loop import Loop
from ..models import AgentRunStopReason, Message, RunMetrics, SteeringMessage, ToolCall, ToolResult
from ..permissions import (
    Action,
    ApprovalChoice,
    Decision,
    PermissionRule,
    PolicyScope,
    ProcessBoundary,
    ProcessTarget,
)
from ..session.models import ResponsePersisted, RunCompletedEvent, ToolExecutionStartedEvent
from ..tooling import dispatch_tool_arguments
from ..utils.content import cached_path
from ..utils.trial import TRIAL_INPUTS, TrialInputs
from ..workspace import Workspace, WorkspaceRepository
from .corpus import ASSETS, Case, Suite, asset_path, check_turn, load_suite, read_transcript
from .judge import judge_checkpoint_async
from .metrics import (
    prefix_pairs,
    summarize_assessment,
    summarize_cases,
    summarize_metrics,
    summarize_model_call,
    task_token_counts,
)
from .models import BenchmarkRequest

_MAX_OUTPUT_TOKENS = 2048
_AUTO_CONTEXT_TOKENS = 18_000
_CACHE_CONDITIONS = "Fresh Loop profile and session per trial. Provider cache state is inherited."


class _Interaction(ConsoleInteraction):
    """Capture run metrics and refuse approvals outside the case's skill scope."""

    def __init__(self, *, console: Console, session: PromptSession, case: Case) -> None:
        super().__init__(console=console, session=session, choices_session=session)
        self.skills = {name for turn in case.turns for name in turn.skills}
        self.call: tuple[str, dict] = ("", {})
        self.metrics: RunMetrics | None = None

    def tool_call(self, name, arguments):
        """Track the tool arguments shown at the regular approval boundary."""
        self.call = (name, json.loads(arguments))
        super().tool_call(name, arguments)

    def run_metrics(self, metrics: RunMetrics) -> None:
        """Capture the normal action metrics for the report."""
        self.metrics = metrics

    def _approve(self, message, choices):
        """Limit automated replies to activation of a skill expected in this case."""
        name, args = self.call
        if choices and "approve" in choices:
            return "deny"
        if choices and ApprovalChoice.ONCE in choices and message == "Proceed?":
            if args.get("name") in self.skills and (
                name == "activate_skill"
                or name == "manage_skills"
                and args.get("action") == "activate"
            ):
                return ApprovalChoice.ONCE
            return ApprovalChoice.DENY
        return False

    def prompt(self, message=None, *, choices=None, **options):
        """Apply the fixture approval policy to synchronous prompts."""
        return self._approve(message, choices)

    async def prompt_async(self, message=None, *, choices=None, **options):
        """Apply the same policy to asynchronous prompts."""
        return self._approve(message, choices)

    async def confirm_async(self, message, *, default=False):
        """Decline optional application actions."""
        return False


def _archive(directory: Path, data: bytes) -> dict:
    """Store fixture bytes once, outside the agent's disposable workspace."""
    digest = sha256(data).hexdigest()
    name = f"blobs/{digest}"
    path = directory.parent / name
    if not path.exists():
        path.write_bytes(data)
    return {"bytes": len(data), "sha256": digest, "artifact": name}


def _write_json(path: Path, data: dict) -> None:
    """Write a structured assessment record."""
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


async def _submit_async(loop: Loop, prompt: str) -> None:
    """Send one user input through the normal mention, command and generation paths."""
    pending = iter((prompt, False))

    async def input_source_async(_completion):
        """Supply the action and terminate its prompt loop."""
        return next(pending)

    await loop.run_async(input_source=input_source_async)


def _restrict(loop: Loop, project: Path, *, script: str | None) -> str | None:
    """Authorize only the exact sandboxed fixture process and prohibit project writes."""
    manager = loop.permission_manager
    manager.set_default(Action.PROCESS_EXECUTE, Decision.DENY, scope=PolicyScope.SESSION)
    for action in (Action.FILESYSTEM_CREATE, Action.FILESYSTEM_REPLACE, Action.FILESYSTEM_DELETE):
        manager.add_rule(
            PermissionRule(
                decision=Decision.DENY,
                action=action,
                resource=f"{escape(str(project))}/*",
            ),
            scope=PolicyScope.SESSION,
        )
    manager.set_default(Action.NETWORK_REQUEST, Decision.DENY, scope=PolicyScope.SESSION)
    manager.update_limit_values("network_origins", "*", add=False, scope=PolicyScope.SESSION)
    manager.set_limit("deny_local_networks", True, scope=PolicyScope.SESSION)
    if script is None:
        return None
    rule = PermissionRule(
        decision=Decision.ALLOW,
        tool="run_command",
        tool_exact=True,
        action=Action.PROCESS_EXECUTE,
        target=ProcessTarget.shell(
            f"sh ./{script}",
            cwd=str(project),
            boundary=ProcessBoundary.SANDBOXED,
        ),
    )
    manager.add_rule(rule, scope=PolicyScope.SESSION)
    return rule.id


async def _seed_async(loop: Loop, interaction: _Interaction, project: Path, case: Case) -> dict:
    """Capture native output through the ordinary registry and retain its result in history."""
    manager = loop.agent_runner.session_manager
    manager.add_user_message("Here is the recorded command and its output.")
    seed_id = "fixture-command"
    args = {"command": f"sh ./{case.seed}", "write_roots": [], "wait_seconds": 10}
    arguments = json.dumps(args)
    manager.add_message(ToolCall(call_id=seed_id, name="run_command", arguments=arguments))
    result = await loop.tool_registry.call_async(
        "run_command",
        arguments,
        call_id=seed_id,
        interaction=interaction,
        instructions_manager=loop.instructions_manager,
        permission_manager=loop.permission_manager,
        execution_started=lambda: manager.record_tool_execution_started_async(seed_id),
    )
    payload = json.loads(result)
    manager.add_tool_call(seed_id, result, str(project), (), succeeded=payload["ok"])
    return payload


def _command_details(payload: dict) -> dict:
    """Read the execution evidence from the tool's success or problem response."""
    return (
        payload["result"] if payload.get("ok") else payload.get("problem", {}).get("metadata", {})
    )


def _check_fixture_command(project: Path, case: Case, report: dict) -> None:
    """Grade the single fixture invocation from its execution receipt and golden output."""
    receipts = []
    for action in report["actions"]:
        calls = {call["call_id"] for call in action["dispatched"] if call["name"] == "run_command"}
        receipts.extend(
            _command_details(json.loads(item["output"]))
            for item in action["tool_results"]
            if item["call_id"] in calls
        )
    status = [receipt.get("exit_code") for receipt in receipts]
    if status != [case.exit_status]:
        report["errors"].append(
            f"Expected a completed fixture command with exit {case.exit_status}, got {status}.",
        )
    elif case.command_log and (
        receipts[0].get("boundary") != "sandbox"
        or receipts[0].get("stdout", {}).get("content", "").encode()
        != asset_path(project, case.command_log).read_bytes()
    ):
        report["errors"].append("Sandbox receipt did not contain the expected test results.")


def _record_seed(directory: Path, project: Path, payload: dict, status: int) -> dict:
    """Validate the seed status and archive exactly the bytes available to retrieval."""
    details = _command_details(payload)
    if details.get("exit_code") != status:
        raise ValueError(f"Fixture expected exit {status}, got {details.get('exit_code')}.")
    retained = {}
    for name in ("stdout", "stderr"):
        stream = details[name]
        if not stream["capture_complete"]:
            raise ValueError(f"Fixture capture was incomplete for {name}.")
        source = cached_path(stream["handle"]) if "handle" in stream else None
        data = source[0].read_bytes() if source else stream["content"].encode()
        fixture = project / f"{name}.log"
        if fixture.is_file() and fixture.read_bytes() != data:
            raise ValueError(f"Retained {name} differs from its fixture bytes.")
        retained[name] = _archive(directory, data)
    return retained


def _compaction_calls(exchanges: tuple[GenerationExchange, ...], start: int = 0) -> list[dict]:
    """Summarize compaction receipts observed within the submitted action."""
    return [
        {
            "exchange": index,
            **summarize_model_call(call),
            "model_call_metrics": call.model_dump(mode="json"),
        }
        for index, exchange in enumerate(exchanges, start=start + 1)
        if (call := exchange.compaction_metrics) is not None
    ]


async def _action_async(
    loop: Loop,
    interaction: _Interaction,
    trace: GenerationTrace,
    prompt: str,
    *,
    compaction_calls: list[dict],
    previous_start: int,
    start: int,
) -> tuple[dict, str | None]:
    """Capture turn evidence and any failure that prevents grading it."""
    begin_item, begin_event = len(loop.messages), len(loop.session.events)
    previous_action = (interaction.metrics, previous_start)
    interaction.metrics = None
    started = perf_counter()
    await _submit_async(loop, SteeringMessage(prompt))
    elapsed = perf_counter() - started
    items = loop.messages[begin_item:]
    events = loop.session.events[begin_event:]
    stop_reason = next(
        (event.stop_reason for event in reversed(events) if isinstance(event, RunCompletedEvent)),
        None,
    )
    calls = {item.call_id: item for item in items if isinstance(item, ToolCall)}
    exchanges = trace.exchanges()
    observed = exchanges[start:]
    compaction_calls.extend(_compaction_calls(observed, start))
    generations = [exchange for exchange in observed if not exchange.compaction]
    metrics = interaction.metrics if any(exchange.succeeded for exchange in generations) else None
    failure = None
    if (
        metrics is None
        or not generations[-1].succeeded
        or stop_reason not in (AgentRunStopReason.COMPLETED, AgentRunStopReason.MAX_TURNS)
    ):
        failure = "The provider or Loop action did not complete successfully."
    elif any(item.model != loop.model for item in observed):
        failure = "The provider request did not use the assessment model."
        metrics = None
    action = {
        "prompt": prompt,
        "stop_reason": stop_reason,
        "exchanges": [start + 1, len(exchanges)] if observed else [],
        "model_observations": [
            {
                "request_route": exchange.route,
                "accepted": exchange.succeeded,
                "reported_model": exchange.reported_model,
                "deployment_fingerprint": exchange.deployment_fingerprint,
            }
            for exchange in observed
        ],
        "elapsed_seconds": elapsed,
        "answer": "\n".join(
            str(item.content)
            for item in items
            if isinstance(item, Message) and item.role == "assistant"
        ),
        "proposals": [exchange.proposals for exchange in observed],
        "proposed_calls": sum(len(exchange.proposals) for exchange in observed),
        "dispatched": [
            {
                **call.model_dump(mode="json", exclude={"retained_output_target"}),
                "arguments": dispatch_tool_arguments(call),
            }
            for event in events
            if isinstance(event, ToolExecutionStartedEvent)
            and (call := calls.get(event.call_id)) is not None
        ],
        "active_skills": [name for name, *_ in loop.session.active_skills],
        "tool_results": [
            item.model_dump(mode="json") for item in items if isinstance(item, ToolResult)
        ],
        "metrics": summarize_metrics(metrics),
        "prefix_reuse": prefix_pairs(
            exchanges,
            metrics,
            start,
            previous_action=previous_action,
        ),
        "errors": ["The agent reached its turn limit before completing the action."]
        if stop_reason is AgentRunStopReason.MAX_TURNS
        else [],
    }
    return action, failure


def _trial_settings(settings: ApplicationSettings, suite: Suite, case: Case) -> ApplicationSettings:
    """Apply stable evaluation settings and a realistic automatic compaction threshold."""
    return settings.model_copy(
        update={
            "app": settings.app.model_copy(
                update={
                    "temperature": suite.temperature,
                    "startup_diagnostics": False,
                    "max_agent_turns": 6,
                    "yolo": False,
                    "allow_direct_host_execution": False,
                    "prompt_on_recoverable_error": False,
                },
            ),
            "backend": settings.backend.model_copy(
                update={
                    "max_retries": 0,
                    "max_output_tokens": min(
                        settings.backend.max_output_tokens or _MAX_OUTPUT_TOKENS,
                        _MAX_OUTPUT_TOKENS,
                    ),
                    "context_window": min(
                        settings.backend.context_window or _AUTO_CONTEXT_TOKENS,
                        _AUTO_CONTEXT_TOKENS,
                    )
                    if case.compact == "auto"
                    else settings.backend.context_window,
                },
            ),
        },
    )


async def _verify_compaction_async(loop: Loop, case: Case, report: dict) -> None:
    """Require a recorded checkpoint and grade the exact committed portable text."""
    checkpoint = loop.session.checkpoint()
    if checkpoint is None or not checkpoint.boundary:
        report["errors"].append("No compaction checkpoint was committed.")
        return
    report["checkpoint"] = checkpoint.model_dump(mode="json")
    text = "\n".join(str(item.content) for item in checkpoint.context if isinstance(item, Message))
    if not text:
        report["errors"].append("Checkpoint did not expose a portable summary to verify.")
        return
    judge = await judge_checkpoint_async(loop.backend, loop.model, text, case.facts)
    report["judge"] = judge
    report["errors"].extend(judge["errors"])


async def _trial_async(
    directory: Path,
    assets: Path,
    suite: Suite,
    case: Case,
    selected: ApplicationSettings,
    report: dict,
    observe_response: Callable[[ResponsePersisted], None],
) -> None:
    """Run each case in a fresh application profile and retain observations on every exit."""
    trace = None
    interaction_log = StringIO()
    try:
        # The parent can remove this workspace even if it has to kill the worker.
        with TemporaryDirectory(prefix="trial-", dir=assets.parent) as temp:
            root = Path(temp).resolve()
            project = root / "workspace" / "project"
            project.parent.mkdir()
            label_root = None
            if case.workspace:
                fixture = asset_path(assets, case.workspace)
                shutil.copytree(fixture, project)
                label_root = fixture.relative_to(assets)
            else:
                project.mkdir()
            report["sources"] = {
                str(path.relative_to(project)): _archive(directory, path.read_bytes())
                for path in sorted(project.rglob("*"))
                if path.is_file()
            }
            paths = ApplicationPaths(root / "config", root / "data", root / "state")
            repository = WorkspaceRepository(paths.workspace_catalog)
            workspace = repository.initialize(Workspace(project, project))
            workspace_paths = replace(
                paths.for_workspace(workspace.id, project),
                scratch_roots=(paths.data_root / "scratch",),
            )
            config = ConfigurationManager(paths.user_configuration, workspace_paths.configuration)
            config.load({})
            instructions = InstructionsManager.discover(
                project,
                skill_manager=SkillManager.discover(
                    project,
                    [project / constants.DEFAULT_SKILLS_DIRECTORY],
                ),
                workspace_id=workspace.id,
                workspace_root=project,
                workspace_label_root=label_root,
            )
            with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
                interaction = _Interaction(
                    console=Console(file=interaction_log, width=120),
                    session=PromptSession(input=pipe, output=DummyOutput()),
                    case=case,
                )
                runtime = ApplicationRuntime.create(
                    workspace,
                    paths,
                    workspace_paths,
                    _trial_settings(selected, suite, case),
                    config,
                    repository,
                    interaction,
                    instructions=instructions,
                )
                try:
                    loop = runtime.loop
                    report["backend_route"] = loop.backend.route
                    trace = loop.backend.start_generation_trace()
                    if trace is None:
                        raise RuntimeError(
                            "The configured backend cannot observe its generation requests.",
                        )
                    manager = loop.agent_runner.session_manager
                    manager.rename_session("Model assessment")
                    grant = _restrict(loop, project, script=case.seed or case.command)
                    if case.seed:
                        payload = await _seed_async(loop, interaction, project, case)
                        loop.permission_manager.remove_rule(grant, scope=PolicyScope.SESSION)
                        report["execution"] = payload
                        report["retained"] = _record_seed(
                            directory,
                            project,
                            payload,
                            case.exit_status,
                        )
                    if case.transcript:
                        history = read_transcript(assets, case.transcript)
                        report["transcript"] = _archive(directory, json.dumps(history).encode())
                        manager.add_messages(
                            Message(role=role, content=content) for role, content in history
                        )
                    task_started = perf_counter()
                    compaction_calls = report["compaction_calls"]
                    if case.compact == "manual":
                        await _submit_async(loop, "/compact")
                        compaction_calls.extend(_compaction_calls(trace.exchanges()))
                        if loop.session.checkpoint() is None:
                            report["errors"].append(
                                "The explicit compaction command did not commit a checkpoint.",
                            )
                    previous_start = len(trace)
                    for turn in case.turns:
                        start = len(trace)
                        with manager.observe_responses(observe_response):
                            action, failure = await _action_async(
                                loop,
                                interaction,
                                trace,
                                turn.prompt,
                                compaction_calls=compaction_calls,
                                previous_start=previous_start,
                                start=start,
                            )
                        previous_start = start
                        report["actions"].append(action)
                        if failure:
                            raise RuntimeError(failure)
                        action["errors"].extend(check_turn(turn, action))
                    report["completion_seconds"] = perf_counter() - task_started
                    if case.command:
                        _check_fixture_command(project, case, report)
                    pairs = [p for action in report["actions"] for p in action["prefix_reuse"]]
                    if not case.compact:
                        if any(
                            p["within_action"]
                            and p["history_before_active_user_identical"] is not True
                            for p in pairs
                        ):
                            report["errors"].append("History before the active request changed.")
                        elif (case.prefix and not pairs) or any(
                            not p["prior_request_replayed"] for p in pairs
                        ):
                            report["errors"].append(
                                "The previous provider prompt was not fully replayed.",
                            )
                    if case.compact:
                        report["judge_exchange_start"] = len(trace) + 1
                        await _verify_compaction_async(loop, case, report)
                finally:
                    await runtime.close_async()
    finally:
        if trace is not None:
            trace.save(directory)
        (directory / "interaction.log").write_text(interaction_log.getvalue(), encoding="utf-8")


def _model_identity(trials: list[dict]) -> dict:
    """Collect service identities seen during the measured model actions."""
    observations = [
        observed
        for trial in trials
        for action in trial["actions"]
        for observed in action["model_observations"]
    ]
    return {
        "backend_routes": sorted(
            {route for trial in trials if (route := trial.get("backend_route"))},
        ),
        "request_routes": sorted({entry["request_route"] for entry in observations}),
        "reported_models": sorted(
            {model for entry in observations if (model := entry["reported_model"])},
        ),
        "deployment_fingerprints": sorted(
            {value for entry in observations if (value := entry["deployment_fingerprint"])},
        ),
    }


async def _run_async(request: BenchmarkRequest, output: Path, assets: Path, suite: Suite) -> None:
    """Retain all repeats and compute weighted and critical pass counts."""
    repeats = suite.repeats if request.repeats is None else request.repeats
    (output / "blobs").mkdir(parents=True)
    tested_models: set[str] = set()

    def observe_response(event: ResponsePersisted) -> None:
        """Retain the provider model from each completed benchmark response."""
        model = event.response.model
        if model:
            tested_models.add(model)

    reports = []
    started = perf_counter()
    for repeat in range(1, repeats + 1):
        for case in suite.cases:
            directory = output / f"{case.id}-{repeat}"
            directory.mkdir()
            category = suite.categories[case.category]
            report = {
                "case": case.model_dump(mode="json"),
                "repeat": repeat,
                "critical": category.critical,
                "weight": category.weight,
                "actions": [],
                "compaction_calls": [],
                "errors": [],
                "trace": directory.name,
            }
            trial_started = perf_counter()
            try:
                with TRIAL_INPUTS.set(TrialInputs(case.id, request.started_at)):
                    await _trial_async(
                        directory,
                        assets,
                        suite,
                        case,
                        request.settings,
                        report,
                        observe_response,
                    )
                report["tokens"] = task_token_counts(report["actions"], report["compaction_calls"])
            except Exception as error:  # noqa: BLE001 - retain each infrastructure failure.
                report["infrastructure_error"] = f"{type(error).__name__}: {error}"
                (directory / "exception.log").write_text(traceback.format_exc(), encoding="utf-8")
            report["elapsed_seconds"] = perf_counter() - trial_started
            report["passed"] = not (
                "infrastructure_error" in report
                or report["errors"]
                or any(action["errors"] for action in report["actions"])
            )
            reports.append(report)
            _write_json(directory / "trial.json", report)
    passing = [item for item in reports if item["passed"]]
    _write_json(
        output / "report.json",
        {
            **request.report_header(),
            "model_identity": {**_model_identity(reports), "tested_models": sorted(tested_models)},
            "temperature": suite.temperature,
            "suite_sha256": sha256((assets / "suite.json").read_bytes()).hexdigest(),
            "cache_conditions": _CACHE_CONDITIONS,
            "repeats": repeats,
            "passing": len(passing),
            "total": len(reports),
            "critical_passing": sum(item["critical"] for item in passing),
            "critical_total": sum(item["critical"] for item in reports),
            "score": sum(item["weight"] for item in passing)
            / sum(item["weight"] for item in reports),
            "infrastructure_errors": sum("infrastructure_error" in item for item in reports),
            "elapsed_seconds": perf_counter() - started,
            "summary": summarize_assessment(reports),
            "cases": summarize_cases(reports),
            "trials": reports,
        },
    )


def run_worker() -> None:
    """Run the assessment and retain a sanitized diagnostic on worker failure.

    Raises:
        OSError: If a benchmark input or output is inaccessible.
        ValueError: If the launch settings or benchmark assets are invalid.
    """
    root = Path.cwd()
    output = root / "report"
    stage = "reading launch settings"
    schema = BenchmarkRequest
    try:
        request = BenchmarkRequest.model_validate_json(sys.stdin.buffer.read())
        stage = "copying benchmark assets"
        with TemporaryDirectory(prefix="assessment-", dir=root) as directory:
            assets = Path(directory) / "corpus"
            shutil.copytree(ASSETS, assets, symlinks=True)
            stage = "loading the benchmark suite"
            schema = Suite
            suite = load_suite(assets)
            stage = "running the benchmark suite"
            asyncio.run(_run_async(request, output, assets, suite))
    except Exception as error:
        # Preserve the original failure if its diagnostic cannot be written.
        with suppress(OSError):
            output.mkdir(exist_ok=True)
            detail = safe_error_detail(error, schema)
            (output / "worker-error.txt").write_text(
                f"Assessment failed while {stage}. {detail}\n",
                encoding="utf-8",
            )
        raise
