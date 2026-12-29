"""Exercise durable model-window assembly with the real agent and session services."""

import asyncio
import json
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock

import pytest

from loop import Message, OpenAIBackend, Reasoning, ResponseCompleted, Session, ToolRegistry, tool
from loop.backend import (
    BackendCompactionInputLimitError,
    BackendConnectionError,
    CompactionHeadroom,
    estimate_context,
)
from loop.configuration import ApplicationSettings, ContextSettings
from loop.errors import ProblemException
from loop.instructions import InstructionsManager, SkillManager
from loop.loop import Loop
from loop.models import (
    CompactionContextItem,
    CompactionResult,
    ContextReference,
    DeveloperInput,
    ModelPreference,
    ReasoningConfiguration,
    ToolCall,
    ToolResult,
    Usage,
)
from loop.session import (
    Compaction,
    CompactionCoverage,
    InstructionSnapshot,
    SessionManager,
    SQLiteSessionStore,
)
from loop.tooling import ToolRuntimeSettings
from loop.tools import (
    BUILTIN_TOOLS,
    activate_skill,
    manage_skills,
    read_cached_content,
    read_text_file,
    search_retained_output,
)
from loop.tools.system import poll_command_job, run_command
from loop.utils import retained_output_search_call, sha256_digest, utc_now
from tests.backend_doubles import model_backend


def _backend(layout="suffix", route="test-route", model="model"):
    """Record the agent's provider-facing arguments and return a settled response."""
    result = ResponseCompleted(items=(Message(role="assistant", content="Recorded."),), model=model)
    backend = model_backend(
        default_model=model,
        route=route,
        instruction_layout=lambda model: layout,
    )
    backend.get_response.side_effect = lambda **kwargs: iter((result,))

    async def respond(**kwargs):
        """Yield the same response through the asynchronous provider boundary."""
        yield result

    backend.get_response_async = Mock(side_effect=respond)
    return backend


def _portable(text):
    """Build a portable checkpoint with the backend's compaction result."""
    return CompactionResult(items=(Message(role="user", content=text),))


def _turn(loop, text):
    """Persist a normal user input and commit the response after dispatch."""
    runner = loop.agent_runner
    runner.session_manager.add_user_message(text)
    response = runner.query()
    runner.session_manager.add_response(response)


async def _turn_async(loop, text):
    """Persist and run one turn through asynchronous hydration and writing."""
    runner = loop.agent_runner
    await runner.session_manager.add_user_message_async(text)
    response = await runner.query_async()
    await runner.session_manager.add_response_async(response)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_main_app_resolves_model_capacity_before_its_first_request(tmp_path, asynchronous):
    """Startup stays local while the first model request still uses the discovered capacity."""
    backend = _backend()
    backend.get_context_window.return_value = 8192
    backend.get_context_window_async.return_value = 8192
    loop = Loop.create_default(backend, working_directory=tmp_path, main_app=True)

    backend.get_context_window.assert_not_called()
    backend.get_context_window_async.assert_not_awaited()

    if asynchronous:
        asyncio.run(_turn_async(loop, "First request"))
    else:
        _turn(loop, "First request")

    assert loop.model_selection.context_window == 8192
    if asynchronous:
        backend.get_response_async.assert_called_once()
        backend.get_context_window.assert_not_called()
    else:
        backend.get_response.assert_called_once()


def test_inline_layout_keeps_environment_out_of_persisted_history(tmp_path):
    """Keep request-local environment at the end and apply disclosure edits without prefix churn."""
    backend = _backend(layout="inline")
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        context_settings=ContextSettings(timezone="UTC", show_country=True, country="LU"),
    )
    _turn(loop, "First")
    first = backend.get_response.call_args.kwargs
    assert first["instructions"] is None
    assert isinstance(first["input"][-1], DeveloperInput)
    assert "country: LU" in first["input"][-1].content
    assert "current_date:" not in first["input"][-1].content
    assert all("<environment_context>" not in item.content for item in first["input"][:-1])

    loop.configure_context(
        ApplicationSettings(
            context=ContextSettings(timezone="Asia/Tokyo", show_country=True, country="LU"),
        ),
    )
    _turn(loop, "Use the new time zone")
    second = backend.get_response.call_args.kwargs
    assert second["instructions"] == first["instructions"]
    assert second["input"][: len(first["input"]) - 1] == first["input"][:-1]
    assert second["input"][-1] == first["input"][-1]

    loop.configure_context(ApplicationSettings(context=ContextSettings(timezone="Asia/Tokyo")))
    _turn(loop, "Limit disclosure")
    third = backend.get_response.call_args.kwargs
    assert third["instructions"] == first["instructions"]
    assert "country:" not in third["input"][-1].content
    assert third["input"][: len(second["input"]) - 1] == second["input"][:-1]
    assert "<environment_context>" not in loop.session.serialize()


def test_inline_environment_is_omitted_when_it_exceeds_the_budget(tmp_path):
    """Drop the complete block when new project instructions consume its available space."""
    backend = _backend(layout="inline")
    probe = Loop.create_default(backend, working_directory=tmp_path)
    budget = len(probe.instructions.encode()) + 512
    manager = InstructionsManager.discover(tmp_path, max_bytes=budget)
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        instructions_manager=manager,
    )
    _turn(loop, "Start")
    assert "<environment_context>" in backend.get_response.call_args.kwargs["input"][-1].content

    (tmp_path / "AGENTS.md").write_text("x" * 450, encoding="utf-8")
    _turn(loop, "Continue")

    sent = backend.get_response.call_args.kwargs
    assert sent["instructions"] is None
    assert all("<environment_context>" not in item.content for item in sent["input"])


def test_checkpointed_generation_retains_submitted_guidance_until_disclosure_changes(tmp_path):
    """Keep the live prompt append-only and exclude runtime facts from durable history and summaries."""
    backend = _backend(layout="inline")
    backend.retains_request_guidance = lambda model: True
    reply = ResponseCompleted(
        items=(Message(role="assistant", content="Recorded."),),
        usage=Usage(input_tokens=1800, output_tokens=20),
    )
    backend.get_response.side_effect = lambda **kwargs: iter((reply,))
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        context_settings=ContextSettings(show_country=True, country="LU"),
    )
    _turn(loop, "First request")
    first = backend.get_response.call_args.kwargs
    _turn(loop, "Follow up")
    second = backend.get_response.call_args.kwargs
    _turn(loop, "Another follow-up")
    third = backend.get_response.call_args.kwargs

    assert "country: LU" in first["input"][-1].content
    assert second["input"][: len(first["input"])] == first["input"]
    assert third["input"][: len(second["input"])] == second["input"]
    assert first["instructions"] is second["instructions"] is third["instructions"] is None
    assert "<environment_context>" not in loop.session.serialize()
    context = loop.agent_runner.request_context
    window = context.capture()
    assert context.compaction_prompt(window, before=1, input_budget=8192) is not None
    assert context.compaction_prompt(window, before=2, input_budget=8192) is None

    loop.configure_context(ApplicationSettings(context=ContextSettings(mode="off")))
    _turn(loop, "Withdraw disclosure")
    next_request = backend.get_response.call_args.kwargs

    assert all("<environment_context>" not in item.content for item in next_request["input"])
    assert next_request["input"][:-1] == loop.session.model_context()[:-2]


@pytest.mark.parametrize(
    ("layout", "too_large"),
    [("leading", False), ("inline", False), ("suffix", False), ("leading", True)],
)
def test_published_tool_instructions_follow_the_request_and_its_budget(tmp_path, layout, too_large):
    """Render the offered tool's instructions once and respect the complete instruction limit."""

    def guide(definition, _settings, _options):
        """Attach fixture instructions to an offered tool definition."""
        definition.instructions = f"Usage guidance for {definition.name}."
        return definition

    @tool(definition_transform=guide)
    def published() -> str:
        """Provide an available tool with its own instructions."""
        return "ready"

    @tool(definition_transform=guide, platform_capability="fixture-missing")
    def unavailable() -> str:
        """Require a capability the fixture does not expose."""
        return "ready"

    backend = _backend(layout=layout)
    registry = ToolRegistry([published, unavailable])
    loop = Loop.create_default(backend, working_directory=tmp_path, tool_registry=registry)
    if too_large:
        instructions = InstructionsManager.discover(
            tmp_path,
            max_bytes=len(loop.instructions.encode()),
        )
        loop = Loop.create_default(
            backend,
            working_directory=tmp_path,
            tool_registry=registry,
            instructions_manager=instructions,
        )
        with pytest.raises(ValueError, match="when including tool instructions"):
            _turn(loop, "Attempt a request")
        backend.get_response.assert_not_called()
        return

    _turn(loop, "Send a request")
    request = backend.get_response.call_args.kwargs
    text = "\n".join(
        [
            request["instructions"] or "",
            *(item.content for item in request["input"] if isinstance(item, DeveloperInput)),
        ],
    )
    assert '<tool name="published">\nUsage guidance for published.' in text
    assert text.count("Usage guidance for published.") == 1
    assert "Usage guidance for unavailable." not in text
    if layout == "leading":
        assert text.index("<tool_instructions>") < text.index("<agent_identity")
    restored = Session.deserialize(loop.session.serialize())
    assert "<tool_instructions>" not in restored.window.baseline.content
    assert next(t for t in restored.window.tools if t.name == "published").instructions == (
        "Usage guidance for published."
    )


def test_instruction_edits_and_removal_append_in_replay_order(tmp_path):
    """Changed project rules replace their prior section without rewriting input history."""
    instructions = tmp_path / "AGENTS.md"
    instructions.write_text("Old rules.", encoding="utf-8")
    backend = _backend()
    loop = Loop.create_default(backend, working_directory=tmp_path)
    _turn(loop, "First prompt")
    first = backend.get_response.call_args.kwargs["input"]
    assert "Old rules." in first[0].content
    instructions.write_text("New rules.", encoding="utf-8")
    _turn(loop, "Next prompt")
    second = backend.get_response.call_args.kwargs["input"]
    assert second[: len(first)] == first
    assert second[-2].content == "Next prompt"
    assert "<instruction_revision>" in second[-1].content
    assert "New rules." in second[-1].content
    assert str(instructions) not in second[-1].content
    loop.instructions_manager.invalidate()
    _turn(loop, "Same rules")
    assert len([record for record in loop.session.dispatches if record.revision]) == 1
    instructions.unlink()
    _turn(loop, "Rules removed")
    updated = backend.get_response.call_args.kwargs["input"]
    assert '"deactivate": ["agents:' in updated[-1].content
    restored = Session.deserialize(loop.session.serialize())
    assert restored.model_context(window=restored.window)[:-1] == updated


def test_uncertain_dispatch_reuses_committed_positions_after_reopen(tmp_path):
    """A resumed retry reuses and budgets the revision already admitted for that request."""
    source = tmp_path / "AGENTS.md"
    source.write_text("First rules.", encoding="utf-8")
    backend = _backend()
    usage = Usage(input_tokens=1800, output_tokens=200, total_tokens=2000)
    completion = ResponseCompleted(
        items=(Message(role="assistant", content="Recorded."),),
        usage=usage,
    )
    backend.get_response.return_value = iter((completion,))
    backend.get_response.side_effect = None
    disclosure = ContextSettings(mode="off")
    loop = Loop.create_default(backend, working_directory=tmp_path, context_settings=disclosure)
    _turn(loop, "First")
    source.write_text("Committed revision.", encoding="utf-8")
    loop.agent_runner.session_manager.add_user_message("Ambiguous delivery")
    backend.get_response.side_effect = BackendConnectionError(
        "connection lost",
        provider="test",
        operation="generation",
    )
    with pytest.raises(BackendConnectionError, match="connection lost"):
        loop.agent_runner.query()
    sent = backend.get_response.call_args.kwargs["input"]
    assert "Committed revision." in sent[-1].content
    original = loop.session.dispatches[-1]
    restored = Session.deserialize(loop.session.serialize())
    source.write_text("Later revision.", encoding="utf-8")
    replay_backend = _backend()
    resumed = Loop.create_default(
        replay_backend,
        working_directory=tmp_path,
        session=restored,
        context_settings=disclosure,
    )
    context = resumed.agent_runner.request_context
    prepared = context.prepare(None)
    assert context.occupied_tokens(
        prepared,
        prepared.input,
    ) == usage.total_tokens + estimate_context(sent[-2:])
    response = resumed.agent_runner.query()
    assert replay_backend.get_response.call_args.kwargs["input"] == sent
    assert resumed.session.dispatches[-1] == original
    resumed.agent_runner.session_manager.add_response(response)
    _turn(resumed, "New logical dispatch")
    after = replay_backend.get_response.call_args.kwargs["input"]
    assert "Later revision." in after[-1].content
    assert after[: len(sent)] == sent


@pytest.mark.parametrize("larger_reserve", [False, True])
def test_live_effort_change_preserves_the_admitted_retry(tmp_path, monkeypatch, larger_reserve):
    """A retry keeps its instructions and environment while applying the current effort."""
    now = datetime(2026, 11, 24, 23, 59, tzinfo=UTC)
    monkeypatch.setattr("loop.agent.context.utc_now", lambda: now)
    source = tmp_path / "AGENTS.md"
    source.write_text("Initial rules.", encoding="utf-8")
    backend = _backend()
    backend.supports_reasoning_updates = lambda model: True
    backend.get_context_window.return_value = 32768
    backend.compact.return_value = _portable("Older conversation.")
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        context_settings=ContextSettings(timezone="UTC"),
        reasoning_effort="low",
    )
    for index in range(7):
        _turn(loop, f"Earlier request {index}")
    loop.session.tokens = 10_000
    source.write_text("Admitted rules.", encoding="utf-8")
    runner = loop.agent_runner
    runner.session_manager.add_user_message("Interrupted request")
    respond = backend.get_response.side_effect
    backend.get_response.side_effect = BackendConnectionError(
        "connection lost",
        provider="test",
        operation="generation",
    )
    with pytest.raises(BackendConnectionError, match="connection lost"):
        runner.query()
    sent = backend.get_response.call_args.kwargs
    assert "Admitted rules." in sent["input"][-1].content
    assert "current_date: 2026-11-24" in sent["instructions"]

    now = datetime(2026, 11, 25, 0, 1, tzinfo=UTC)
    source.write_text("Later rules.", encoding="utf-8")
    assert loop.instructions_manager.refresh()
    settings = ApplicationSettings.model_validate(
        {
            "app": {
                "reasoning_effort": "high",
                "compaction_reserve_tokens": 26_000 if larger_reserve else None,
            },
        },
    )
    loop.apply_runtime_settings("app.reasoning_effort", settings)
    loop.apply_runtime_settings("app.compaction_reserve_tokens", settings)
    backend.get_response.side_effect = respond
    runner.session_manager.add_response(runner.query())

    backend.compact.assert_not_called()
    retried = backend.get_response.call_args.kwargs
    assert retried["input"] == [*sent["input"], ReasoningConfiguration("high")]
    assert retried["instructions"] == sent["instructions"]

    _turn(loop, "New request")
    next_request = backend.get_response.call_args.kwargs
    assert "current_date: 2026-11-25" in next_request["instructions"]
    if larger_reserve:
        backend.compact.assert_called_once()
        assert "Later rules." in next_request["input"][0].content
    else:
        backend.compact.assert_not_called()
        assert "Later rules." in next_request["input"][-1].content


def test_same_model_preference_reset_follows_new_backend_default_on_resume(tmp_path):
    """Resetting selection to the same effective model preserves the window and follows defaults."""
    backend = _backend(model="first-model")
    loop = Loop.create_default(backend, model="first-model", working_directory=tmp_path)
    _turn(loop, "Start with an explicit selection")
    window_id = loop.session.window.id

    loop.apply_runtime_settings("app.model", ApplicationSettings())
    _turn(loop, "Use the current default")
    assert loop.session.window.id == window_id

    backend = _backend(model="new-default")
    resumed = Loop.create_default(
        backend,
        working_directory=tmp_path,
        session=Session.deserialize(loop.session.serialize()),
    )
    _turn(resumed, "Continue with the new default")
    assert backend.get_response.call_args.kwargs["model"] == "new-default"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_preparing_a_request_keeps_the_last_provider_assignment(tmp_path, asynchronous):
    """The requested model and the provider's last reported assignment stay distinct."""
    backend = _backend(model="provider-version")
    loop = Loop.create_default(backend, model="selected-alias", working_directory=tmp_path)
    runner = loop.agent_runner
    runner.session_manager.add_user_message("First")
    if asynchronous:
        asyncio.run(runner.run_async())
    else:
        runner.run()
    assert loop.model == "selected-alias"
    assert loop.session.model == "provider-version"

    runner.session_manager.add_user_message("Second")
    if asynchronous:
        asyncio.run(runner.query_async())
        request = backend.get_response_async.call_args.kwargs
    else:
        runner.query()
        request = backend.get_response.call_args.kwargs
    assert request["model"] == "selected-alias"
    persisted = Session.deserialize(loop.session.serialize())
    assert persisted.model == "provider-version"
    assert persisted.window.model == "selected-alias"

    replacement = _backend(model="provider-version")
    replacement.get_context_window.return_value = 32768
    resumed = Loop.create_default(replacement, session=persisted, working_directory=tmp_path)
    assert resumed.model == "selected-alias"
    assert resumed.session.model == "provider-version"
    assert resumed.session.context_window == 32768


@pytest.mark.parametrize("reported_model", [None, "origin-version"])
def test_backend_switch_keeps_the_in_flight_response_assignment(tmp_path, reported_model):
    """A response uses the model and capacity of the deployment that produced it."""
    origin = _backend(layout="leading", route="origin", model="origin-model")
    origin.get_context_window.return_value = 8192
    origin.get_context_window_async.return_value = 8192
    replacement = _backend(layout="leading", route="replacement", model="next-model")
    replacement.get_context_window_async.return_value = 16384
    loop = Loop.create_default(origin, working_directory=tmp_path, tool_registry=ToolRegistry([]))

    async def respond(**kwargs):
        """Apply a backend change as the old request streams its response."""
        await loop.replace_backend_async(replacement)
        yield ResponseCompleted(
            items=(Message(role="assistant", content="Completed by the original backend."),),
            model=reported_model,
        )

    origin.get_response_async.side_effect = respond

    async def scenario():
        """Finish the admitted response and dispatch the next request on the replacement."""
        runner = loop.agent_runner
        await runner.session_manager.add_user_message_async("First request")
        await runner.run_async()
        assert loop.session.model == (reported_model or "origin-model")
        assert loop.session.context_window == 8192
        assert (
            runner.session_manager.store.load(loop.session.id).assignment == loop.session.assignment
        )
        await runner.session_manager.add_user_message_async("Next request")
        await runner.run_async()
        assert replacement.get_response_async.call_args.kwargs["model"] == "next-model"
        assert loop.session.context_window == 16384

    asyncio.run(scenario())


@pytest.mark.parametrize("asynchronous", [False, True])
def test_completed_response_is_saved_when_capacity_lookup_fails(tmp_path, caplog, asynchronous):
    """Lost response metadata preserves the reply and the selected model's dispatch limit."""
    backend = _backend()
    backend.get_context_window.return_value = backend.get_context_window_async.return_value = 8192
    loop = Loop.create_default(backend, working_directory=tmp_path)
    metadata = backend.get_context_window_async if asynchronous else backend.get_context_window
    metadata.side_effect = BackendConnectionError(
        "catalog unavailable",
        provider="test",
        operation="get_context_window",
    )
    runner = loop.agent_runner
    runner.session_manager.add_user_message("Finish the task")

    if asynchronous:
        asyncio.run(runner.run_async())
        backend.get_response_async.assert_called_once()
    else:
        runner.run()
        backend.get_response.assert_called_once()

    assert loop.session.messages[-1] == Message(role="assistant", content="Recorded.")
    assert loop.session.model == "model"
    assert loop.session.context_window == 8192
    assert "Model context capacity is unavailable" in caplog.text

    request = "An oversized active request " * 1_500
    runner.session_manager.add_user_message(request)
    runner.session_manager.begin_run()
    with pytest.raises(ProblemException) as error:
        if asynchronous:
            asyncio.run(runner.query_async())
        else:
            runner.query()

    assert error.value.problem.code == "agent.context_limit"
    generation = backend.get_response_async if asynchronous else backend.get_response
    generation.assert_called_once()
    summary = backend.compact_async if asynchronous else backend.compact
    summary.assert_not_called()
    saved = runner.session_manager.store.load(loop.session.id)
    assert saved.messages[-1] == Message(role="user", content=request)


@pytest.mark.parametrize(("wait", "reused"), [(20.0, True), (True, False)])
def test_initial_window_reuses_already_normalized_tool_settings(tmp_path, wait, reused):
    """Keep the startup settings snapshot when window validation produces the same timings."""
    settings = ToolRuntimeSettings(command_default_initial_wait_seconds=wait)
    tools = ToolRegistry(settings=settings)

    Loop.create_default(_backend(), working_directory=tmp_path, tool_registry=tools)

    assert (tools.settings is settings) is reused
    assert type(tools.settings.command_default_initial_wait_seconds) is float
    assert tools.settings.command_default_initial_wait_seconds == float(wait)


def test_saved_name_file_and_four_timings_wait_for_rebuild(tmp_path):
    """Deferred values remain pinned across mixed live updates, fresh clients, and resume."""
    wait_cap = 20.0
    backend = _backend(layout="leading")
    tools = ToolRegistry([run_command, poll_command_job])
    loop = Loop.create_default(backend, working_directory=tmp_path, tool_registry=tools)
    settings = ApplicationSettings.model_validate(
        {
            "app": {"agent_name": "First identity"},
            "backend": {"file_input_mode": "text"},
            "tools": {"command_max_wait_seconds": wait_cap},
        },
    )
    loop.configure_context(settings)
    _turn(loop, "First")
    first = backend.get_response.call_args.kwargs
    assert "First identity" in first["instructions"]
    before = loop.session.window
    assert before.settings.command_default_initial_wait_seconds == wait_cap
    assert before.settings.command_default_poll_wait_seconds == wait_cap
    updated = ApplicationSettings.model_validate(
        {
            "app": {"agent_name": "Pending identity", "temperature": 0.6},
            "backend": {"file_input_mode": "native"},
            "tools": {
                "command_job_runtime_limit_seconds": 42,
                "command_default_initial_wait_seconds": 2,
                "command_default_poll_wait_seconds": 3,
                "command_max_wait_seconds": 4,
            },
        },
    )
    loop.apply_runtime_settings("app.temperature", updated)
    loop.configure_context(updated)
    assert "effective value is 'text'" in loop.configuration_status("backend.file_input_mode")
    for key in type(updated.tools).model_fields:
        if key.startswith("command_"):
            assert loop.configuration_status(f"tools.{key}") is not None
    replacement = _backend(layout="leading")
    loop.replace_backend(replacement)
    loop.configure_context(updated)
    _turn(loop, "Second")
    second = replacement.get_response.call_args.kwargs
    assert second["instructions"] == first["instructions"]
    assert second["tools"] == first["tools"]
    assert second["hyperparameters"].temperature == 0.6
    assert loop.session.window == before
    restored = Session.deserialize(loop.session.serialize())
    next_backend = _backend(layout="leading")
    resumed = Loop.create_default(
        next_backend,
        session=restored,
        working_directory=tmp_path,
        tool_registry=ToolRegistry([run_command, poll_command_job]),
    )
    pinned = resumed.tool_registry.settings
    assert pinned.command_default_initial_wait_seconds == wait_cap
    assert pinned.command_default_poll_wait_seconds == wait_cap
    assert pinned.command_max_wait_seconds == wait_cap
    resumed.configure_context(updated)
    assert resumed.tool_registry.settings is pinned
    _turn(resumed, "After resume")
    assert resumed.session.window == before
    assert next_backend.get_response.call_args.kwargs["tools"] == first["tools"]
    next_backend.compact.return_value = _portable("Old history")
    assert resumed.agent_runner.compaction.compact()
    _turn(resumed, "After rebuild")
    after = resumed.session.window
    assert after.settings.agent_name == "Pending identity"
    assert after.settings.file_input_mode == "native"
    assert after.settings.command_job_runtime_limit_seconds == 42
    assert after.settings.command_default_initial_wait_seconds == 2
    assert after.settings.command_default_poll_wait_seconds == 3
    assert after.settings.command_max_wait_seconds == 4
    assert resumed.configuration_status("app.agent_name") is None
    assert resumed.tool_registry.settings.command_max_wait_seconds == 4
    next_backend.compact.assert_not_called()
    latest = next_backend.get_response.call_args.kwargs
    assert "Pending identity" in latest["instructions"]
    assert latest["tools"] != first["tools"]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_live_reasoning_replays_updates_and_restores_effort_after_rebuild(tmp_path, asynchronous):
    """Preserve each requested effort through replay, export, and a context rebuild."""
    backend = _backend()
    backend.supports_reasoning_updates = lambda model: True
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        reasoning_effort="low",
        temperature=0.4,
    )
    submitted = backend.get_response_async if asynchronous else backend.get_response

    def turn(text):
        """Complete a turn through the selected dispatch path."""
        if asynchronous:
            asyncio.run(_turn_async(loop, text))
        else:
            _turn(loop, text)

    turn("First")
    loop.apply_runtime_settings(
        "app.reasoning_effort",
        ApplicationSettings.model_validate({"app": {"reasoning_effort": "high"}}),
    )
    turn("Second")
    request = submitted.call_args.kwargs
    assert request["hyperparameters"].reasoning_effort == "low"
    assert request["input"][-1] == ReasoningConfiguration("high")
    loop.apply_runtime_settings("app.reasoning_effort", ApplicationSettings())
    turn("Reset effort")
    request = submitted.call_args.kwargs
    reasoning = [item for item in request["input"] if isinstance(item, ReasoningConfiguration)]
    assert reasoning == [ReasoningConfiguration("high"), ReasoningConfiguration(None)]
    backend.compact.return_value = _portable("Old history")
    backend.count_generation = Mock(return_value=1000)
    assert loop.agent_runner.compaction.compact()
    measured = backend.count_generation.call_args.args[0]
    assert [item for item in measured if isinstance(item, ReasoningConfiguration)] == [
        ReasoningConfiguration(None),
    ]
    turn("After compaction")
    request = submitted.call_args.kwargs
    reasoning = [item for item in request["input"] if isinstance(item, ReasoningConfiguration)]
    assert request["hyperparameters"].reasoning_effort == "low"
    assert reasoning == [ReasoningConfiguration(None)]
    destination = tmp_path / "transcript.md"
    loop.command_manager.call("export", f'destination="{destination}"')
    transcript = destination.read_text(encoding="utf-8")
    assert [line for line in transcript.splitlines() if line.startswith("- Reasoning")] == [
        "- Reasoning: low",
        "- Reasoning: high",
        "- Reasoning: default",
        "- Reasoning: default",
    ]
    assert transcript.count("- Requested temperature: 0.4") == 4


def test_unavailable_pinned_route_requires_explicit_switch_and_projects_semantic_pairs(tmp_path):
    """Resume blocks another deployment until selected and then drops its foreign continuation."""
    backend = _backend()
    loop = Loop.create_default(backend, working_directory=tmp_path)
    _turn(loop, "First")
    owner = loop.agent_runner.session_manager
    owner.add_user_message("Tool work")
    owner.add_message(Reasoning(content="Old reasoning", encrypted_content="opaque"))
    owner.add_message(ToolCall(call_id="foreign", name="test", arguments="{}", id="foreign-id"))
    owner.add_message(ToolResult(call_id="foreign", output="completed work"))
    owner.add_message(ToolResult(call_id="no matched call", output="orphan"))
    owner.save_model_preference(
        owner.session.id,
        ModelPreference(model="model", reasoning_effort="high"),
    )
    new_backend = _backend(route="another-route")
    other = Loop.create_default(
        new_backend,
        working_directory=tmp_path,
        session=Session.deserialize(loop.session.serialize()),
    )
    assert other.model_selection.reasoning_effort == "high"
    with pytest.raises(ProblemException, match="saved model route is unavailable"):
        other.agent_runner.query()
    new_backend.get_response.assert_not_called()
    other.select_model("model")
    other.agent_runner.query()
    outgoing = new_backend.get_response.call_args.kwargs["input"]
    assert not any(isinstance(item, Reasoning) for item in outgoing)
    call = next(item for item in outgoing if isinstance(item, ToolCall))
    result = next(item for item in outgoing if isinstance(item, ToolResult))
    assert call.call_id == result.call_id != "foreign"
    assert call.id is None
    assert sum(isinstance(item, ToolResult) for item in outgoing) == 1
    assert other.session.window.route == "another-route"
    new_backend.compact.assert_not_called()
    assert not other.session.compactions

    owner = other.agent_runner.session_manager
    owner.add_message(ToolCall(call_id="current", name="test", arguments="{}", id="current-id"))
    owner.add_message(ToolResult(call_id="current", output="new completed work"))
    other.agent_runner.query()
    replay = new_backend.get_response.call_args.kwargs["input"]
    assert replay[-2].call_id == replay[-1].call_id == "current"
    assert replay[-2].id == "current-id"


@pytest.mark.parametrize("native", [False, True])
def test_backend_switch_replays_locally_without_summarizing_after_a_checkpoint(tmp_path, native):
    """A route switch keeps portable text or expands native history without another compaction."""
    previous = _backend()
    loop = Loop.create_default(previous, working_directory=tmp_path)
    _turn(loop, "Initial request")
    session = loop.session
    owner = loop.agent_runner.session_manager
    item = (
        CompactionContextItem(
            route=previous.route,
            model="model",
            data={"type": "compaction", "encrypted_content": "private provider state"},
        )
        if native
        else Message(role="user", content="Portable checkpoint")
    )
    checkpoint = Compaction(
        id="saved-checkpoint",
        model="model",
        created_at=utc_now(),
        boundary=len(session.messages),
        context=(item,),
        input_tokens_after=30_000,
        instructions=InstructionSnapshot(
            working_directory=str(tmp_path),
            content=None,
            digest=sha256_digest(""),
        ),
    )
    window = session.window.model_copy(update={"id": "compacted", "checkpoint_id": checkpoint.id})
    owner.commit_model_window(session.id, session.window.id, None, window, checkpoint=checkpoint)
    owner.add_message(Reasoning(content="", encrypted_content="recent opaque reasoning"))
    other = _backend(route="next-route")
    other.get_context_window.return_value = 32768
    loop.replace_backend(other)

    _turn(loop, "Continue")

    sent = other.get_response.call_args.kwargs["input"]
    assert not any(isinstance(entry, (CompactionContextItem, Reasoning)) for entry in sent)
    assert sent[1].content == ("Initial request" if native else "Portable checkpoint")
    assert session.compactions == [checkpoint]
    restored = Session.deserialize(session.serialize())
    assert restored.window.checkpoint_id == (None if native else checkpoint.id)
    assert not any(isinstance(entry, Reasoning) for entry in restored.model_context())
    assert session.tokens == 0
    _turn(loop, "Next request without a usage report")
    other.compact.assert_not_called()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("verified_first", [False, True])
def test_withdrawn_tool_rebuilds_native_checkpoint_without_a_count(
    tmp_path,
    asynchronous,
    verified_first,
):
    """Keep relying on an opaque checkpoint only while its new window can size it."""

    @tool
    def lookup() -> str:
        """Return the recorded fixture status."""
        return "available"

    backend = _backend(layout="leading")
    backend.get_context_window.return_value = backend.get_context_window_async.return_value = 8192
    backend.count_generation = Mock(return_value=6000)
    backend.count_generation_async = AsyncMock(return_value=6000)
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        tool_registry=ToolRegistry([lookup]),
    )
    for index in range(7):
        _turn(loop, f"Record observation {index}.")
    native = CompactionContextItem(
        route=backend.route,
        model="model",
        data={"type": "compaction", "encrypted_content": "opaque checkpoint"},
    )
    backend.compact.return_value = CompactionResult(items=(native,))
    assert loop.agent_runner.compaction.compact()
    checkpoint = loop.session.checkpoint()
    assert checkpoint.context == (native,)

    portable = _portable("Current project observations.")
    backend.compact.reset_mock()
    backend.compact.return_value = backend.compact_async.return_value = portable
    backend.native_compaction_support = Mock(return_value=False)
    reopened = Loop.create_default(
        backend,
        working_directory=tmp_path,
        session=Session.deserialize(loop.session.serialize()),
        tool_registry=ToolRegistry([]),
    )
    summary = backend.compact_async if asynchronous else backend.compact
    generation = backend.get_response_async if asynchronous else backend.get_response

    def turn(text):
        """Continue the reopened session through the selected public runner path."""
        if asynchronous:
            asyncio.run(_turn_async(reopened, text))
        else:
            _turn(reopened, text)

    if verified_first:
        turn("Continue with the available tools.")
        assert native in generation.call_args.kwargs["input"]
        assert reopened.session.checkpoint() == checkpoint
        summary.assert_not_called()

    backend.count_generation.return_value = backend.count_generation_async.return_value = None
    turn("Continue the task.")

    summary.assert_called_once()
    assert not any(isinstance(item, CompactionContextItem) for item in summary.call_args.args[0])
    assert native not in generation.call_args.kwargs["input"]
    assert generation.call_args.kwargs["tools"] == ()
    assert reopened.session.checkpoint().context == portable.items
    assert reopened.session.compactions[0] == checkpoint


@pytest.mark.parametrize("asynchronous", [False, True])
def test_first_request_after_switch_uses_target_compaction_capacity(tmp_path, asynchronous):
    """A provider switch defers compaction to the first request on its smaller route."""
    previous = _backend(layout="leading")
    previous.get_context_window.return_value = 32768
    loop = Loop.create_default(previous, working_directory=tmp_path, tool_registry=ToolRegistry([]))
    for index in range(8):
        _turn(loop, f"Turn {index} about " + "sample " * 600)
    previous_window = loop.session.window

    target = _backend(layout="leading", route="smaller-route")
    target.get_context_window.return_value = 13000
    target.get_context_window_async.return_value = 13000
    target.compact.return_value = _portable("Previous decisions")
    target.compact_async = AsyncMock(return_value=_portable("Previous decisions"))

    async def switch_and_run():
        """Replace the backend and admit the next request through the async path."""
        await loop.replace_backend_async(target)
        target.compact_async.assert_not_called()
        assert loop.session.window == previous_window
        await _turn_async(loop, "Next request")

    if asynchronous:
        asyncio.run(switch_and_run())
        target.compact_async.assert_awaited_once()
    else:
        loop.replace_backend(target)
        target.compact.assert_not_called()
        assert loop.session.window == previous_window
        _turn(loop, "Next request")
        target.compact.assert_called_once()

    assert loop.session.window.route == target.route
    assert len(loop.session.compactions) == 1
    assert loop.session.checkpoint().context == _portable("Previous decisions").items
    generation = target.get_response_async if asynchronous else target.get_response
    assert 0 < generation.call_args.kwargs["hyperparameters"].output_token_ceiling < 13000


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "change",
    ["smaller_model", "reopened", "smaller_window", "manual", "unfit_round"],
)
def test_downsizing_rebuilds_an_unfit_checkpoint_without_new_history(
    tmp_path,
    asynchronous,
    change,
):
    """Keep the old checkpoint until execution and rebuild only when whole rounds fit."""
    backend = _backend(layout="leading")
    backend.get_context_window.side_effect = lambda model: 8192 if model == "small" else 14_000
    backend.get_context_window_async.side_effect = backend.get_context_window.side_effect
    history = [Message(role="user", content="Previous request " * 250)]
    for label in ("first", "second", "third"):
        history.extend(
            [
                ToolCall(name="read_report", call_id=label, arguments="{}"),
                ToolResult(call_id=label, output=f"Fact from the {label} report. " + "x" * 13_500),
            ],
        )
    history.extend(
        [
            Message(role="assistant", content="Finished checking reports."),
            Message(role="user", content="Which reports were checked?"),
        ],
    )
    manager = SessionManager(session=Session(messages=history))
    loop = Loop.create_default(
        backend,
        session_manager=manager,
        working_directory=tmp_path,
        tool_registry=ToolRegistry([]),
        context_settings=ContextSettings(mode="off"),
    )
    runner = loop.agent_runner
    manager.begin_run()
    original = _portable("Large checkpoint " + "x" * 25_000)
    backend.compact.return_value = original
    assert runner.compaction.compact()
    previous = loop.session.checkpoint()
    previous_window = loop.session.window
    assert previous.context == original.items
    assert previous.boundary == len(history)

    summary = backend.compact_async if asynchronous else backend.compact
    backend.compact.reset_mock()
    backend.compact_async.reset_mock()
    backend.compaction_evidence = OpenAIBackend().compaction_evidence
    rolling = _portable("Reports checked so far")

    def compact_batch(items, **kwargs):
        """Reject the final round in the failure case after earlier batches succeeded."""
        if change == "unfit_round" and any(
            isinstance(item, ToolResult) and "third report" in item.output for item in items
        ):
            raise BackendCompactionInputLimitError("The final report exceeds the summary budget.")
        if change == "unfit_round" and any(
            isinstance(item, Message) and item.content.startswith("Historical item excerpt.")
            for item in items
        ):
            raise BackendCompactionInputLimitError("The provider cannot fit an excerpt.")
        return rolling

    summary.side_effect = compact_batch

    def assert_idle():
        """Ensure metadata changes alone leave the saved checkpoint and model requests idle."""
        backend.compact.assert_not_called()
        backend.compact_async.assert_not_called()
        backend.get_response.assert_not_called()
        backend.get_response_async.assert_not_called()
        assert loop.session.window == previous_window
        assert loop.session.compactions == [previous]
        assert manager.store.load(loop.session.id).checkpoint() == previous

    if change == "reopened":
        backend.get_context_window.side_effect = lambda model: 8192
        backend.get_context_window_async.side_effect = backend.get_context_window.side_effect
        manager = SessionManager(session=loop.session.id, session_store=manager.store)
        loop = Loop.create_default(
            backend,
            session_manager=manager,
            working_directory=tmp_path,
            tool_registry=ToolRegistry([]),
            context_settings=ContextSettings(mode="off"),
        )
        runner = loop.agent_runner
        assert manager.context_window == 8192
        assert_idle()

    async def downsize_and_query():
        """Apply the smaller capacity, optionally compact explicitly, and request a reply."""
        if change == "smaller_model":
            await loop.model_selection.select_async("small")
        elif change != "reopened":
            manager.context_window = 8192
        assert_idle()
        if change == "manual":
            assert await runner.compaction.compact_async()
        await runner.query_async()

    def query():
        """Exercise the normal model dispatch with the selected capacity."""
        if asynchronous:
            asyncio.run(downsize_and_query())
            return
        if change == "smaller_model":
            loop.select_model("small")
        elif change != "reopened":
            manager.context_window = 8192
        assert_idle()
        if change == "manual":
            assert runner.compaction.compact()
        runner.query()

    generation = backend.get_response_async if asynchronous else backend.get_response
    if change == "unfit_round":
        with pytest.raises(ProblemException) as error:
            query()
        assert error.value.problem.code == "agent.context_limit"
        assert summary.call_count > 2
        assert loop.session.compactions == [previous]
        assert manager.store.load(loop.session.id).checkpoint() == previous
        assert loop.session.messages == history
        generation.assert_not_called()
        return

    query()
    batches = summary.call_args_list
    assert len(batches) == 3
    assert [call.kwargs["checkpoint_items"] for call in batches] == [0, 1, 1]
    assert all(call.kwargs["capacity"] == 8192 and not call.kwargs["native"] for call in batches)
    source = [item for call in batches for item in call.args[0][call.kwargs["checkpoint_items"] :]]
    assert source[0] == history[0]
    assert source[-1] == history[-2]
    calls = [item.call_id for item in source if isinstance(item, ToolCall)]
    results = [item.call_id for item in source if isinstance(item, ToolResult)]
    assert calls == results and len(calls) == 3
    assert [item.output for item in source if isinstance(item, ToolResult)] == [
        item.output for item in history if isinstance(item, ToolResult)
    ]
    generation.assert_called_once()
    assert generation.call_args.kwargs["input"][-2:] == [*rolling.items, history[-1]]
    assert 0 < generation.call_args.kwargs["hyperparameters"].output_token_ceiling < 8192
    assert loop.session.compactions == [previous, loop.session.checkpoint()]
    assert loop.session.checkpoint().context == rolling.items
    assert loop.session.messages == history


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("source", ["message", "round"])
def test_dispatch_summarizes_all_slices_of_oversized_historical_evidence(
    tmp_path,
    asynchronous,
    source,
):
    """Use ordered, redacted excerpts in a rolling summary and preserve canonical history."""
    secret = "registered-fixture-slice-secret"
    payload = "α" * 12_000 + " beginning " + secret + " end " + "β" * 12_000
    archived = (
        [Message(role="assistant", content=payload)]
        if source == "message"
        else [
            ToolCall(name="first", call_id="a", arguments="{}"),
            ToolCall(name="second", call_id="b", arguments="{}"),
            ToolResult(call_id="a", output=payload),
            ToolResult(call_id="b", output="Second output"),
        ]
    )
    pending = Message(role="user", content="Continue with the archived evidence.")
    history = [Message(role="user", content="Previous request"), *archived, pending]
    session = Session(messages=deepcopy(history))
    backend = _backend(layout="leading")
    backend.get_context_window.return_value = backend.get_context_window_async.return_value = 8192
    backend.native_compaction_support = Mock(return_value=False)
    backend.compaction_evidence = OpenAIBackend(api_key=secret).compaction_evidence
    manager = SessionManager(session=session)
    loop = Loop.create_default(
        backend,
        session_manager=manager,
        working_directory=tmp_path,
        tool_registry=ToolRegistry([]),
        context_settings=ContextSettings(mode="off"),
    )
    manager.begin_run()
    fragments = []
    rejected = []
    rolling = []

    def compact(items, *, checkpoint_items, hyperparameters, **kwargs):
        """Reject whole history and subdivide any excerpt that still exceeds the wire limit."""
        item = items[-1]
        if not isinstance(item, Message) or not item.content.startswith("Historical item excerpt."):
            raise BackendCompactionInputLimitError(
                "The complete history exceeds the summary limit.",
            )
        fragment = json.loads(item.content.split("\n", 1)[1])
        assert secret not in item.content
        assert checkpoint_items == len(rolling)
        assert items[:-1] == rolling
        assert 0 < hyperparameters.output_token_ceiling < 8192
        if len(fragment["json_fragment"]) > 3000:
            rejected.append(fragment)
            raise BackendCompactionInputLimitError("This excerpt exceeds the summary limit.")
        fragments.append(fragment)
        rolling[:] = _portable(f"Checkpoint after fragment {len(fragments)}").items
        return CompactionResult(items=tuple(rolling))

    summary = backend.compact_async if asynchronous else backend.compact
    summary.side_effect = compact
    runner = loop.agent_runner
    if asynchronous:
        asyncio.run(runner.query_async())
    else:
        runner.query()

    assert rejected
    grouped = {}
    assert [fragment["position"] for fragment in fragments] == sorted(
        fragment["position"] for fragment in fragments
    )
    for fragment in fragments:
        grouped.setdefault(fragment["position"], []).append(fragment)
    projected = []
    for group in grouped.values():
        offset = 0
        text = []
        for fragment in group:
            assert fragment["start"] == offset
            offset += len(fragment["json_fragment"])
            assert fragment["end"] == offset
            text.append(fragment["json_fragment"])
        assert offset == group[-1]["length"]
        projected.append(json.loads("".join(text)))
    redacted = payload.replace(secret, "<redacted:secret>")
    if source == "message":
        assert len(projected) == 1 and projected[0]["content"] == redacted
        assert all(fragment["role"] == "assistant" for fragment in fragments)
    else:
        first, second, first_result, second_result = projected
        assert first["call_id"] == first_result["call_id"]
        assert second["call_id"] == second_result["call_id"]
        assert first_result["output"] == redacted and second_result["output"] == "Second output"
        for fragment in fragments:
            assert fragment["call_id"] == projected[fragment["position"]]["call_id"]
            assert fragment["tool_name"] == ("first" if fragment["position"] % 2 == 0 else "second")

    generation = backend.get_response_async if asynchronous else backend.get_response
    generation.assert_called_once()
    assert generation.call_args.kwargs["input"] == [history[0], *rolling, pending]
    saved = manager.store.load(session.id)
    assert saved.messages == history
    assert len(saved.compactions) == 1
    assert saved.checkpoint().context == tuple(rolling)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "outcome",
    [
        "smaller",
        "underestimated",
        "regrows",
        "oversized_checkpoint",
        "unchanged",
        "empty",
        "unavailable",
        "opaque_checkpoint",
        "opaque_reduction",
    ],
)
def test_dispatch_recovers_when_rolling_checkpoint_crowds_out_a_slice(
    tmp_path,
    asynchronous,
    outcome,
):
    """Shrink the prior checkpoint and resume every pending slice, or leave history intact."""
    archived = Message(role="assistant", content="Historical evidence " * 1500)
    pending = Message(role="user", content="Continue with the recorded evidence.")
    history = [Message(role="user", content="Previous request"), archived, pending]
    manager = SessionManager(session=Session(messages=deepcopy(history)))
    backend = _backend(layout="leading")
    backend.get_context_window.return_value = backend.get_context_window_async.return_value = 8192
    backend.native_compaction_support = Mock(return_value=False)
    backend.compaction_evidence = OpenAIBackend().compaction_evidence
    loop = Loop.create_default(
        backend,
        session_manager=manager,
        working_directory=tmp_path,
        tool_registry=ToolRegistry([]),
        context_settings=ContextSettings(mode="off"),
    )
    manager.begin_run()
    checkpoint_size = {"oversized_checkpoint": 30_000, "underestimated": 400}.get(outcome, 16_000)
    opaque = CompactionResult(
        items=(CompactionContextItem(data={"type": "compaction", "encrypted_content": "opaque"}),),
    )
    large = (
        opaque
        if outcome == "opaque_checkpoint"
        else _portable("Earlier evidence " + "x" * checkpoint_size)
    )
    small = _portable("Earlier evidence, compressed")
    final = _portable("Earlier and newer evidence")
    accepted = []
    refused = []
    checkpoint_slices = []
    reduction_attempts = []
    crowded_after = {1, 3} if outcome == "regrows" else {1}

    def compact(items, *, checkpoint_items, hyperparameters, **kwargs):
        """Enforce a limit on the combined prompt and on oversized checkpoints alone."""
        if tuple(items) == large.items:
            reduction_attempts.append(hyperparameters.output_token_ceiling)
            assert checkpoint_items == 0
            if outcome == "oversized_checkpoint":
                raise BackendCompactionInputLimitError("The checkpoint itself exceeds the limit.")
            if outcome == "unavailable":
                return None
            if outcome == "empty":
                return CompactionResult(items=())
            if outcome == "opaque_reduction":
                return opaque
            return large if outcome == "unchanged" else small

        item = items[-1]
        if not isinstance(item, Message) or not item.content.startswith("Historical item excerpt."):
            raise BackendCompactionInputLimitError("The complete history exceeds the limit.")
        fragment = json.loads(item.content.split("\n", 1)[1])
        previous = tuple(items[:checkpoint_items])
        if fragment["role"] == "user":
            assert outcome == "oversized_checkpoint"
            assert previous == (small.items if checkpoint_slices else ())
            checkpoint_slices.append(fragment)
            return small
        if previous == large.items:
            refused.append(fragment)
            raise BackendCompactionInputLimitError("The checkpoint leaves no room for the slice.")
        if not accepted:
            assert not previous
        else:
            assert previous == (small.items if len(accepted) in crowded_after else final.items)
        accepted.append(fragment)
        return large if len(accepted) in crowded_after else final

    summary = backend.compact_async if asynchronous else backend.compact
    summary.side_effect = compact
    runner = loop.agent_runner
    generation = backend.get_response_async if asynchronous else backend.get_response

    def query():
        """Execute the request through the selected runner transport."""
        return asyncio.run(runner.query_async()) if asynchronous else runner.query()

    if outcome in ("unchanged", "empty", "unavailable", "opaque_checkpoint", "opaque_reduction"):
        with pytest.raises(ProblemException) as error:
            query()
        assert error.value.problem.code == "agent.context_limit"
        assert len(accepted) == 1
        assert not manager.store.load(loop.session.id).compactions
        generation.assert_not_called()
    else:
        query()
        if outcome == "regrows":
            assert [accepted[index] for index in sorted(crowded_after)] == refused
        else:
            assert accepted[1] == refused[-1]
        assert [fragment["start"] for fragment in accepted] == [
            0,
            *[fragment["end"] for fragment in accepted[:-1]],
        ]
        assert (
            json.loads("".join(fragment["json_fragment"] for fragment in accepted))["content"]
            == archived.content
        )
        assert manager.store.load(loop.session.id).checkpoint().context == final.items
        generation.assert_called_once()
        assert generation.call_args.kwargs["input"] == [history[0], *final.items, pending]
    if outcome == "opaque_checkpoint":
        assert not reduction_attempts
    else:
        assert len(reduction_attempts) == len(crowded_after)
        assert all(0 < limit < 4096 for limit in reduction_attempts)
    if outcome == "oversized_checkpoint":
        assert len(checkpoint_slices) > 1
        contents = "".join(fragment["json_fragment"] for fragment in checkpoint_slices)
        assert json.loads(contents)["content"] == large.items[0].content
    assert manager.store.load(loop.session.id).messages == history


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("outcome", ["fits", "empty", "still_large", "no_headroom", "no_replay"])
def test_dispatch_refits_the_final_slice_summary_beside_the_active_request(
    tmp_path,
    asynchronous,
    outcome,
):
    """Try one final checkpoint reduction and dispatch only with a fitting replay."""
    archived = Message(role="assistant", content="x" * 36_000)
    pending = Message(role="user", content="Continue the saved request. " * 400)
    history = [archived, pending]
    manager = SessionManager(session=Session(messages=deepcopy(history)))
    backend = _backend(layout="leading")
    backend.get_context_window.return_value = backend.get_context_window_async.return_value = 8192
    backend.native_compaction_support = Mock(return_value=False)
    backend.compaction_evidence = OpenAIBackend().compaction_evidence
    loop = Loop.create_default(
        backend,
        session_manager=manager,
        working_directory=tmp_path,
        tool_registry=ToolRegistry([]),
        context_settings=ContextSettings(mode="off"),
    )
    manager.begin_run()
    growing = _portable("Earlier evidence " + "y" * 14_000)
    rolling = _portable("Earlier evidence in progress")
    reduced = _portable("Earlier evidence, compressed")
    accepted = []
    reductions = []

    def count(items, **kwargs):
        """Report an exact fit for the retained request in the no-headroom case."""
        if outcome == "no_headroom" and items == [pending]:
            return 8192 - backend.generation_reserve(8192)
        return None

    backend.count_generation = Mock(side_effect=count)
    backend.count_generation_async = AsyncMock(side_effect=count)
    if outcome == "no_replay":
        backend.can_replay_checkpoint = Mock(side_effect=lambda items, *args, **kwargs: bool(items))

    def compact(items, *, checkpoint_items, hyperparameters, **kwargs):
        """Grow after the final slice, when the active request still needs generation space."""
        if tuple(items) == growing.items:
            assert checkpoint_items == 0
            reductions.append(hyperparameters.output_token_ceiling)
            if outcome == "empty":
                return CompactionResult(items=())
            if outcome == "still_large":
                return growing
            return reduced
        item = items[-1]
        if not isinstance(item, Message) or not item.content.startswith("Historical item excerpt."):
            raise BackendCompactionInputLimitError("The complete history exceeds the limit.")
        assert tuple(items[:checkpoint_items]) == (rolling.items if accepted else ())
        fragment = json.loads(item.content.split("\n", 1)[1])
        accepted.append(fragment)
        return growing if fragment["end"] == fragment["length"] else rolling

    summary = backend.compact_async if asynchronous else backend.compact
    summary.side_effect = compact

    def query():
        """Dispatch the retained request through the selected transport."""
        if asynchronous:
            asyncio.run(loop.agent_runner.query_async())
        else:
            loop.agent_runner.query()

    if outcome == "fits":
        query()
    else:
        with pytest.raises(ProblemException) as error:
            query()
        assert error.value.problem.code == "agent.context_limit"

    assert len(accepted) > 1
    assert json.loads("".join(fragment["json_fragment"] for fragment in accepted)) == {
        "role": "assistant",
        "content": archived.content,
        "context": [],
    }
    generation = backend.get_response_async if asynchronous else backend.get_response
    saved = manager.store.load(loop.session.id)
    assert saved.messages == history
    if outcome == "fits":
        generation.assert_called_once()
        assert generation.call_args.kwargs["input"][-2:] == [*reduced.items, pending]
        assert saved.checkpoint().context == reduced.items
    else:
        generation.assert_not_called()
        assert not saved.compactions
    if outcome in ("no_headroom", "no_replay"):
        assert not reductions
    else:
        assert len(reductions) == 1 and 0 < reductions[0] < 8192


def test_compaction_charges_only_new_input_when_usage_is_known(tmp_path):
    """A small follow-up does not re-estimate a prefix already measured by the model."""
    (tmp_path / "AGENTS.md").write_text("Keep these instructions.", encoding="utf-8")
    backend = _backend(layout="leading")
    backend.get_context_window.return_value = 32768
    backend.compact.return_value = _portable("Previous decisions")
    result = ResponseCompleted(
        items=(Message(role="assistant", content="Recorded."),),
        usage=Usage(input_tokens=1100, output_tokens=100, total_tokens=1200),
    )
    backend.get_response.side_effect = lambda **kwargs: iter((result,))
    loop = Loop.create_default(backend, working_directory=tmp_path, tool_registry=ToolRegistry([]))
    for index in range(8):
        _turn(loop, f"Turn {index} followed by whitespace" + " " * 4200)

    loop.session.context_window = 13000
    _turn(loop, "Small follow-up")

    backend.compact.assert_not_called()
    assert not loop.session.compactions
    assert "Keep these instructions." in backend.get_response.call_args.kwargs["instructions"]


@pytest.mark.parametrize("reused", [False, True])
def test_observed_generation_budget_charges_the_attachment_payload_sent_on_resume(tmp_path, reused):
    """Use hydrated attachment content and deduplication when estimating new input."""
    payload = "1234567890" * 240
    reference = ContextReference(
        kind="file",
        path="numbers.txt",
        content=payload,
        included_bytes=len(payload),
        size_bytes=len(payload),
        truncated=False,
    )
    usage = Usage(input_tokens=5900, output_tokens=100, total_tokens=6000)
    completion = ResponseCompleted(
        items=(Message(role="assistant", content="Recorded."),),
        usage=usage,
    )
    backend = _backend(layout="leading")
    backend.get_response.side_effect = lambda **kwargs: iter((completion,))
    manager = SessionManager(
        session_store=SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="fixture"),
    )
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        session_manager=manager,
        context_settings=ContextSettings(mode="off"),
        tool_registry=ToolRegistry([]),
    )
    manager.add_user_message("First request", (reference,) if reused else ())
    manager.add_response(loop.agent_runner.query())
    manager.add_user_message("Read the attached numbers.", (reference,))
    manager.add_user_message("Continue the same task.")
    manager.load_session(manager.session.id)

    context = loop.agent_runner.request_context
    request = context.prepare(None)
    items = backend.prepare_context(manager.hydrate_context(request.input))
    assert items[-2].context[0].reused is reused
    assert context.occupied_tokens(request, items) == usage.total_tokens + estimate_context(
        items[-2:],
    )


@pytest.mark.parametrize("observed", [2500, 7000])
def test_observed_generation_budget_reestimates_a_prefix_on_a_different_renderer(
    tmp_path,
    observed,
):
    """Check both estimates when new input might change the format of the measured prefix."""
    backend = _backend(layout="leading")
    audio = b"sample audio"
    reference = ContextReference(
        kind="file",
        path="recording.wav",
        content=audio,
        included_bytes=len(audio),
        size_bytes=len(audio),
        truncated=False,
        media_type="audio/wav",
    )

    def preserves_rendering(changes, model):
        """Select a different format for a conversation that adds an audio attachment."""
        return all(not isinstance(item, Message) or not item.context for item in changes)

    backend.preserves_prefix_rendering = preserves_rendering
    completion = ResponseCompleted(
        items=(Message(role="assistant", content="Recorded."),),
        usage=Usage(input_tokens=observed - 100, output_tokens=100),
    )
    backend.get_response.side_effect = lambda **kwargs: iter((completion,))
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        context_settings=ContextSettings(mode="off"),
        tool_registry=ToolRegistry([]),
    )
    _turn(loop, "Review the handoff.\n" + "Keep these earlier notes in view.\n" * 250)
    sessions = loop.agent_runner.session_manager
    sessions.add_user_message("Compare these notes with the recording.", (reference,))
    context = loop.agent_runner.request_context
    request = context.prepare(None)
    items = backend.prepare_context(sessions.hydrate_context(request.input))

    occupied = context.occupied_tokens(request, items)

    assert occupied == max(
        estimate_context(items, instructions=request.instructions),
        observed + estimate_context(items[-1:]),
    )


def test_observed_generation_budget_charges_the_policy_prepared_tool_result(tmp_path):
    """Include the added tokens from redaction when a tool round resumes without a count."""
    backend = _backend(layout="leading")
    backend.prepare_context = OpenAIBackend(api_key="tiny-key").prepare_context
    usage = Usage(input_tokens=5900, output_tokens=100, total_tokens=6000)
    call = ToolCall(call_id="call_lookup", name="lookup", arguments="{}")
    completion = ResponseCompleted(items=(call,), usage=usage)
    backend.get_response.side_effect = lambda **kwargs: iter((completion,))
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        context_settings=ContextSettings(mode="off"),
        tool_registry=ToolRegistry([]),
    )
    _turn(loop, "Find the recorded configuration.")
    runner = loop.agent_runner
    sessions = runner.session_manager
    sessions.add_tool_call(
        call.call_id,
        json.dumps({"ok": True, "result": {"content": "api_key=tiny-key\n" * 100}}),
        str(tmp_path),
        (),
    )
    context = runner.request_context
    request = context.prepare(None)
    items = backend.prepare_context(sessions.hydrate_context(request.input))

    occupied = context.occupied_tokens(request, items)

    assert isinstance(items[-1], ToolResult)
    assert "<redacted:secret>" in items[-1].output
    assert estimate_context(items[-1:]) > estimate_context(request.input[-1:])
    assert occupied == usage.total_tokens + estimate_context(items[-1:])


@pytest.mark.parametrize("keep_prefix", [False, True])
def test_observed_generation_budget_estimates_changed_input_shape(tmp_path, keep_prefix):
    """Re-estimate shorter prepared input even when old messages can fill the gap."""
    backend = _backend(layout="leading")
    completion = ResponseCompleted(
        items=(Message(role="assistant", content="Recorded."),),
        usage=Usage(input_tokens=5900, output_tokens=100, total_tokens=6000),
    )
    backend.get_response.side_effect = lambda **kwargs: iter((completion,))
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        context_settings=ContextSettings(mode="off"),
        tool_registry=ToolRegistry([]),
    )
    _turn(loop, "First request")
    runner = loop.agent_runner
    for text in ("One addition", "Another addition", "Keep this addition"):
        runner.session_manager.add_user_message(text)
    context = runner.request_context
    request = context.prepare(None)
    items = [*request.input[:2], request.input[-1]] if keep_prefix else request.input[-1:]

    occupied = context.occupied_tokens(request, items)

    assert occupied == estimate_context(items, instructions=request.instructions)


@pytest.mark.parametrize("initial_disclosure", ["off", "basic"])
def test_observed_generation_budget_includes_request_guidance_once(tmp_path, initial_disclosure):
    """Reserve newly disclosed guidance and reuse measured guidance when it stays the same."""
    backend = _backend(layout="leading")
    result = ResponseCompleted(
        items=(Message(role="assistant", content="Recorded."),),
        usage=Usage(input_tokens=1100, output_tokens=100, total_tokens=1200),
    )
    backend.get_response.side_effect = lambda **kwargs: iter((result,))
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        context_settings=ContextSettings(mode=initial_disclosure),
        tool_registry=ToolRegistry([]),
    )
    _turn(loop, "First request")
    runner = loop.agent_runner
    runner.session_manager.add_user_message("Follow-up")
    context = runner.request_context
    request = context.prepare(None)
    base = result.usage.total_tokens + estimate_context(request.input[-1:])
    assert context.occupied_tokens(request, request.input) == base

    loop.configure_context(ApplicationSettings(context=ContextSettings(mode="basic")))
    disclosed = context.prepare(None)
    after = context.occupied_tokens(disclosed, disclosed.input)

    assert disclosed.instructions and "<environment_context>" in disclosed.instructions
    guidance = context.rebuild_guidance_tokens(disclosed.window, request=disclosed)
    assert guidance > 0
    assert after == base + (guidance if initial_disclosure == "off" else 0)


@pytest.mark.parametrize("measured", [False, True])
def test_generation_budget_includes_redaction_in_request_guidance(tmp_path, measured):
    """Budget disclosed request guidance as sent when usage only covers the durable prefix."""
    working_directory = tmp_path / "api_key=dummy" / "api_key=dummy"
    working_directory.mkdir(parents=True)
    backend = _backend(layout="leading")
    estimator = OpenAIBackend(api_key="dummy")
    backend.estimate_generation = estimator.estimate_generation
    usage = Usage(input_tokens=1100, output_tokens=100, total_tokens=1200)
    result = ResponseCompleted(items=(Message(role="assistant", content="Recorded."),), usage=usage)
    backend.get_response.side_effect = lambda **kwargs: iter((result,))
    loop = Loop.create_default(
        backend,
        working_directory=working_directory,
        context_settings=ContextSettings(mode="off"),
        tool_registry=ToolRegistry([]),
    )
    _turn(loop, "First request")
    runner = loop.agent_runner
    runner.session_manager.add_user_message("Follow-up")
    loop.configure_context(
        ApplicationSettings(context=ContextSettings(show_workspace_path=True)),
    )
    context = runner.request_context
    request = context.prepare(None)
    continuation = estimate_context(request.input[-1:])
    if measured:
        backend.count_generation = Mock(return_value=usage.total_tokens + continuation)

    occupied = context.occupied_tokens(request, request.input)

    assert "api_key=dummy" in request.instructions
    separate = request.instructions.removeprefix(request.leading)
    prepared = separate.replace("api_key=dummy", "api_key=<redacted:secret>")
    guidance = estimate_context((), instructions=prepared)
    assert guidance > estimate_context((), instructions=separate)
    assert occupied == usage.total_tokens + continuation + guidance


@pytest.mark.parametrize("layout", ["leading", "inline"])
def test_observed_generation_budget_includes_admitted_edits_after_the_last_usage(tmp_path, layout):
    """Account for instruction changes admitted by a response without token usage."""
    policy = tmp_path / "AGENTS.md"
    policy.write_text("Keep the initial rule.", encoding="utf-8")
    backend = _backend(layout=layout)
    usage = Usage(input_tokens=1800, output_tokens=200, total_tokens=2000)
    measured = ResponseCompleted(
        items=(Message(role="assistant", content="Recorded."),),
        usage=usage,
    )
    unmeasured = ResponseCompleted(items=measured.items)
    backend.get_response.side_effect = [iter((measured,)), iter((unmeasured,))]
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        context_settings=ContextSettings(mode="off"),
        tool_registry=ToolRegistry([]),
    )
    _turn(loop, "First request")
    policy.write_text("Use the newly adopted project rule. " * 180, encoding="utf-8")
    _turn(loop, "Take note of the new rule")
    runner = loop.agent_runner
    runner.session_manager.add_user_message("Continue")

    context = runner.request_context
    request = context.prepare(None)
    occupied = context.occupied_tokens(request, request.input)

    assert request.dispatch.revision is None
    if layout == "leading":
        assert "newly adopted project rule" in request.instructions
        assert occupied == estimate_context(request.input, instructions=request.instructions)
    else:
        assert any(
            "newly adopted project rule" in item.content
            for item in request.input[-4:]
            if isinstance(item, DeveloperInput)
        )
        assert occupied == usage.total_tokens + estimate_context(request.input[-4:])


def test_observed_generation_budget_estimates_the_full_prompt_for_zero_usage(tmp_path):
    """An empty usage report cannot stand in for the measured cost of a nonempty prefix."""
    backend = _backend(layout="leading")
    completion = ResponseCompleted(
        items=(Message(role="assistant", content="Recorded."),),
        usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0),
    )
    backend.get_response.side_effect = lambda **kwargs: iter((completion,))
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        context_settings=ContextSettings(mode="off"),
        tool_registry=ToolRegistry([]),
    )
    _turn(loop, "Initial project details " * 300)
    runner = loop.agent_runner
    runner.session_manager.add_user_message("Continue")

    context = runner.request_context
    request = context.prepare(None)
    occupied = context.occupied_tokens(request, request.input)

    assert occupied == estimate_context(request.input, instructions=request.instructions)


@pytest.mark.parametrize("restore", [False, True])
@pytest.mark.parametrize("disclosure", ["off", "basic"])
def test_observed_generation_budget_preserves_the_native_checkpoint_cost(
    tmp_path,
    restore,
    disclosure,
):
    """Reuse a measured native replay and budget the current guidance once after zero usage."""
    backend = _backend(layout="leading")
    backend.get_context_window.return_value = 32_768
    options = {
        "working_directory": tmp_path,
        "context_settings": ContextSettings(mode=disclosure),
        "tool_registry": ToolRegistry([]),
    }
    loop = Loop.create_default(backend, **options)
    for index in range(7):
        _turn(loop, f"Record observation {index}.")
    native = CompactionContextItem(
        route=backend.route,
        model="model",
        data={"type": "compaction", "encrypted_content": "opaque checkpoint"},
    )
    measured = 30_000
    backend.compact.return_value = CompactionResult(items=(native,))
    backend.count_generation = Mock(return_value=measured)
    assert loop.agent_runner.compaction.compact()
    zero_usage = ResponseCompleted(
        items=(Message(role="assistant", content="Recorded."),),
        usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0),
    )
    backend.get_response.side_effect = lambda **kwargs: iter((zero_usage,))
    _turn(loop, "Continue from the checkpoint.")

    if restore:
        payload = json.loads(loop.session.serialize())
        payload.update(tokens=0, usage_boundary=len(loop.session.messages))
        loop = Loop.create_default(
            backend,
            session=Session.deserialize(json.dumps(payload)),
            **options,
        )
    backend.count_generation.return_value = None
    runner = loop.agent_runner
    runner.session_manager.add_user_message("Next request.")
    context = runner.request_context
    request = context.prepare(None)
    occupied = context.occupied_tokens(request, request.input)

    assert native in request.input
    guidance = context.rebuild_guidance_tokens(request.window, request=request)
    assert bool(guidance) is (disclosure == "basic")
    assert occupied == measured + estimate_context(request.input[-3:]) + guidance


def test_observed_generation_budget_includes_effort_added_after_a_checkpoint(tmp_path):
    """Include a reasoning update placed before the replayed tail after compaction."""
    backend = _backend()
    backend.supports_reasoning_updates = lambda model: True
    backend.count_generation = Mock(return_value=2500)
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        context_settings=ContextSettings(mode="off"),
        reasoning_effort="low",
        tool_registry=ToolRegistry([]),
    )
    runner = loop.agent_runner
    runner.session_manager.add_user_message("Earlier request")
    assert runner.compaction.compact()
    loop.apply_runtime_settings(
        "app.reasoning_effort",
        ApplicationSettings.model_validate({"app": {"reasoning_effort": "high"}}),
    )
    _turn(loop, "Continue after compaction")
    backend.count_generation.return_value = None
    runner.session_manager.add_user_message("Next request")

    context = runner.request_context
    request = context.prepare(None)
    occupied = context.occupied_tokens(request, request.input)

    update = ReasoningConfiguration("high")
    assert request.input[1] == update
    assert occupied == 2500 + estimate_context([update, *request.input[-3:]])


def test_shorter_leading_instructions_release_context_before_automatic_compaction(tmp_path):
    """Shorter leading instructions release measured budget with the default tools pinned."""
    policy = tmp_path / "AGENTS.md"
    policy.write_text("Keep every synthetic record in the leading policy. " * 320)
    backend = _backend(layout="leading")
    backend.get_context_window.return_value = 32768
    backend.compact.return_value = _portable("Previous decisions")
    usage = Usage(input_tokens=7900, output_tokens=100, total_tokens=8000)
    result = ResponseCompleted(items=(Message(role="assistant", content="Recorded."),), usage=usage)
    backend.get_response.side_effect = lambda **kwargs: iter((result,))
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        tool_registry=ToolRegistry(BUILTIN_TOOLS),
    )
    for index in range(7):
        _turn(loop, f"Turn {index}")
    window = loop.session.window
    previous = backend.get_response.call_args.kwargs["input"]
    loop.agent_runner.compaction.reserve_tokens = 32768 - usage.total_tokens - 10
    policy.write_text("Keep this shorter instruction.")
    backend.count_generation = Mock(return_value=7800)

    _turn(loop, "Continue.")

    backend.compact.assert_not_called()
    assert not loop.session.compactions
    assert loop.session.window == window
    request = backend.get_response.call_args.kwargs
    assert request["input"][: len(previous)] == previous
    assert "Keep this shorter instruction." in request["instructions"]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("grows", [False, True])
def test_automatic_summary_uses_the_rebuild_instruction_budget(tmp_path, asynchronous, grows):
    """Count the history that fits around the instructions a rebuild would actually adopt."""
    policy = tmp_path / "AGENTS.md"
    shorter = "Preserve the release record."
    longer = "Preserve approved release records for every synthetic test item. " * 140
    policy.write_text(shorter if grows else longer, encoding="utf-8")
    backend = _backend(layout="leading")
    backend.get_context_window.return_value = backend.get_context_window_async.return_value = 8400
    backend.count_generation = Mock(return_value=1000)
    backend.count_generation_async = AsyncMock(return_value=1000)
    backend.compact.return_value = backend.compact_async.return_value = _portable("Saved release.")
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        tool_registry=ToolRegistry([]),
        context_settings=ContextSettings(mode="off"),
    )
    for index in range(6):
        _turn(loop, f"Settled request {index}")
    marker = "Release record at the retention boundary."
    _turn(loop, marker + "=" * 9000)
    policy.write_text(longer if grows else shorter, encoding="utf-8")
    summaries = []

    def measure(items, **kwargs):
        """Report a full summary budget when the release record needs archiving."""
        archives_record = any(
            isinstance(item, Message) and marker in item.content for item in items
        )
        summaries.append(archives_record)
        return CompactionHeadroom(0 if archives_record else 1, measured=True)

    backend.compaction_headroom.side_effect = measure
    backend.compaction_headroom_async.side_effect = measure

    if asynchronous:
        asyncio.run(_turn_async(loop, "Continue."))
    else:
        _turn(loop, "Continue.")

    assert summaries == [grows]
    assert bool(loop.session.compactions) is grows


def test_unfit_rebuild_instructions_allow_fitting_generation(tmp_path):
    """New settings that cannot fit a rebuild leave the admitted request usable."""
    backend = _backend(layout="leading")
    backend.get_context_window.return_value = 32_768
    backend.count_generation = Mock(return_value=1000)
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        instructions_manager=InstructionsManager(
            project_instructions="Keep the record.",
            max_bytes=12_000,
        ),
        tool_registry=ToolRegistry([]),
        context_settings=ContextSettings(mode="off"),
    )
    _turn(loop, "First request")
    loop.configure_context(
        ApplicationSettings.model_validate(
            {"app": {"agent_name": "x" * 12_000}, "context": {"mode": "off"}},
        ),
    )

    _turn(loop, "Continue.")

    assert backend.get_response.call_count == 2
    backend.compact.assert_not_called()
    assert not loop.session.compactions


@pytest.mark.parametrize("retained", ["history", "tools", "opaque"])
def test_shorter_leading_instructions_keep_retained_context_in_budget(tmp_path, retained):
    """A byte-based shrink estimate cannot erase measured history or opaque replay."""
    policy = tmp_path / "AGENTS.md"
    policy.write_text("Keep these markers." + " " * 12300 + "Keep this marker too.")
    backend = _backend(layout="leading")
    capacity = 32768
    backend.get_context_window.return_value = capacity
    context_tokens = 7028 if retained == "tools" else 2028
    usage = Usage(input_tokens=context_tokens - 8, output_tokens=8, total_tokens=context_tokens)
    reply = ResponseCompleted(items=(Message(role="assistant", content="Recorded."),), usage=usage)
    backend.get_response.side_effect = lambda **kwargs: iter((reply,))
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        tool_registry=ToolRegistry(BUILTIN_TOOLS if retained == "tools" else ()),
        context_settings=ContextSettings(mode="off"),
    )
    for index in range(7):
        _turn(loop, f"Turn {index}. " + "The stage retained a sample. " * 25)
    compaction = loop.agent_runner.compaction
    if retained == "opaque":
        native = CompactionContextItem(data={"type": "compaction", "encrypted_content": "opaque"})
        backend.compact.return_value = CompactionResult(items=(native,))
        backend.count_generation = Mock(return_value=30000)
        assert compaction.compact()
        backend.count_generation.side_effect = [None, 30000, 30000]
    previous = loop.session.checkpoint()
    backend.compact.return_value = _portable("Previous decisions")
    compaction.reserve_tokens = capacity - loop.session.tokens - 80
    policy.write_text("Keep these markers. Keep this marker too.")

    _turn(loop, "Next sample. " + "Preserve this label in the synthetic note. " * 50)

    checkpoint = loop.session.checkpoint()
    assert checkpoint is not None and checkpoint != previous
    assert checkpoint.boundary == len(loop.session.messages) - 1


@pytest.mark.parametrize("grows", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_provider_count_decides_threshold_after_leading_instruction_rewrite(
    tmp_path,
    grows,
    asynchronous,
):
    """Use the rendered count even when instruction bytes move in the opposite direction."""
    policy = tmp_path / "AGENTS.md"
    padded = "Before" + " " * 12300 + "after."
    substantive = "Keep the sample and record its outcome. " * 130
    policy.write_text(padded if grows else substantive, encoding="utf-8")
    backend = _backend(layout="leading")
    backend.get_context_window.return_value = 32768
    backend.get_context_window_async.return_value = 32768
    backend.compact.return_value = _portable("Previous decisions")
    backend.compact_async.return_value = _portable("Previous decisions")
    observed = 2028 if grows else 2903
    reply = ResponseCompleted(
        items=(Message(role="assistant", content="Recorded."),),
        usage=Usage(input_tokens=observed - 8, output_tokens=8, total_tokens=observed),
    )
    backend.get_response.side_effect = lambda **kwargs: iter((reply,))

    async def respond(**kwargs):
        """Report the measured usage for the original instruction prefix."""
        yield reply

    backend.get_response_async.side_effect = respond
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        tool_registry=ToolRegistry([]),
        context_settings=ContextSettings(mode="off"),
    )
    for index in range(7):
        _turn(loop, f"Turn {index}.")
    compaction = loop.agent_runner.compaction
    compaction.reserve_tokens = 32768 - observed - 80
    policy.write_text(substantive if grows else padded, encoding="utf-8")
    measured = 2913 if grows else 2038
    backend.count_generation = Mock(return_value=measured)
    backend.count_generation_async = AsyncMock(return_value=measured)

    if asynchronous:
        asyncio.run(_turn_async(loop, "Continue."))
    else:
        _turn(loop, "Continue.")

    assert bool(loop.session.compactions) is grows
    count = backend.count_generation_async if asynchronous else backend.count_generation
    assert "Continue." == count.call_args_list[0].args[0][-1].content
    assert (substantive.strip() if grows else padded) in count.call_args_list[0].kwargs[
        "instructions"
    ]


@pytest.mark.parametrize("grows", [False, True])
def test_leading_rewrite_reestimates_the_replay_when_counting_is_unavailable(tmp_path, grows):
    """A rewritten leading field invalidates the previous measurement of the replay."""
    policy = tmp_path / "AGENTS.md"
    short = "Record the outcome."
    long = "Keep the relevant sample and record its outcome in the fixture. " * 150
    policy.write_text(short if grows else long, encoding="utf-8")
    backend = _backend(layout="leading")
    capacity = 32768
    backend.get_context_window.return_value = capacity
    backend.compact.return_value = _portable("Previous decisions")
    observed = 1850 if grows else 6000
    reply = ResponseCompleted(
        items=(Message(role="assistant", content="Recorded."),),
        usage=Usage(input_tokens=observed - 8, output_tokens=8, total_tokens=observed),
    )
    backend.get_response.side_effect = lambda **kwargs: iter((reply,))
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        tool_registry=ToolRegistry([]),
        context_settings=ContextSettings(mode="off"),
    )
    owner = loop.agent_runner.session_manager
    owner.add_user_message("Read the fixture")
    owner.add_message(ToolCall(call_id="fixture", name="read_text_file", arguments="{}"))
    owner.add_message(ToolResult(call_id="fixture", output="Sample found"))
    for index in range(7):
        _turn(loop, f"Turn {index}.")
    assert loop.session.tokens == observed
    loop.agent_runner.compaction.reserve_tokens = capacity - 3300
    policy.write_text(long if grows else short, encoding="utf-8")

    _turn(loop, "Continue.")

    assert bool(loop.session.compactions) is grows


@pytest.mark.parametrize("asynchronous", [False, True])
def test_compaction_uses_the_same_route_and_replay_checks_as_generation(tmp_path, asynchronous):
    """History reaches a replacement route only after authorization and portable projection."""
    origin = _backend()
    origin.get_context_window.return_value = 32768
    loop = Loop.create_default(origin, working_directory=tmp_path)
    _turn(loop, "Saved user task")
    for index in range(6):
        _turn(loop, f"Saved turn {index}")
    checkpoint = CompactionContextItem(
        route=origin.route,
        model="model",
        data={"type": "compaction", "encrypted_content": "opaque checkpoint"},
    )
    origin.compact.return_value = CompactionResult(items=(checkpoint,))
    origin.count_generation = Mock(return_value=1200)
    assert loop.agent_runner.compaction.compact()
    _turn(loop, "Continue on the same route")
    bound = origin.get_response.call_args.kwargs["input"]
    assert checkpoint in bound
    loop.agent_runner.session_manager.add_message(
        Reasoning(content="Private", encrypted_content="opaque"),
    )

    replacement = _backend(route="other")
    replacement.compact.return_value = _portable("Portable summary")
    replacement.compact_async = AsyncMock(return_value=_portable("Portable summary"))
    resumed = Loop.create_default(
        replacement,
        working_directory=tmp_path,
        session=Session.deserialize(loop.session.serialize()),
    )
    compaction = resumed.agent_runner.compaction
    transport = replacement.compact_async if asynchronous else replacement.compact

    def compact():
        """Exercise the compactor's public boundary."""
        return asyncio.run(compaction.compact_async()) if asynchronous else compaction.compact()

    with pytest.raises(ProblemException, match="saved model route is unavailable"):
        compact()
    transport.assert_not_called()

    settings = ApplicationSettings.model_validate({"app": {"model": "model"}})
    if asynchronous:
        asyncio.run(resumed.apply_runtime_settings_async("app.model", settings))
    else:
        resumed.apply_runtime_settings("app.model", settings)
    assert compact()
    sent = transport.call_args.args[0]
    assert sent[0] == Message(role="assistant", content="Recorded.")
    assert all(isinstance(item, Message) for item in sent)
    assert resumed.session.compactions[-1].context == _portable("Portable summary").items
    assert resumed.session.window.route == replacement.route


@pytest.mark.parametrize(
    ("layout", "settings", "eligible"),
    [
        ("leading", ContextSettings(mode="off"), True),
        ("leading", ContextSettings(), False),
        ("inline", ContextSettings(mode="off"), True),
        ("inline", ContextSettings(), True),
        ("suffix", ContextSettings(show_country=True, country="LU"), True),
        ("leading", ContextSettings(show_country=True, country="LU"), False),
        ("leading", ContextSettings(show_workspace_path=True), False),
    ],
)
def test_compaction_projects_only_the_generation_prefix_without_request_guidance(
    tmp_path,
    layout,
    settings,
    eligible,
):
    """Keep cache-eligible prompt inputs while excluding automatic generation guidance."""

    @tool
    def lookup() -> str:
        """Return the catalog status."""
        return "available"

    backend = _backend(layout=layout)
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        context_settings=settings,
        tool_registry=ToolRegistry([lookup]),
        reasoning_effort="none",
    )
    context = loop.agent_runner.request_context
    _turn(loop, "First request")
    _turn(loop, "Retained request")
    sent = backend.get_response.call_args.kwargs

    replay = context.compaction_prompt(context.capture(), before=2, input_budget=8192)

    if not eligible:
        assert replay is None
    else:
        if layout == "suffix":
            assert "country: LU" in sent["instructions"]
            assert replay.instructions is None
        else:
            assert replay.instructions == sent["instructions"]
        request_end = -2 if layout == "inline" and settings.mode != "off" else -1
        assert replay.items == sent["input"][:request_end]
        assert all("<environment_context>" not in item.content for item in replay.items)
        assert all(
            not isinstance(item, Message) or item.content != "Retained request"
            for item in replay.items
        )
        assert replay.tools == sent["tools"]
        assert len(replay.tools) == 1
        assert replay.hyperparameters == sent["hyperparameters"]


def test_trailing_environment_allows_append_to_reuse_the_full_stable_prefix(tmp_path):
    """Reuse the dispatched history without its request-local environment item."""
    backend = _backend(layout="leading")
    backend.supports_trailing_guidance = lambda model: True
    reply = ResponseCompleted(
        items=(Message(role="assistant", content="Recorded."),),
        usage=Usage(input_tokens=1800, output_tokens=20),
    )
    backend.get_response.side_effect = lambda **kwargs: iter((reply,))
    loop = Loop.create_default(backend, working_directory=tmp_path)
    context = loop.agent_runner.request_context
    _turn(loop, "First request")
    _turn(loop, "Retained request")
    request = backend.get_response.call_args.kwargs
    position = loop.session.model_dispatches(loop.session.window)[-1].position

    replay = context.compaction_prompt(
        context.capture(),
        before=2,
        input_budget=8192,
        replay_end=position,
    )

    assert "<environment_context>" in request["input"][-1].content
    assert replay.items == request["input"][:-1]
    assert replay.instructions == request["instructions"]
    assert replay.retained_tail == 1
    assert replay.input_token_estimate_is_upper_bound
    assert "<environment_context>" not in loop.session.serialize()


def test_rebuilt_context_keeps_generation_input_and_tool_catalog_unchanged(tmp_path):
    """Send ordinary user and tool-result messages after a rebuild with stable instructions."""

    @tool
    def list_records() -> str:
        """Return the catalog index."""
        return "index"

    @tool
    def find_record(namespace: str, key: str) -> str:
        """Return the selected catalog record."""
        return f"{namespace}/{key}"

    backend = _backend(layout="leading")
    backend.compact.return_value = _portable("Continue inspecting the import history.")
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        context_settings=ContextSettings(mode="off"),
        tool_registry=ToolRegistry([list_records, find_record]),
    )
    runner = loop.agent_runner
    context = runner.request_context
    assert context.rebuild_guidance_tokens(context.capture()) == 0
    for index in range(6):
        _turn(loop, f"Earlier request {index}")
    earlier = backend.get_response.call_args.kwargs
    tools = earlier["tools"]
    assert runner.compaction.compact()

    user_text = "Call list_records. Explain this instruction to a new operator."
    _turn(loop, user_text)
    sent = backend.get_response.call_args.kwargs
    replay = context.compaction_prompt(
        context.capture(),
        before=len(loop.session.messages),
        input_budget=8192,
    )

    assert sent["input"][-1] == Message(role="user", content=user_text)
    controls = sent["hyperparameters"]
    assert controls == replace(
        earlier["hyperparameters"],
        output_token_ceiling=controls.output_token_ceiling,
    )
    assert replay.items[:-1] == sent["input"]
    assert replay.instructions == sent["instructions"]
    assert replay.tools == sent["tools"] == tools

    owner = runner.session_manager
    owner.add_user_message("Comprueba la entrada R-2 del catálogo regional.")
    owner.begin_run()
    call = ToolCall(
        name="find_record",
        arguments='{"namespace": "regional", "key": "R-2"}',
        call_id="lookup",
    )
    owner.add_message(call)
    owner.add_tool_call(call.call_id, '{"ok": true, "result": "regional/R-2"}', str(tmp_path), ())
    runner.query()

    resumed = backend.get_response.call_args.kwargs
    assert isinstance(resumed["input"][-1], ToolResult)
    assert resumed["instructions"] == sent["instructions"]
    assert resumed["tools"] == tools


def test_compaction_prefix_declines_unadmitted_or_replaced_instruction_sources(tmp_path):
    """Only reuse guidance belonging to the authorized and already admitted generation window."""
    guide = tmp_path / "AGENTS.md"
    guide.write_text("Old workspace guidance", encoding="utf-8")
    loop = Loop.create_default(
        _backend(layout="leading"),
        working_directory=tmp_path,
        context_settings=ContextSettings(mode="off"),
    )
    context = loop.agent_runner.request_context
    owner = loop.agent_runner.session_manager
    window = context.capture()

    assert context.compaction_prompt(window, before=0, input_budget=8192) is None
    owner.commit_model_window(owner.session.id, None, None, window)
    assert context.compaction_prompt(context.capture(), before=0, input_budget=8192) is None
    _turn(loop, "Continue")
    guide.write_text("Replacement workspace guidance", encoding="utf-8")

    assert context.compaction_prompt(context.capture(), before=2, input_budget=8192) is None


@pytest.mark.parametrize("case", ["settled", "tool", "budget", "unsettled", "required_oversized"])
def test_compaction_stops_at_the_coverage_boundary(tmp_path, case):
    """Keep only covered history even when measured usage could fit more recent input."""
    backend = _backend(layout="leading")
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        context_settings=ContextSettings(mode="off"),
    )
    _turn(loop, "Earlier task")
    runner = loop.agent_runner
    reply = (
        ToolCall(name="lookup", arguments="{}", call_id="call_pending")
        if case == "tool"
        else Message(role="assistant", content="Latest authorized reply")
    )
    backend.get_response.side_effect = lambda **kwargs: iter(
        (ResponseCompleted(items=(reply,), usage=Usage(total_tokens=7000)),),
    )
    _turn(loop, "Recent request")
    recent = list(loop.session.messages)
    if case != "tool":
        runner.session_manager.add_user_message("New input beyond the warm prefix")
    if case == "unsettled":
        runner.query()
    if case == "required_oversized":
        runner.session_manager.add_message(Message(role="assistant", content="Completed."))
    context = runner.request_context

    replay = context.compaction_prompt(
        context.capture(),
        before=len(loop.session.messages) if case == "required_oversized" else 2,
        input_budget=6000 if case in ("budget", "required_oversized") else 8192,
    )

    if case in ("unsettled", "required_oversized"):
        assert replay is None
        return
    assert replay.items == recent[:2]
    assert replay.input_token_estimate == (None if case == "budget" else 7000)
    assert replay.input_token_estimate_is_upper_bound == (case != "budget")


@pytest.mark.parametrize("output_tokens", [None, 1500])
def test_compaction_uses_input_usage_only_through_the_dispatch_boundary(tmp_path, output_tokens):
    """Use measured input for a shorter cached prefix, then include any replayed output."""
    backend = _backend(layout="leading")
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        context_settings=ContextSettings(mode="off"),
    )
    _turn(loop, "Prepare the handoff.")
    response = ResponseCompleted(
        items=(Message(role="assistant", content="Handoff recorded."),),
        usage=Usage(input_tokens=5500, output_tokens=output_tokens),
    )
    backend.get_response.side_effect = lambda **kwargs: iter((response,))
    _turn(loop, "Record the review results.")
    context = loop.agent_runner.request_context
    window = context.capture()
    before_reply = len(loop.session.messages) - 1

    prefix = context.compaction_prompt(window, before=before_reply, input_budget=6000)
    extended = context.compaction_prompt(window, before=before_reply + 1, input_budget=8192)

    assert prefix.items == backend.get_response.call_args.kwargs["input"]
    assert prefix.input_token_estimate == 5500
    assert not prefix.input_token_estimate_is_upper_bound
    assert extended.items[-1] == response.items[0]
    assert extended.input_token_estimate == (None if output_tokens is None else 7000)
    assert extended.input_token_estimate_is_upper_bound == (output_tokens is not None)


def test_compaction_has_no_optional_tail_when_replay_omits_an_orphan_result(tmp_path):
    """Keep the rendered prefix unchanged when newer legacy history adds no model input."""
    first = Message(role="user", content="Opening request")
    orphan = ToolResult(call_id="orphan", output="An imported result without its call")
    checkpoint = Compaction(
        id="rebuilt",
        created_at=datetime.now(UTC),
        boundary=1,
        model="model",
        context=(),
        coverage=CompactionCoverage(cut=0, opening=(), tail=(0,)),
        instructions=InstructionSnapshot(working_directory=str(tmp_path), content=None, digest=""),
    )
    owner = SessionManager(session=Session(messages=[first, orphan], compactions=[checkpoint]))
    backend = _backend(layout="leading")
    response = ResponseCompleted(usage=Usage(input_tokens=5500))
    backend.get_response.side_effect = lambda **kwargs: iter((response,))
    loop = Loop.create_default(
        backend,
        session_manager=owner,
        working_directory=tmp_path,
        context_settings=ContextSettings(mode="off"),
    )
    runner = loop.agent_runner
    owner.add_response(runner.query())
    context = runner.request_context

    replay = context.compaction_prompt(
        context.capture(),
        before=1,
        input_budget=8192,
        replay_end=2,
    )

    assert replay.items == backend.get_response.call_args.kwargs["input"] == [first]
    assert replay.retained_tail == 0


def test_compaction_does_not_size_an_unmetered_dispatch_from_an_older_reply(tmp_path):
    """Keep the reusable prefix without using usage from before its instruction rewrite."""
    guide = tmp_path / "AGENTS.md"
    guide.write_text("Keep the handoff brief.", encoding="utf-8")
    backend = _backend(layout="leading")
    measured = ResponseCompleted(
        items=(Message(role="assistant", content="Handoff recorded."),),
        usage=Usage(total_tokens=7000),
    )
    backend.get_response.side_effect = lambda **kwargs: iter((measured,))
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        context_settings=ContextSettings(mode="off"),
    )
    _turn(loop, "Prepare the handoff.")
    runner = loop.agent_runner
    context = runner.request_context
    boundary = loop.session.usage_boundary
    original = context.compaction_prompt(context.capture(), before=boundary, input_budget=8192)
    assert original.input_token_estimate == 7000

    guide.write_text("Include the open decisions in the handoff.", encoding="utf-8")
    backend.get_response.side_effect = lambda **kwargs: iter((ResponseCompleted(),))
    runner.session_manager.add_response(runner.query())
    sent = backend.get_response.call_args.kwargs

    replay = context.compaction_prompt(context.capture(), before=boundary, input_budget=8192)

    assert loop.session.usage_boundary == boundary == len(loop.session.messages)
    assert replay.items == sent["input"]
    assert replay.instructions == sent["instructions"]
    assert replay.instructions != original.instructions
    assert replay.input_token_estimate is None


def test_compaction_declines_a_prefix_with_outdated_inline_instructions(tmp_path):
    """Avoid reviving superseded instructions by slicing before their revision."""
    guide = tmp_path / "AGENTS.md"
    guide.write_text("Original project guidance", encoding="utf-8")
    backend = _backend(layout="inline")
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        context_settings=ContextSettings(mode="off"),
    )
    _turn(loop, "Earlier task")
    guide.write_text("Current project guidance", encoding="utf-8")
    pending = ToolCall(name="lookup", arguments="{}", call_id="call_pending")
    response = ResponseCompleted(items=(pending,), usage=Usage(total_tokens=3000))
    backend.get_response.side_effect = lambda **kwargs: iter((response,))
    _turn(loop, "Look up the current result")
    request = backend.get_response.call_args.kwargs
    context = loop.agent_runner.request_context

    replay = context.compaction_prompt(context.capture(), before=2, input_budget=8192)

    sent = request["input"]
    assert "Current project guidance" in sent[-1].content
    assert replay is None


def test_compaction_respects_the_leading_guidance_from_the_last_dispatch(tmp_path):
    """Tie leading disclosure to the matching dispatch across edits and durable admission."""
    backend = _backend(layout="leading")
    loop = Loop.create_default(backend, working_directory=tmp_path)
    context = loop.agent_runner.request_context
    _turn(loop, "First request")
    loop.configure_context(ApplicationSettings(context=ContextSettings(mode="off")))

    assert context.compaction_prompt(context.capture(), before=2, input_budget=8192) is None

    owner = loop.agent_runner.session_manager
    owner.add_user_message("New request with automatic facts disabled")
    request = context.prepare(None)
    owner.commit_model_window(
        request.session_id,
        request.previous_window,
        request.previous_checkpoint,
        request.window,
        dispatch=request.dispatch,
    )
    assert context.compaction_prompt(context.capture(), before=2, input_budget=8192) is None

    response = loop.agent_runner.query()
    owner.add_response(response)
    replay = context.compaction_prompt(context.capture(), before=2, input_budget=8192)
    assert replay.instructions == request.instructions
    assert replay.items == loop.session.messages[:2]


@pytest.mark.parametrize("change", ["resume", "client", "renderer"])
def test_compaction_waits_for_a_settled_request_from_the_current_renderer(tmp_path, change):
    """Use isolated compaction until the current renderer settles a request with known guidance."""
    backend = _backend(layout="leading")
    settings = {"working_directory": tmp_path, "context_settings": ContextSettings(mode="off")}
    loop = Loop.create_default(backend, **settings)
    _turn(loop, "First request")

    if change == "resume":
        loop = Loop.create_default(
            backend,
            session=Session.deserialize(loop.session.serialize()),
            **settings,
        )
    elif change == "client":
        backend = _backend(layout="leading")
        loop.replace_backend(backend)
    else:
        backend.token_count_scope = lambda model: "different rendering"
    context = loop.agent_runner.request_context

    assert context.compaction_prompt(context.capture(), before=2, input_budget=8192) is None
    _turn(loop, "Warm the current renderer")
    replay = context.compaction_prompt(context.capture(), before=2, input_budget=8192)
    assert replay.instructions == backend.get_response.call_args.kwargs["instructions"]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("capacity", [None, 8192])
def test_compaction_reuses_the_format_that_sent_generation(tmp_path, asynchronous, capacity):
    """Keep a renderer change during a reply from certifying the old prefix or usage."""
    validators = []
    renderer = "original"
    submitted = []
    backend = _backend(layout="leading")
    backend.token_count_scope = lambda model: renderer
    backend.get_context_window.return_value = capacity
    backend.get_context_window_async.return_value = capacity

    @contextmanager
    def request_validation(validate):
        """Apply the request owner's guard immediately before sending input."""
        validators.append(validate)
        try:
            yield
        finally:
            validators.pop()

    def submit(request):
        """Change renderer capability after the first request has been submitted."""
        nonlocal renderer
        for validate in validators:
            validate()
        submitted.append(request)
        usage = Usage(total_tokens=6000) if renderer == "original" else Usage()
        renderer = "replacement"
        return ResponseCompleted(items=(Message(role="assistant", content="Done."),), usage=usage)

    def respond(**request):
        """Yield the reply from the submitted synchronous request."""
        yield submit(request)

    async def respond_async(**request):
        """Yield the reply from the submitted asynchronous request."""
        yield submit(request)

    backend.request_validation = request_validation
    backend.get_response.side_effect = respond
    backend.get_response_async.side_effect = respond_async
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        context_settings=ContextSettings(mode="off"),
        tool_registry=ToolRegistry([]),
    )

    def turn(text):
        """Send and settle a turn through the selected public runner path."""
        if asynchronous:
            asyncio.run(_turn_async(loop, text))
        else:
            _turn(loop, text)

    context = loop.agent_runner.request_context
    turn("First request")
    assert context.compaction_prompt(context.capture(), before=2, input_budget=8192) is None
    turn("Warm the replacement renderer")
    replay = context.compaction_prompt(context.capture(), before=2, input_budget=8192)
    assert replay.instructions == submitted[-1]["instructions"]
    if capacity is not None:
        request = submitted[-1]
        estimated = backend.estimate_generation(
            request["input"],
            instructions=request["instructions"],
            tools=request["tools"],
            model=request["model"],
        )
        assert request["hyperparameters"].output_token_ceiling == capacity - estimated


def test_compaction_waits_for_a_matching_reasoning_prefix_after_a_live_setting_change(tmp_path):
    """Use isolated compaction until generation admits the changed request-level reasoning."""
    backend = _backend(layout="leading")
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        context_settings=ContextSettings(mode="off"),
        reasoning_effort="none",
    )
    context = loop.agent_runner.request_context
    _turn(loop, "First request")
    loop.apply_runtime_settings(
        "app.reasoning_effort",
        ApplicationSettings(app={"reasoning_effort": "low"}),
    )

    assert context.compaction_prompt(context.capture(), before=2, input_budget=8192) is None

    _turn(loop, "Warm the new rendering")
    replay = context.compaction_prompt(context.capture(), before=2, input_budget=8192)
    assert replay.hyperparameters == backend.get_response.call_args.kwargs["hyperparameters"]
    assert replay.hyperparameters.reasoning_effort == "low"


def test_slash_skill_state_persists_before_next_revision(tmp_path):
    """Activation and deactivation persist as state before model-only replay is updated."""
    skill = tmp_path / ".agents" / "skills" / "demo"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: demo\ndescription: Demo skill.\n---\nFollow the demo procedure.\n",
        encoding="utf-8",
    )
    backend = _backend()
    tools = ToolRegistry([activate_skill, manage_skills])
    loop = Loop.create_default(backend, working_directory=tmp_path, tool_registry=tools)
    _turn(loop, "Initial turn")
    assert loop.command_manager.handle_user_command("/use demo")
    assert Session.deserialize(loop.session.serialize()).active_skills[0][0] == "demo"
    assert all(record.revision is None for record in loop.session.dispatches)
    _turn(loop, "Use the skill")
    assert (
        "Follow the demo procedure." in backend.get_response.call_args.kwargs["input"][-1].content
    )
    _turn(loop, "Continue with the recorded result")
    followup = backend.get_response.call_args.kwargs["input"]
    assert any(
        isinstance(item, DeveloperInput) and "Follow the demo procedure." in item.content
        for item in followup
    )
    assert Session.deserialize(loop.session.serialize()).active_skills[0][0] == "demo"
    assert loop.command_manager.handle_user_command("/skills deactivate demo")
    assert Session.deserialize(loop.session.serialize()).active_skills == []
    assert loop.command_manager.handle_user_command("/skills activate demo")
    assert loop.command_manager.handle_user_command("/skills deactivate-all")
    assert Session.deserialize(loop.session.serialize()).active_skills == []
    _turn(loop, "Continue without it")
    assert (
        '"deactivate": ["active_skill:'
        in backend.get_response.call_args.kwargs["input"][-1].content
    )


def test_skill_tools_follow_discovered_capabilities(tmp_path):
    """Offer skill operations only when a catalog exists, including after discovery."""
    backend = _backend()
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        tool_registry=ToolRegistry([read_text_file, activate_skill, manage_skills]),
    )
    _turn(loop, "Inspect the project")
    context = loop.agent_runner.request_context
    original = loop.session.window
    assert original is not None
    assert {tool.name for tool in original.tools} == {"read_text_file"}

    skill = tmp_path / ".agents" / "skills" / "inspection"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: inspection\ndescription: Inspect project files.\n---\nRead the target.\n",
        encoding="utf-8",
    )
    loop.agent_runner.session_manager.add_user_message("Use the inspection skill")
    request = context.prepare(None)
    assert request.window.id != original.id
    assert {tool.name for tool in request.window.tools} == {
        "read_text_file",
        "activate_skill",
        "manage_skills",
    }
    context.verify(request)


def test_retries_reuse_the_same_ephemeral_environment_sample(tmp_path, monkeypatch):
    """A retry uses the same policy-prepared date until a distinct request is admitted."""
    moments = Mock(
        side_effect=[
            datetime(2026, 11, 22, 23, 59, tzinfo=UTC),
            datetime(2026, 11, 23, 0, 1, tzinfo=UTC),
        ],
    )
    monkeypatch.setattr("loop.agent.context.utc_now", moments)
    backend = _backend()
    response = ResponseCompleted(items=(Message(role="assistant", content="Done."),))
    backend.get_response.side_effect = [
        BackendConnectionError("transport lost", provider="test", operation="generation"),
        iter((response,)),
        iter((response,)),
    ]
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        context_settings=ContextSettings(timezone="UTC"),
    )
    runner = loop.agent_runner
    runner.session_manager.add_user_message("Current task")
    with pytest.raises(BackendConnectionError):
        runner.query()
    first = backend.get_response.call_args.kwargs
    runner.session_manager.add_response(runner.query())
    second = backend.get_response.call_args.kwargs
    assert first["instructions"] == second["instructions"]
    moments.assert_called_once()
    _turn(loop, "Different request")
    assert "current_date: 2026-11-23" in backend.get_response.call_args.kwargs["instructions"]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_leading_source_change_updates_the_field_without_rebuilding(tmp_path, asynchronous):
    """Leading routes use current instructions while retaining the same window and history."""
    source = tmp_path / "AGENTS.md"
    source.write_text("Initial rules.", encoding="utf-8")
    backend = _backend(layout="leading")
    loop = Loop.create_default(backend, working_directory=tmp_path)
    _turn(loop, "Initial request")
    old = loop.session.window
    source.write_text("Updated rules.", encoding="utf-8")
    method = backend.get_response_async if asynchronous else backend.get_response
    if asynchronous:
        asyncio.run(_turn_async(loop, "New"))
    else:
        _turn(loop, "New")
    request = method.call_args.kwargs
    assert "Updated rules." in request["instructions"]
    assert "Initial rules." not in request["instructions"]
    assert request["input"] == loop.session.messages[:-1]
    assert loop.session.window == old
    assert loop.session.dispatches[-1].revision is not None
    assert not loop.session.compactions


def test_request_validation_checks_withdrawn_disclosure(tmp_path):
    """An admitted turn cannot send environment facts after its policy changed."""
    loop = Loop.create_default(_backend(), working_directory=tmp_path)
    context = loop.agent_runner.request_context
    request = context.prepare(None)
    loop.configure_context(ApplicationSettings(context=ContextSettings(mode="off")))
    with pytest.raises(ProblemException, match="request changed before dispatch"):
        context.verify(request)
    assert not loop.session.dispatches


def test_async_dispatch_rechecks_disclosure_after_persisting(tmp_path, monkeypatch):
    """A policy edit during the session write prevents sending withdrawn facts."""

    async def scenario():
        """Withdraw optional facts in the interval between admission and transport."""
        backend = _backend()
        loop = Loop.create_default(
            backend,
            working_directory=tmp_path,
            context_settings=ContextSettings(show_country=True, country="LU"),
        )
        runner = loop.agent_runner
        manager = runner.session_manager
        await manager.add_user_message_async("Pending message")
        commit = manager.commit_model_window_async

        async def commit_then_withdraw(*args, **kwargs):
            """Simulate an edit after a real durable dispatch write."""
            await commit(*args, **kwargs)
            loop.configure_context(ApplicationSettings(context=ContextSettings(mode="off")))

        monkeypatch.setattr(manager, "commit_model_window_async", commit_then_withdraw)
        with pytest.raises(ProblemException, match="request changed before dispatch"):
            await runner.query_async()
        backend.get_response_async.assert_not_called()
        assert loop.session.pending_dispatch == loop.session.dispatches[-1].id

        await runner.query_async()
        assert backend.get_response_async.call_args.kwargs["instructions"] is None
        assert len(loop.session.dispatches) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "outcome",
    ["fits", "unfit", "capacity_changes_again", "capacity_changes_at_dispatch"],
)
def test_first_rebuilt_dispatch_rechecks_live_generation_budget(
    tmp_path,
    monkeypatch,
    asynchronous,
    outcome,
):
    """Recount the first rebuilt request after a live edit during checkpoint publication."""
    backend = _backend()
    capacity = 8192
    available = capacity - backend.generation_reserve(capacity)
    backend.get_context_window.return_value = backend.get_context_window_async.return_value = (
        capacity
    )
    messages = [
        item
        for index in range(7)
        for item in (
            Message(role="user", content=f"Question {index}"),
            Message(role="assistant", content=f"Answer {index}"),
        )
    ] + [Message(role="user", content="Finish the current request.")]
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="fixture")
    manager = SessionManager(
        session=Session(messages=messages, workspace_id="fixture"),
        session_store=store,
    )
    loop = Loop.create_default(
        backend,
        session_manager=manager,
        working_directory=tmp_path,
        tool_registry=ToolRegistry([]),
        context_settings=ContextSettings(mode="off"),
    )
    runner = loop.agent_runner
    summaries = [_portable("First summary"), _portable("Reduced summary")]
    backend.compact.side_effect = summaries
    backend.compact_async.side_effect = summaries

    def count(items, **kwargs):
        """Count the rebuilt input near the limit until one older turn is summarized."""
        texts = {item.content for item in items if isinstance(item, Message)}
        if texts.intersection({"First summary", "Reduced summary"}):
            return 1200 if outcome != "unfit" and "Question 3" not in texts else available - 4
        return available + 10

    backend.count_generation = Mock(side_effect=count)
    backend.count_generation_async = AsyncMock(side_effect=count)
    settings = ApplicationSettings(context=ContextSettings(mode="basic"))
    commit = manager.commit_model_window
    commit_async = manager.commit_model_window_async

    def update_budget(checkpoint):
        """Change the live budget after each relevant write settles."""
        if checkpoint is not None and len(loop.session.compactions) == 1:
            loop.configure_context(settings)
        elif outcome == (
            "capacity_changes_again" if checkpoint is not None else "capacity_changes_at_dispatch"
        ):
            manager.context_window = 1024

    def commit_with_update(*args, **kwargs):
        """Apply a late budget change after the checkpoint or dispatch has been saved."""
        commit(*args, **kwargs)
        update_budget(kwargs.get("checkpoint"))

    async def commit_with_update_async(*args, **kwargs):
        """Apply the same change at the async checkpoint boundary."""
        await commit_async(*args, **kwargs)
        update_budget(kwargs.get("checkpoint"))

    monkeypatch.setattr(manager, "commit_model_window", commit_with_update)
    monkeypatch.setattr(manager, "commit_model_window_async", commit_with_update_async)

    def query():
        """Dispatch through the public runner for the selected execution path."""
        return asyncio.run(runner.query_async()) if asynchronous else runner.query()

    transport = backend.get_response_async if asynchronous else backend.get_response
    if outcome == "fits":
        query()
        request = transport.call_args.kwargs
        assert "<environment_context>" in request["instructions"]
        assert messages[-1] == request["input"][-1]
        assert Message(role="user", content="Reduced summary") in request["input"]
        assert messages[6] not in request["input"]
        transport.assert_called_once()
        assert len(loop.session.compactions) == 2
    else:
        if outcome == "unfit":
            compact = backend.compact_async if asynchronous else backend.compact
            compact.side_effect = None
            compact.return_value = summaries[0]
        with pytest.raises(ProblemException) as error:
            query()
        assert error.value.problem.code == "agent.context_limit"
        transport.assert_not_called()
        assert len(loop.session.dispatches) == (outcome == "capacity_changes_at_dispatch")
        assert len(loop.session.compactions) == (1 if outcome == "unfit" else 2)
    assert store.load(loop.session.id).window == loop.session.window


@pytest.mark.parametrize("asynchronous", [False, True])
def test_unfit_rebuilt_dispatch_preserves_the_admitted_request(tmp_path, asynchronous):
    """Recheck a first dispatch retry without replacing its uncertain replay record."""
    backend = _backend()
    backend.get_context_window.return_value = backend.get_context_window_async.return_value = 8192
    backend.count_generation = Mock(return_value=1200)
    backend.count_generation_async = AsyncMock(return_value=1200)
    loop = Loop.create_default(backend, working_directory=tmp_path, tool_registry=ToolRegistry([]))
    runner = loop.agent_runner
    runner.session_manager.add_user_message("Continue after compaction.")
    assert runner.compaction.compact()
    checkpoint = loop.session.checkpoint()
    transport = backend.get_response_async if asynchronous else backend.get_response
    transport.side_effect = BackendConnectionError(
        "transport lost",
        provider="test",
        operation="generation",
    )

    def query():
        """Use the same runner entry point for the original request and its retry."""
        return asyncio.run(runner.query_async()) if asynchronous else runner.query()

    with pytest.raises(BackendConnectionError, match="transport lost"):
        query()
    dispatch = loop.session.dispatches[-1]
    backend.count_generation.return_value = backend.count_generation_async.return_value = 9000
    with pytest.raises(ProblemException) as error:
        query()
    assert error.value.problem.code == "agent.context_limit"
    transport.assert_called_once()
    assert loop.session.compactions == [checkpoint]
    assert loop.session.dispatches == [dispatch]
    assert loop.session.pending_dispatch == dispatch.id


@pytest.mark.parametrize("compaction", [False, True], ids=["generation", "compaction"])
def test_async_instruction_discovery_rejects_a_superseded_model_target(
    tmp_path,
    monkeypatch,
    compaction,
):
    """An asynchronous discovery result for a previous model cannot seed a window."""

    async def scenario():
        """Select another model while collecting the previous target's instructions."""
        backend = _backend()
        loop = Loop.create_default(backend, working_directory=tmp_path)
        prepare = loop.instructions_manager.prepare_async

        async def prepare_then_switch(*args, **kwargs):
            """Apply the new selection at the suspension point."""
            snapshot = await prepare(*args, **kwargs)
            await loop.apply_runtime_settings_async(
                "app.model",
                ApplicationSettings.model_validate({"app": {"model": "next-model"}}),
            )
            return snapshot

        monkeypatch.setattr(loop.instructions_manager, "prepare_async", prepare_then_switch)
        with pytest.raises(ProblemException, match="request changed before dispatch"):
            if compaction:
                await loop.agent_runner.compaction.compact_async()
            else:
                await loop.agent_runner.query_async()
        backend.get_response_async.assert_not_called()
        backend.compact_async.assert_not_called()
        assert not loop.session.dispatches

    asyncio.run(scenario())


def test_first_dispatch_rejects_settings_changed_during_preparation(tmp_path):
    """A window is pinned only after its candidate settings survive admission."""
    loop = Loop.create_default(_backend(), working_directory=tmp_path)
    context = loop.agent_runner.request_context
    request = context.prepare(None)
    loop.configure_context(ApplicationSettings.model_validate({"app": {"agent_name": "Changed"}}))
    with pytest.raises(ProblemException, match="request changed before dispatch"):
        context.verify(request)
    assert loop.session.window is None


def test_inline_recovery_suffix_is_request_local(tmp_path):
    """Transient recovery guidance expires without a durable model input item."""
    loop = Loop.create_default(
        _backend(layout="inline"),
        working_directory=tmp_path,
        context_settings=ContextSettings(mode="off"),
    )
    context = loop.agent_runner.request_context
    request = context.prepare("repetition")
    followup = context.prepare(None)
    assert "previous generation was stopped" in request.input[-1].content
    assert all("previous generation was stopped" not in item.content for item in followup.input)
    assert not loop.session.dispatches


def test_async_uncertain_request_replays_without_second_commit(tmp_path):
    """An asynchronous retry restores the input record that preceded uncertain transport."""

    async def scenario():
        """Drive two dispatches separated by a transport error and source edit."""
        source = tmp_path / "AGENTS.md"
        source.write_text("Pinned rules.", encoding="utf-8")
        backend = _backend()
        respond = backend.get_response_async.side_effect
        backend.get_response_async.side_effect = BackendConnectionError(
            "transport lost",
            provider="test",
            operation="generation",
        )
        loop = Loop.create_default(backend, working_directory=tmp_path)
        runner = loop.agent_runner
        await runner.session_manager.add_user_message_async("Pending")
        with pytest.raises(BackendConnectionError):
            await runner.query_async()
        before = backend.get_response_async.call_args.kwargs["input"]
        persisted = loop.session.dispatches[-1]
        source.write_text("Future rules.", encoding="utf-8")
        backend.get_response_async.side_effect = respond
        await runner.query_async()
        assert loop.session.dispatches == [persisted]
        assert backend.get_response_async.call_args.kwargs["input"] == before

    asyncio.run(scenario())


def test_compatible_legacy_checkpoint_gets_a_fresh_baseline(tmp_path):
    """A portable legacy checkpoint remains eligible at its original frontier."""
    older = Message(role="user", content="previous task")
    later = Message(role="user", content="next task")
    item = Message(role="user", content="Summary")
    checkpoint = Compaction(
        id="old",
        created_at=utc_now(),
        boundary=1,
        model="model",
        context=(item,),
        instructions=InstructionSnapshot(
            working_directory=str(tmp_path),
            content=None,
            digest=sha256_digest(""),
        ),
    )
    backend = _backend()
    session = Session(messages=[older, later], compactions=[checkpoint], model="model")
    loop = Loop.create_default(backend, working_directory=tmp_path, session=session)
    loop.agent_runner.query()
    request = backend.get_response.call_args.kwargs["input"]
    assert isinstance(request[0], DeveloperInput)
    assert "Opening messages and checkpoints" not in request[0].content
    assert request[1:] == [item, later]
    assert loop.session.window.checkpoint_id == "old"
    assert loop.session.messages == [older, later]


def test_generation_budget_ignores_usage_from_before_a_restored_checkpoint(tmp_path):
    """Size the active replay when a restored checkpoint supersedes the last usage report."""
    covered = [Message(role="user", content=f"Old request {index}") for index in range(8)]
    checkpoint = Compaction(
        id="older-checkpoint",
        created_at=utc_now(),
        boundary=len(covered),
        model="model",
        context=(Message(role="user", content="Summary of the old requests."),),
        instructions=InstructionSnapshot(
            working_directory=str(tmp_path),
            content=None,
            digest=sha256_digest(""),
        ),
    )
    session = Session(
        messages=covered,
        compactions=[checkpoint],
        model="model",
        tokens=28_000,
        usage_boundary=1,
    )
    loop = Loop.create_default(
        _backend(layout="leading"),
        working_directory=tmp_path,
        session=Session.deserialize(session.serialize()),
        context_settings=ContextSettings(mode="off"),
        tool_registry=ToolRegistry([]),
    )
    _turn(loop, "Continue from the checkpoint")
    runner = loop.agent_runner
    runner.session_manager.add_user_message("Next request")

    context = runner.request_context
    request = context.prepare(None)
    occupied = context.occupied_tokens(request, request.input)

    assert occupied == estimate_context(request.input, instructions=request.instructions)


def test_legacy_session_replays_without_unattributed_provider_state(tmp_path):
    """The first compatible dispatch retains legacy text and complete tool pairs."""
    history = [
        Message(role="user", content="Previous task"),
        Reasoning(content="Prior reasoning", encrypted_content="Opaque state", id="rs_old"),
        ToolCall(call_id="old-call", name="lookup", arguments="{}", id="fc_old"),
        ToolResult(call_id="old-call", output="Completed work"),
        Message(role="assistant", content="Previous answer"),
    ]
    legacy = json.loads(Session(messages=history, model="model").serialize())
    legacy["version"] = 16
    for field in ("windows", "dispatches", "pending_dispatch"):
        del legacy[field]

    backend = _backend(layout="leading")
    session = Session.deserialize(json.dumps(legacy))
    loop = Loop.create_default(backend, working_directory=tmp_path, session=session)
    _turn(loop, "Continue on this gateway")

    sent = backend.get_response.call_args.kwargs["input"]
    assert not any(isinstance(item, Reasoning) for item in sent)
    previous, call, result, answer, follow_up = sent
    assert previous == history[0]
    assert answer == history[-1]
    assert follow_up == Message(role="user", content="Continue on this gateway")
    assert isinstance(call, ToolCall) and call.id is None and call.name == "lookup"
    assert call.call_id != "old-call"
    assert result == ToolResult(call_id=call.call_id, output="Completed work")
    assert loop.session.messages[: len(history)] == history


def test_skill_activation_budget_includes_the_pinned_agent_instructions(tmp_path):
    """A skill that exceeds the complete instruction budget is rejected before persistence."""
    skill = tmp_path / ".agents" / "skills" / "too-large"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: too-large\ndescription: A large skill.\n---\n" + "x" * 400,
        encoding="utf-8",
    )
    backend = _backend()
    probe = Loop.create_default(backend, working_directory=tmp_path)
    manager = InstructionsManager.discover(
        tmp_path,
        max_bytes=len(probe.instructions.encode()) + 40,
    )
    registry = ToolRegistry([activate_skill])
    loop = Loop.create_default(
        backend,
        working_directory=tmp_path,
        tool_registry=registry,
        instructions_manager=manager,
    )
    _turn(loop, "Before activation")
    result = manager.activate_skill("too-large")
    assert result.code == "skill.instruction_budget_exceeded"
    assert not manager.active_skill_identities
    _turn(loop, "The baseline still fits")
    assert not any(item.revision for item in loop.session.dispatches)


def test_failed_bound_instruction_refresh_preserves_the_committed_snapshot(tmp_path):
    """An instruction edit that exceeds the pinned budget never replaces the prior sources."""
    source = tmp_path / "AGENTS.md"
    source.write_text("Short rules.", encoding="utf-8")
    baseline = Loop.create_default(_backend(), working_directory=tmp_path)
    manager = InstructionsManager.discover(tmp_path, max_bytes=len(baseline.instructions.encode()))
    backend = _backend()
    loop = Loop.create_default(backend, working_directory=tmp_path, instructions_manager=manager)
    _turn(loop, "First")
    current = loop.session.window
    source.write_text("More instructions. " * 100, encoding="utf-8")
    with pytest.raises(ValueError, match="Prepared instructions exceed"):
        _turn(loop, "Second")
    assert loop.session.window == current
    assert "Short rules." in manager.instructions
    backend.get_response.assert_called_once()


@pytest.mark.parametrize(
    ("with_skill", "prompt", "suggests_skill"),
    [
        (True, "Inspect the captured process.", True),
        (True, "Why did it stop?", False),
        (False, "Why did it stop?", False),
    ],
)
def test_recent_retained_result_brings_skill_descriptions_into_request_guidance(
    tmp_path,
    with_skill,
    prompt,
    suggests_skill,
):
    """Match applicable skills before reviewing evidence without changing earlier history."""
    root = tmp_path / "skills"
    skill = root / "inspection"
    if with_skill:
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            "---\nname: inspection\ndescription: Inspect captured processes.\n---\n"
            "Use the inspection report format.\n",
        )
    instructions = InstructionsManager.discover(
        tmp_path,
        skill_manager=SkillManager.discover(tmp_path, [root]),
    )
    command = ToolCall(call_id="call_loop_1", name="run_command", arguments="{}")
    handle = "0123456789abcdef0123456789abcdef"
    recorded = ToolResult(
        call_id=command.call_id,
        output=json.dumps({"output_search": {"stdout": retained_output_search_call(handle)}}),
    )
    user = Message(role="user", content=prompt)
    earlier = [Message(role="user", content="I ran a check."), command, recorded, user]
    loop = Loop.create_default(
        _backend(),
        working_directory=tmp_path,
        instructions_manager=instructions,
        session=Session(messages=earlier),
        tool_registry=ToolRegistry([activate_skill, search_retained_output]),
        context_settings=ContextSettings(mode="off"),
    )

    request = loop.agent_runner.request_context.prepare(None)

    assert request.input[-len(earlier) :] == earlier
    assert ("<skill_selection>" in request.separate_guidance) is with_skill
    assert ("Inspect captured processes." in request.separate_guidance) is with_skill
    assert (
        "<suggested_skill>inspection</suggested_skill>" in request.separate_guidance
    ) is suggests_skill
    assert ("read the shown tail and middle excerpts" in request.separate_guidance) is (
        not suggests_skill
    )
    assert "Use the inspection report format." not in request.separate_guidance
    assert loop.session.active_skills == []


def test_loaded_skill_guidance_composes_without_activation_tools(tmp_path):
    """A follow-up keeps the active skill's response format without requiring a tool."""
    root = tmp_path / "skills"
    skill = root / "inspection"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: inspection\ndescription: Inspect captured processes.\n---\n"
        "Use the inspection report format.\n",
        encoding="utf-8",
    )
    instructions = InstructionsManager.discover(
        tmp_path,
        skill_manager=SkillManager.discover(tmp_path, [root]),
    )
    loop = Loop.create_default(
        _backend(layout="inline"),
        working_directory=tmp_path,
        instructions_manager=instructions,
        tool_registry=ToolRegistry([]),
        context_settings=ContextSettings(mode="off"),
    )
    assert instructions.activate_skill("inspection")["status"] == "activated"
    _turn(loop, "Summarize the inspection.")
    loop.agent_runner.session_manager.add_user_message("Update the same report.")

    request = loop.agent_runner.request_context.prepare(None)

    assert any("Use the inspection report format." in str(item) for item in request.input)
    [guidance] = request.trailing_guidance
    assert "Active skills remain loaded." in guidance.content
    assert request.window.tools == ()


@pytest.mark.parametrize("cached", [False, True])
def test_split_attachment_guidance_treats_the_snapshot_as_supplied_evidence(tmp_path, cached):
    """Keep instructions about the visible snapshot separate from the attached source text."""
    head = "fixture opening marker\n"
    omitted = "private middle\n"
    tail = "fixture closing marker\n"
    reference = ContextReference(
        kind="file",
        path="notes.txt",
        content=head + omitted + tail,
        size_bytes=len((head + omitted + tail).encode()),
        included_bytes=len(head.encode()),
        tail_start_byte=len((head + omitted).encode()),
        truncated=True,
    )
    loop = Loop.create_default(
        _backend(layout="inline"),
        tool_registry=ToolRegistry(
            [read_text_file, read_cached_content] if cached else [read_text_file],
        ),
        working_directory=tmp_path,
        context_settings=ContextSettings(mode="off"),
    )
    loop.agent_runner.session_manager.add_user_message("Quote the excerpt.", (reference,))

    request = loop.agent_runner.request_context.prepare(None)

    assert request.input[-2 if cached else -1].content == "Quote the excerpt."
    [snapshot] = request.input[-2 if cached else -1].context
    assert snapshot.included_bytes == reference.included_bytes
    assert snapshot.tail_start_byte == reference.tail_start_byte
    if cached:
        [guidance] = request.trailing_guidance
        assert (
            "call read_cached_content with its handle and a distinctive literal query"
            in guidance.content
        )
        assert "search starts at byte zero" in guidance.content
        assert "A live file tool sees the current workspace version" in guidance.content
        assert head.strip() not in guidance.content
    else:
        assert not request.trailing_guidance
    read = next(tool for tool in request.window.tools if tool.name == "read_text_file")
    assert "Use attached excerpts directly" in read.instructions
    assert head.strip() not in read.instructions
    assert tail.strip() not in read.instructions


def test_followup_file_read_guidance_uses_current_scope_with_earlier_command_history(tmp_path):
    """Keep earlier command locations in the prefix and preserve the current path's meaning."""
    handle = "0123456789abcdef0123456789abcdef"
    earlier = [
        Message(role="user", content="Run the report."),
        ToolCall(name="run_command", call_id="call_loop_1", arguments="{}"),
        ToolResult(
            call_id="call_loop_1",
            output=json.dumps(
                {
                    "scratch": "$TMPDIR/report",
                    "stdout": {"handle": handle},
                    "output_search": {
                        "stdout": retained_output_search_call(
                            handle,
                            reference="stdout",
                            default=True,
                        ),
                    },
                },
            ),
        ),
        Message(role="assistant", content="The report completed."),
    ]
    loop = Loop.create_default(
        _backend(layout="inline"),
        tool_registry=ToolRegistry([read_text_file]),
        working_directory=tmp_path,
        context_settings=ContextSettings(mode="off"),
        session=Session(messages=list(earlier)),
    )
    loop.agent_runner.session_manager.add_user_message("Read status.txt.")

    request = loop.agent_runner.request_context.prepare(None)

    assert request.input[-6:-2] == earlier
    assert request.input[-2].content == "Read status.txt."
    [guidance] = request.trailing_guidance
    assert request.input[-1] == guidance
    assert "use the exact path the user supplied" in guidance.content
    assert "$TMPDIR/report" not in guidance.content
    read = next(tool for tool in request.window.tools if tool.name == "read_text_file")
    assert "pass the supplied path verbatim" in read.instructions


def test_summary_only_handoff_needs_no_previous_tool_location_guidance(tmp_path):
    """A retained summary and reply do not imply earlier file tool output."""
    earlier = [
        Message(role="assistant", content="Earlier work was summarized."),
        Message(role="assistant", content="There is one follow-up to review."),
    ]
    loop = Loop.create_default(
        _backend(layout="inline"),
        tool_registry=ToolRegistry([read_text_file]),
        working_directory=tmp_path,
        context_settings=ContextSettings(mode="off"),
        session=Session(messages=earlier),
    )
    loop.agent_runner.session_manager.add_user_message("Read status.txt.")

    request = loop.agent_runner.request_context.prepare(None)

    assert request.input[-1].content == "Read status.txt."
    assert not request.trailing_guidance
