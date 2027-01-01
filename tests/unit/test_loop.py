"""Tests for normalized response handling and conversation orchestration."""

import asyncio
import json
import platform
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
from threading import Event
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, MagicMock, Mock, call, patch

import pytest
from prompt_toolkit.document import Document

from loop import (
    BUILTIN_TOOLS,
    Agent,
    AgentRecoveryStatus,
    AgentRunResult,
    AgentRunStopReason,
    AnswerCompleted,
    AnswerDelta,
    ApprovalChoice,
    BackendAuthenticationError,
    BackendConnectionError,
    BackendModelNotFoundError,
    BackendNotFoundError,
    BackendServerError,
    CommandManager,
    CompactionResult,
    ConsoleInteraction,
    ContextReference,
    GenerationHyperparameters,
    InstructionsManager,
    Interaction,
    Loop,
    MemorySessionStore,
    MentionManager,
    Message,
    ModelInfo,
    PermissionConfiguration,
    PermissionManager,
    PermissionPreset,
    ProblemException,
    ProjectPathMentionHandler,
    Response,
    ResponseCompleted,
    ResponsePersisted,
    RunControl,
    RunMetrics,
    RuntimeEnvironment,
    Session,
    SessionController,
    SessionExecutionConflictError,
    SessionManager,
    ShutdownRequested,
    Skill,
    SkillManager,
    SQLiteSessionStore,
    ToolCall,
    ToolCallCompleted,
    ToolRegistry,
    ToolResult,
    Usage,
    activate_skill,
    constants,
    manage_skills,
    tool,
)
from loop.application import ApplicationPaths
from loop.application.commands import ApplicationCommands
from loop.configuration import (
    ApplicationSettings,
    ConfigurationCommands,
    ConfigurationManager,
    ContextSettings,
)
from loop.conversation import (
    ConversationCommands,
    ConversationRecoveryCommands,
    MessageRecallOutcome,
)
from loop.conversation.interaction import MailboxInteraction
from loop.conversation.models import (
    AdmittedConversationInput,
    PendingInputPriorityOutcome,
)
from loop.models import ModelPreference, SteeringMessage
from loop.permissions import PermissionLoadFailure
from loop.session import GeneratedSessionName, LocalSessionNameGenerator
from loop.telemetry import MemoryTelemetryAdapter, Telemetry, set_telemetry
from loop.tooling import ToolRuntimeSettings
from loop.utils import PathHolder, content_identity
from loop.workspace import Workspace, WorkspaceCommands
from tests.backend_doubles import model_backend


def function_call() -> ToolCall:
    """Build a completed local function-tool call."""
    return ToolCall(call_id="call_123", name="get_current_datetime", arguments="{}", id="fc_123")


def loop_backend(**attributes):
    """Build a minimal backend satisfying the loop contract."""
    defaults = {
        "default_model": "default-model",
        "get_context_window": lambda _model: None,
        "get_context_window_async": AsyncMock(return_value=None),
        "prepare_context": list,
    }
    return model_backend(**(defaults | attributes))


def output_interaction() -> MagicMock:
    """Build an interaction mock with a no-op response scope."""
    interaction = MagicMock(spec=Interaction)
    interaction.response_context.return_value = nullcontext()
    interaction.confirm.return_value = True
    interaction.prompt.return_value = ApprovalChoice.SESSION
    return interaction


@pytest.mark.parametrize("same_session", [False, True])
def test_rejected_session_rebind_preserves_active_command_authority(tmp_path, same_session):
    """A failed Loop construction leaves an active command's permission authority untouched."""
    permissions = PermissionManager(tmp_path)
    first = SessionManager()
    second = first if same_session else SessionManager()
    permissions.bind_temporary_directory(first.temporary_directory)
    permissions.recorder = first
    revision = permissions.try_egress_policy_revision()
    service = Mock()
    service.has_active_jobs.return_value = True
    registry = ToolRegistry(
        [],
        permission_manager=permissions,
        execution_service=service,
        session_manager=first,
    )

    with pytest.raises(RuntimeError, match="active"):
        Loop.create_default(
            loop_backend(),
            working_directory=tmp_path,
            permission_manager=permissions,
            session_manager=second,
            tool_registry=registry,
        )

    assert permissions.temporary_directory == first.temporary_directory
    assert permissions.recorder is first
    assert permissions.try_egress_policy_revision() == revision
    registry.close()


def test_default_loop_routes_runner_confirmations_through_yolo(tmp_path):
    """The direct factory honors current permission state without hiding the user interface."""
    interaction = output_interaction()
    interaction.confirm.return_value = False
    permissions = PermissionManager(tmp_path, yolo=True)
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        permission_manager=permissions,
        working_directory=tmp_path,
    )
    assert loop.interaction is interaction
    assert loop.agent_runner.interaction.confirm("Proceed?", default=False) is True
    interaction.confirm.assert_not_called()
    permissions.set_yolo(False)
    assert loop.agent_runner.interaction.confirm("Proceed?", default=False) is False
    interaction.confirm.assert_called_once_with("Proceed?", default=False)


def test_default_loop_routes_async_runner_confirmations_through_yolo(tmp_path):
    """Direct async runner confirmations use the same current YOLO policy."""
    interaction = MagicMock(spec=ConsoleInteraction)
    interaction.confirm_async = AsyncMock(return_value=False)
    permissions = PermissionManager(tmp_path, yolo=True)
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        permission_manager=permissions,
        working_directory=tmp_path,
    )
    assert asyncio.run(loop.agent_runner.interaction.confirm_async("Proceed?")) is True
    interaction.confirm_async.assert_not_awaited()
    permissions.set_yolo(False)
    assert asyncio.run(loop.agent_runner.interaction.confirm_async("Proceed?")) is False
    interaction.confirm_async.assert_awaited_once_with("Proceed?", default=False)


@pytest.mark.parametrize(
    ("command_marker", "path_marker", "skill_marker"),
    [("/", "%", "%"), ("@", "@", "$"), ("$", "@", "$")],
)
def test_default_loop_rejects_duplicate_input_markers(
    tmp_path,
    command_marker,
    path_marker,
    skill_marker,
):
    """A command and a mention cannot claim the same input marker."""
    with pytest.raises(ValueError, match="Command and mention markers must be distinct"):
        Loop.create_default(
            loop_backend(),
            interaction=output_interaction(),
            working_directory=tmp_path,
            command_marker=command_marker,
            path_marker=path_marker,
            skill_marker=skill_marker,
        )


def test_default_loop_rejects_conflicts_with_injected_mention_markers(tmp_path):
    """An injected handler's marker is reserved for mentions in the conversation."""
    mentions = MentionManager(
        (
            ProjectPathMentionHandler(
                PathHolder(tmp_path),
                marker="%",
                permission_manager=PermissionManager(tmp_path),
            ),
        ),
    )

    with pytest.raises(ValueError, match="Command and mention markers must be distinct"):
        Loop.create_default(
            loop_backend(),
            interaction=output_interaction(),
            working_directory=tmp_path,
            command_marker="%",
            mention_manager=mentions,
        )


@pytest.mark.parametrize(
    ("option", "marker"),
    [("command_marker", "\x1b"), ("path_marker", "too long"), ("skill_marker", " ")],
)
def test_default_loop_validates_input_markers_before_selecting_a_session(tmp_path, option, marker):
    """Invalid input syntax leaves the caller's selected session alone."""
    interaction = output_interaction()
    sessions = SessionManager(interaction=interaction)
    original = sessions.session

    with pytest.raises(ValueError, match="one non-alphanumeric"):
        Loop.create_default(
            loop_backend(),
            interaction=interaction,
            working_directory=tmp_path,
            session_manager=sessions,
            session=Session(),
            **{option: marker},
        )

    assert sessions.session is original


def test_loop_exposes_its_configured_state(tmp_path):
    """Loop accessors expose configured dependencies and mutable state."""
    backend = loop_backend()
    interaction = MagicMock(spec=Interaction)
    loop = Loop.create_default(
        backend=backend,
        agent_name="Reviewer",
        model="requested-model",
        debug=True,
        interaction=interaction,
        working_directory=tmp_path,
    )

    assert loop.backend is backend
    assert loop.agent.name == "Reviewer"
    assert loop.agent_runner.agent is loop.agent
    assert loop.messages == []
    assert loop.debug is True
    assert loop.stream is False
    assert loop.interaction is interaction
    assert loop.working_directory == tmp_path.resolve()
    assert loop.instructions is not None
    assert (
        loop.instructions_manager.virtual_paths.display(
            str(loop.permission_manager.temporary_directory),
        )
        in loop.instructions
    )
    assert "temporary_directory:" in loop.instructions
    assert loop.instructions_manager is not None
    assert loop.permission_manager.configuration_path == tmp_path / ".loop" / "permissions.yaml"
    assert loop.tool_registry.names == []
    assert loop.session.id is not None
    assert loop.session.model == "requested-model"
    assert loop.session.messages == []
    assert loop.model == "requested-model"
    assert loop.model_selection.effective == "requested-model"


def test_sync_loop_run_rejects_an_active_event_loop(tmp_path):
    """The native synchronous loop fails clearly instead of blocking an async caller."""
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=output_interaction(),
        working_directory=tmp_path,
    )

    async def scenario():
        """Attempt synchronous execution while this test owns an event loop."""
        with pytest.raises(RuntimeError, match="cannot run inside an event loop"):
            loop.run()

    asyncio.run(scenario())


def test_sync_loop_rejects_another_session_owner_before_accepting_input(tmp_path):
    """A competing thread cannot persist input before the session lease rejects it."""
    session = Session(id="shared-session", workspace_id="shared-workspace")
    owner = SessionManager(session=session)
    sessions = SessionManager(
        session=Session(id=session.id, workspace_id=session.workspace_id),
        session_store=owner.store,
    )
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=output_interaction(),
        mention_manager=MentionManager(),
        session_manager=sessions,
        working_directory=tmp_path,
    )
    acquired = Event()
    release = Event()
    input_calls = []

    def read_input(_completer):
        """Record whether the conflicting run consumed its input source."""
        input_calls.append(True)
        return "must not persist"

    def hold_session():
        """Retain the shared session lease until the competing call is checked."""
        with owner.execution():
            acquired.set()
            release.wait(timeout=5)

    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(hold_session)
        assert acquired.wait(timeout=5)
        try:
            with pytest.raises(SessionExecutionConflictError):
                loop.run(input_source=read_input)
        finally:
            release.set()
        pending.result(timeout=5)

    assert loop.messages == []
    assert input_calls == []


def test_async_loop_rejects_a_child_task_before_accepting_input(tmp_path):
    """A child task cannot persist input while its parent owns the same session."""
    sessions = SessionManager(session=Session(id="shared-session", workspace_id="shared-workspace"))
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=output_interaction(),
        mention_manager=MentionManager(),
        session_manager=sessions,
        working_directory=tmp_path,
    )

    async def input_source(_completer):
        """Record whether the conflicting child consumed its input source."""
        input_calls.append(True)
        return "must not persist"

    input_calls = []

    async def scenario():
        """Attempt a conversation from a child task under the parent lease."""
        with sessions.execution():
            task = asyncio.create_task(loop.run_async(input_source=input_source))
            with pytest.raises(SessionExecutionConflictError):
                await task

    asyncio.run(scenario())

    assert loop.messages == []
    assert input_calls == []


def test_runtime_command_providers_keep_contextual_completion_in_the_active_loop(tmp_path):
    """Runtime and built-in command providers retain values in the active completer."""
    interaction = output_interaction()
    interaction.prompt.return_value = False
    skill = Skill("review", "Review code.", tmp_path / "skills" / "review" / "SKILL.md")
    instructions = InstructionsManager(skill_manager=SkillManager([skill]))
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        instructions_manager=instructions,
        working_directory=tmp_path,
    )
    configuration = ConfigurationManager(tmp_path / ".loop" / "config.toml")
    configuration.load()
    loop.register_command_provider(ConfigurationCommands(configuration, Mock()))
    paths = ApplicationPaths(tmp_path / "config", tmp_path / "data", tmp_path / "state")
    workspace = Workspace(tmp_path, tmp_path, "workspace-id", "Project", "directory", 1, 1)
    loop.register_command_provider(
        ApplicationCommands(
            paths,
            paths.for_workspace("workspace-id", tmp_path),
            workspace,
            Mock(),
            Mock(),
        ),
    )
    repository = Mock()
    repository.list.return_value = (workspace,)
    loop.register_command_provider(WorkspaceCommands(workspace, repository))

    loop.run()

    completer = interaction.prompt.call_args.kwargs["completer"]
    config_arguments = {
        item.text for item in completer.get_completions(Document("/config get "), Mock())
    }
    app_arguments = {
        item.text for item in completer.get_completions(Document("/app logs "), Mock())
    }
    workspace_arguments = {
        item.text for item in completer.get_completions(Document("/workspace forget "), Mock())
    }
    skill_arguments = {
        item.text for item in completer.get_completions(Document("/skills activate "), Mock())
    }

    command_names = {command.name for command in loop.command_manager.commands}
    assert {"config", "app", "workspace"} <= command_names
    assert "app.debug" in config_arguments
    assert "path=" not in config_arguments
    assert {"destination=", "workspace_id=", "force="} <= app_arguments
    assert "workspace-id" in workspace_arguments
    assert "name=" not in workspace_arguments
    assert skill_arguments == {"review"}


def test_loop_replaces_shared_backend(tmp_path):
    """Explicit backend replacement updates every backend consumer."""
    backend = loop_backend()
    loop = Loop.create_default(
        backend=backend,
        interaction=MagicMock(spec=Interaction),
        working_directory=tmp_path,
    )

    replacement = loop_backend()
    loop.replace_backend(replacement)

    assert loop.backend is replacement
    assert loop.agent_runner.backend is replacement
    assert loop.agent_runner.model_selection.backend is replacement


def test_loop_replaces_the_default_session_name_backend(tmp_path):
    """Default title generation sends conversation excerpts only to the replacement backend."""
    interaction = output_interaction()
    interaction.prompt.side_effect = ["hello", False]
    old_backend = loop_backend(get_response=Mock())
    replacement = loop_backend(
        get_response=Mock(
            side_effect=[
                [ResponseCompleted(items=(Message(role="assistant", content="answer"),))],
                [ResponseCompleted(structured_output=GeneratedSessionName(title="New backend"))],
            ],
        ),
    )
    loop = Loop.create_default(
        backend=old_backend,
        interaction=interaction,
        working_directory=tmp_path,
    )

    loop.replace_backend(replacement)
    loop.run()

    old_backend.get_response.assert_not_called()
    assert replacement.get_response.call_count == 2
    assert loop.session.name == "New backend"


def test_loop_preserves_an_injected_name_generator_during_backend_replacement(tmp_path):
    """Backend replacement never replaces or reconfigures an injected naming strategy."""
    interaction = output_interaction()
    interaction.prompt.side_effect = ["hello", False]
    generator = Mock()
    generator.generate.return_value = "Custom title"
    replacement = loop_backend(
        get_response=Mock(
            return_value=[ResponseCompleted(items=(Message(role="assistant", content="answer"),))],
        ),
    )
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        session_name_generator=generator,
        working_directory=tmp_path,
    )

    loop.replace_backend(replacement)
    loop.run()

    generator.generate.assert_called_once_with("hello", "answer", "default-model", automatic=True)
    assert loop.session.name == "Custom title"


def test_loop_consumes_workspace_owned_path_reference(tmp_path):
    """A stable directory holder propagates loop-owned path changes."""
    directory = PathHolder(tmp_path)
    loop = Loop.create_default(
        backend=loop_backend(),
        working_directory=directory,
        stream=False,
        debug=False,
        compaction_reserve_tokens=16384,
        prompt_on_recoverable_error=True,
        max_agent_turns=25,
    )

    loop.set_working_directory(tmp_path)
    loop.restore_model(None)

    assert loop.stream is False
    assert loop.debug is False
    assert directory.get() == tmp_path


@pytest.mark.parametrize("asynchronous", [False, True])
def test_model_and_reasoning_survive_restart_and_session_resume(tmp_path, asynchronous):
    """Persist explicit choices, match across models, and warn on a default fallback."""
    user_file = tmp_path / "user.toml"
    workspace_file = tmp_path / "workspace.toml"
    configuration = ConfigurationManager(user_file, workspace_file)
    configuration.load({})
    configuration.set("app.reasoning_effort", "low", scope="user")
    store = MemorySessionStore()
    models = [
        ModelInfo(id="default-model", reasoning_efforts=("low", "deep-v2")),
        ModelInfo(id="matching", reasoning_efforts=("deep-v2",)),
        ModelInfo(id="different", reasoning_efforts=("low",)),
    ]
    backend = loop_backend(
        get_models=Mock(return_value=models),
        get_models_async=AsyncMock(return_value=models),
        reasoning_efforts=Mock(side_effect=lambda model: model.reasoning_efforts),
        reasoning_efforts_async=AsyncMock(side_effect=lambda model: model.reasoning_efforts),
    )

    def start(config, interaction):
        """Assemble a new conversation from the actual workspace settings."""
        interaction.confirm_async = AsyncMock(return_value=False)
        interaction.prompt_async = AsyncMock(return_value=False)
        interaction.worker_calls_routed = True
        settings = config.load({})
        sessions = SessionManager(session_store=store, interaction=interaction)
        loop = Loop.create_default(
            backend,
            interaction=interaction,
            working_directory=tmp_path,
            session_manager=sessions,
            model=settings.app.model,
            reasoning_effort=settings.app.reasoning_effort,
            on_model_select=config.set_model_preference,
        )
        loop.register_command_provider(
            ConfigurationCommands(
                config,
                loop.apply_runtime_settings,
                model_selection=loop.model_selection,
            ),
        )
        return loop, sessions

    def run(loop, *inputs):
        """Exercise ordinary command dispatch and the session-switch boundary."""
        pending = iter((*inputs, False))
        if asynchronous:
            asyncio.run(loop.run_async(input_source=AsyncMock(side_effect=pending)))
        else:
            loop.run(input_source=lambda _completer: next(pending))

    first, sessions = start(configuration, output_interaction())
    sessions.add_messages(
        (
            Message(role="user", content="Saved conversation"),
            Message(role="assistant", content="Saved response"),
        ),
    )
    session_id = first.session.id
    run(first, "/reasoning deep-v2", "/model matching")
    saved = ModelPreference(model="matching", reasoning_effort="deep-v2")
    assert sessions.load_persisted_session(session_id).model_preference == saved

    interaction = output_interaction()
    second, _ = start(ConfigurationManager(user_file, workspace_file), interaction)
    assert second.model_selection.effective == "matching"
    assert second.agent.hyperparameters.reasoning_effort == "deep-v2"
    run(second, "/model different")
    interaction.warning.assert_called_once_with(
        "Could not match reasoning 'deep-v2' for model 'different'. Using Provider default.",
    )

    interaction = output_interaction()
    third, _ = start(ConfigurationManager(user_file, workspace_file), interaction)
    assert third.model_selection.effective == "different"
    assert third.agent.hyperparameters.reasoning_effort is None
    run(third, f"/resume {session_id}", "/model", "/reasoning")
    assert third.session.id == session_id
    assert third.model_selection.effective == "matching"
    assert third.agent.hyperparameters.reasoning_effort == "deep-v2"
    interaction.info.assert_any_call("Model: matching · Reasoning: deep-v2")
    interaction.info.assert_any_call("Reasoning: deep-v2")
    run(third, "/new")
    assert third.model_selection.effective == "different"
    assert third.agent.hyperparameters.reasoning_effort is None
    for loop in (first, second, third):
        loop.command_manager.close()


def test_loop_exposes_stream_and_debug_setters(tmp_path):
    """Loop callers can change response presentation through the public facade."""
    loop = Loop.create_default(backend=loop_backend(), working_directory=tmp_path)

    loop.stream = True
    loop.debug = True

    assert loop.stream is True
    assert loop.debug is True


def test_loop_applies_live_settings_through_owning_components(tmp_path):
    """Live configuration updates component state while static settings require restart."""
    loop = Loop.create_default(backend=loop_backend(), working_directory=tmp_path)
    settings = ApplicationSettings.model_validate(
        {
            "app": {
                "debug": True,
                "yolo": True,
                "allow_direct_host_execution": True,
                "allow_direct_host_fallback": False,
                "yolo_auto_approve_host_fallback": True,
                "stream": False,
                "max_agent_turns": 7,
                "prompt_on_recoverable_error": False,
                "compaction_mode": "prepend",
                "compaction_reserve_tokens": 4096,
                "model": "configured",
                "temperature": 0.2,
                "reasoning_effort": "medium",
            },
            "web": {"user_agent": "updated"},
            "tools": {
                "sandbox_environment": {"MODE": "test"},
                "sandbox_path_aliases": ["/opt/tools/stable"],
                "command_job_runtime_limit_seconds": 42,
                "command_default_initial_wait_seconds": 0.25,
                "command_default_poll_wait_seconds": 0.1,
                "command_max_wait_seconds": 50,
            },
        },
    )

    for path in (
        "app.debug",
        "app.yolo",
        "app.allow_direct_host_execution",
        "app.yolo_auto_approve_host_fallback",
        "app.stream",
        "app.max_agent_turns",
        "app.prompt_on_recoverable_error",
        "app.compaction_mode",
        "app.compaction_reserve_tokens",
        "app.model",
        "app.temperature",
        "app.reasoning_effort",
        "web.user_agent",
        "tools.sandbox_environment",
        "tools.sandbox_path_aliases",
        "tools.command_default_initial_wait_seconds",
        "tools.command_default_poll_wait_seconds",
        "tools.command_max_wait_seconds",
        "tools.command_job_runtime_limit_seconds",
    ):
        assert loop.apply_runtime_settings(path, settings) == "applied now"
    assert loop.permission_manager.direct_host_execution_enabled
    assert loop.permission_manager.yolo_auto_approve_host_fallback_enabled
    assert loop.apply_runtime_settings("app.allow_direct_host_fallback", settings) == "applied now"
    assert loop.permission_manager.host_fallback_revision() is None
    assert not loop.permission_manager.yolo_auto_approve_host_fallback_enabled
    assert loop.permission_manager.direct_host_execution_enabled
    assert loop.apply_runtime_settings("telemetry.batch_size", settings) == (
        "saved; restart required"
    )
    assert loop.debug is True
    assert loop.permission_manager.yolo is True
    assert loop.agent_runner.max_turns == 7
    assert loop.agent_runner.prompt_on_recoverable_error is False
    assert loop.agent_runner.compaction.mode == "prepend"
    assert loop.agent_runner.compaction.reserve_tokens == 4096
    assert loop.model == "configured"
    assert loop.agent.hyperparameters.temperature == 0.2
    assert loop.agent.hyperparameters.reasoning_effort == "medium"
    assert loop.tool_registry.settings.user_agent == "updated"
    assert loop.tool_registry.settings.sandbox_environment == {"MODE": "test"}
    assert loop.tool_registry.settings.sandbox_path_aliases == ("/opt/tools/stable",)
    assert loop.tool_registry.settings.command_default_initial_wait_seconds == 0.25
    assert loop.tool_registry.settings.command_job_runtime_limit_seconds == 42
    assert loop.tool_registry.settings.command_default_poll_wait_seconds == 0.1
    assert loop.tool_registry.settings.command_max_wait_seconds == 50


def test_loop_applies_model_changes_through_async_backend_metadata(tmp_path):
    """Async runtime updates and backend replacement never query context metadata synchronously."""
    original_sync_lookup = Mock(return_value=None)
    original_backend = loop_backend(get_context_window=original_sync_lookup)
    loop = Loop.create_default(
        backend=original_backend,
        model="initial",
        working_directory=tmp_path,
    )
    original_sync_lookup.reset_mock()
    original_backend.get_context_window_async.reset_mock()
    replacement_sync_lookup = Mock(side_effect=AssertionError("sync metadata lookup"))
    replacement = loop_backend(
        get_context_window=replacement_sync_lookup,
        get_context_window_async=AsyncMock(return_value=4096),
    )
    settings = ApplicationSettings.model_validate({"app": {"debug": True, "model": "updated"}})

    async def apply():
        """Apply a model update, a scalar update, and an async backend replacement."""
        assert await loop.apply_runtime_settings_async("app.model", settings) == "applied now"
        assert await loop.apply_runtime_settings_async("app.debug", settings) == "applied now"
        await loop.replace_backend_async(replacement)

    asyncio.run(apply())

    original_sync_lookup.assert_not_called()
    original_backend.get_context_window_async.assert_awaited_once_with("updated")
    replacement_sync_lookup.assert_not_called()
    replacement.get_context_window_async.assert_awaited_once_with("updated")
    assert loop.model == "updated"
    assert loop.debug is True


def test_loop_accepts_an_explicitly_assembled_runtime(tmp_path):
    """Core loop construction derives runtime services without applying fallback policy."""
    agent = Agent("Explicit")
    session_manager = Mock()
    session_manager.messages = []
    session_manager.session = Session()
    model_selection = Mock(selected=None)
    compaction = Mock()
    interaction = Mock(spec=Interaction)
    command_manager = Mock()
    completion_manager = Mock()
    name_generator = Mock()
    mention_manager = Mock()
    instructions = InstructionsManager()
    permissions = Mock()
    backend = model_backend(prepare_context=Mock(side_effect=list))
    runner = Mock(
        agent=agent,
        backend=backend,
        instructions_manager=instructions,
        permission_manager=permissions,
        session_manager=session_manager,
        model_selection=model_selection,
        compaction=compaction,
        interaction=interaction,
        stream=True,
        debug=False,
    )

    loop = Loop(
        agent_runner=runner,
        command_manager=command_manager,
        completion_manager=completion_manager,
        session_name_generator=name_generator,
        mention_manager=mention_manager,
        working_directory=tmp_path,
    )

    assert loop.agent is agent
    assert loop.agent_runner is runner
    assert loop.command_manager is command_manager
    assert loop.backend is backend
    assert loop.instructions_manager is instructions
    assert loop.permission_manager is permissions
    assert loop.working_directory == tmp_path
    assert loop.stream is True
    loop.set_working_directory(tmp_path)
    with pytest.raises(NotADirectoryError, match="does not exist"):
        loop.set_working_directory(tmp_path / "missing")


def test_loop_continues_with_supervised_defaults_after_permission_load_failure(tmp_path):
    """An explicit choice enables interactive fallback during Loop construction."""
    path = tmp_path / ".loop" / "permissions.yaml"
    path.parent.mkdir()
    path.write_text("version: 999\n", "utf-8")
    interaction = output_interaction()
    interaction.prompt.return_value = "continue"

    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
    )

    interaction.report.assert_called_once()
    interaction.warning.assert_called_once()
    assert loop.permission_manager.configuration == PermissionConfiguration()


def test_loop_resets_invalid_permission_policy_only_after_user_selection(tmp_path):
    """The reset choice delegates archival and default activation to PermissionManager."""
    path = tmp_path / ".loop" / "permissions.yaml"
    path.parent.mkdir()
    path.write_text("version: 999\n", "utf-8")
    interaction = output_interaction()
    interaction.prompt.return_value = "reset"

    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
    )

    assert loop.permission_manager.configuration == PermissionConfiguration()
    assert path.exists()
    assert list(path.parent.glob("permissions.yaml.*.bak"))


@pytest.mark.parametrize("choice", ["exit", False, None])
def test_loop_can_exit_when_permission_recovery_is_declined(tmp_path, choice):
    """The recovery prompt can stop startup without changing the invalid policy file."""
    path = tmp_path / ".loop" / "permissions.yaml"
    path.parent.mkdir()
    path.write_text("version: 999\n", "utf-8")
    interaction = output_interaction()
    interaction.prompt.return_value = choice

    with pytest.raises(ShutdownRequested):
        Loop.create_default(
            backend=loop_backend(),
            interaction=interaction,
            working_directory=tmp_path,
        )

    assert path.read_text("utf-8") == "version: 999\n"


def test_loop_reports_presets_excluded_by_permission_manager(tmp_path, monkeypatch):
    """Malformed shipped presets cannot be silently excluded during Loop construction."""
    from loop.permissions import PermissionPresetError

    failure = PermissionLoadFailure(
        source="preset",
        path="presets/broken.yaml",
        message="invalid schema",
    )
    monkeypatch.setattr(
        PermissionPreset,
        "load_builtin_presets",
        classmethod(lambda cls: ((), (failure,))),
    )
    interaction = output_interaction()

    with pytest.raises(PermissionPresetError):
        Loop.create_default(
            backend=loop_backend(),
            interaction=interaction,
            working_directory=tmp_path,
        )


def test_loop_rejects_an_invalid_compaction_reserve(tmp_path):
    """Loop construction validates automatic compaction policy at its composition boundary."""
    with pytest.raises(ValueError, match="Compaction reserve must be a positive integer"):
        Loop.create_default(
            backend=loop_backend(),
            working_directory=tmp_path,
            compaction_reserve_tokens=0,
        )


def test_model_command_selects_models_and_reports_backend_catalog_failures(tmp_path, monkeypatch):
    """Model selection uses the catalog while status shows live settings even offline."""
    interaction = MagicMock(spec=Interaction)
    backend = model_backend(default_model="default-model", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = 8192
    backend.get_context_window_async = AsyncMock(return_value=8192)
    backend.get_models.return_value = [ModelInfo(id="selected-model")]
    backend.get_models_async = AsyncMock(return_value=[ModelInfo(id="selected-model")])
    now = [0.0]
    monkeypatch.setattr("loop.model_selection.selection.monotonic", lambda: now[0])
    loop = Loop.create_default(backend=backend, interaction=interaction, working_directory=tmp_path)

    loop.select_model("direct-model")
    assert loop.model == "direct-model"
    assert loop.session.context_window == 8192

    interaction.prompt.side_effect = ["/model selected-model", False]
    loop.run()
    assert loop.model == "selected-model"
    assert interaction.info.call_args.args[0] == "Using model: selected-model"

    backend.get_models_async.side_effect = BackendConnectionError(
        "offline",
        provider="test",
        operation="list_models",
    )
    now[0] = 5.0
    interaction.prompt.side_effect = ["/model unavailable", False]
    loop.run()
    interaction.warning.assert_called_with("The backend is not reachable.")

    loop.apply_runtime_settings(
        "app.reasoning_effort",
        ApplicationSettings.model_validate({"app": {"reasoning_effort": "deep-v2"}}),
    )
    catalog_requests = backend.get_models_async.await_count
    interaction.prompt.side_effect = ["/model", False]
    loop.run()

    interaction.info.assert_any_call("Model: selected-model · Reasoning: deep-v2")
    assert backend.get_models_async.await_count == catalog_requests


@pytest.mark.parametrize("main_app", [False, True])
def test_default_loop_registers_single_sandbox_provider_with_main_app_authority(
    tmp_path,
    monkeypatch,
    main_app,
):
    """Linux registration supplies management dispatch with explicit main-app context."""
    from loop.execution.sandbox.linux import commands as linux_commands

    monkeypatch.setattr(linux_commands, "installation_status", Mock(return_value="Inventory"))
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    interaction = output_interaction()
    interaction.supports_fresh_host_approval = True
    interaction.confirm_host.return_value = True

    def manage(action, review, *, main_app, helper_bytes):
        """Model direct management consent only when the main app is authorized."""
        assert helper_bytes is None
        return review("reviewed setup") if main_app else False

    management = Mock(side_effect=manage)
    monkeypatch.setattr(linux_commands, "manage_setup", management)
    refresh_backend = Mock(prepare_context=Mock(side_effect=list))
    loop = Loop.create_default(
        loop_backend(),
        working_directory=tmp_path,
        interaction=interaction,
        main_app=main_app,
        refresh_sandbox_backend=refresh_backend,
    )
    assert [command.name for command in loop.command_manager.commands].count("sandbox") == 1
    loop.command_manager.call("sandbox", "uninstall")
    assert management.call_args.kwargs == {"main_app": main_app, "helper_bytes": None}
    if main_app:
        interaction.confirm_host.assert_called_once_with("Uninstall the Linux sandbox?")
        refresh_backend.assert_called_once_with()
    else:
        interaction.confirm_host.assert_not_called()
        refresh_backend.assert_not_called()


def test_default_loop_omits_linux_management_on_macos(tmp_path, monkeypatch):
    """A macOS app registers no Linux installation command."""
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    loop = Loop.create_default(
        loop_backend(),
        working_directory=tmp_path,
        interaction=output_interaction(),
    )

    assert "sandbox" not in [command.name for command in loop.command_manager.commands]


def test_run_supplies_registered_dynamic_completion_capabilities(tmp_path):
    """Interactive input receives adapters for current commands, files, skills, and tools."""
    interaction = MagicMock(spec=Interaction)
    interaction.prompt.return_value = False
    skill = Skill("review", "Review code.", tmp_path / "skills" / "review" / "SKILL.md")
    instructions = InstructionsManager(
        skill_manager=SkillManager([skill]),
        working_directory=tmp_path,
    )
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    older = Session(id="older-session", name="Alpha session", name_source="user")
    older.add_message(Message(role="user", content="First question"))
    store.save(older)
    newer = Session(id="newer-session", name="Zebra session", name_source="user")
    newer.add_message(Message(role="user", content="Second question"))
    store.save(newer)
    session_manager = SessionManager(interaction=interaction, session_store=store)
    registry = ToolRegistry()

    @tool
    def inspect() -> str:
        """Inspect the project."""
        return "done"

    registry.register(inspect)
    loop = Loop.create_default(
        backend=loop_backend(),
        tool_registry=registry,
        instructions_manager=instructions,
        interaction=interaction,
        session_manager=session_manager,
        working_directory=tmp_path,
    )

    loop.run()

    completer = interaction.prompt.call_args.kwargs["completer"]

    def values(text):
        return [item.text for item in completer.get_completions(Document(text), Mock())]

    assert values("/he") == ["/help", "/check"]
    assert values("$rev") == ["$review"]
    assert values("/permissions rule add session allow ins") == ["inspect"]
    resume = list(completer.get_completions(Document("/resume "), Mock()))
    assert [item.text for item in resume] == ["newer-session", "older-session"]
    assert [item.display_text for item in resume] == ["Zebra session", "Alpha session"]


def test_resume_command_loads_a_persisted_session_id(tmp_path):
    """Resume restores the selected model and history without changing the activity date."""
    interaction = MagicMock(spec=Interaction)
    interaction.prompt.side_effect = ["/resume internal-id", False]
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    selected = Session(
        id="internal-id",
        name="Alpha session",
        name_source="user",
        model="session-model",
        messages=[Message(role="user", content="Saved question")],
    )
    store.save(selected)
    saved = store.list()
    sessions = SessionManager(interaction=interaction, session_store=store)
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        session_manager=sessions,
        working_directory=tmp_path,
    )

    loop.run()

    assert sessions.session.id == "internal-id"
    assert loop.model == "session-model"
    assert store.list() == saved
    assert sessions.session.revision == selected.revision
    assert interaction.prompt.call_args_list[0].args == ()


def test_resume_command_restores_its_linked_model_over_the_application_default(tmp_path):
    """Resuming history retains the model linked to that session for reproducibility."""
    interaction = MagicMock(spec=Interaction)
    interaction.prompt.side_effect = ["/resume internal-id", False]
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    store.save(
        Session(
            id="internal-id",
            model="old",
            messages=[Message(role="user", content="Saved question")],
        ),
    )
    selection_writer = Mock()
    sessions = SessionManager(interaction=interaction, session_store=store)
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        session_manager=sessions,
        model="configured",
        on_model_select=selection_writer,
        working_directory=tmp_path,
    )

    loop.run()

    assert loop.model == "old"
    selection_writer.assert_not_called()


@pytest.mark.parametrize(
    ("preference", "selected", "expected"),
    [(None, None, "new-default"), ("", None, "new-default"), ("chosen", "chosen", "chosen")],
)
@pytest.mark.parametrize("resume_command", [False, True], ids=["open-session", "resume-command"])
def test_resume_preserves_explicit_models_and_follows_changed_backend_defaults(
    tmp_path,
    preference,
    selected,
    expected,
    resume_command,
):
    """Resume keeps the admitted choice, and starting over uses the application preference."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    completion = ResponseCompleted(items=(Message(role="assistant", content="Done"),))
    original = Loop.create_default(
        backend=loop_backend(get_response=Mock(return_value=[completion])),
        session_manager=SessionManager(session_store=store),
        model=preference,
        working_directory=tmp_path,
    )
    runner = original.agent_runner
    runner.session_manager.add_user_message("Saved turn")
    runner.run()
    saved_id = original.session.id
    saved_window = original.session.window
    assert saved_window.follows_default is (selected is None)

    interaction = output_interaction()
    interaction.prompt.side_effect = [f"/resume {saved_id}", False] if resume_command else [False]
    backend = loop_backend(
        default_model="new-default",
        get_response=Mock(return_value=[completion]),
    )
    resumed = Loop.create_default(
        backend=backend,
        interaction=interaction,
        model="application-preference",
        session=None if resume_command else saved_id,
        session_manager=SessionManager(session_store=store),
        working_directory=tmp_path,
    )
    resumed.run()

    assert resumed.session.id == saved_id
    assert resumed.model == selected
    assert resumed.session.model == (selected or "default-model")

    runner = resumed.agent_runner
    runner.session_manager.add_user_message("Follow-up turn")
    runner.run()
    assert backend.get_response.call_args.kwargs["model"] == expected
    assert resumed.session.model == expected
    assert (resumed.session.window.id == saved_window.id) is (selected is not None)

    interaction.prompt.side_effect = ["/new", False]
    resumed.run()

    assert resumed.session.id != saved_id
    assert resumed.model == "application-preference"


def test_loop_uses_an_initial_session_model_over_the_application_default(tmp_path):
    """An initial restored session retains its linked model for reproducible continuation."""
    loop = Loop.create_default(
        backend=loop_backend(),
        session=Session(model="session-model"),
        model="application-default",
        working_directory=tmp_path,
    )

    assert loop.model == "session-model"


def test_run_restores_initial_prompt_history_before_opening_the_editor(tmp_path):
    """Synchronous startup seeds the editor used by the loop from the selected session."""
    session = Session(messages=[Message(role="user", content="Saved question")])
    interaction = MagicMock(spec=Interaction)
    interaction.confirm.return_value = False

    def read_message(**_kwargs):
        """Observe history at the first ordinary prompt and leave the loop."""
        interaction.replace_input_history.assert_called_once_with(
            ("Saved question",),
            is_user_command=loop.command_manager.is_user_command,
        )
        return False

    interaction.prompt.side_effect = read_message
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        session=session,
        working_directory=tmp_path,
    )

    loop.run()

    interaction.prompt.assert_called_once()


@pytest.mark.parametrize("asynchronous", [False, True])
def test_run_restores_initial_prompt_history_before_reading_from_a_callable(tmp_path, asynchronous):
    """Ordinary input readers receive the selected session's history without a controller."""
    interaction = MagicMock(spec=ConsoleInteraction)
    interaction.confirm.return_value = False
    interaction.confirm_async.return_value = False
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        session=Session(messages=[Message(role="user", content="Saved question")]),
        working_directory=tmp_path,
    )

    def read(_completer):
        """Check the editor's history at the first callback and stop reading."""
        interaction.replace_input_history.assert_called_once_with(
            ("Saved question",),
            is_user_command=loop.command_manager.is_user_command,
        )
        return False

    if asynchronous:
        asyncio.run(loop.run_async(input_source=AsyncMock(side_effect=read)))
    else:
        loop.run(input_source=read)

    interaction.prompt.assert_not_called()
    interaction.prompt_async.assert_not_awaited()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("bind_sessions", [False, True])
def test_controller_restores_history_once_with_wrapped_interaction(
    tmp_path,
    asynchronous,
    bind_sessions,
):
    """Wrapped input and editor calls restore history once with the controller's recognizer."""

    class WrappedInteraction(MailboxInteraction):
        """Forward editor setup through a wrapper that can be recreated on lookup."""

        @property
        def replace_input_history(self):
            """Return a fresh callable for each lookup of the history operation."""
            return partial(super().replace_input_history)

    interaction = MagicMock(spec=ConsoleInteraction)
    interaction.confirm_async.return_value = False
    controller = SessionController(WrappedInteraction(interaction))
    sessions = SessionManager(
        interaction=controller.interaction,
        session_store=MemorySessionStore(),
    )
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=controller.interaction,
        session=Session(messages=[Message(role="user", content="Saved question")]),
        session_manager=sessions,
        working_directory=tmp_path,
    )
    commands = CommandManager(interaction=controller.interaction, marker=":")
    controller.bind_command_manager(commands)
    if bind_sessions:
        controller.bind_session_manager(sessions)

    async def prompt(*_args, **_kwargs):
        """Check the installed history before the first ordinary prompt reads input."""
        interaction.replace_input_history.assert_called_once_with(
            ("Saved question",),
            is_user_command=commands.is_user_command,
        )
        return False

    def run(receive):
        """Adapt the synchronous reader with an ordinary callable."""
        loop.run(input_source=lambda completer: receive(completer))

    async def run_async(receive):
        """Adapt the asynchronous reader with an ordinary callable."""
        await loop.run_async(input_source=lambda completer: receive(completer))

    interaction.prompt_async.side_effect = prompt
    if asynchronous:
        asyncio.run(controller.run_async(run_async))
    else:
        controller.run(run)

    interaction.prompt_async.assert_awaited_once()


def test_resume_command_offers_and_completes_an_interrupted_agent_run(tmp_path):
    """Resuming unfinished history continues it before accepting another user turn."""
    interaction = output_interaction()
    interaction.prompt.side_effect = ["/resume internal-id", False]
    interaction.confirm.return_value = True
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    interrupted = Session(id="internal-id", name="Interrupted", name_source="user")
    interrupted.add_message(Message(role="user", content="question"))
    store.save(interrupted)
    sessions = SessionManager(interaction=interaction, session_store=store)
    backend = loop_backend(
        get_response=Mock(
            return_value=[ResponseCompleted(items=(Message(role="assistant", content="answer"),))],
        ),
    )

    loop = Loop.create_default(
        backend=backend,
        interaction=interaction,
        session_manager=sessions,
        working_directory=tmp_path,
    )
    loop.run()

    assert backend.get_response.call_count == 1
    assert loop.messages == [
        Message(role="user", content="question"),
        Message(role="assistant", content="answer"),
    ]


@pytest.mark.parametrize("synchronous", [False, True])
@pytest.mark.parametrize("failed", [False, True])
def test_message_resumes_declined_recovery_with_new_input(tmp_path, synchronous, failed):
    """Sending text resumes an incomplete or failed run with the new instruction in context."""
    session = Session(messages=[Message(role="user", content="unfinished")])
    interaction = MagicMock(spec=ConsoleInteraction)
    interaction.response_context.side_effect = nullcontext
    interaction.confirm.return_value = False
    interaction.confirm_async = AsyncMock(return_value=False)
    values = iter(("new question", False))
    requests = []

    def response(**kwargs):
        """Verify the new message is applied before the first resumed model request."""
        requests.append(kwargs["input"])
        assert [item.content for item in kwargs["input"] if isinstance(item, Message)] == [
            "unfinished",
            "new question",
        ]
        return [
            ResponseCompleted(
                answer="answer",
                items=(Message(role="assistant", content="answer"),),
            ),
        ]

    async def response_async(**kwargs):
        """Expose the same response contract to native asynchronous execution."""
        for event in response(**kwargs):
            yield event

    loop = Loop.create_default(
        backend=loop_backend(get_response=response, get_response_async=response_async),
        interaction=interaction,
        session=session,
        working_directory=tmp_path,
        session_name_generator=LocalSessionNameGenerator(),
    )
    loop.agent_runner.compaction.compact_if_needed = Mock(return_value=False)
    loop.agent_runner.compaction.compact_if_needed_async = AsyncMock(return_value=False)
    if failed:
        loop.agent_runner.session_manager.begin_run()
        loop.agent_runner.session_manager.record_run_failure()

    async def read_async(_completer):
        """Return a new instruction without an explicit recovery command."""
        return next(values)

    if synchronous:
        loop.run(input_source=lambda _completer: next(values))
        interaction.confirm.assert_called_once()
    else:
        asyncio.run(loop.run_async(input_source=read_async))
        interaction.confirm_async.assert_awaited_once()

    assert len(requests) == 1
    assert [item.content for item in loop.messages] == ["unfinished", "new question", "answer"]
    assert loop.recovery_pending is False
    assert sum(event.type == "run_retry_started" for event in session.events) == int(failed)
    interaction.warning.assert_not_called()


def test_sync_run_keeps_loop_available_after_recoverable_failure(tmp_path):
    """A recoverable run result leaves the same conversation available for retry."""
    interaction = output_interaction()
    interaction.prompt.side_effect = ["question", False]
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
    )

    def fail_run(**_kwargs):
        """Persist a recoverable failure and return its metrics to the loop."""
        loop._session_manager.begin_run()
        loop._session_manager.record_run_failure()
        return AgentRunResult(
            final_response=None,
            turns=0,
            stop_reason=AgentRunStopReason.RECOVERY_REQUIRED,
            metrics=RunMetrics(
                active_duration_seconds=0,
                model_duration_seconds=0,
                tool_duration_seconds=0,
                message_count=1,
                item_count=1,
            ),
        )

    loop.agent_runner.run = Mock(side_effect=fail_run)

    loop.run()

    assert loop.recovery_pending is True
    assert loop.retry_pending is True
    interaction.run_metrics.assert_called_once()


def test_sync_startup_recovery_result_keeps_the_loop_available(tmp_path):
    """A recoverable startup result presents metrics and keeps recovery available."""
    interaction = output_interaction()
    interaction.prompt.return_value = False
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
    )
    loop._session_manager.add_user_message("unfinished")
    loop._session_manager.begin_run()
    loop._session_manager.record_run_failure()
    loop.agent_runner.recover_session = Mock(
        return_value=AgentRecoveryStatus(
            pending=False,
            result=AgentRunResult(
                final_response=None,
                turns=0,
                stop_reason=AgentRunStopReason.RECOVERY_REQUIRED,
                metrics=RunMetrics(
                    active_duration_seconds=0,
                    model_duration_seconds=0,
                    tool_duration_seconds=0,
                    message_count=1,
                    item_count=1,
                ),
            ),
        ),
    )

    loop.run()

    assert loop.recovery_pending is True
    assert loop.retry_pending is True
    interaction.run_metrics.assert_called_once()


def test_run_completes_approved_startup_recovery_before_prompting(tmp_path):
    """An approved startup recovery is presented before ordinary conversation input."""
    session = Session(
        name="Interrupted",
        name_source="user",
        messages=[Message(role="user", content="unfinished")],
    )
    interaction = output_interaction()
    interaction.confirm.return_value = True
    interaction.prompt.return_value = False
    backend = loop_backend(
        get_response=Mock(
            return_value=[
                ResponseCompleted(items=(Message(role="assistant", content="recovered"),)),
            ],
        ),
    )
    loop = Loop.create_default(
        backend=backend,
        interaction=interaction,
        session=session,
        working_directory=tmp_path,
    )

    loop.run()

    assert loop.messages[-1] == Message(role="assistant", content="recovered")
    interaction.run_metrics.assert_called_once()


def test_resumed_missing_model_uses_existing_query_fallback(tmp_path):
    """A resumed model is tried first and replaced through normal query recovery."""
    interaction = output_interaction()
    interaction.prompt.side_effect = ["/resume internal-id", "hello", "replacement", False]
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    store.save(
        Session(
            id="internal-id",
            name="Saved work",
            name_source="user",
            model="missing",
            messages=[
                Message(role="user", content="Saved question"),
                Message(role="assistant", content="Saved answer"),
            ],
        ),
    )
    sessions = SessionManager(interaction=interaction, session_store=store)
    backend = model_backend(default_model="default-model", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = None
    backend.get_models.return_value = [ModelInfo(id="replacement")]
    backend.get_response.side_effect = [
        BackendModelNotFoundError(
            "model missing",
            provider="openai",
            operation="create_response",
            status_code=404,
        ),
        [ResponseCompleted(model="replacement")],
    ]
    loop = Loop.create_default(
        backend=backend,
        interaction=interaction,
        session_manager=sessions,
        working_directory=tmp_path,
    )

    loop.run()

    assert [request.kwargs["model"] for request in backend.get_response.call_args_list] == [
        "missing",
        "replacement",
    ]
    assert loop.model == "replacement"


def test_resume_command_reports_an_unknown_session_id(tmp_path):
    """An unknown session ID is rejected through normal command feedback."""
    interaction = MagicMock(spec=Interaction)
    interaction.prompt.side_effect = ["/resume missing-id", False]
    sessions = SessionManager(interaction=interaction)
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        session_manager=sessions,
        working_directory=tmp_path,
    )

    loop.run()

    assert "Session 'missing-id' was not found" in interaction.report.call_args.args[0].detail


@pytest.mark.parametrize(("path_marker", "skill_marker"), [("@", "$"), ("%", "~")])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_run_attaches_files_but_treats_skill_mentions_as_non_mutating_hints(
    tmp_path,
    path_marker,
    skill_marker,
    asynchronous,
):
    """The configured mentions attach files and prioritize skill metadata without activation."""
    source = tmp_path / "my app.py"
    source.write_text("print('hello')\n", encoding="utf-8")
    (tmp_path / "legacy.txt").write_text("An unmentioned file.", encoding="utf-8")
    location = tmp_path / "skills" / "review" / "SKILL.md"
    location.parent.mkdir(parents=True)
    location.write_text(
        "---\nname: review\ndescription: Review code.\n---\nFollow review instructions.\n",
        encoding="utf-8",
    )
    instructions = InstructionsManager(
        skill_manager=SkillManager(
            [
                Skill("lint", "Lint code.", tmp_path / "skills" / "lint" / "SKILL.md"),
                Skill("review", "Review code.", location),
            ],
        ),
        working_directory=tmp_path,
    )
    backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = None
    backend.get_response.return_value = [ResponseCompleted()]

    async def respond(**kwargs):
        """Record the async request and return the same events as the sync backend."""
        for event in backend.get_response(**kwargs):
            yield event

    backend.get_response_async = respond
    interaction = output_interaction()
    prompt = f'Use {skill_marker}review on {path_marker}"my app.py"'
    if path_marker != "@":
        prompt = f"Treat $lint and @legacy.txt as text. {prompt}"

    loop = Loop.create_default(
        backend=backend,
        interaction=interaction,
        instructions_manager=instructions,
        working_directory=tmp_path,
        path_marker=path_marker,
        skill_marker=skill_marker,
    )
    if asynchronous:
        read_input = AsyncMock(side_effect=[prompt, False])
        asyncio.run(loop.run_async(input_source=read_input))
    else:
        read_input = interaction.prompt
        read_input.side_effect = [prompt, False]
        loop.run()

    message = backend.get_response.call_args.kwargs["input"][0]
    assert message == Message(
        role="user",
        content=prompt,
        context=(
            ContextReference(
                kind="file",
                path="my app.py",
                file_sources=(str(source.resolve()),),
                content="print('hello')\n",
                size_bytes=15,
                included_bytes=15,
                truncated=False,
                handle=message.context[0].handle,
                version=content_identity("print('hello')\n")[1],
                media_type="text/x-python",
            ),
        ),
    )
    request_instructions = backend.get_response.call_args.kwargs["instructions"]
    assert "Follow review instructions." not in request_instructions
    effective_catalog = request_instructions.rsplit("<available_skills>", 1)[-1]
    assert effective_catalog.index("<name>review</name>") < effective_catalog.index(
        "<name>lint</name>",
    )
    assert "Activate skills required by the current task." in request_instructions
    assert "Infer applicability from the task, project guidance" in request_instructions
    assert "send only the applicable activation calls in that turn." in request_instructions
    assert instructions.request_suffix() is None
    assert loop.session.active_skills == []
    assert interaction.info.call_args_list[0] == call("Attached my app.py: 15 bytes.")
    first_input = read_input.call_args_list[0]
    completer = first_input.args[0] if asynchronous else first_input.kwargs["completer"]
    assert [
        item.text for item in completer.get_completions(Document(f"{skill_marker}rev"), Mock())
    ] == [f"{skill_marker}review"]
    assert [
        item.text for item in completer.get_completions(Document(f'{path_marker}"my'), Mock())
    ] == [f'{path_marker}"my app.py"']
    if path_marker != "@":
        assert not list(completer.get_completions(Document("@leg"), Mock()))
        assert not list(completer.get_completions(Document("$lin"), Mock()))


def test_run_warns_when_a_skill_hint_cannot_fit_the_instruction_budget(tmp_path):
    """A rejected skill hint reports that its metadata was not made available to the model."""
    skills = [
        Skill("ascii", "a" * 6500, tmp_path / "ascii" / "SKILL.md"),
        Skill("unicode", "€" * 6500, tmp_path / "unicode" / "SKILL.md"),
    ]
    probe = InstructionsManager(skill_manager=SkillManager(skills))
    runtime = RuntimeEnvironment(tmp_path, tmp_path / "temporary")
    instruction_limit = (
        len(probe.prepare(Agent("Loop")).content.encode("utf-8"))
        + len(runtime.render().encode("utf-8"))
        + 128
    )
    instructions = InstructionsManager(
        skill_manager=SkillManager(skills),
        max_bytes=instruction_limit,
    )
    backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = None
    backend.get_response.return_value = [ResponseCompleted()]
    interaction = output_interaction()
    interaction.prompt.side_effect = ["Use $unicode", False]

    Loop.create_default(
        backend=backend,
        interaction=interaction,
        instructions_manager=instructions,
        working_directory=tmp_path,
    ).run()

    interaction.warning.assert_called_once_with(
        "Referenced skill metadata could not fit in the instruction budget; "
        "use activate_skill to load a skill.",
    )
    request_instructions = backend.get_response.call_args.kwargs["instructions"]
    assert "<name>ascii</name>" in request_instructions
    assert "<name>unicode</name>" not in request_instructions


def test_run_reports_a_skill_hint_instruction_refresh_failure(tmp_path):
    """Skill-hint refresh failures are reported without starting an agent run."""
    agents = tmp_path / "AGENTS.md"
    agents.write_text("Initial project instructions.", encoding="utf-8")
    skill = Skill("review", "Review code.", tmp_path / "skills" / "review" / "SKILL.md")
    instructions = InstructionsManager(
        skill_manager=SkillManager([skill]),
        working_directory=tmp_path,
    )
    backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
    interaction = output_interaction()
    interaction.prompt.side_effect = ["Use $review", False]

    loop = Loop.create_default(
        backend=backend,
        interaction=interaction,
        instructions_manager=instructions,
        working_directory=tmp_path,
    )
    agents.write_bytes(b"\xff")

    loop.run()

    problem = interaction.report.call_args.args[0]
    assert problem.code == "skill_hint.preparation_failed"
    assert problem.operation == "prepare_skill_hint"
    backend.get_response.assert_not_called()


def test_run_reports_a_skill_hint_cleanup_failure_without_masking_completion(tmp_path):
    """Skill-hint cleanup failures preserve the completed agent run and report the problem."""
    skill = Skill("review", "Review code.", tmp_path / "skills" / "review" / "SKILL.md")
    instructions = InstructionsManager(skill_manager=SkillManager([skill]))
    original_set_priorities = instructions.set_skill_catalog_priorities
    set_priorities = Mock(wraps=original_set_priorities)
    set_priorities.side_effect = lambda names, agent=None: (
        original_set_priorities(names, agent)
        if names
        else (_ for _ in ()).throw(UnicodeError("invalid project instructions"))
    )
    instructions.set_skill_catalog_priorities = set_priorities
    backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = None
    backend.get_response.return_value = [ResponseCompleted()]
    interaction = output_interaction()
    interaction.prompt.side_effect = ["Use $review", False]

    Loop.create_default(
        backend=backend,
        interaction=interaction,
        instructions_manager=instructions,
        working_directory=tmp_path,
    ).run()

    problem = interaction.report.call_args.args[0]
    assert problem.code == "skill_hint.cleanup_failed"
    assert problem.operation == "clear_skill_hint"
    assert backend.get_response.call_count == 1


def test_run_reports_each_attached_reference_and_local_remainder(tmp_path):
    """Every attached reference reports its included bytes and any local remainder."""
    backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = None
    backend.get_response.return_value = [ResponseCompleted()]
    interaction = output_interaction()
    interaction.prompt.side_effect = ["Review the attached files", False]
    references = (
        ContextReference(
            kind="file",
            path="complete.py",
            content="pass\n",
            size_bytes=5,
            included_bytes=5,
            truncated=False,
        ),
        ContextReference(
            kind="file",
            path="large.py",
            content="pass\n" + "x" * 95,
            size_bytes=100,
            included_bytes=5,
            truncated=True,
        ),
    )
    mentions = Mock(spec=MentionManager)
    mentions.markers = frozenset()
    mentions.resolve.return_value = references
    mentions.completion_adapters = ()
    loop = Loop.create_default(
        backend=backend,
        interaction=interaction,
        mention_manager=mentions,
        working_directory=tmp_path,
    )

    loop.run()

    assert [call.args[0] for call in interaction.info.call_args_list[:2]] == [
        "Attached complete.py: 5 bytes.",
        "Attached large.py: 5 bytes of 100 bytes. Additional content stays local until read.",
    ]


@pytest.mark.parametrize("fragment", [None, "setup"])
def test_default_loop_persists_lazy_mentions_through_the_session_store(tmp_path, fragment):
    """Default mention wiring stores whole-file and section snapshots outside the message body."""
    content = "## Setup\n" + "x" * (constants.MAX_REFERENCE_PREVIEW_BYTES + 1) + "\n"
    guide = tmp_path / "large.md"
    guide.write_text(content + "## Sibling\nOutside.\n" if fragment else content, encoding="utf-8")
    backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = None
    backend.get_response.return_value = [ResponseCompleted()]
    interaction = output_interaction()
    target = f"{guide.name}#{fragment}" if fragment else guide.name
    interaction.prompt.side_effect = [f"Review @{target}", False]
    sessions = SessionManager(interaction=interaction)

    Loop.create_default(
        backend=backend,
        interaction=interaction,
        session_manager=sessions,
        working_directory=tmp_path,
    ).run()

    reference = sessions.messages[0].context[0]
    assert reference.content == content
    assert reference.fragment == fragment
    assert reference.version == content_identity(content)[1]
    assert sessions.store.load_reference(reference.version) == content.encode()
    persisted = sessions.store.load(sessions.session.id).messages[0].context[0]
    assert persisted.label == target


def test_run_preserves_binary_mentions_and_queries_the_backend(tmp_path):
    """Binary mentions reach the backend as immutable byte snapshots."""
    path = tmp_path / "binary.bin"
    path.write_bytes(b"bad\0data")
    backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
    interaction = output_interaction()
    interaction.prompt.side_effect = ["Read @binary.bin", False]
    backend.get_context_window.return_value = None
    backend.get_response.return_value = [ResponseCompleted()]
    loop = Loop.create_default(backend=backend, interaction=interaction, working_directory=tmp_path)

    loop.run()

    reference = loop.messages[0].context[0]
    assert reference.content == b"bad\0data"
    assert reference.media_type == "application/octet-stream"
    backend.get_response.assert_called_once()


def test_run_reports_invalid_mentions_without_mutating_or_querying(tmp_path):
    """Mention resolution failures return to input without storing a partial user turn."""
    path = tmp_path / "too-large.bin"
    path.write_bytes(b"x" * (constants.MAX_FETCH_BYTES + 1))
    backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
    interaction = MagicMock(spec=Interaction)
    interaction.prompt.side_effect = ["Read @too-large.bin", False]
    loop = Loop.create_default(backend=backend, interaction=interaction, working_directory=tmp_path)

    loop.run()

    assert loop.messages == []
    backend.get_response.assert_not_called()
    problem = interaction.report.call_args.args[0]
    assert problem.code == "mention.resolution_failed"
    assert "Mentioned path 'too-large.bin' exceeds" in problem.detail


def test_run_retries_an_exhausted_recoverable_failure(tmp_path):
    """Interactive approval retries the unchanged turn after automatic recovery is exhausted."""
    error = BackendServerError(
        "temporarily unavailable",
        provider="openai",
        operation="create_response",
        status_code=503,
        request_id="request-1",
        retry_after=2.5,
    )
    backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = None
    backend.get_response.side_effect = [error, [ResponseCompleted(answer="done")]]
    interaction = output_interaction()
    interaction.prompt.side_effect = ["hello", False]

    with patch("loop.agent.runner.sleep") as sleep:
        Loop.create_default(
            backend=backend,
            interaction=interaction,
            working_directory=tmp_path,
        ).run()

    assert backend.get_response.call_count == 2
    problem = interaction.report.call_args.args[0]
    assert problem.detail == "temporarily unavailable"
    assert problem.metadata == {"status_code": 503, "request_id": "request-1"}
    interaction.confirm.assert_called_once_with(
        "Retry the complete response after 2.500s?",
        default=False,
    )
    interaction.info.assert_any_call("Retrying in 2.500s...")
    sleep.assert_called_once_with(2.5)
    assert [
        item for item in backend.get_response.call_args.kwargs["input"] if item.role == "user"
    ] == [Message(role="user", content="hello")]


def test_run_describes_partial_output_before_retrying(tmp_path):
    """A failed streamed attempt warns that retrying replaces its discarded partial output."""
    error = BackendConnectionError(
        "stream ended",
        provider="openai",
        operation="stream_response",
        response_started=True,
    )
    backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = None
    backend.get_response.side_effect = [error, [ResponseCompleted()]]
    interaction = output_interaction()
    interaction.prompt.side_effect = ["hello", False]

    Loop.create_default(backend=backend, interaction=interaction, working_directory=tmp_path).run()

    interaction.confirm.assert_called_once_with(
        "Partial output was discarded. Retry the complete response?",
        default=False,
    )


def test_run_declines_or_disables_recoverable_retries(tmp_path):
    """Declined and disabled recovery report retained usage without assistant output."""
    for enabled in (True, False):
        error = BackendConnectionError("offline", provider="openai", operation="create_response")
        backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
        backend.get_context_window.return_value = None
        backend.get_response.side_effect = error
        interaction = output_interaction()
        interaction.confirm.return_value = False
        interaction.prompt.side_effect = ["hello", False]

        loop = Loop.create_default(
            backend=backend,
            interaction=interaction,
            working_directory=tmp_path,
            prompt_on_recoverable_error=enabled,
        )
        loop.run()

        assert loop.messages == [Message(role="user", content="hello")]
        assert interaction.confirm.call_count == int(enabled)
        interaction.run_metrics.assert_called_once()
        assert interaction.run_metrics.call_args.args[0].active_duration_seconds == 0


def test_run_rejects_a_runner_result_without_metrics(tmp_path):
    """The loop rejects an incomplete runner result before presenting statistics."""
    interaction = output_interaction()
    interaction.prompt.side_effect = ["hello"]
    loop = Loop.create_default(
        backend=loop_backend(get_response=Mock(return_value=[ResponseCompleted()])),
        interaction=interaction,
        working_directory=tmp_path,
    )
    loop.agent_runner.run = Mock(
        return_value=AgentRunResult(final_response=None, turns=0, stop_reason="cancelled"),
    )

    with pytest.raises(TypeError, match="completion metrics"):
        loop.run()


def test_run_async_uses_async_input_and_agent_orchestration(tmp_path):
    """Async loop entry reads through native input and never calls the sync runner."""
    interaction = MagicMock(spec=ConsoleInteraction)
    interaction.response_context.return_value = nullcontext()
    interaction.prompt_async = AsyncMock(side_effect=["hello", False])
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
        mention_manager=MentionManager(),
    )
    loop.agent_runner.recover_session_async = AsyncMock(
        return_value=SimpleNamespace(pending=False, result=None),
    )
    loop.agent_runner.run = Mock(side_effect=AssertionError("sync runner used"))
    loop.agent_runner.run_async = AsyncMock(
        return_value=AgentRunResult(
            final_response=None,
            turns=0,
            stop_reason="cancelled",
            metrics=RunMetrics(
                active_duration_seconds=0,
                model_duration_seconds=0,
                tool_duration_seconds=0,
                message_count=1,
                item_count=1,
            ),
        ),
    )

    asyncio.run(loop.run_async())

    assert loop.messages == [Message(role="user", content="hello")]
    assert interaction.prompt_async.await_count == 2
    assert all(
        prompt.kwargs["completer"] is loop._completion_manager
        for prompt in interaction.prompt_async.await_args_list
    )
    loop.agent_runner.run_async.assert_awaited_once_with(admitted_at=ANY)
    interaction.conversation_ended.assert_called_once_with()


def test_async_run_completion_uses_async_session_naming(tmp_path):
    """Completed async runs finish title generation through the native async service."""
    interaction = output_interaction()
    generator = SimpleNamespace(generate=lambda *_args: pytest.fail("sync generator used"))
    generator.generate_async = AsyncMock(return_value="Async title")
    control = Mock()
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
        session_name_generator=generator,
        run_control=control,
    )
    metrics = RunMetrics(
        active_duration_seconds=0,
        model_duration_seconds=0,
        tool_duration_seconds=0,
        message_count=1,
        item_count=2,
    )
    result = AgentRunResult(
        final_response=None,
        turns=1,
        stop_reason="completed",
        metrics=metrics,
    )
    loop.agent_runner.recover_session_async = AsyncMock(
        return_value=SimpleNamespace(pending=False, result=None),
    )

    async def run_agent(**_kwargs):
        """Persist a completed response before returning its run metrics."""
        loop.session.add_message(Message(role="assistant", content="Answer"))
        return result

    loop.agent_runner.run_async = AsyncMock(side_effect=run_agent)
    messages = iter(("Question", False))

    async def read_input(_completer):
        """Submit one prompt and then finish the conversation."""
        return next(messages)

    asyncio.run(loop.run_async(input_source=read_input))

    generator.generate_async.assert_awaited_once_with(
        "Question",
        "Answer",
        "default-model",
        automatic=True,
    )
    assert loop.session.name == "Async title"
    interaction.run_metrics.assert_called_once_with(metrics)
    control.checkpoint.assert_called_once_with()


def test_async_run_resumes_while_automatic_title_generation_is_pending(tmp_path):
    """The next input is accepted while title generation remains in its owned task."""
    started = asyncio.Event()
    release = asyncio.Event()
    interaction = output_interaction()
    generation_count = 0

    async def generate_async(*_args, **_kwargs):
        """Hold title generation until the conversation reaches its next input."""
        nonlocal generation_count
        generation_count += 1
        started.set()
        await release.wait()
        return "Generated title"

    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
        session_name_generator=SimpleNamespace(generate_async=generate_async),
        mention_manager=MentionManager(),
    )
    loop.agent_runner.recover_session_async = AsyncMock(
        return_value=SimpleNamespace(pending=False, result=None),
    )
    responses = (
        Response(
            answer="Answer",
            reasoning="",
            items=(Message(role="assistant", content="Answer"),),
        ),
        Response(
            answer="Follow-up answer",
            reasoning="",
            items=(Message(role="assistant", content="Follow-up answer"),),
        ),
    )
    loop.agent_runner._query_with_recovery_async = AsyncMock(side_effect=responses)

    async def handle_tools(_response):
        """Let title generation start while the agent handles its persisted response."""
        assert len(loop._session_name_tasks) == 1
        await started.wait()
        return ()

    loop.agent_runner.handle_tool_calls_async = AsyncMock(side_effect=handle_tools)
    input_count = 0

    async def read_input(_completer):
        """Return a prompt, then release title generation after the next read begins."""
        nonlocal input_count
        input_count += 1
        if input_count == 1:
            return "Question"
        if input_count == 2:
            await started.wait()
            assert not release.is_set()
            return "Follow-up question"
        await started.wait()
        assert not release.is_set()
        release.set()
        return False

    async def scenario():
        """Run with a timeout so a blocking title request fails without hanging the suite."""
        await asyncio.wait_for(loop.run_async(input_source=read_input), timeout=5)

    asyncio.run(scenario())

    assert input_count == 3
    assert loop.session.name == "Generated title"
    assert generation_count == 1
    assert loop.agent_runner._query_with_recovery_async.await_count == 2
    assert loop.agent_runner.handle_tool_calls_async.await_count == 2
    assert interaction.run_metrics.call_count == 2


def test_session_name_task_cleanup_preserves_a_newer_request(tmp_path):
    """Finishing an older title task does not remove a newer task for its session."""
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=output_interaction(),
        working_directory=tmp_path,
    )
    older = object()
    newer = object()
    loop._session_name_tasks["session-id"] = newer

    loop._discard_session_name_task("session-id", older)
    assert loop._session_name_tasks["session-id"] is newer

    loop._discard_session_name_task("session-id", newer)
    assert "session-id" not in loop._session_name_tasks


def test_loop_ignores_response_notifications_for_a_different_session(tmp_path):
    """Late notifications for an inactive session cannot schedule title work."""
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=output_interaction(),
        working_directory=tmp_path,
    )
    schedule = Mock()
    loop._schedule_session_name_generation = schedule
    event = ResponsePersisted(
        session_id="inactive-session",
        response=Response(answer="answer", reasoning=""),
    )

    loop._on_response_persisted(event)

    schedule.assert_not_called()


def test_async_loop_cancels_title_task_and_preserves_conversation_error(tmp_path):
    """A conversation failure cancels owned title work and keeps its original exception."""
    started = asyncio.Event()
    cancelled = asyncio.Event()
    interaction = output_interaction()

    async def generate_async(*_args, **_kwargs):
        """Remain pending until the parent conversation fails and cancels this task."""
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
        session_name_generator=SimpleNamespace(generate_async=generate_async),
        mention_manager=MentionManager(),
    )
    loop.agent_runner.recover_session_async = AsyncMock(
        return_value=SimpleNamespace(pending=False, result=None),
    )

    async def run_agent(**_kwargs):
        """Persist an answer, start title generation, then raise the original failure."""
        await loop._session_manager.add_response_async(
            Response(
                answer="Answer",
                reasoning="",
                items=(Message(role="assistant", content="Answer"),),
            ),
        )
        await started.wait()
        raise ValueError("agent run failed")

    loop.agent_runner.run_async = AsyncMock(side_effect=run_agent)

    async def read_input(_completer):
        """Submit the request that reaches the failing agent run."""
        return "Question"

    with pytest.raises(ValueError, match="agent run failed"):
        asyncio.run(loop.run_async(input_source=read_input))

    assert cancelled.is_set()


def test_async_cold_stop_keeps_recovery_pending_in_session_history(tmp_path):
    """A cold-stopped run remains continuable from its unmatched durable run event."""
    interaction = output_interaction()
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
        mention_manager=MentionManager(),
    )
    loop.agent_runner.recover_session_async = AsyncMock(
        return_value=SimpleNamespace(pending=False, result=None),
    )

    async def stop_run(**_kwargs):
        """Persist the run start and return a cold-stop result without completion."""
        await loop._session_manager.begin_run_async()
        return AgentRunResult(
            final_response=None,
            turns=0,
            stop_reason="stopped",
            metrics=RunMetrics(
                active_duration_seconds=0,
                model_duration_seconds=0,
                tool_duration_seconds=0,
                message_count=1,
                item_count=1,
            ),
        )

    loop.agent_runner.run_async = AsyncMock(side_effect=stop_run)
    messages = iter(("question", False))

    async def read_input(_completer):
        """Submit one user turn and leave the conversation open for recovery controls."""
        return next(messages)

    asyncio.run(loop.run_async(input_source=read_input))

    assert loop._session_manager.recovery_pending is True
    assert loop._session_manager.recovery_state.action == "query_model"


@pytest.mark.parametrize("synchronous", [False, True])
@pytest.mark.parametrize("boundary", ["paused", "stopped", "stopping"])
def test_message_resumes_controlled_run_before_old_tools_execute(tmp_path, synchronous, boundary):
    """New text wakes a paused or stopped owner and supersedes its remaining tool work."""
    source = MagicMock(spec=ConsoleInteraction)
    source.response_context.side_effect = nullcontext
    controller = SessionController(source, input_mode="queue")
    sessions = SessionManager(
        interaction=controller.interaction,
        session_store=MemorySessionStore(),
    )
    controller.bind_session_manager(sessions)
    requests = []
    results = []
    paused_or_stopping, stopped, finished = (asyncio.Event() for _ in range(3))
    owner_loop = None
    old_call = ToolCall(call_id="old", name="effect", arguments="{}")

    def events(**kwargs):
        """Pause or stop during the first response, before its tool can execute."""
        requests.append(kwargs["input"])
        if len(requests) == 1:
            if boundary == "paused":
                assert controller.request_pause()
            else:
                assert controller.request_stop_run()
            owner_loop.call_soon_threadsafe(paused_or_stopping.set)
            yield ToolCallCompleted(call=old_call)
            yield ResponseCompleted(items=(old_call,))
        else:
            assert [
                item.content
                for item in kwargs["input"]
                if isinstance(item, Message) and item.role == "user"
            ] == ["delete files", "only list files"]
            yield ResponseCompleted(
                answer="listed",
                items=(Message(role="assistant", content="listed"),),
            )

    async def events_async(**kwargs):
        """Expose the same controlled response to the asynchronous owner."""
        for event in events(**kwargs):
            yield event

    loop = Loop.create_default(
        backend=loop_backend(get_response=events, get_response_async=events_async),
        interaction=controller.interaction,
        session_manager=sessions,
        run_control=controller.control,
        working_directory=tmp_path,
        session_name_generator=LocalSessionNameGenerator(),
    )
    controller.bind_command_manager(loop.command_manager)
    loop.agent_runner.compaction.compact_if_needed = Mock(return_value=False)
    loop.agent_runner.compaction.compact_if_needed_async = AsyncMock(return_value=False)
    loop.agent.tools.call_with_timing = Mock()
    loop.agent.tools.call_with_timing_async = AsyncMock()
    prompts = 0

    def metrics(result):
        """Expose run settlement without relying on scheduler timing."""
        results.append(result)
        if len(results) == 1:
            stopped.set()
        if len(results) == 2:
            finished.set()

    source.run_metrics.side_effect = metrics

    async def prompt(*_args, **_kwargs):
        """Send a correction after the requested control boundary, then exit on completion."""
        nonlocal prompts
        prompts += 1
        if prompts == 1:
            return "delete files"
        if prompts == 2:
            await paused_or_stopping.wait()
            if boundary == "stopped":
                await stopped.wait()
            return "only list files"
        await finished.wait()
        return False

    source.prompt_async.side_effect = prompt

    async def scenario():
        """Run the real controller and conversation through both ownership modes."""
        nonlocal owner_loop
        owner_loop = asyncio.get_running_loop()
        if synchronous:
            await controller._run_sync_callback_async(
                lambda receive: loop.run(input_source=receive),
            )
        else:
            await controller.run_async(lambda receive: loop.run_async(input_source=receive))

    asyncio.run(scenario())

    assert len(requests) == 2
    assert len(results) == 2
    assert loop.recovery_pending is False
    assert sessions.session.pending_inputs == ()
    assert [
        item.content for item in loop.messages if isinstance(item, Message) and item.role == "user"
    ] == ["delete files", "only list files"]
    loop.agent.tools.call_with_timing.assert_not_called()
    loop.agent.tools.call_with_timing_async.assert_not_awaited()
    source.confirm.assert_not_called()
    source.confirm_async.assert_not_called()
    source.warning.assert_not_called()


@pytest.mark.parametrize("synchronous", [False, True])
@pytest.mark.parametrize("retry_uncertain", [False, True])
def test_new_message_cancels_unstarted_recovery_tools_and_confirms_uncertain_retry(
    tmp_path,
    monkeypatch,
    synchronous,
    retry_uncertain,
):
    """Recovery applies new input first, preserves results, and never silently repeats effects."""
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr("loop.loop.perf_counter", lambda: clock.now)
    monkeypatch.setattr("loop.telemetry.timing.perf_counter", lambda: clock.now)

    def resolve_mentions(*_args):
        """Model accepted-input preparation before recovery starts."""
        clock.now += 2.0
        return ()

    monkeypatch.setattr(MentionManager, "resolve", resolve_mentions)
    monkeypatch.setattr(MentionManager, "resolve_async", AsyncMock(side_effect=resolve_mentions))
    source = MagicMock(spec=ConsoleInteraction)
    source.response_context.side_effect = nullcontext
    # Decline startup recovery; Send supplies run-level continuation intent.
    source.confirm.side_effect = [False, retry_uncertain]
    source.confirm_async = AsyncMock(side_effect=[False, retry_uncertain])
    sessions = SessionManager(interaction=source, session_store=MemorySessionStore())
    sessions.add_user_message("delete files")
    sessions.begin_run()
    calls = tuple(
        ToolCall(call_id=name, name=name, arguments="{}")
        for name in ("completed", "uncertain", "unstarted")
    )
    sessions.add_response(Response(answer="", reasoning="", tool_calls=calls, items=calls))
    sessions.add_tool_call(
        call_id="completed",
        output='{"ok":true}',
        working_directory=str(tmp_path),
        active_skills=(),
        succeeded=True,
    )
    sessions.add_tool_call_event("uncertain")
    sessions.record_tool_execution_started("uncertain")
    queried = []

    def response(**kwargs):
        """Verify that the first recovered query contains the correction and settled calls."""
        queried.append(kwargs["input"])
        assert [
            item.content
            for item in kwargs["input"]
            if isinstance(item, Message) and item.role == "user"
        ] == ["delete files", "only list files"]
        assert len([item for item in kwargs["input"] if isinstance(item, ToolResult)]) == 3
        return [
            ResponseCompleted(
                answer="listed",
                items=(Message(role="assistant", content="listed"),),
            ),
        ]

    async def response_async(**kwargs):
        """Yield the same checked response through the asynchronous backend boundary."""
        for event in response(**kwargs):
            yield event

    loop = Loop.create_default(
        backend=loop_backend(get_response=response, get_response_async=response_async),
        interaction=source,
        session_manager=sessions,
        working_directory=tmp_path,
        session_name_generator=LocalSessionNameGenerator(),
    )
    loop.agent_runner.compaction.compact_if_needed = Mock(return_value=False)
    loop.agent_runner.compaction.compact_if_needed_async = AsyncMock(return_value=False)

    def check_retry(name):
        """Allow only the approved uncertain retry after the new message is saved."""
        assert retry_uncertain
        assert name == "uncertain"
        assert sessions.messages[-1].content == "only list files"

    def execute(name, *_args, **kwargs):
        """Record the synchronous retry's durable start and admission."""
        check_retry(name)
        kwargs["execution_started"]()
        assert kwargs["execution_admission"]()
        return '{"ok":true}', 0.01

    async def execute_async(name, *_args, **kwargs):
        """Record the asynchronous retry's durable start and admission."""
        check_retry(name)
        await kwargs["execution_started"]()
        assert kwargs["execution_admission"]()
        return '{"ok":true}', 0.01

    loop.agent.tools.call_with_timing = Mock(side_effect=execute)
    loop.agent.tools.call_with_timing_async = AsyncMock(side_effect=execute_async)
    values = iter(("only list files", False))

    async def read_async(_completer):
        """Submit a correction without an explicit continue command."""
        return next(values)

    if synchronous:
        loop.run(input_source=lambda _completer: next(values))
        source.confirm.assert_called_with(
            "Tool 'uncertain' may already have run. Retry it?",
            default=False,
        )
        assert source.confirm.call_count == 2
        assert loop.agent.tools.call_with_timing.call_count == int(retry_uncertain)
    else:
        asyncio.run(loop.run_async(input_source=read_async))
        source.confirm_async.assert_awaited_with(
            "Tool 'uncertain' may already have run. Retry it?",
            default=False,
        )
        assert source.confirm_async.await_count == 2
        assert loop.agent.tools.call_with_timing_async.await_count == int(retry_uncertain)

    outputs = {item.call_id: item.output for item in loop.messages if isinstance(item, ToolResult)}
    assert "cancelled before execution" in outputs["unstarted"]
    assert outputs["completed"] == '{"ok":true}'
    if not retry_uncertain:
        assert "outcome is unknown" in outputs["uncertain"]
    assert len(queried) == 1
    assert loop.recovery_pending is False
    metrics = source.run_metrics.call_args.args[0]
    assert metrics.active_duration_seconds == metrics.timing.overhead == 2.0
    source.warning.assert_not_called()


@pytest.mark.parametrize("edit_pending", [False, True])
@pytest.mark.parametrize("synchronous", [False, True])
@pytest.mark.parametrize("boundary", ["stopped", "max_turns", "recovery_required"])
def test_recovery_keeps_full_mailbox_inputs_until_the_owner_can_consume_them(
    tmp_path,
    monkeypatch,
    synchronous,
    boundary,
    edit_pending,
):
    """Recovery commands bypass parked input without losing or duplicating accepted messages."""
    capacity = 3
    monkeypatch.setattr("loop.conversation.controller._QUEUE_CAPACITY", capacity)
    source = MagicMock(spec=ConsoleInteraction)
    source.response_context.side_effect = nullcontext
    controller = SessionController(source)
    store = MemorySessionStore()
    sessions = SessionManager(
        interaction=controller.interaction,
        session_store=store,
        workspace_id="workspace",
    )
    controller.bind_session_manager(sessions)
    started, recovery_wait, complete = (asyncio.Event() for _ in range(3))
    release = Event() if synchronous else asyncio.Event()
    prompt_count = 0
    expected = [f"queued {index}" for index in range(capacity)]
    recovery_inputs = []

    def response(**kwargs):
        """Observe canonical input at recovery and return a complete response."""
        if not recovery_inputs:
            recovery_inputs.extend(item.content for item in sessions.messages)
        return [
            ResponseCompleted(
                answer="answer",
                items=(Message(role="assistant", content="answer"),),
            ),
        ]

    async def response_async(**kwargs):
        """Expose the same deterministic model boundary to the native async owner."""
        for event in response(**kwargs):
            yield event

    loop = Loop.create_default(
        backend=loop_backend(get_response=response, get_response_async=response_async),
        interaction=controller.interaction,
        session_manager=sessions,
        run_control=controller.control,
        working_directory=tmp_path,
        session_name_generator=LocalSessionNameGenerator(),
    )
    loop.register_command_provider(ConversationCommands(controller))
    loop.register_command_provider(ConversationRecoveryCommands(loop))
    controller.bind_command_manager(loop.command_manager)
    session_id = sessions.session.id
    loop.agent_runner.compaction.compact_if_needed_async = AsyncMock(return_value=False)
    loop.agent_runner.compaction.compact_if_needed = Mock(return_value=False)
    owner_loop = None

    def signal(event):
        """Wake scripted input on its UI loop from either conversation ownership mode."""
        owner_loop.call_soon_threadsafe(event.set)

    def metrics(value):
        """End scripted input only after every follow-up has a committed run."""
        users = [
            item.content
            for item in sessions.messages
            if isinstance(item, Message) and item.role == "user"
        ]
        if users == ["first", *expected] and not sessions.recovery_pending:
            complete.set()

    source.run_metrics.side_effect = metrics

    async def prompt(*args, **kwargs):
        """Fill ordinary capacity, then issue recovery through the reserved command slot."""
        nonlocal prompt_count, owner_loop
        owner_loop = asyncio.get_running_loop()
        prompt_count += 1
        if prompt_count == 1:
            return "first"
        if prompt_count == 2:
            await started.wait()
            for message in expected:
                assert await controller.queue_async(message, source)
            release.set()
            await recovery_wait.wait()
            if edit_pending:
                recalled_id = sessions.session.pending_inputs[-1].input_id
                assert await controller.recall_latest_async() is MessageRecallOutcome.RECALLED
                expected.pop()
                assert all(item.input_id != recalled_id for item in sessions.session.pending_inputs)
                assert (
                    await controller.reprioritize_latest_async(steer=True)
                    is PendingInputPriorityOutcome.UPDATED
                )
                expected.insert(0, expected.pop())
                expected.append("edited follow-up")
                assert await controller.queue_async(expected[-1], source)
                assert sessions.session.pending_inputs[-1].input_id != recalled_id
            assert sum(event.type == "input_delivered" for event in sessions.session.events) == 1
            return "/retry" if boundary == "recovery_required" else "/continue"
        await complete.wait()
        return False

    source.prompt_async.side_effect = prompt

    def boundary_result(run):
        """Create one recoverable boundary without replacing subsequent runner behavior."""
        if boundary == "max_turns":
            sessions.record_run(
                boundary,
                run.started_at,
                RunMetrics(
                    active_duration_seconds=0,
                    model_duration_seconds=0,
                    tool_duration_seconds=0,
                    message_count=1,
                    item_count=1,
                ),
            )
        elif boundary == "recovery_required":
            sessions.record_run_failure()
        return AgentRunResult(
            final_response=None,
            turns=0,
            stop_reason=boundary,
            metrics=RunMetrics(
                active_duration_seconds=0,
                model_duration_seconds=0,
                tool_duration_seconds=0,
                message_count=1,
                item_count=1,
            ),
        )

    original_run = loop.agent_runner.run
    original_run_async = loop.agent_runner.run_async

    def stop_run(**_kwargs):
        """Hold one synchronous run while input is admitted, then preserve its boundary."""
        loop.agent_runner.run = original_run
        run = sessions.begin_run()
        with controller.control.execution():
            signal(started)
            assert release.wait(timeout=5), "test synchronization was not released"
        return boundary_result(run)

    async def stop_run_async(**_kwargs):
        """Hold one async run while input is admitted, then preserve its boundary."""
        loop.agent_runner.run_async = original_run_async
        run = await sessions.begin_run_async()
        with controller.control.execution(async_owner=True):
            signal(started)
            await release.wait()
        return boundary_result(run)

    def conversation(receive):
        """Observe the stopped owner's next input boundary without changing its reader."""

        def read(completer):
            """Expose the recovery wait while retaining the controller's durable reader."""
            if sessions.recovery_pending and not controller.control.active:
                signal(recovery_wait)
            return receive(completer)

        loop.run(input_source=read)

    async def conversation_async(receive):
        """Observe async recovery input and retain the actual loop and controller handoff."""

        async def read(completer):
            """Expose the recovery wait before forwarding the durable input request."""
            if sessions.recovery_pending and not controller.control.active:
                signal(recovery_wait)
            return await receive(completer)

        await loop.run_async(input_source=read)

    loop.agent_runner.run = stop_run
    loop.agent_runner.run_async = stop_run_async
    if synchronous:
        controller.run(conversation, route_idle_commands=True)
    else:
        asyncio.run(controller.run_async(conversation_async, route_idle_commands=True))

    assert recovery_inputs == ["first"]
    saved = store.load(session_id)
    assert [
        item.content for item in saved.messages if isinstance(item, Message) and item.role == "user"
    ] == ["first", *expected]
    assert saved.pending_inputs == ()
    assert sum(event.type == "input_consumed" for event in saved.events) == capacity + 1
    assert sum(event.type == "run_retry_started" for event in saved.events) == int(
        boundary == "recovery_required",
    )
    source.warning.assert_not_called()


@pytest.mark.parametrize("retry", [False, True])
def test_sync_recovery_commands_reenter_the_established_owner(tmp_path, retry):
    """Explicit recovery uses native synchronous I/O and preserves exclusive session ownership."""
    interaction = output_interaction()
    interaction.confirm.return_value = False
    sessions = SessionManager(interaction=interaction)
    sessions.add_user_message("unfinished")
    sessions.begin_run()
    if retry:
        sessions.record_run_failure()
    backend = loop_backend(get_response=Mock(return_value=[ResponseCompleted(answer="done")]))
    loop = Loop.create_default(
        backend,
        interaction=interaction,
        session_manager=sessions,
        working_directory=tmp_path,
        session_name_generator=LocalSessionNameGenerator(),
    )
    loop.agent_runner.compaction.compact_if_needed = Mock(return_value=False)
    loop.register_command_provider(ConversationRecoveryCommands(loop))
    inputs = iter(("/retry" if retry else "/continue", False))
    loop.run(input_source=lambda completer: next(inputs))
    assert sessions.recovery_pending is False
    backend.get_response.assert_called_once()
    assert sum(event.type == "run_retry_started" for event in sessions.session.events) == int(retry)
    interaction.confirm.assert_called_once()
    interaction.info.assert_any_call("Recovery completed." if retry else "Run continued.")


def test_async_continue_recovers_a_cold_stopped_run_from_its_durable_boundary(tmp_path):
    """The continue command recovers a stopped run without rebuilding its input owner."""
    interaction = output_interaction()
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
        mention_manager=MentionManager(),
    )
    loop.register_command_provider(ConversationRecoveryCommands(loop))

    async def recover_session(*, confirmed=False, **_kwargs):
        """Complete the persisted run only after the explicit continue command."""
        if confirmed:
            run = loop._session_manager.session.active_run
            await loop._session_manager.record_run_async(
                "completed",
                run.started_at,
                RunMetrics(
                    active_duration_seconds=0,
                    model_duration_seconds=0,
                    tool_duration_seconds=0,
                    message_count=1,
                    item_count=1,
                ),
            )
        return SimpleNamespace(pending=False, result=None)

    loop.agent_runner.recover_session_async = AsyncMock(side_effect=recover_session)

    async def stop_run(**_kwargs):
        """Persist the run start and leave it unresolved for the continue command."""
        await loop._session_manager.begin_run_async()
        return AgentRunResult(
            final_response=None,
            turns=0,
            stop_reason="stopped",
            metrics=RunMetrics(
                active_duration_seconds=0,
                model_duration_seconds=0,
                tool_duration_seconds=0,
                message_count=1,
                item_count=1,
            ),
        )

    loop.agent_runner.run_async = AsyncMock(side_effect=stop_run)
    values = iter(("question", "/continue", False))

    async def read_input(_completer):
        """Submit work, continue its pause boundary, and leave the conversation."""
        return next(values)

    asyncio.run(loop.run_async(input_source=read_input))

    assert loop.agent_runner.recover_session_async.await_args_list == [
        call(confirmed=False, admitted_at=None),
        call(confirmed=True, admitted_at=None),
    ]
    assert loop._session_manager.recovery_pending is False
    interaction.info.assert_any_call("Run continued.")


def test_async_recoverable_run_failure_keeps_the_input_owner_for_retry(tmp_path):
    """A recoverable agent failure leaves the loop open for an explicit retry command."""
    interaction = output_interaction()
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
        mention_manager=MentionManager(),
    )
    loop.register_command_provider(ConversationRecoveryCommands(loop))

    async def recover_session(*, confirmed=False, **_kwargs):
        """Complete the failed run after explicit retry authorization."""
        if confirmed:
            run = loop._session_manager.session.active_run
            await loop._session_manager.record_run_async(
                "completed",
                run.started_at,
                RunMetrics(
                    active_duration_seconds=0,
                    model_duration_seconds=0,
                    tool_duration_seconds=0,
                    message_count=1,
                    item_count=1,
                ),
            )
        return SimpleNamespace(pending=False, result=None)

    loop.agent_runner.recover_session_async = AsyncMock(side_effect=recover_session)

    async def fail_run(**_kwargs):
        """Persist failure state and return the recoverable run result."""
        await loop._session_manager.begin_run_async()
        await loop._session_manager.record_run_failure_async()
        return AgentRunResult(
            final_response=None,
            turns=0,
            stop_reason=AgentRunStopReason.RECOVERY_REQUIRED,
            metrics=RunMetrics(
                active_duration_seconds=0,
                model_duration_seconds=0,
                tool_duration_seconds=0,
                message_count=1,
                item_count=1,
            ),
        )

    loop.agent_runner.run_async = AsyncMock(side_effect=fail_run)
    values = iter(("question", "/retry", False))

    async def read_input(_completer):
        """Fail one recoverable run, retry it, then end the conversation."""
        return next(values)

    asyncio.run(loop.run_async(input_source=read_input))

    assert loop.agent_runner.recover_session_async.await_args_list == [
        call(confirmed=False, admitted_at=None),
        call(confirmed=True, admitted_at=None),
    ]
    assert loop._session_manager.recovery_pending is False
    assert loop.recovery_pending is False
    interaction.run_metrics.assert_called_once()
    interaction.info.assert_any_call("Recovery completed.")


def test_sync_recovery_rejects_event_loops_and_ignores_unavailable_boundaries(tmp_path):
    """Native synchronous recovery rejects async callers and leaves idle state unchanged."""
    loop = Loop.create_default(
        loop_backend(),
        interaction=output_interaction(),
        working_directory=tmp_path,
    )
    assert loop.recover_pending() is False
    assert loop.recover_pending(retry=True) is False

    async def scenario():
        """Require native async recovery while an event loop owns this thread."""
        with pytest.raises(RuntimeError, match="recover_pending_async"):
            loop.recover_pending()

    asyncio.run(scenario())


def test_sync_recovery_releases_a_live_pause_without_replaying_history(tmp_path):
    """Continuation unblocks the existing paused owner instead of starting durable recovery."""
    control = RunControl()
    loop = Loop.create_default(
        loop_backend(),
        interaction=output_interaction(),
        working_directory=tmp_path,
        run_control=control,
    )
    with control.execution():
        assert control.pause()
        assert loop.recover_pending() is False
        assert control.paused is False
    assert loop.session.events == []


@pytest.mark.parametrize("marker", ["/", ":"])
def test_sync_recovery_commands_report_repeated_failures_without_losing_retry(
    tmp_path,
    caplog,
    marker,
):
    """Failed recovery remains retryable and displays the configured retry command."""
    interaction = output_interaction()
    interaction.confirm.return_value = False
    sessions = SessionManager(interaction=interaction)
    sessions.add_user_message("unfinished")
    sessions.begin_run()
    backend = loop_backend(
        get_response=Mock(
            side_effect=BackendConnectionError("offline", provider="fixture", operation="query"),
        ),
    )
    loop = Loop.create_default(
        backend,
        interaction=interaction,
        session_manager=sessions,
        working_directory=tmp_path,
        session_name_generator=LocalSessionNameGenerator(),
        command_marker=marker,
    )
    loop.agent_runner.compaction.compact_if_needed = Mock(return_value=False)
    loop.register_command_provider(ConversationRecoveryCommands(loop))
    inputs = iter((f"{marker}continue", f"{marker}retry", False))
    loop.run(input_source=lambda completer: next(inputs))
    assert sessions.retry_pending
    assert sessions.recovery_pending
    assert backend.get_response.call_count == 2
    assert len(caplog.records) == 2
    assert all(
        record.levelname == "ERROR" and record.message.startswith("Backend request failed")
        for record in caplog.records
    )
    assert (
        interaction.warning.call_args_list.count(
            call(f"Recovery remains pending. Use {marker}retry to try again."),
        )
        == 2
    )
    assert sum(event.type == "run_failed" for event in sessions.session.events) == 2
    assert sum(event.type == "run_retry_started" for event in sessions.session.events) == 1


def test_recover_pending_async_does_nothing_without_a_recovery_gate(tmp_path):
    """Explicit recovery is unavailable when the session has no pending run."""
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=output_interaction(),
        working_directory=tmp_path,
    )
    loop.agent_runner.recover_session_async = AsyncMock()

    assert asyncio.run(loop.recover_pending_async()) is False
    assert asyncio.run(loop.recover_pending_async(retry=True)) is False
    loop.agent_runner.recover_session_async.assert_not_awaited()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("boundary", ["saved_request", "unfinished_round"])
@pytest.mark.parametrize("reopen", [False, True], ids=["live", "reopened"])
def test_switching_back_resumes_after_a_context_limit_failure(
    tmp_path,
    asynchronous,
    boundary,
    reopen,
):
    """Resume saved requests and tool rounds after switching back, including from disk."""
    oversized = "Saved evidence " + "x" * 17_000
    executed = []

    @tool
    def read_report(section: str) -> str:
        """Return the requested report section."""
        executed.append(section)
        return oversized if section == "first" else "Second section"

    capacities = {"large": 32_768, "small": 4096}
    answer = Message(role="assistant", content="Done.")
    completion = ResponseCompleted(items=(answer,), model="large")

    async def responses(**kwargs):
        """Deliver a final reply through the asynchronous backend interface."""
        yield completion

    def open_loop(sessions):
        """Compose a fresh loop and backend around the supplied session owner."""
        backend = loop_backend(
            default_model="large",
            get_context_window=capacities.__getitem__,
            get_context_window_async=AsyncMock(side_effect=capacities.__getitem__),
            get_response=Mock(side_effect=lambda **kwargs: iter((completion,))),
            get_response_async=Mock(side_effect=responses),
        )
        return Loop.create_default(
            backend,
            interaction=output_interaction(),
            session_manager=sessions,
            tool_registry=ToolRegistry([read_report]),
            working_directory=tmp_path,
            context_settings=ContextSettings(mode="off"),
        )

    database = tmp_path / "sessions.db"
    store = SQLiteSessionStore(database, workspace_id="fixture")
    owner = SessionManager(
        session=Session(name="Saved work", name_source="user", workspace_id="fixture"),
        session_store=store,
    )
    loop = open_loop(owner)
    runner = loop.agent_runner
    owner.add_user_message("Earlier request.")
    runner.run()
    assert loop.session.window.model == "large"
    loop.backend.get_response.reset_mock()

    saved_request = Message(
        role="user",
        content=oversized if boundary == "saved_request" else "Use both report sections.",
    )
    owner.add_user_message(saved_request.content)
    owner.begin_run()
    if boundary == "unfinished_round":
        first = ToolCall(name="read_report", call_id="first", arguments='{"section":"first"}')
        second = ToolCall(name="read_report", call_id="second", arguments='{"section":"second"}')
        owner.add_response(
            Response(answer="", reasoning="", items=(first, second), tool_calls=(first, second)),
        )
        runner.handle_tool_calls(
            Response(answer="", reasoning="", items=(first,), tool_calls=(first,)),
        )
        assert executed == ["first"]
        assert [item.status for item in owner.recovery_state.pending_calls] == [
            "result_available",
            "not_started",
        ]

    before = store.load(loop.session.id)
    generation = loop.backend.get_response_async if asynchronous else loop.backend.get_response
    loop.select_model("small")
    with pytest.raises(ProblemException) as error:
        if asynchronous:
            asyncio.run(runner.query_async())
        else:
            runner.query()
    assert error.value.problem.code == "agent.context_limit"
    generation.assert_not_called()
    blocked = store.load(loop.session.id)
    assert blocked.messages == before.messages
    assert blocked.dispatches == before.dispatches
    assert blocked.window == before.window

    if reopen:
        store = SQLiteSessionStore(database, workspace_id="fixture")
        owner = SessionManager(session=blocked.id, session_store=store)
        loop = open_loop(owner)
        assert loop.model == "small"
        assert loop.session.messages == blocked.messages
        assert loop.session.dispatches == blocked.dispatches
        assert loop.continuable
        loop.backend.get_response.assert_not_called()
        loop.backend.get_response_async.assert_not_called()
        assert executed == (["first"] if boundary == "unfinished_round" else [])

    loop.select_model("large")
    generation = loop.backend.get_response_async if asynchronous else loop.backend.get_response
    generation.assert_not_called()
    pending = (
        asyncio.run(loop.recover_pending_async(retry=not reopen))
        if asynchronous
        else loop.recover_pending(retry=not reopen)
    )

    assert not pending and not loop.recovery_pending
    generation.assert_called_once()
    submitted = generation.call_args.kwargs
    assert submitted["model"] == "large"
    assert submitted["input"].count(saved_request) == 1
    completed = store.load(loop.session.id)
    assert completed.messages[: len(before.messages)] == before.messages
    assert completed.messages.count(saved_request) == 1
    if boundary == "unfinished_round":
        assert executed == ["first", "second"]
        calls = [item for item in submitted["input"] if isinstance(item, ToolCall)]
        results = [item for item in submitted["input"] if isinstance(item, ToolResult)]
        assert (
            [item.call_id for item in calls]
            == [item.call_id for item in results]
            == [
                "first",
                "second",
            ]
        )
        assert results[0] == before.messages[-1]
        assert json.loads(results[1].output)["result"] == "Second section"
        assert completed.messages[len(before.messages) :] == [results[1], answer]
    else:
        assert not executed
        assert completed.messages[len(before.messages) :] == [answer]


def test_recover_pending_async_releases_a_live_pause_without_session_recovery(tmp_path):
    """Continuing a live pause changes its state without starting another recovery run."""
    control = RunControl()
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=output_interaction(),
        working_directory=tmp_path,
        run_control=control,
    )
    loop.agent_runner.recover_session_async = AsyncMock()

    async def scenario():
        """Park and release the same scoped run through the shared control state."""
        with control.execution(async_owner=True):
            assert control.pause() is True
            assert await loop.recover_pending_async() is False
            assert control.paused is False

    asyncio.run(scenario())
    loop.agent_runner.recover_session_async.assert_not_awaited()


@pytest.mark.parametrize("command", ["/continue", "/retry"])
@pytest.mark.parametrize("failed", [False, True])
def test_commands_resume_startup_recovery_after_the_prompt_was_declined(tmp_path, command, failed):
    """Either recovery command continues a run after startup recovery was declined."""
    interaction = output_interaction()
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        session=Session(messages=[Message(role="user", content="unfinished")]),
        working_directory=tmp_path,
        mention_manager=MentionManager(),
    )
    loop.register_command_provider(ConversationRecoveryCommands(loop))
    if failed:
        loop._session_manager.begin_run()
        loop._session_manager.record_run_failure()

    async def recover_session(*, confirmed=False, **_kwargs):
        """Leave startup recovery pending, then durably finish explicit continuation."""
        if not confirmed:
            return SimpleNamespace(pending=True, result=None)
        if loop._session_manager.retry_pending:
            await loop._session_manager.begin_run_retry_async()
        run = loop.session.active_run or await loop._session_manager.begin_run_async()
        await loop._session_manager.record_run_async(
            "completed",
            run.started_at,
            RunMetrics(
                active_duration_seconds=0,
                model_duration_seconds=0,
                tool_duration_seconds=0,
                message_count=1,
                item_count=1,
            ),
        )
        return SimpleNamespace(pending=False, result=None)

    loop.agent_runner.recover_session_async = AsyncMock(side_effect=recover_session)
    assert loop.continuable is True
    assert loop.retry_pending is True
    values = iter((command, False))

    async def read_input(_completer):
        """Continue the declined recovery and then exit the conversation."""
        return next(values)

    asyncio.run(loop.run_async(input_source=read_input))

    assert loop.agent_runner.recover_session_async.await_args_list == [
        call(confirmed=False, admitted_at=None),
        call(confirmed=True, admitted_at=None),
    ]
    assert loop.recovery_pending is False


@pytest.mark.parametrize("explicit", [False, True])
def test_async_recovery_retains_pending_state_after_recoverable_failure(tmp_path, explicit):
    """A recoverable failure keeps the recovery gate set until a later attempt."""
    interaction = output_interaction()
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
    )
    loop._session_manager.add_user_message("unfinished")
    await_manager_run = loop._session_manager.begin_run()
    assert await_manager_run is not None
    loop._session_manager.record_run_failure()
    loop.agent_runner.recover_session_async = AsyncMock(
        return_value=AgentRecoveryStatus(
            pending=False,
            result=AgentRunResult(
                final_response=None,
                turns=0,
                stop_reason=AgentRunStopReason.RECOVERY_REQUIRED,
                metrics=RunMetrics(
                    active_duration_seconds=0,
                    model_duration_seconds=0,
                    tool_duration_seconds=0,
                    message_count=1,
                    item_count=1,
                ),
            ),
        ),
    )

    assert asyncio.run(loop._recover_session_async(explicit=explicit)) is True

    assert loop._session_manager.recovery_pending is True
    assert loop._session_manager.retry_pending is True
    interaction.run_metrics.assert_called_once()
    loop.agent_runner.recover_session_async.assert_awaited_once_with(
        confirmed=explicit,
        admitted_at=None,
    )


def test_async_run_completion_preserves_user_named_sessions(tmp_path):
    """A user-controlled name bypasses automatic async naming after completion."""
    interaction = output_interaction()
    generator = SimpleNamespace(generate_async=AsyncMock())
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
        session_name_generator=generator,
    )
    loop.session.rename("Chosen title", source="user")
    loop.agent_runner.recover_session_async = AsyncMock(
        return_value=SimpleNamespace(pending=False, result=None),
    )
    loop.agent_runner.run_async = AsyncMock(
        return_value=AgentRunResult(
            final_response=None,
            turns=1,
            stop_reason="completed",
            metrics=RunMetrics(
                active_duration_seconds=0,
                model_duration_seconds=0,
                tool_duration_seconds=0,
                message_count=1,
                item_count=1,
            ),
        ),
    )

    messages = iter(("Question", False))

    async def read_input(_completer):
        """Submit one message before the conversation exits."""
        return next(messages)

    asyncio.run(loop.run_async(input_source=read_input))

    generator.generate_async.assert_not_awaited()
    assert loop.session.name == "Chosen title"


def test_async_run_completion_rejects_missing_metrics(tmp_path):
    """Async run completion requires the same final metrics as the synchronous path."""
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=output_interaction(),
        working_directory=tmp_path,
    )
    result = AgentRunResult(final_response=None, turns=0, stop_reason="cancelled")
    loop.agent_runner.recover_session_async = AsyncMock(
        return_value=SimpleNamespace(pending=False, result=None),
    )
    loop.agent_runner.run_async = AsyncMock(return_value=result)

    async def read_input(_completer):
        """Submit a prompt that reaches run completion."""
        return "Question"

    with pytest.raises(TypeError, match="completion metrics"):
        asyncio.run(loop.run_async(input_source=read_input))


def test_run_async_accepts_an_awaitable_input_source_and_preserves_steering(tmp_path):
    """Explicit steering text bypasses command dispatch on the async path."""
    interaction = output_interaction()
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
    )
    loop.agent_runner.recover_session_async = AsyncMock(
        return_value=SimpleNamespace(pending=False, result=None),
    )
    loop.agent_runner.run_async = AsyncMock(
        return_value=AgentRunResult(
            final_response=None,
            turns=0,
            stop_reason="cancelled",
            metrics=RunMetrics(
                active_duration_seconds=0,
                model_duration_seconds=0,
                tool_duration_seconds=0,
                message_count=1,
                item_count=1,
            ),
        ),
    )
    values = iter((SteeringMessage("/exit"), False))

    async def read_input(_completer):
        """Return a steering message, then finish the async input stream."""
        return next(values)

    asyncio.run(loop.run_async(input_source=read_input))

    assert loop.messages == [Message(role="user", content="/exit")]
    loop.agent_runner.run_async.assert_awaited_once_with(admitted_at=ANY)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_loop_skips_admitted_input_from_a_different_session(tmp_path, asynchronous):
    """Stale durable input envelopes are rejected before message preparation or execution."""
    interaction = output_interaction()
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
    )
    loop.agent_runner.run = Mock()
    loop.agent_runner.run_async = AsyncMock()
    admitted = AdmittedConversationInput(
        input_id="stale-input",
        session_id="different-session",
        message="must not execute",
        bypass_commands=True,
    )

    if asynchronous:
        loop.agent_runner.recover_session_async = AsyncMock(
            return_value=SimpleNamespace(pending=False, result=None),
        )
        values = iter((admitted, False))

        async def read_input(_completer):
            """Return stale input and then end the async stream."""
            return next(values)

        asyncio.run(loop.run_async(input_source=read_input))
    else:
        loop.agent_runner.recover_session = Mock(
            return_value=SimpleNamespace(pending=False, result=None),
        )
        values = iter((admitted, False))
        loop.run(input_source=lambda _completer: next(values))

    interaction.warning.assert_called_once_with(
        "Queued input belongs to a different session and was skipped.",
    )
    loop.agent_runner.run.assert_not_called()
    loop.agent_runner.run_async.assert_not_awaited()


@pytest.mark.parametrize("asynchronous", [False, True])
def test_loop_consumes_current_session_envelopes_as_user_messages(tmp_path, asynchronous):
    """Accepted durable envelopes bypass commands and consume with canonical history."""
    interaction = output_interaction()
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
    )
    accepted = loop._session_manager.queue_input("/exit", priority=1, bypass_commands=True)
    admitted = AdmittedConversationInput(
        input_id=accepted.input_id,
        session_id=loop.session.id,
        message=accepted.content,
        bypass_commands=True,
    )
    result = AgentRunResult(
        final_response=None,
        turns=0,
        stop_reason="cancelled",
        metrics=RunMetrics(
            active_duration_seconds=0,
            model_duration_seconds=0,
            tool_duration_seconds=0,
            message_count=1,
            item_count=1,
        ),
    )

    if asynchronous:
        loop.agent_runner.recover_session_async = AsyncMock(
            return_value=SimpleNamespace(pending=False, result=None),
        )
        loop.agent_runner.run_async = AsyncMock(return_value=result)
        values = iter((admitted, False))

        async def read_input(_completer):
            """Return one accepted durable envelope and finish the stream."""
            return next(values)

        asyncio.run(loop.run_async(input_source=read_input))
        loop.agent_runner.run_async.assert_awaited_once_with(admitted_at=ANY)
    else:
        loop.agent_runner.recover_session = Mock(
            return_value=SimpleNamespace(pending=False, result=None),
        )
        loop.agent_runner.run = Mock(return_value=result)
        values = iter((admitted, False))
        loop.run(input_source=lambda _completer: next(values))
        loop.agent_runner.run.assert_called_once_with(admitted_at=ANY)

    assert loop.messages == [Message(role="user", content="/exit")]
    assert loop._session_manager.session.pending_inputs == ()


def test_run_async_requires_native_input_for_legacy_interactions(tmp_path):
    """Async orchestration refuses a synchronous prompt instead of blocking the event loop."""
    interaction = output_interaction()
    interaction.prompt.return_value = False
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
    )
    loop.agent_runner.recover_session_async = AsyncMock(
        return_value=SimpleNamespace(pending=False, result=None),
    )

    with pytest.raises(ProblemException) as captured:
        asyncio.run(loop.run_async())

    assert captured.value.problem.code == "interaction.async_required"
    interaction.prompt.assert_not_called()
    interaction.conversation_ended.assert_not_called()


def test_run_async_keeps_handled_commands_in_the_current_session(tmp_path):
    """Handled commands that retain their session do not trigger recovery again."""
    interaction = output_interaction()
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
        mention_manager=MentionManager(),
    )
    loop.agent_runner.recover_session_async = AsyncMock(
        return_value=SimpleNamespace(pending=False, result=None),
    )

    def probe():
        """Handle one command without changing the current session."""

    loop.command_manager.register(probe)
    values = iter(("/probe", False))

    async def read_input(_completer):
        """Return a handled command, then end the conversation."""
        return next(values)

    asyncio.run(loop.run_async(input_source=read_input))

    loop.agent_runner.recover_session_async.assert_awaited_once_with(
        confirmed=False,
        admitted_at=None,
    )


def test_run_async_skips_input_after_exit_was_requested(tmp_path):
    """An already requested exit still finalizes the conversation once."""
    interaction = output_interaction()
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
    )
    loop.agent_runner.recover_session_async = AsyncMock(
        return_value=SimpleNamespace(pending=False, result=None),
    )
    loop.command_manager.request_exit()

    asyncio.run(loop.run_async())

    interaction.prompt.assert_not_called()
    interaction.conversation_ended.assert_called_once_with()


def test_run_async_recovers_session_changes_and_resumes_on_new_input(
    tmp_path,
):
    """Session selection checks recovery and new input explicitly resumes its boundary."""
    interaction = output_interaction()
    interaction.worker_calls_routed = True
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
    )
    recovered = AgentRunResult(
        final_response=None,
        turns=0,
        stop_reason="cancelled",
        metrics=RunMetrics(
            active_duration_seconds=0,
            model_duration_seconds=0,
            tool_duration_seconds=0,
            message_count=0,
            item_count=0,
        ),
    )
    recovery_calls = 0

    async def recover_session_async(**kwargs):
        """Verify new input precedes automatic recovery after session selection."""
        nonlocal recovery_calls
        recovery_calls += 1
        if recovery_calls == 2:
            await loop._session_manager.begin_run_async()
            return SimpleNamespace(pending=True, result=None)
        if recovery_calls == 3:
            assert kwargs == {"confirmed": True, "admitted_at": ANY}
            assert loop.messages[-1].content == "hello"
        return SimpleNamespace(pending=False, result=recovered)

    loop.agent_runner.recover_session_async = AsyncMock(side_effect=recover_session_async)
    loop.agent_runner.run_async = AsyncMock()
    values = iter(("/new", "hello", False))

    async def read_input(_completer):
        """Feed the new-session command and an input that authorizes recovery."""
        return next(values)

    asyncio.run(loop.run_async(input_source=read_input))

    assert loop.agent_runner.recover_session_async.await_count == 3
    loop.agent_runner.run_async.assert_not_awaited()
    assert interaction.run_metrics.call_count == 2
    interaction.warning.assert_not_called()


def test_run_async_handles_skill_priorities_and_attached_reference_sizes(tmp_path):
    """Async message preparation retains skill hints and attachment size notices."""
    interaction = output_interaction()
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
    )
    instructions = Mock()
    instructions.skill_manager.names = ("guide",)
    instructions.set_skill_catalog_priorities_async = AsyncMock(return_value=True)
    loop._instructions_manager = instructions
    references = [
        ContextReference(
            kind="file",
            path="small.txt",
            content="text",
            included_bytes=4,
            size_bytes=4,
            truncated=False,
        ),
        ContextReference(
            kind="file",
            path="large.txt",
            content="text",
            included_bytes=2,
            size_bytes=4,
            truncated=True,
        ),
    ]
    loop._mention_manager.resolve_async = AsyncMock(return_value=references)
    loop.agent_runner.recover_session_async = AsyncMock(
        return_value=SimpleNamespace(pending=False, result=None),
    )
    loop.agent_runner.run_async = AsyncMock(
        return_value=AgentRunResult(
            final_response=None,
            turns=0,
            stop_reason="cancelled",
            metrics=RunMetrics(
                active_duration_seconds=0,
                model_duration_seconds=0,
                tool_duration_seconds=0,
                message_count=1,
                item_count=1,
            ),
        ),
    )
    values = iter(("$guide", False))

    async def read_input(_completer):
        """Return a skill mention, then end the input stream."""
        return next(values)

    asyncio.run(loop.run_async(input_source=read_input))

    instructions.set_skill_catalog_priorities_async.assert_has_awaits(
        [call(("guide",), loop.agent), call(())],
    )
    assert interaction.info.call_args_list[:2] == [
        call("Attached small.txt: 4 bytes."),
        call("Attached large.txt: 2 bytes of 4 bytes. Additional content stays local until read."),
    ]


def test_run_async_warns_when_skill_metadata_does_not_fit(tmp_path):
    """A rejected skill hint warns but still runs the requested message."""
    interaction = output_interaction()
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
    )
    instructions = Mock()
    instructions.skill_manager.names = ("guide",)
    instructions.set_skill_catalog_priorities_async = AsyncMock(return_value=False)
    loop._instructions_manager = instructions
    loop._mention_manager.resolve_async = AsyncMock(return_value=[])
    loop._session_manager.add_user_message = Mock()
    loop.agent_runner.recover_session_async = AsyncMock(
        return_value=SimpleNamespace(pending=False, result=None),
    )
    loop.agent_runner.run_async = AsyncMock(
        return_value=AgentRunResult(
            final_response=None,
            turns=0,
            stop_reason="cancelled",
            metrics=RunMetrics(
                active_duration_seconds=0,
                model_duration_seconds=0,
                tool_duration_seconds=0,
                message_count=1,
                item_count=1,
            ),
        ),
    )
    values = iter(("$guide", False))

    async def read_input(_completer):
        """Return one skill reference, then finish the input stream."""
        return next(values)

    asyncio.run(loop.run_async(input_source=read_input))

    interaction.warning.assert_called_once_with(
        "Referenced skill metadata could not fit in the instruction budget; "
        "use activate_skill to load a skill.",
    )
    loop.agent_runner.run_async.assert_awaited_once_with(admitted_at=ANY)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("failure", ["hint", "mention"])
def test_delivered_input_preparation_failure_has_a_durable_terminal_outcome(
    tmp_path,
    monkeypatch,
    caplog,
    asynchronous,
    failure,
):
    """An unusable accepted input is visibly rejected and cannot reappear on restart."""
    interaction = output_interaction()
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    sessions = SessionManager(
        interaction=interaction,
        session_store=store,
        workspace_id="workspace",
    )
    event = sessions.queue_input("invalid input", priority=1, bypass_commands=True)
    sessions.mark_input_delivered(event.input_id)
    loop = Loop.create_default(
        loop_backend(),
        interaction=interaction,
        session_manager=sessions,
        working_directory=tmp_path,
    )
    error = ValueError("invalid preparation")
    target = loop.instructions_manager if failure == "hint" else loop._mention_manager
    name = "set_skill_catalog_priorities" if failure == "hint" else "resolve"
    monkeypatch.setattr(
        target,
        name + ("_async" if asynchronous else ""),
        AsyncMock(side_effect=error) if asynchronous else Mock(side_effect=error),
    )
    inputs = iter(
        (AdmittedConversationInput(event.input_id, event.session_id, event.content, True), False),
    )

    async def receive_async(completer):
        """Return the delivered envelope through the asynchronous input boundary."""
        return next(inputs)

    if asynchronous:
        asyncio.run(loop.run_async(input_source=receive_async))
    else:
        loop.run(input_source=lambda completer: next(inputs))
    assert sessions.messages == []
    saved = store.load(sessions.session.id)
    assert saved.pending_inputs == ()
    assert saved.events[-1].type == "input_rejected"
    interaction.report.assert_called_once()
    expected_code = (
        "skill_hint.preparation_failed" if failure == "hint" else "mention.resolution_failed"
    )
    assert interaction.report.call_args.args[0].code == expected_code
    assert len(caplog.records) == 1
    assert caplog.records[0].levelname == "ERROR"


def test_run_async_reports_skill_hint_cleanup_failure_after_completion(tmp_path):
    """Async hint cleanup failures are reported without masking a completed turn."""
    interaction = output_interaction()
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
    )
    instructions = Mock()
    instructions.skill_manager.names = ("guide",)

    async def set_priorities(names, agent=None):
        """Accept the request hint and fail only when cleanup clears it."""
        if names:
            return True
        raise UnicodeError("invalid project instructions")

    instructions.set_skill_catalog_priorities_async = AsyncMock(side_effect=set_priorities)
    loop._instructions_manager = instructions
    loop._mention_manager.resolve_async = AsyncMock(return_value=[])
    loop.agent_runner.recover_session_async = AsyncMock(
        return_value=SimpleNamespace(pending=False, result=None),
    )
    loop.agent_runner.run_async = AsyncMock(
        return_value=AgentRunResult(
            final_response=None,
            turns=0,
            stop_reason="cancelled",
            metrics=RunMetrics(
                active_duration_seconds=0,
                model_duration_seconds=0,
                tool_duration_seconds=0,
                message_count=1,
                item_count=1,
            ),
        ),
    )
    values = iter(("$guide", False))

    async def read_input(_completer):
        """Return one skill hint, then finish the conversation."""
        return next(values)

    asyncio.run(loop.run_async(input_source=read_input))

    assert interaction.report.call_args.args[0].code == "skill_hint.cleanup_failed"
    loop.agent_runner.run_async.assert_awaited_once_with(admitted_at=ANY)


@pytest.mark.parametrize(
    ("failure", "skill_hints_enabled"),
    [("priority", True), ("mention", True), ("mention", False)],
)
def test_run_async_reports_message_preparation_failures(tmp_path, failure, skill_hints_enabled):
    """Async preparation errors report safely and keep the conversation available."""
    interaction = output_interaction()
    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        working_directory=tmp_path,
        mention_manager=None if skill_hints_enabled else MentionManager(),
    )
    instructions = Mock()
    instructions.skill_manager.names = ("guide",)
    instructions.set_skill_catalog_priorities_async = AsyncMock(
        side_effect=(ValueError("priority") if failure == "priority" else None),
    )
    loop._instructions_manager = instructions
    if failure == "mention":
        loop._mention_manager.resolve_async = AsyncMock(side_effect=OSError("mention"))
    loop.agent_runner.run_async = AsyncMock()
    loop.agent_runner.recover_session_async = AsyncMock(
        return_value=SimpleNamespace(pending=False, result=None),
    )
    values = iter(("$guide", False))

    async def read_input(_completer):
        """Return one preparation input, then end the conversation."""
        return next(values)

    asyncio.run(loop.run_async(input_source=read_input))

    interaction.report.assert_called_once()
    assert loop.agent_runner.run_async.await_count == 0
    if failure == "mention" and skill_hints_enabled:
        instructions.set_skill_catalog_priorities_async.assert_has_awaits(
            [call(("guide",), loop.agent), call(())],
        )
    elif failure == "mention":
        instructions.set_skill_catalog_priorities_async.assert_not_awaited()


def test_run_does_not_offer_to_retry_permanent_failures(tmp_path):
    """Permanent backend failures are reported once and leave the application running."""
    error = BackendAuthenticationError(
        "invalid key",
        provider="openai",
        operation="create_response",
        status_code=401,
    )
    backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = None
    backend.get_response.side_effect = error
    interaction = output_interaction()
    interaction.prompt.side_effect = ["hello", False]

    Loop.create_default(backend=backend, interaction=interaction, working_directory=tmp_path).run()

    problem = interaction.report.call_args.args[0]
    assert problem.detail == "invalid key"
    assert problem.metadata == {"status_code": 401}
    interaction.confirm.assert_not_called()


def test_run_reports_a_missing_backend_resource_without_model_selection(tmp_path):
    """Report a missing request resource through the backend error path."""
    backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = None
    backend.get_models.return_value = [ModelInfo(id="model")]
    backend.get_response.side_effect = BackendNotFoundError(
        "A referenced provider file was not found.",
        provider="openai",
        operation="create_response",
        code="file_not_found",
        status_code=404,
    )
    interaction = output_interaction()
    interaction.prompt.side_effect = ["hello", False, False]

    Loop.create_default(backend=backend, interaction=interaction, working_directory=tmp_path).run()

    interaction.report.assert_called_once()
    assert interaction.report.call_args.args[0].metadata["provider_code"] == "file_not_found"
    assert interaction.prompt.call_count == 2


def test_run_selects_an_available_model_after_not_found(tmp_path):
    """A missing model delegates replacement selection to the interaction."""
    error = BackendModelNotFoundError(
        "model missing",
        provider="openai",
        operation="create_response",
        status_code=404,
    )
    models = [ModelInfo(id="first"), ModelInfo(id="second")]
    backend = model_backend(default_model="missing", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = None
    backend.get_models.return_value = models
    backend.get_response.side_effect = [error, [ResponseCompleted(model="second")]]
    interaction = output_interaction()
    interaction.prompt.side_effect = ["hello", "second", False]

    loop = Loop.create_default(backend=backend, interaction=interaction, working_directory=tmp_path)
    loop.run()

    assert loop.model == "second"
    assert loop.session.model == "second"
    assert backend.get_response.call_args_list[1].kwargs["model"] == "second"
    assert interaction.prompt.call_args_list[1].args == ("Select a replacement model:",)
    assert interaction.prompt.call_args_list[1].kwargs == {
        "choices": {"first": "first", "second": "second"},
    }
    interaction.info.assert_any_call("Using model: second")


def test_run_re_prompts_when_user_selects_same_failed_model(tmp_path):
    """The fallback selector re-prompts when the user selects the already-failed model."""
    error = BackendModelNotFoundError("missing", provider="openai", operation="create_response")
    backend = model_backend(default_model="missing", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = None
    backend.get_models.return_value = [ModelInfo(id="second"), ModelInfo(id="missing")]
    backend.get_response.side_effect = [error, [ResponseCompleted()], [ResponseCompleted()]]
    interaction = output_interaction()
    interaction.prompt.side_effect = ["hello", "missing", "second", False]
    # First call returns False (re-prompt), second call returns True (accept)
    interaction.confirm.side_effect = [False, True]

    loop = Loop.create_default(
        backend=backend,
        interaction=interaction,
        model="missing",
        working_directory=tmp_path,
    )
    loop.run()

    assert loop.model == "second"
    interaction.warning.assert_any_call(
        "Model 'missing' was already unavailable; the same failure is "
        "likely to re-occur unless the backend is updated.",
    )
    interaction.confirm.assert_called()


def test_run_accepts_same_failed_model_on_confirm(tmp_path):
    """Selecting the failed model and confirming accepts it, breaking immediately."""
    error = BackendModelNotFoundError("missing", provider="openai", operation="create_response")
    backend = model_backend(default_model="missing", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = None
    backend.get_models.return_value = [ModelInfo(id="second"), ModelInfo(id="missing")]
    backend.get_response.side_effect = [error, [ResponseCompleted()]]
    interaction = output_interaction()
    interaction.prompt.side_effect = ["hello", "missing", False]
    # confirm returns True to accept the same failed model
    interaction.confirm.return_value = True

    loop = Loop.create_default(
        backend=backend,
        interaction=interaction,
        model="missing",
        working_directory=tmp_path,
    )
    loop.run()

    assert loop.model == "missing"
    assert loop.session.model == "missing"
    interaction.warning.assert_any_call(
        "Model 'missing' was already unavailable; the same failure is "
        "likely to re-occur unless the backend is updated.",
    )


@pytest.mark.parametrize(
    "models",
    [[], BackendConnectionError("offline", provider="openai", operation="list_models")],
)
def test_run_stops_model_fallback_when_discovery_fails(tmp_path, models):
    """Unavailable or empty model discovery returns safely to the conversation prompt."""
    missing = BackendModelNotFoundError("missing", provider="openai", operation="create_response")
    backend = model_backend(default_model="missing", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = None
    backend.get_response.side_effect = missing
    if isinstance(models, Exception):
        backend.get_models.side_effect = models
    else:
        backend.get_models.return_value = models
    interaction = output_interaction()
    interaction.prompt.side_effect = ["hello", False]

    Loop.create_default(backend=backend, interaction=interaction, working_directory=tmp_path).run()

    if isinstance(models, Exception):
        assert any(
            problem.detail == "The backend is not reachable."
            for problem in (call.args[0] for call in interaction.report.call_args_list)
        )
    else:
        interaction.warning.assert_any_call("The backend reported no available models.")


def test_run_can_stop_model_selection(tmp_path):
    """Declining the shared singleton choice prompt abandons the failed response turn."""
    missing = BackendModelNotFoundError("missing", provider="openai", operation="create_response")
    backend = model_backend(default_model="missing", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = None
    backend.get_models.return_value = [ModelInfo(id="replacement")]
    backend.get_response.side_effect = missing
    interaction = output_interaction()
    interaction.prompt.side_effect = ["hello", False, False]

    Loop.create_default(backend=backend, interaction=interaction, working_directory=tmp_path).run()

    assert backend.get_response.call_count == 1
    assert interaction.prompt.call_args_list[1].args == ("Select a replacement model:",)
    assert interaction.prompt.call_args_list[1].kwargs == {
        "choices": {"replacement": "replacement"},
    }


def test_run_accepts_the_only_available_model_after_not_found(tmp_path):
    """Selecting the sole discovered model retries the response with that model."""
    missing = BackendModelNotFoundError("missing", provider="openai", operation="create_response")
    backend = model_backend(default_model="missing", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = None
    backend.get_models.return_value = [ModelInfo(id="replacement")]
    backend.get_response.side_effect = [missing, [ResponseCompleted(model="replacement")]]
    interaction = output_interaction()
    interaction.prompt.side_effect = ["hello", "replacement", False]

    loop = Loop.create_default(backend=backend, interaction=interaction, working_directory=tmp_path)
    loop.run()

    assert loop.model == "replacement"
    assert backend.get_response.call_args_list[1].kwargs["model"] == "replacement"
    assert interaction.prompt.call_args_list[1].args == ("Select a replacement model:",)


def test_run_can_exit_multi_model_fallback_selection(tmp_path):
    """Exiting a multi-model fallback selector abandons only the failed response turn."""
    missing = BackendModelNotFoundError("missing", provider="openai", operation="create_response")
    backend = model_backend(default_model="missing", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = None
    backend.get_models.return_value = [ModelInfo(id="first"), ModelInfo(id="second")]
    backend.get_response.side_effect = missing
    interaction = output_interaction()
    interaction.prompt.side_effect = ["hello", False, False]

    Loop.create_default(backend=backend, interaction=interaction, working_directory=tmp_path).run()

    assert backend.get_response.call_count == 1
    interaction.confirm.assert_not_called()


def test_loop_uses_an_injected_mention_registry(tmp_path):
    """Library callers can replace all default mention semantics and completion."""
    mentions = Mock(spec=MentionManager)
    mentions.markers = frozenset()
    mentions.completion_adapters = ()
    mentions.resolve.return_value = ()
    skill = Skill("review", "Review code.", tmp_path / "skills" / "review" / "SKILL.md")
    instructions = InstructionsManager(skill_manager=SkillManager([skill]))
    set_priorities = Mock(wraps=instructions.set_skill_catalog_priorities)
    instructions.set_skill_catalog_priorities = set_priorities
    backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = None
    backend.get_response.return_value = [ResponseCompleted()]
    interaction = output_interaction()
    interaction.prompt.side_effect = ["Custom $review", False]

    Loop.create_default(
        backend=backend,
        interaction=interaction,
        mention_manager=mentions,
        instructions_manager=instructions,
        working_directory=tmp_path,
    ).run()

    mentions.resolve.assert_called_once_with("Custom $review")
    set_priorities.assert_not_called()
    completer = interaction.prompt.call_args_list[0].kwargs["completer"]
    assert not list(completer.get_completions(Document("$"), Mock()))


def test_loop_leaves_skill_hints_unchanged_after_an_injected_mention_failure(tmp_path):
    """Injected mention failures do not mutate the skill-hint presentation state."""
    mentions = Mock(spec=MentionManager)
    mentions.markers = frozenset()
    mentions.completion_adapters = ()
    mentions.resolve.side_effect = ValueError("invalid custom reference")
    instructions = InstructionsManager()
    set_priorities = Mock(wraps=instructions.set_skill_catalog_priorities)
    instructions.set_skill_catalog_priorities = set_priorities
    backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
    interaction = output_interaction()
    interaction.prompt.side_effect = ["Custom $reference", False]

    Loop.create_default(
        backend=backend,
        interaction=interaction,
        mention_manager=mentions,
        instructions_manager=instructions,
        working_directory=tmp_path,
    ).run()

    set_priorities.assert_not_called()
    backend.get_response.assert_not_called()


def test_loop_passes_custom_instruction_fallbacks_to_discovery(tmp_path):
    """Loop discovery exposes configured fallback instruction filenames to library callers."""
    (tmp_path / "CUSTOM.md").write_text("custom instructions", encoding="utf-8")

    loop = Loop.create_default(
        backend=loop_backend(),
        working_directory=tmp_path,
        agents_filenames=("AGENTS.md", "CUSTOM.md"),
    )

    assert loop.instructions is not None
    assert loop.instructions.index("</agent_instructions>") < loop.instructions.index(
        "custom instructions",
    )


def test_loop_uses_an_injected_permission_manager(tmp_path):
    """An explicit permission manager replaces local policy discovery."""
    permissions = PermissionManager(configuration=PermissionConfiguration())

    loop = Loop.create_default(
        backend=loop_backend(),
        permission_manager=permissions,
        working_directory=tmp_path,
    )

    assert loop.permission_manager is permissions


def test_loops_share_local_conversation_context(tmp_path):
    """Injected context keeps history while each loop applies its backend metadata."""
    session = Session(
        messages=[Message(role="user", content="hello")],
        tokens=12,
        model="served-model",
    )
    first = Loop.create_default(backend=loop_backend(), session=session, working_directory=tmp_path)
    second_backend = model_backend(
        default_model="other-model",
        prepare_context=Mock(side_effect=list),
    )
    second_backend.get_response.return_value = [ResponseCompleted()]
    second = Loop.create_default(
        backend=second_backend,
        session=session,
        working_directory=tmp_path,
        stream=True,
        context_settings=ContextSettings(mode="off"),
    )

    assert first.session is second.session is session
    assert second.messages == [Message(role="user", content="hello")]
    assert second.session.tokens == 12
    assert second.session.model == "served-model"
    response = second.agent_runner.query()
    assert response.answer == ""
    assert response.reasoning == ""
    assert response.metrics.duration_seconds >= 0
    second_backend.get_response.assert_called_once_with(
        input=session.messages,
        instructions=second.instructions,
        stream=True,
        model="served-model",
        hyperparameters=GenerationHyperparameters(),
        tools=(),
    )


def test_new_session_is_not_persisted_until_its_first_completed_query(tmp_path):
    """A fresh session commits working identity before persisting its first conversation snapshot."""
    backend = loop_backend(
        get_response=Mock(
            return_value=[
                ResponseCompleted(
                    items=(Message(role="assistant", content="answer"),),
                    usage=Usage(total_tokens=9),
                    model="served-model",
                ),
            ],
        ),
    )
    interaction = output_interaction()
    interaction.prompt.side_effect = ["hello", False]
    store = SQLiteSessionStore(tmp_path / ".loop" / "sessions.db", workspace_id="workspace")
    session_manager = SessionManager(interaction=interaction, session_store=store)
    loop = Loop.create_default(
        backend=backend,
        working_directory=tmp_path,
        interaction=interaction,
        session_manager=session_manager,
    )

    assert store.path.exists()
    assert store.list() == []

    loop.run()

    session_info = store.list()[0]
    assert store.load(session_info.id) == loop.session
    assert loop.session.messages == [
        Message(role="user", content="hello"),
        Message(role="assistant", content="answer"),
    ]
    assert loop.session.tokens == 9
    assert loop.session.model == "served-model"


def test_loop_correlates_first_message_and_run_with_its_session_identifier(tmp_path):
    """A new session retains one identifier throughout its first traced run."""
    interaction = output_interaction()
    interaction.prompt.side_effect = ["hello", False]
    backend = loop_backend(get_response=Mock(return_value=[ResponseCompleted()]))
    adapter = MemoryTelemetryAdapter()
    telemetry = Telemetry(adapter, flush_seconds=0.01)
    set_telemetry(telemetry)
    try:
        loop = Loop.create_default(
            backend=backend,
            interaction=interaction,
            working_directory=tmp_path,
        )
        loop.run()
        assert telemetry.close(1)
    finally:
        set_telemetry(None)

    message = next(record for record in adapter.records if record.event_name == "message.accepted")
    session_records = [record for record in adapter.records if record.session_id is not None]
    assert {record.session_id for record in session_records} == {loop.session.id}
    assert message.message_sequence == 0
    assert message.trace_id is not None


def test_loop_does_not_mark_a_message_accepted_before_sync_persistence(tmp_path):
    """A failed durable write cannot emit the message-accepted activity."""
    interaction = output_interaction()
    interaction.prompt.return_value = "hello"
    store = Mock(spec=MemorySessionStore)
    store.save.side_effect = OSError("store unavailable")
    store.temporary_root = tmp_path / "scratch"
    store.scratch_roots = ()
    sessions = SessionManager(interaction=interaction, session_store=store)
    adapter = MemoryTelemetryAdapter()
    telemetry = Telemetry(adapter, flush_seconds=0.01)
    set_telemetry(telemetry)
    try:
        loop = Loop.create_default(
            backend=loop_backend(),
            interaction=interaction,
            session_manager=sessions,
            working_directory=tmp_path,
        )
        with pytest.raises(OSError, match="store unavailable"):
            loop.run()
        assert telemetry.close(1)
    finally:
        set_telemetry(None)

    assert loop.messages == []
    assert store.save.call_count == 1
    assert not any(record.event_name == "message.accepted" for record in adapter.records)


def test_run_does_not_generate_a_name_for_an_already_named_session(tmp_path):
    """Completed queries retain a non-provisional session name at the loop boundary."""
    interaction = output_interaction()
    interaction.prompt.side_effect = ["hello", False]
    generator = Mock()
    loop = Loop.create_default(
        backend=loop_backend(get_response=Mock(return_value=[ResponseCompleted()])),
        working_directory=tmp_path,
        interaction=interaction,
        session=Session(name="My session", name_source="user"),
        session_name_generator=generator,
    )

    loop.run()

    generator.generate.assert_not_called()
    assert loop.session.name == "My session"


def test_run_reports_a_problem_when_automatic_session_naming_fails(tmp_path):
    """Completed runs report automatic naming failures without interrupting the conversation."""
    interaction = output_interaction()
    interaction.prompt.side_effect = ["hello", False]
    generator = Mock()
    generator.generate.side_effect = RuntimeError("Generator is unavailable")
    loop = Loop.create_default(
        backend=loop_backend(
            get_response=Mock(
                return_value=[
                    ResponseCompleted(items=(Message(role="assistant", content="answer"),)),
                ],
            ),
        ),
        working_directory=tmp_path,
        interaction=interaction,
        session_name_generator=generator,
    )

    loop.run()

    problem = interaction.report.call_args.args[0]
    assert problem.code == "session.name_generation_failed"
    assert problem.title == "Could not generate session name"
    assert problem.detail == "Could not generate the session name."
    assert problem.severity == "warning"
    assert problem.retryable is True
    assert problem.operation == "generate_session_name"
    interaction.warning.assert_not_called()
    interaction.conversation_ended.assert_called_once()


def test_loop_without_a_session_store_never_creates_session_files(tmp_path):
    """A caller that omits persistence keeps completed queries entirely in memory."""
    interaction = output_interaction()
    interaction.prompt.side_effect = ["hello", False]
    loop = Loop.create_default(
        backend=loop_backend(get_response=Mock(return_value=[ResponseCompleted()])),
        working_directory=tmp_path,
        interaction=interaction,
    )

    loop.run()

    assert not (tmp_path / ".loop").exists()


def test_loop_delegates_a_session_identifier_to_an_injected_manager(tmp_path):
    """A persisted identifier is resolved through the injected session manager."""
    stored = Session(messages=[Message(role="user", content="saved")])
    manager = Mock(spec=SessionManager)
    manager.temporary_directory = PathHolder(tmp_path)
    manager.session = stored
    manager.interaction = MagicMock(spec=Interaction)
    manager.model = None

    loop = Loop.create_default(
        backend=loop_backend(),
        session="session-id",
        session_manager=manager,
        working_directory=tmp_path,
    )

    assert loop.session is stored
    manager.load_session.assert_called_once_with("session-id")


def test_loop_loads_a_persisted_session_identifier(tmp_path):
    """The constructor resumes persisted state under the attached backend model."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    stored = Session(
        messages=[Message(role="user", content="saved")],
        tokens=4,
        model="saved-model",
    )
    session_id = store.save(stored)

    manager = SessionManager(session_store=store)
    loop = Loop.create_default(
        backend=loop_backend(),
        session=session_id,
        session_manager=manager,
        working_directory=tmp_path,
    )

    assert loop.session.messages == stored.messages
    assert loop.session.tokens == stored.tokens
    assert loop.session.model == "saved-model"


def test_loop_uses_an_injected_manager_session_without_reloading_it(tmp_path):
    """An injected manager keeps its active session when no replacement is requested."""
    session = Session(messages=[Message(role="user", content="saved")])
    manager = SessionManager(session=session)

    loop = Loop.create_default(
        backend=loop_backend(),
        session_manager=manager,
        working_directory=tmp_path,
    )

    assert loop.session is session


def test_loop_prefers_an_explicit_interaction_over_the_manager_interaction(tmp_path):
    """An explicit interaction controls loop I/O when a manager is also supplied."""
    manager = SessionManager(interaction=output_interaction())
    interaction = MagicMock(spec=Interaction)

    loop = Loop.create_default(
        backend=loop_backend(),
        interaction=interaction,
        session_manager=manager,
        working_directory=tmp_path,
    )

    assert loop.interaction is interaction


def test_loop_loads_project_instructions_for_its_normalized_working_directory(tmp_path):
    """A loop exposes instructions discovered for its normalized working directory."""
    (tmp_path / "AGENTS.md").write_text("project rules", encoding="utf-8")

    loop = Loop.create_default(backend=loop_backend(), working_directory=str(tmp_path))

    assert loop.instructions is not None
    assert loop.instructions.index("</agent_instructions>") < loop.instructions.index(
        "project rules",
    )


def test_query_refreshes_instructions_and_explicit_working_directory(tmp_path):
    """Each query prepares current sources and an explicit directory change updates scope."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "AGENTS.md").write_text("First rules.", encoding="utf-8")
    (second / "AGENTS.md").write_text("Second rules.", encoding="utf-8")
    backend = model_backend(default_model="default-model", prepare_context=Mock(side_effect=list))
    backend.get_response.return_value = [ResponseCompleted()]
    loop = Loop.create_default(
        backend=backend,
        tool_registry=ToolRegistry(BUILTIN_TOOLS),
        working_directory=first,
    )

    loop.set_working_directory(second)
    loop.agent_runner.query()

    assert loop.working_directory == second.resolve()
    instructions = backend.get_response.call_args.kwargs["instructions"]
    assert instructions.index("</agent_instructions>") < instructions.index("Second rules.")
    assert "working_directory: $WORKSPACE_ROOT" in instructions


def test_query_composes_recovery_guidance_without_replacing_active_instructions(tmp_path):
    """A recovery query preserves project instructions through the manager-owned mode."""
    (tmp_path / "AGENTS.md").write_text("Project rules.", encoding="utf-8")
    backend = model_backend(default_model="default-model", prepare_context=Mock(side_effect=list))
    backend.get_response.return_value = [ResponseCompleted()]
    loop = Loop.create_default(backend=backend, working_directory=tmp_path)

    loop.agent_runner._query("repetition")

    instructions = backend.get_response.call_args.kwargs["instructions"]
    assert "Project rules." in instructions
    assert "The previous generation was stopped after repetitive output." in instructions


def test_query_does_not_request_model_metadata_or_tokenization(tmp_path):
    """A query persists model context capacity without hidden tokenization calls."""
    backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = 128000
    backend.get_response.return_value = [ResponseCompleted()]
    (tmp_path / "AGENTS.md").write_text("Project rules.", encoding="utf-8")
    loop = Loop.create_default(
        backend=backend,
        tool_registry=ToolRegistry(BUILTIN_TOOLS),
        working_directory=tmp_path,
    )

    loop.agent_runner.query()

    backend.get_context_window.assert_called_once_with("model")
    backend.count_tokens.assert_not_called()
    assert loop.session.context_window == 128000


def test_shared_backend_receives_each_loops_agent_scoped_tools(tmp_path):
    """Loops sharing one backend expose only their own tool definitions on each request."""
    backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = None
    backend.get_response.return_value = [ResponseCompleted()]

    @tool
    def first_tool() -> str:
        """Run the first capability."""
        return "first"

    @tool
    def second_tool() -> str:
        """Run the second capability."""
        return "second"

    first_registry = ToolRegistry([first_tool])
    second_registry = ToolRegistry([second_tool])
    first = Loop.create_default(
        backend=backend,
        tool_registry=first_registry,
        working_directory=tmp_path,
    )
    second = Loop.create_default(
        backend=backend,
        tool_registry=second_registry,
        working_directory=tmp_path,
    )

    first.agent_runner.query()
    second.agent_runner.query()

    assert first.tool_registry is first_registry
    assert second.tool_registry is second_registry
    assert first.tool_registry is first.agent.tools.registry
    assert second.tool_registry is second.agent.tools.registry
    assert first.agent.tools is not first.tool_registry
    assert second.agent.tools is not second.tool_registry
    assert [request.kwargs["tools"][0].name for request in backend.get_response.call_args_list] == [
        "first_tool",
        "second_tool",
    ]


def test_reused_tool_registry_keeps_agent_views_synchronized(tmp_path):
    """Agents sharing a registry observe its live catalog without owning runtime state."""
    declarations = ToolRegistry()
    first_interaction = output_interaction()
    second_interaction = output_interaction()
    first_permissions = PermissionManager(tmp_path / "first", interaction=first_interaction)
    second_permissions = PermissionManager(tmp_path / "second", interaction=second_interaction)

    first = Loop.create_default(
        backend=loop_backend(),
        tool_registry=declarations,
        interaction=first_interaction,
        permission_manager=first_permissions,
        working_directory=tmp_path,
    )
    second = Loop.create_default(
        backend=loop_backend(),
        tool_registry=declarations,
        interaction=second_interaction,
        permission_manager=second_permissions,
        working_directory=tmp_path,
    )

    @tool
    def inspect() -> str:
        """Inspect the current state."""
        return "ready"

    declarations.register(inspect)

    assert first.tool_registry is second.tool_registry is declarations
    assert first.tool_registry is first.agent.tools.registry
    assert second.tool_registry is second.agent.tools.registry
    assert first.agent.tools.names == second.agent.tools.names == ["inspect"]
    output, _ = first.agent.tools.call_with_timing("inspect", "{}")
    assert json.loads(output) == {"ok": True, "result": "ready"}


def test_loop_aligns_injected_session_capacity_with_backend(tmp_path):
    """Loop construction replaces stale persisted capacity with backend runtime metadata."""
    session = Session(model="old-model", context_window=32768)
    manager = SessionManager(session=session)
    backend = loop_backend(
        default_model="active-model",
        get_context_window=Mock(return_value=128000),
    )

    Loop.create_default(backend=backend, session_manager=manager, working_directory=tmp_path)

    backend.get_context_window.assert_called_once_with("old-model")
    assert session.model == "old-model"
    assert session.context_window == 128000


def test_query_compacts_when_generation_needs_room_and_retains_the_active_request(tmp_path):
    """The runner uses the rebuilt baseline and canonical retained request for generation."""
    messages = [
        Message(role="user", content="Opening request"),
        Message(role="assistant", content="Opening answer"),
        *(
            item
            for index in range(6)
            for item in (
                Message(role="user", content=f"Follow-up {index}"),
                Message(role="assistant", content=f"Answer {index}"),
            )
        ),
        Message(role="user", content="Active request"),
    ]
    session = Session(messages=messages, tokens=31_000)
    compacted = Message(role="user", content="Middle summary")
    backend = loop_backend(
        get_context_window=Mock(return_value=32768),
        compact=Mock(
            return_value=CompactionResult(
                items=(compacted,),
                usage=Usage(input_tokens=85, output_tokens=20, total_tokens=105),
            ),
        ),
        get_response=Mock(return_value=[ResponseCompleted()]),
    )
    interaction = MagicMock(spec=Interaction)
    loop = Loop.create_default(
        backend=backend,
        session=session,
        interaction=interaction,
        working_directory=tmp_path,
    )

    loop.agent_runner.query()

    assert session.messages == messages
    assert len(session.compactions) == 1
    assert session.compactions[0].boundary == len(messages)
    assert session.compactions[0].instructions.working_directory == str(tmp_path)
    assert session.tokens > 20
    backend.compact.assert_called_once_with(
        messages[1:6],
        model="default-model",
        capacity=32768,
        native=True,
        prefix=True,
        replay=None,
        hyperparameters=GenerationHyperparameters(),
        validate_target=ANY,
        checkpoint_items=0,
        retained_request=None,
    )
    assert backend.get_response.call_args.kwargs["input"] == [messages[0], compacted, *messages[6:]]
    assert "estimated" in interaction.info.call_args.args[0]


def test_loop_rejects_a_missing_explicit_working_directory(tmp_path):
    """Explicit directory changes reject missing targets without altering loop state."""
    loop = Loop.create_default(backend=loop_backend(), working_directory=tmp_path)

    with pytest.raises(NotADirectoryError, match="does not exist"):
        loop.set_working_directory(tmp_path / "missing")

    assert loop.working_directory == tmp_path.resolve()


def test_slash_skill_edits_commit_to_the_store_and_roll_back_failed_writes(tmp_path, monkeypatch):
    """Skill edits join saved history, and a failed edit preserves prior authority."""
    source = tmp_path / ".agents/skills/demo/SKILL.md"
    source.parent.mkdir(parents=True)
    source.write_text("---\nname: demo\ndescription: Demo.\n---\nUse demo.\n", encoding="utf-8")
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    sessions = SessionManager(session_store=store)
    interaction = output_interaction()
    loop = Loop.create_default(
        backend=loop_backend(),
        session_manager=sessions,
        working_directory=tmp_path,
        interaction=interaction,
    )
    skills = [("demo", str(source))]
    assert loop.command_manager.handle_user_command("/use demo")
    assert store.list() == []
    sessions.add_user_message("First prompt")
    assert store.load(loop.session.id).active_skills == skills
    assert not loop.session.dispatches
    assert loop.command_manager.handle_user_command("/use demo")
    generation = loop.instructions_manager.generation

    with monkeypatch.context() as override:
        override.setattr(store, "save", Mock(side_effect=OSError("disk is full")))
        assert loop.command_manager.handle_user_command("/skills deactivate demo")
        assert interaction.report.call_args.args[0].code == "session.skill_state_save_failed"
        assert loop.instructions_manager.active_skill_identities == skills
        assert loop.instructions_manager.generation == generation
        assert store.load(loop.session.id).active_skills == skills

    assert loop.command_manager.handle_user_command("/skills deactivate-all")
    assert store.load(loop.session.id).active_skills == []


def test_loop_restores_only_skills_with_the_same_discovered_identity(tmp_path):
    """Session restoration reloads valid active identities and ignores stale locations."""
    (tmp_path / ".git").mkdir()
    location = tmp_path / ".agents" / "skills" / "review" / "SKILL.md"
    location.parent.mkdir(parents=True)
    location.write_text(
        "---\nname: review\ndescription: Review code.\n---\n\nRestored body.\n",
        encoding="utf-8",
    )
    session = Session(
        instruction_working_directory=str(tmp_path),
        active_skills=[
            ("missing", str(tmp_path / "missing" / "SKILL.md")),
            ("review", str(location.resolve())),
        ],
    )

    loop = Loop.create_default(backend=loop_backend(), session=session)

    assert loop.working_directory == tmp_path.resolve()
    assert "Restored body." in loop.instructions


def test_skill_activation_updates_instructions_for_the_immediate_requery(tmp_path):
    """A skill tool result stays compact while its body enters the next backend request."""
    location = tmp_path / "review" / "SKILL.md"
    location.parent.mkdir()
    location.write_text(
        "---\nname: review\ndescription: Review code.\n---\n\nFollow review instructions.",
        encoding="utf-8",
    )
    registry = ToolRegistry([activate_skill])
    backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
    backend.get_response.return_value = [ResponseCompleted()]
    manager = SkillManager([Skill("review", "Review code.", location)])
    instructions_manager = InstructionsManager(skill_manager=manager)
    loop = Loop.create_default(
        backend=backend,
        tool_registry=registry,
        interaction=output_interaction(),
        working_directory=tmp_path,
        instructions_manager=instructions_manager,
    )
    call = ToolCall(
        call_id="skill-call",
        name="activate_skill",
        arguments='{"name":"review"}',
    )
    response = Response(
        answer="",
        reasoning="",
        tool_calls=(call,),
        items=(call,),
    )
    loop.session.add_message(response)

    assert len(loop.agent_runner.handle_tool_calls(response)) == 1
    result = loop.messages[-1]
    loop.agent_runner.query()

    assert isinstance(result, ToolResult)
    assert "Follow review instructions." not in result.output
    assert "Follow review instructions." in backend.get_response.call_args.kwargs["instructions"]


def test_skill_activation_is_persisted_with_its_tool_result(tmp_path):
    """A successful skill mutation is durable without requiring another backend query."""
    location = tmp_path / "review" / "SKILL.md"
    location.parent.mkdir()
    location.write_text(
        "---\nname: review\ndescription: Review code.\n---\n\nReview.",
        encoding="utf-8",
    )
    registry = ToolRegistry([activate_skill])
    backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    sessions = SessionManager(session_store=store)
    manager = InstructionsManager(
        skill_manager=SkillManager([Skill("review", "Review code.", location)]),
    )
    interaction = output_interaction()
    loop = Loop.create_default(
        backend=backend,
        tool_registry=registry,
        instructions_manager=manager,
        session_manager=sessions,
        interaction=interaction,
        working_directory=tmp_path,
    )
    call = ToolCall(
        call_id="skill-call",
        name="activate_skill",
        arguments='{"name":"review"}',
    )

    response = Response(answer="", reasoning="", tool_calls=(call,), items=(call,))
    sessions.add_response(response)
    loop.agent_runner.handle_tool_calls(response)

    restored = store.load(loop.session.id)
    assert restored.active_skills == [("review", str(location))]


def test_skill_deactivation_updates_instructions_for_the_immediate_requery(tmp_path):
    """Deactivation removes a skill body from the next backend request."""
    location = tmp_path / "review" / "SKILL.md"
    location.parent.mkdir()
    location.write_text(
        "---\nname: review\ndescription: Review code.\n---\n\nFollow review instructions.",
        encoding="utf-8",
    )
    registry = ToolRegistry([manage_skills])
    backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
    backend.get_response.return_value = [ResponseCompleted()]
    manager = SkillManager([Skill("review", "Review code.", location)])
    instructions_manager = InstructionsManager(skill_manager=manager)
    instructions_manager.activate_skill("review")
    loop = Loop.create_default(
        backend=backend,
        tool_registry=registry,
        interaction=output_interaction(),
        working_directory=tmp_path,
        instructions_manager=instructions_manager,
    )
    call = ToolCall(
        call_id="skill-call",
        name="manage_skills",
        arguments='{"action":"deactivate","name":"review"}',
    )
    response = Response(answer="", reasoning="", tool_calls=(call,), items=(call,))
    loop.session.add_message(response)

    assert len(loop.agent_runner.handle_tool_calls(response)) == 1
    result = loop.messages[-1]
    loop.agent_runner.query()

    assert isinstance(result, ToolResult)
    assert json.loads(result.output)["result"]["instructions_updated"] is True
    updated_instructions = backend.get_response.call_args.kwargs["instructions"]
    assert "Follow review instructions." not in updated_instructions


def test_run_requeries_after_a_tool_call_and_records_local_items(tmp_path):
    """The runner freezes each request, records the final answer, reports usage, and exits."""
    registry = ToolRegistry()

    @tool
    def echo(text: str) -> str:
        """Echo text."""
        return text

    registry.register(echo)
    call = ToolCall(call_id="call", name="echo", arguments='{"text":"done"}', id="fc")
    backend = model_backend(default_model="requested-model", prepare_context=Mock(side_effect=list))
    backend.get_context_window.return_value = 8192
    backend.get_response.side_effect = [
        [
            ToolCallCompleted(call=call),
            ResponseCompleted(items=(call,), usage=Usage(total_tokens=10)),
        ],
        [
            AnswerDelta(text="done"),
            AnswerCompleted(text="done"),
            ResponseCompleted(
                items=(Message(role="assistant", content="done"),),
                usage=Usage(total_tokens=12),
                answer="done",
            ),
        ],
    ]
    interaction = output_interaction()
    interaction.prompt.side_effect = ["hello", False]

    loop = Loop.create_default(
        backend=backend,
        interaction=interaction,
        tool_registry=registry,
        working_directory=tmp_path,
        session=Session(name="Tool session", name_source="user"),
    )
    loop.run()

    second_input = backend.get_response.call_args_list[1].kwargs["input"]
    assert second_input == [
        Message(role="user", content="hello"),
        call,
        ToolResult(call_id="call", output='{"ok": true, "result": "done"}'),
    ]
    assert loop.messages[-1] == Message(role="assistant", content="done")
    interaction.answer_delta.assert_called_once_with("done")
    assert interaction.response_context.call_count == 2
    interaction.run_metrics.assert_called_once()
    metrics = interaction.run_metrics.call_args.args[0]
    assert metrics.model == "requested-model"
    assert metrics.context_tokens == 12
    assert metrics.context_window == 8192
    assert len(metrics.model_calls) == 2
    assert [call.usage.total_tokens for call in metrics.model_calls] == [10, 12]
    assert metrics.usage.total_tokens == 22
    assert [event.type for event in loop.session.events] == [
        "conversation_item",
        "run_started",
        "model_request_completed",
        "conversation_item",
        "permission",
        "tool_execution_started",
        "conversation_item",
        "tool_execution_completed",
        "conversation_item",
        "model_request_completed",
        "run_completed",
    ]
    visible_items = [
        loop.messages[event.item_index]
        for event in loop.session.events
        if event.type == "conversation_item"
    ]
    assert [type(item) for item in visible_items] == [Message, ToolCall, ToolResult, Message]
    interaction.conversation_ended.assert_called_once_with()


def test_run_keeps_handled_commands_out_of_model_history(tmp_path):
    """The runner skips every command consumed by its command manager."""
    backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
    interaction = MagicMock(spec=Interaction)
    interaction.prompt.side_effect = ["/help", "/missing", False]

    loop = Loop.create_default(backend=backend, interaction=interaction, working_directory=tmp_path)
    loop.run()

    assert loop.messages == []
    backend.get_response.assert_not_called()


@pytest.mark.parametrize(("marker", "name"), [("/", "exit"), ("/", "quit"), (":", "quit")])
def test_run_exit_commands_end_the_conversation(marker, name, tmp_path):
    """Exit commands with the configured marker terminate without a backend request."""
    backend = model_backend(default_model="model", prepare_context=Mock(side_effect=list))
    interaction = MagicMock(spec=Interaction)
    interaction.prompt.return_value = f"{marker}{name}"

    loop = Loop.create_default(
        backend=backend,
        interaction=interaction,
        working_directory=tmp_path,
        command_marker=marker,
    )
    loop.run()

    assert loop.messages == []
    backend.get_response.assert_not_called()
    interaction.conversation_ended.assert_called_once_with()


def test_handle_tool_calls_delegates_session_updates(tmp_path):
    """Tool results and instruction state are delegated to the session manager."""
    registry = Mock()
    registry.registry.settings = ToolRuntimeSettings()
    registry.registry.definitions.return_value = []
    registry.compose_session.return_value = nullcontext()
    registry.call_with_timing.return_value = ("tool result", 0.25)
    backend = loop_backend(get_response=Mock(return_value=[ResponseCompleted()]))
    session_manager = Mock(spec=SessionManager)
    session_manager.execution.side_effect = nullcontext
    session_manager.temporary_directory = PathHolder(tmp_path)
    session_manager.interaction = MagicMock(spec=Interaction)
    session_manager.session = Session()
    session_manager.model = None
    session_manager.execution.side_effect = nullcontext
    loop = Loop.create_default(
        backend=backend,
        tool_registry=registry,
        session_manager=session_manager,
        working_directory=tmp_path,
    )
    fn_call = function_call()
    response = Response(answer="", reasoning="", tool_calls=(fn_call,), items=(fn_call,))

    assert len(loop.agent_runner.handle_tool_calls(response)) == 1

    session_manager.add_tool_call.assert_called_once_with(
        call_id="call_123",
        output="tool result",
        working_directory=str(loop.working_directory),
        active_skills=[],
        succeeded=False,
        duration_seconds=0.25,
    )
    registry.call_with_timing.assert_called_once_with(
        fn_call.name,
        fn_call.arguments,
        interaction=loop.agent_runner.interaction,
        instructions_manager=loop.instructions_manager,
        permission_manager=loop.permission_manager,
        call_id="call_123",
        cancellation_event=None,
        execution_started=ANY,
    )
    assert loop.permission_manager.recorder is session_manager
    assert loop.agent_runner.handle_tool_calls(Response(answer="", reasoning="")) == ()


def test_query_selects_only_the_event_production_mode(tmp_path):
    """Both loop modes forward identical history with only the stream flag differing."""
    backend = loop_backend(get_response=Mock(return_value=[ResponseCompleted()]))
    session = Session(messages=[Message(role="user", content="hello")])

    Loop.create_default(
        backend=backend,
        session=session,
        working_directory=tmp_path,
    ).agent_runner.query()
    Loop.create_default(
        backend=backend,
        session=session,
        stream=True,
        working_directory=tmp_path,
    ).agent_runner.query()

    assert backend.get_response.call_args_list[0].kwargs["stream"] is False
    assert backend.get_response.call_args_list[1].kwargs["stream"] is True


def test_query_delegates_instruction_state_to_the_session_manager(tmp_path):
    """Queries delegate their prepared instruction state to the session manager."""
    backend = loop_backend(get_response=Mock(return_value=[ResponseCompleted()]))
    session_manager = Mock(spec=SessionManager)
    session_manager.execution.side_effect = nullcontext
    session_manager.temporary_directory = PathHolder(tmp_path)
    session_manager.interaction = MagicMock(spec=Interaction)
    session_manager.session = Session()
    session_manager.model = None
    session_manager.messages = []
    session_manager.model_context = []
    session_manager.tokens = 0
    session_manager.hydrate_context.side_effect = list
    session_manager.model_context_window.return_value = None
    loop = Loop.create_default(
        backend=backend,
        session_manager=session_manager,
        working_directory=tmp_path,
    )

    loop.agent_runner.query()

    session_manager.commit_model_window.assert_called_once()
    session_id, previous_window, previous_checkpoint, window = (
        session_manager.commit_model_window.call_args.args
    )
    assert session_id == loop.session.id
    assert previous_window is previous_checkpoint is None
    assert window.baseline.working_directory == loop.working_directory
    assert not window.baseline.active_skills


def test_query_prefers_the_restored_session_model_over_the_application_default(tmp_path):
    """A resumed query uses its session-linked model for reproducible continuation."""
    backend = loop_backend(get_response=Mock(return_value=[ResponseCompleted()]))
    session = Session(model="served-model")

    Loop.create_default(
        backend=backend,
        model="requested-model",
        session=session,
        working_directory=tmp_path,
    ).agent_runner.query()

    assert backend.get_response.call_args.kwargs["model"] == "served-model"


def test_query_rejects_missing_model_selection(tmp_path):
    """A query fails clearly when neither the loop nor backend selects a model."""
    backend = loop_backend(default_model=None, get_response=Mock())

    with pytest.raises(ValueError, match="No model was selected"):
        Loop.create_default(backend=backend, working_directory=tmp_path).agent_runner.query()

    backend.get_response.assert_not_called()


def test_mailbox_rejects_session_change_and_preserves_conversation_order(tmp_path):
    """A session replacement is rejected during a run while queued input stays ordered."""
    source = MagicMock(spec=ConsoleInteraction)
    source.response_context.side_effect = nullcontext
    controller = SessionController(source)
    release = Event()
    queries = []
    adapter = MemoryTelemetryAdapter()
    telemetry = Telemetry(adapter, flush_seconds=0.01)
    set_telemetry(telemetry)
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    sessions = SessionManager(
        interaction=controller.interaction,
        session_store=store,
        workspace_id="workspace",
    )

    async def scenario():
        """Submit a second request while the first backend operation is suspended."""
        inputs = asyncio.Queue()
        started, rejected, queued, completed = (asyncio.Event() for _ in range(4))
        metrics = []

        async def read(*_args, **_kwargs):
            """Read only explicitly submitted ordinary user messages."""
            return await inputs.get()

        source.prompt_async = AsyncMock(side_effect=read)

        def output(message=""):
            """Expose backend blocking and queue acceptance at their UI boundaries."""
            if message == "backend working":
                started.set()
            elif message.startswith("Queued input"):
                queued.set()

        def warning(message):
            """Observe rejection of session replacement while a run owns the session."""
            if message.startswith("Command '/new' is unavailable"):
                rejected.set()

        def run_metrics(value):
            """Observe completion only after canonical response and run metrics are saved."""
            metrics.append(value)
            if len(metrics) == 2:
                completed.set()

        def get_response(**kwargs):
            """Return ordered canonical responses while controlling the first network boundary."""
            queries.append(kwargs["input"])
            if len(queries) == 1:
                controller.interaction.info("backend working")
                assert release.wait(timeout=5), "test synchronization was not released"
            answer = f"answer {len(queries)}"
            return [
                AnswerCompleted(text=answer),
                ResponseCompleted(
                    answer=answer,
                    items=(Message(role="assistant", content=answer),),
                ),
            ]

        source.info.side_effect = output
        source.warning.side_effect = warning
        source.run_metrics.side_effect = run_metrics
        loop = Loop.create_default(
            backend=loop_backend(get_response=get_response),
            interaction=controller.interaction,
            run_control=controller.control,
            working_directory=tmp_path,
            session_manager=sessions,
            session_name_generator=LocalSessionNameGenerator(),
        )
        loop.register_command_provider(ConversationCommands(controller))
        controller.bind_command_manager(loop.command_manager)
        task = asyncio.create_task(
            controller._run_sync_callback_async(lambda receive: loop.run(input_source=receive)),
        )
        try:
            inputs.put_nowait("first private request")
            await started.wait()
            inputs.put_nowait("/new")
            await rejected.wait()
            inputs.put_nowait("/queue second private request")
            await queued.wait()
            assert len(queries) == 1
            release.set()
            await completed.wait()
            inputs.put_nowait("/exit")
            await task
            return loop
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    try:
        loop = asyncio.run(scenario())
    finally:
        try:
            assert telemetry.close(1)
        finally:
            set_telemetry(None)

    expected = [
        "first private request",
        "answer 1",
        "second private request",
        "answer 2",
    ]
    assert [item.content for item in loop.messages] == expected
    accepted = [record for record in adapter.records if record.event_name == "message.accepted"]
    assert [record.message_sequence for record in accepted] == [0, 1]
    assert accepted[0].session_id == loop.session.id
    assert accepted[-1].session_id == loop.session.id
    assert [item.content for item in store.load(loop.session.id).messages] == expected
    assert "unavailable in the current conversation state" in source.warning.call_args.args[0]
    assert all(record.trace_id is not None for record in accepted)
    activity = [repr(record) for record in adapter.records if record.signal == "activity"]
    assert all("private request" not in record for record in activity)


@pytest.mark.parametrize("correction", [None, "/new", "use @context.txt"])
def test_mailbox_steers_or_interrupts_active_generation_without_losing_queued_messages(
    tmp_path,
    correction,
):
    """Controls discard unfinished generation, validate corrections, and preserve queued history."""
    (tmp_path / "context.txt").write_text("verified attachment", encoding="utf-8")
    source = MagicMock(spec=ConsoleInteraction)
    source.response_context.side_effect = nullcontext
    controller = SessionController(source)
    release = Event()
    requests, closed, results = [], [], []
    adapter = MemoryTelemetryAdapter()
    telemetry = Telemetry(adapter, flush_seconds=0.01)
    set_telemetry(telemetry)
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    sessions = SessionManager(
        interaction=controller.interaction,
        session_store=store,
        workspace_id="workspace",
    )
    session_id = sessions.session.id

    async def scenario():
        """Submit controls before the held transport can return its stale tool request."""
        inputs = asyncio.Queue()
        working, interrupted, completed = (asyncio.Event() for _ in range(3))
        count = 2 if correction is None else 3

        async def read(*_args, **_kwargs):
            """Read ordinary text independently of agent and permission processing."""
            return await inputs.get()

        def info(text=""):
            """Observe input acceptance while the execution owner is suspended."""
            if text == "working":
                working.set()
            elif text.startswith("Interrupt requested"):
                interrupted.set()

        def metrics(value):
            """Wait until all accepted messages have durable completion events."""
            results.append(value)
            if len(results) == count:
                completed.set()

        def stream():
            """Keep a partially displayed response open until after the control is accepted."""
            try:
                yield AnswerDelta(text="partial answer")
                controller.interaction.info("working")
                assert release.wait(timeout=5), "test synchronization was not released"
                stale = ToolCall(call_id="stale", name="effect", arguments="{}")
                yield ToolCallCompleted(call=stale)
                yield ResponseCompleted(items=(stale,))
            finally:
                closed.append(True)

        def get_response(**kwargs):
            """Observe real prepared model input and return deterministic complete responses."""
            requests.append(kwargs["input"])
            if len(requests) == 1:
                return stream()
            answer = f"answer {len(requests)}"
            return [
                ResponseCompleted(
                    answer=answer,
                    items=(Message(role="assistant", content=answer),),
                ),
            ]

        source.prompt_async.side_effect = read
        source.info.side_effect = info
        source.run_metrics.side_effect = metrics
        loop = Loop.create_default(
            backend=loop_backend(get_response=get_response),
            interaction=controller.interaction,
            run_control=controller.control,
            working_directory=tmp_path,
            session_manager=sessions,
            session_name_generator=LocalSessionNameGenerator(),
        )
        task = asyncio.create_task(
            controller._run_sync_callback_async(lambda receive: loop.run(input_source=receive)),
        )
        try:
            inputs.put_nowait("first private request")
            await working.wait()
            inputs.put_nowait("/queue queued private message")
            inputs.put_nowait("/interrupt" if correction is None else f"/steer {correction}")
            await interrupted.wait()
            assert len(requests) == 1
            assert controller.control.stopped is False
            release.set()
            await completed.wait()
            inputs.put_nowait("/exit")
            await task
            return loop
        finally:
            release.set()
            controller.stop()
            await asyncio.gather(task, return_exceptions=True)

    try:
        loop = asyncio.run(scenario())
    finally:
        try:
            assert telemetry.close(1)
        finally:
            set_telemetry(None)

    assert closed == [True]
    assert loop.session.id == session_id
    assert sessions.recovery_state is None
    expected = ["first private request"]
    if correction is not None:
        expected.extend([correction, "answer 2"])
    expected.extend(["queued private message", f"answer {len(requests)}"])
    assert [item.content for item in loop.messages] == expected
    saved = store.load(session_id)
    assert [item.content for item in saved.messages] == expected
    restored = SessionManager(interaction=source, session_store=store, workspace_id="workspace")
    restored.load_session(session_id)
    assert restored.model_context == sessions.model_context
    completed_runs = [event for event in saved.events if event.type == "run_completed"]
    assert [event.stop_reason for event in completed_runs] == [
        "cancelled",
        *(["completed"] * (len(requests) - 1)),
    ]
    if correction == "use @context.txt":
        reference = requests[1][-1].context[0]
        assert reference.content == "verified attachment"
    accepted = [record for record in adapter.records if record.event_name == "message.accepted"]
    assert [record.message_sequence for record in accepted] == list(range(len(requests)))
    assert all(record.session_id == session_id and record.trace_id for record in accepted)
    assert all(
        "private" not in repr(record) for record in adapter.records if record.signal == "activity"
    )


def test_loop_binds_file_paths_and_permissions_to_the_selected_session(tmp_path):
    """New and resumed conversations switch the shared temporary root without deleting files."""
    sessions = SessionManager()
    loop = Loop.create_default(
        backend=loop_backend(),
        working_directory=tmp_path,
        session_manager=sessions,
    )
    first = loop.permission_manager.temporary_directory
    (first / "report").write_text("draft")
    sessions.add_user_message("save")
    identifier = sessions.session.id
    assert loop.instructions_manager.virtual_paths.resolve("$TMPDIR/report") == str(
        first / "report",
    )

    loop.command_manager.call("sessions", "new")
    second = loop.permission_manager.temporary_directory
    assert second != first
    assert loop.instructions_manager.virtual_paths.resolve("$TMPDIR/report") == str(
        second / "report",
    )
    assert (first / "report").read_text() == "draft"

    loop.command_manager.call("sessions", f"resume {identifier}")
    assert loop.permission_manager.temporary_directory == first
    assert loop.instructions_manager.virtual_paths.resolve("$TMPDIR/report") == str(
        first / "report",
    )
    loop.permission_manager.close()
    assert (first / "report").read_text() == "draft"
