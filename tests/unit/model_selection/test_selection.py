"""Tests for active conversation model selection."""

import asyncio
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, call

import pytest

from loop import (
    BackendConnectionError,
    CommandManager,
    ConsoleInteraction,
    GenerationHyperparameters,
    Interaction,
    MemorySessionStore,
    ModelInfo,
    ModelSelection,
    ModelSelectionError,
    ProblemException,
    Session,
    SessionManager,
)
from loop.models import (
    ModelCallMetrics,
    ModelPreference,
    ReasoningConfiguration,
    RequestedGenerationSettings,
)
from loop.session.models import ModelRequestCompletedEvent
from loop.utils import utc_now
from tests.scheduling import deliver_callbacks


def backend(**attributes):
    """Build a backend double with configurable model metadata."""
    defaults = {
        "default_model": "default",
        "route": "model-test",
        "get_context_window": Mock(return_value=8192),
        "get_context_window_async": AsyncMock(return_value=8192),
        "get_models": Mock(return_value=[ModelInfo(id="default")]),
    }
    return SimpleNamespace(**(defaults | attributes))


def test_selection_initializes_from_its_input_or_backend_default():
    """A new session uses the configured model or the backend default."""
    explicit_session = SessionManager()
    explicit = ModelSelection(backend(), explicit_session, selected="explicit")
    assert explicit.selected == "explicit"
    assert explicit.effective == "explicit"
    assert explicit.context_window == 8192
    assert explicit_session.model == "explicit"
    assert explicit_session.context_window == 8192

    default_session = SessionManager()
    default = ModelSelection(backend(), default_session)
    assert default.selected is None
    assert default.effective == "default"
    assert default_session.model == "default"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("capacity", [65_535, 65_536, 65_537, None, False, 0, -1])
def test_deferred_startup_warns_once_for_a_known_small_window(asynchronous, capacity):
    """First model work warns only below the threshold and reuses the initial lookup."""
    interaction = Mock(spec=Interaction)
    service = backend(
        get_context_window=Mock(return_value=capacity),
        get_context_window_async=AsyncMock(return_value=capacity),
    )
    selection = ModelSelection(
        service,
        SessionManager(),
        interaction=interaction,
        defer_initial_metadata=True,
    )
    interaction.warning.assert_not_called()

    for _ in range(2):
        if asynchronous:
            asyncio.run(selection.resolve_initial_metadata_async())
        else:
            selection.resolve_initial_metadata()

    assert service.get_context_window.call_count == int(not asynchronous)
    assert service.get_context_window_async.await_count == int(asynchronous)
    if capacity == 65_535:
        interaction.warning.assert_called_once_with(
            "Model 'default' has a context window of 65,535 tokens, below 65,536 tokens.",
        )
    else:
        interaction.warning.assert_not_called()


@pytest.mark.parametrize("asynchronous", [False, True])
def test_selection_warns_again_after_switching_away_from_a_small_model(asynchronous):
    """Warn when a small target becomes active and suppress repeats for the same target."""
    interaction = Mock(spec=Interaction)
    capacities = {"default": 65_536, "small": 32_768}
    service = backend(
        get_context_window=Mock(side_effect=capacities.get),
        get_context_window_async=AsyncMock(side_effect=capacities.get),
    )
    selection = ModelSelection(service, SessionManager(), interaction=interaction)
    warning = "Model 'small' has a context window of 32,768 tokens, below 65,536 tokens."

    for model in ("small", "small", "default", "small"):
        if asynchronous:
            asyncio.run(selection.select_async(model))
        else:
            selection.select(model)

    assert selection.effective == "small"
    assert selection.context_window == 32_768
    assert interaction.warning.call_args_list == [call(warning), call(warning)]


def test_context_warning_ignores_capacity_from_a_previous_target():
    """Late replies from an old model or backend cannot warn for the selected target."""
    interaction = Mock(spec=Interaction)
    original = backend(get_context_window=Mock(return_value=65_536))
    current = backend(get_context_window=Mock(return_value=65_536))
    selection = ModelSelection(original, SessionManager(), interaction=interaction)
    selection.backend = current
    selection.select("current")

    selection.warn_small_context_window(original, "current", 32_768)
    selection.warn_small_context_window(current, "default", 32_768)

    interaction.warning.assert_not_called()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("has_saved_preference", [False, True])
def test_deferred_startup_restores_provider_metadata_once(asynchronous, has_saved_preference):
    """Restore local preferences without discovery, then validate them before model work."""
    remembered_model = "previous"
    preference = ModelPreference(model=remembered_model, reasoning_effort="high")
    saved = Session(
        model=remembered_model,
        model_preference=preference if has_saved_preference else None,
    )
    sessions = SessionManager(session=saved)
    info = ModelInfo(id=remembered_model, reasoning_efforts=())
    service = backend(
        get_models=Mock(return_value=[info]),
        get_models_async=AsyncMock(return_value=[info]),
        reasoning_efforts=Mock(return_value=()),
        reasoning_efforts_async=AsyncMock(return_value=()),
    )

    selection = ModelSelection(service, sessions, defer_initial_metadata=True)

    assert selection.effective == remembered_model
    assert selection.reasoning_effort == ("high" if has_saved_preference else None)
    assert selection.context_window is None
    service.get_context_window.assert_not_called()
    service.get_models.assert_not_called()

    for _ in range(2):
        if asynchronous:
            asyncio.run(selection.resolve_initial_metadata_async())
        else:
            selection.resolve_initial_metadata()

    assert selection.context_window == 8192
    assert selection.reasoning_effort is None
    assert saved.model_preference == (preference if has_saved_preference else None)
    if asynchronous:
        service.get_context_window_async.assert_awaited_once_with(remembered_model)
        assert service.get_models_async.await_count == int(has_saved_preference)
        service.get_context_window.assert_not_called()
    else:
        service.get_context_window.assert_called_once_with(remembered_model)
        assert service.get_models.call_count == int(has_saved_preference)
        service.get_context_window_async.assert_not_awaited()


def test_deferred_startup_keeps_an_explicit_reasoning_change():
    """An explicit effort choice completes initial discovery without restoring stale preferences."""
    service = backend()
    sessions = SessionManager()
    selection = ModelSelection(service, sessions, defer_initial_metadata=True)

    asyncio.run(selection.select_async(None, ReasoningConfiguration("low")))
    asyncio.run(selection.resolve_initial_metadata_async())

    assert selection.reasoning_effort == "low"
    assert selection.context_window == 8192
    service.get_context_window_async.assert_awaited_once_with("default")


@pytest.mark.parametrize("outcome", ["advertised", "unsupported", "offline"])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_restore_matches_saved_reasoning_without_rewriting_the_preference(outcome, asynchronous):
    """Restore a requested effort and keep the original preference after temporary fallback."""
    requested = ModelPreference(model="saved", reasoning_effort="high")
    saved = Session(model_preference=requested)
    sessions = SessionManager(session=None if asynchronous else saved)
    info = ModelInfo(id="saved", reasoning_efforts=() if outcome == "unsupported" else ("high",))
    error = (
        BackendConnectionError("offline", provider="test", operation="list_models")
        if outcome == "offline"
        else None
    )
    service = backend(
        get_context_window=Mock(return_value=65_536),
        get_context_window_async=AsyncMock(return_value=65_536),
        get_models=Mock(return_value=[info], side_effect=error),
        get_models_async=AsyncMock(return_value=[info], side_effect=error),
        reasoning_efforts=Mock(return_value=info.reasoning_efforts),
        reasoning_efforts_async=AsyncMock(return_value=info.reasoning_efforts),
    )
    app_controls = GenerationHyperparameters()
    interaction = Mock(spec=Interaction)
    save = Mock()

    selection = ModelSelection(
        service,
        sessions,
        on_select=save,
        hyperparameters=app_controls,
        interaction=interaction,
    )

    if asynchronous:
        sessions.load_session(saved)
        asyncio.run(selection.restore_session_async())

    assert selection.effective == "saved"
    assert selection.reasoning_effort == (None if outcome == "unsupported" else "high")
    assert sessions.session.model_preference == requested
    save.assert_not_called()
    if outcome == "unsupported":
        interaction.warning.assert_called_once_with(
            "Could not match reasoning 'high' for model 'saved'. Using Provider default.",
        )
    else:
        interaction.warning.assert_not_called()


def test_restore_recovers_requested_reasoning_for_older_sessions():
    """Recover the latest saved request setting even when that request used a fallback."""
    event = ModelRequestCompletedEvent(
        id="response",
        created_at=utc_now(),
        metrics=ModelCallMetrics(
            model="saved",
            duration_seconds=1,
            requested_settings=RequestedGenerationSettings(reasoning_effort="high"),
            submitted_reasoning=ReasoningConfiguration(None),
        ),
    )
    session = SessionManager(session=Session(model="saved", events=[event]))
    info = ModelInfo(id="saved", reasoning_efforts=("high",))
    service = backend(
        get_models=Mock(return_value=[info]),
        reasoning_efforts=Mock(return_value=("high",)),
    )

    selection = ModelSelection(service, session)

    assert selection.effective == "saved"
    assert selection.reasoning_effort == "high"


def test_reasoning_default_skips_model_discovery_for_the_active_target():
    """The provider default remains selectable when no model metadata can be fetched."""
    service = backend()
    sessions = SessionManager()
    selection = ModelSelection(service, sessions)

    asyncio.run(selection.select_async(None, ReasoningConfiguration(None)))

    service.get_context_window_async.assert_not_awaited()
    assert sessions.session.model_preference == ModelPreference(model="default")


def test_explicit_reasoning_requires_an_active_model():
    """Changing an effort cannot persist an incomplete model preference."""
    selection = ModelSelection(backend(default_model=None), SessionManager())

    with pytest.raises(ModelSelectionError, match="backend has no default model"):
        asyncio.run(selection.select_async(None, ReasoningConfiguration(None)))

    assert selection.active_preference() is None
    asyncio.run(selection.restore_session_async())


def test_selection_rejects_a_session_changed_during_metadata_lookup():
    """Metadata for one session cannot publish preferences into its replacement."""
    sessions = SessionManager()
    service = backend()
    save = Mock()
    selection = ModelSelection(service, sessions, on_select=save)

    async def resolve(_model):
        """Switch the active session before the preference is published."""
        sessions.new_session()
        return 8192

    service.get_context_window_async.side_effect = resolve

    with pytest.raises(ModelSelectionError, match="The active session changed"):
        asyncio.run(selection.select_async("next"))

    save.assert_not_called()
    assert sessions.session.model_preference is None
    assert selection.effective == "default"


def test_async_restore_discards_effort_from_a_replaced_backend():
    """A restore in flight cannot overwrite reasoning after the deployment changes."""
    sessions = SessionManager()
    service = backend()
    replacement = backend(default_model="replacement")
    selection = ModelSelection(service, sessions)

    async def list_models():
        """Swap deployments while resolving reasoning metadata."""
        selection.backend = replacement
        return [ModelInfo(id="default", reasoning_efforts=("high",))]

    service.get_models_async = AsyncMock(side_effect=list_models)
    sessions.load_session(
        Session(model_preference=ModelPreference(model="default", reasoning_effort="high")),
    )

    asyncio.run(selection.restore_session_async())

    assert selection.reasoning_effort is None


@pytest.mark.parametrize("listed", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_reasoning_discovery_uses_only_the_active_model(listed, asynchronous):
    """Native discovery receives the exact selection and only its matching catalog metadata."""
    catalog = [ModelInfo(id="other", reasoning_efforts=("high",))]
    selected = ModelInfo(id="active", reasoning_efforts=("low",) if listed else None)
    if listed:
        catalog.append(selected)
    adapter = backend(
        get_models=Mock(return_value=catalog),
        get_models_async=AsyncMock(return_value=catalog),
        reasoning_efforts=Mock(return_value=("deep-v2",)),
        reasoning_efforts_async=AsyncMock(return_value=("deep-v2",)),
    )
    selection = ModelSelection(adapter, SessionManager(), selected="active")

    active = (
        asyncio.run(selection.reasoning_model_async())
        if asynchronous
        else selection.reasoning_model()
    )

    assert active == ModelInfo(id="active", reasoning_efforts=("deep-v2",))
    if asynchronous:
        adapter.reasoning_efforts_async.assert_awaited_once_with(selected)
    else:
        adapter.reasoning_efforts.assert_called_once_with(selected)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_reasoning_discovery_does_not_probe_an_unlisted_command_target(asynchronous):
    """Names entered for combined completion must belong to the serving catalog."""
    service = backend(
        get_models_async=AsyncMock(return_value=[ModelInfo(id="default")]),
        reasoning_efforts=Mock(),
        reasoning_efforts_async=AsyncMock(),
    )
    selection = ModelSelection(service, SessionManager())

    with pytest.raises(ModelSelectionError, match="The named model is unavailable"):
        if asynchronous:
            asyncio.run(selection.reasoning_model_async("unlisted"))
        else:
            selection.reasoning_model("unlisted")

    service.reasoning_efforts.assert_not_called()
    service.reasoning_efforts_async.assert_not_awaited()


def test_reasoning_discovery_checks_options_from_the_backend_contract():
    """Invalid effort names from an adapter are excluded from command completion."""
    service = backend(reasoning_efforts=Mock(return_value=("bad value",)))
    selection = ModelSelection(service, SessionManager())

    with pytest.raises(ModelSelectionError, match="The backend returned invalid reasoning options"):
        selection.reasoning_model()


def test_selection_restores_last_used_model_without_a_backend_fallback():
    """A durable last-used assignment remains usable when no backend default is configured."""
    session_manager = SessionManager(session=Session(model="stale", context_window=1024))
    selection = ModelSelection(backend(default_model=None), session_manager, selected="stale")

    assert selection.effective == "stale"
    assert selection.assignment.context_window == 8192
    assert session_manager.model == "stale"
    assert session_manager.context_window == 8192

    empty = ModelSelection(backend(default_model=None), SessionManager())
    assert empty.context_window is None
    with pytest.raises(ModelSelectionError, match="No model was selected"):
        _ = empty.effective


@pytest.mark.parametrize("context_window", [None, True, False, 0, -1, "8192"])
def test_selection_normalizes_invalid_context_windows(context_window):
    """Only positive integer context-window metadata is persisted in the active session."""
    session_manager = SessionManager()
    ModelSelection(
        backend(get_context_window=Mock(return_value=context_window)),
        session_manager,
    )

    assert session_manager.context_window is None


def test_selection_does_not_reuse_capacity_after_a_failed_model_lookup():
    """A failed lookup leaves the newly selected target's capacity unknown."""
    active_backend = backend(
        get_context_window=Mock(
            side_effect=[
                8192,
                BackendConnectionError("lookup failed", provider="test", operation="list_models"),
            ],
        ),
    )
    selection = ModelSelection(active_backend, SessionManager())
    assert selection.context_window == 8192

    with pytest.raises(BackendConnectionError, match="lookup failed"):
        selection.restore("other-model")

    assert selection.selected == "other-model"
    assert selection.context_window is None


def test_selection_persists_explicit_intent_and_resolves_model_metadata():
    """Explicit choices persist and a metadata lookup preserves the selected model."""
    models = [ModelInfo(id="first"), ModelInfo(id="second")]
    active_backend = backend(get_models=Mock(return_value=models))
    session_manager = SessionManager()
    persist = Mock()
    selection = ModelSelection(active_backend, session_manager, on_select=persist)

    assert selection.available() == models
    selection.select("second")
    assert selection.selected == "second"
    persist.assert_called_once_with(ModelPreference(model="second"))
    assert session_manager.model == "second"

    selection.restore(None)
    assert selection.selected is None
    assert selection.effective == "default"
    assert session_manager.model == "default"

    assert selection.resolve_assignment(active_backend, "provider-alias").model == "provider-alias"
    assert selection.selected is None
    assert session_manager.model == "default"

    no_default = backend(default_model=None)
    unconfigured_session = SessionManager()
    unconfigured = ModelSelection(no_default, unconfigured_session, selected="temporary")
    unconfigured.restore(None)
    assert unconfigured.selected is None
    assert unconfigured_session.model is None
    assert unconfigured_session.context_window is None

    restored_session = SessionManager()
    restored = ModelSelection(no_default, restored_session)
    restored.restore(None)
    assert restored.selected is None
    assert restored_session.model is None


def test_selection_replaces_backend_and_invalidates_its_catalog():
    """A replacement backend becomes the catalog source without retaining stale values."""
    selection = ModelSelection(backend(), SessionManager())
    selection.available()
    replacement = backend(default_model="replacement")

    selection.backend = replacement

    assert selection.backend is replacement
    assert selection.effective == "replacement"
    assert selection.available() == replacement.get_models.return_value


@pytest.mark.parametrize("asynchronous", [False, True])
def test_workspace_save_failure_keeps_the_session_choice_and_warns(asynchronous):
    """Keep the saved session selection and the previous default for new conversations."""
    session_manager = SessionManager()
    interaction = Mock(spec=Interaction)
    selection = ModelSelection(
        backend(),
        session_manager,
        on_select=Mock(side_effect=OSError("private workspace path")),
        interaction=interaction,
    )

    if asynchronous:
        asyncio.run(selection.select_async("next", ReasoningConfiguration("high")))
    else:
        selection.select("next")

    assert selection.effective == session_manager.model == "next"
    assert session_manager.session.model_preference == selection.active_preference()
    assert selection.preference is None
    warning = interaction.report.call_args.args[0]
    assert warning.code == "model_selection.preference_save_failed"
    assert warning.severity == "warning"
    assert "active for this session" in warning.detail
    assert "private workspace path" not in warning.detail


@pytest.mark.parametrize("asynchronous", [False, True])
def test_failed_session_save_does_not_change_the_workspace_preference(asynchronous, monkeypatch):
    """A session refusal prevents publishing the choice or warning about its capacity."""
    store = MemorySessionStore()
    sessions = SessionManager(session_store=store)
    sessions.add_user_message("A saved conversation")
    writer = Mock(return_value=True)
    interaction = Mock(spec=Interaction)
    selection = ModelSelection(backend(), sessions, on_select=writer, interaction=interaction)
    interaction.warning.reset_mock()
    monkeypatch.setattr(store, "save", Mock(side_effect=OSError("private session path")))

    with pytest.raises(ProblemException) as failure:
        if asynchronous:
            asyncio.run(selection.select_async("next"))
        else:
            selection.select("next")

    assert failure.value.problem.code == "session.model_preference_save_failed"
    assert sessions.session.model_preference is None
    assert selection.effective == "default"
    writer.assert_not_called()
    interaction.warning.assert_not_called()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("fault", ["session", "metadata"])
def test_recovery_reports_failure_and_stays_on_the_original_model(
    asynchronous,
    fault,
    monkeypatch,
):
    """Replacement metadata and persistence failures leave the conversation usable."""
    store = MemorySessionStore()
    sessions = SessionManager(session_store=store)
    sessions.add_user_message("A saved conversation")
    models = [ModelInfo(id="replacement")]
    service = backend(
        get_models=Mock(return_value=models),
        get_models_async=AsyncMock(return_value=models),
    )
    interaction = MagicMock(spec=ConsoleInteraction)
    interaction.prompt.return_value = "replacement"
    interaction.prompt_async.return_value = "replacement"
    selection = ModelSelection(service, sessions, interaction=interaction)
    if fault == "session":
        expected = "session.model_preference_save_failed"
        monkeypatch.setattr(store, "save", Mock(side_effect=OSError("private session path")))
    else:
        expected = "backend.replacement_model_failed"
        error = BackendConnectionError("private endpoint", provider="test", operation="context")
        service.get_context_window.side_effect = error
        service.get_context_window_async.side_effect = error

    recovered = (
        asyncio.run(selection.select_fallback_async(interaction))
        if asynchronous
        else selection.select_fallback(interaction)
    )

    assert recovered is False
    assert selection.effective == "default"
    problem = interaction.report.call_args.args[0]
    assert problem.code == expected
    assert "private" not in problem.detail


@pytest.mark.parametrize("asynchronous", [False, True])
def test_fallback_does_not_automatically_reselect_the_rejected_backend_default(asynchronous):
    """Automatic model recovery stops when its picker offers only the already rejected model."""
    models = [ModelInfo(id="default")]
    service = backend(
        get_models=Mock(return_value=models),
        get_models_async=AsyncMock(return_value=models),
    )
    interaction = MagicMock(spec=ConsoleInteraction)
    interaction.yolo = True
    interaction.prompt.return_value = "default"
    interaction.prompt_async.return_value = "default"
    selection = ModelSelection(service, SessionManager())

    recovered = (
        asyncio.run(selection.select_fallback_async(interaction))
        if asynchronous
        else selection.select_fallback(interaction)
    )

    assert recovered is False
    interaction.warning.assert_any_call("Select a different model to continue recovery.")
    interaction.info.assert_not_called()


def test_selection_reuses_a_recent_non_empty_model_catalog(monkeypatch):
    """Available models are reused until the short catalog cache expires."""
    models = [ModelInfo(id="first")]
    active_backend = backend(get_models=Mock(return_value=models))
    now = [10.0]
    monkeypatch.setattr("loop.model_selection.selection.monotonic", lambda: now[0])
    selection = ModelSelection(active_backend, SessionManager())

    assert selection.available() == models
    now[0] = 14.9
    assert selection.available() == models
    now[0] = 15.0
    assert selection.available() == models
    assert active_backend.get_models.call_count == 2


def test_selection_does_not_cache_empty_or_failed_model_catalogs():
    """Empty and failed discovery requests are retried rather than retained."""
    active_backend = backend(
        get_models=Mock(
            side_effect=[
                [],
                BackendConnectionError("offline", provider="test", operation="list"),
                [],
            ],
        ),
    )
    selection = ModelSelection(active_backend, SessionManager())

    assert selection.available() == []
    with pytest.raises(BackendConnectionError, match="offline"):
        selection.available()
    assert selection.available() == []
    assert active_backend.get_models.call_count == 3


def test_reasoning_discovery_cannot_publish_a_replaced_backends_catalog():
    """A late catalog result cannot be reused by the replacement backend."""
    entered, finish = asyncio.Event(), asyncio.Event()
    replacement_model = ModelInfo(id="replacement", reasoning_efforts=("high",))
    replacement = backend(
        default_model="replacement",
        get_models_async=AsyncMock(return_value=[replacement_model]),
    )

    async def get_catalog():
        """Return the old catalog once replacement is complete."""
        entered.set()
        await finish.wait()
        return [ModelInfo(id="default")]

    service = backend(get_models_async=get_catalog, reasoning_efforts_async=AsyncMock())
    selection = ModelSelection(service, SessionManager())

    async def run():
        """Replace the backend while a catalog request is in flight."""
        pending = asyncio.create_task(selection.reasoning_model_async())
        await entered.wait()
        selection.backend = replacement
        finish.set()
        with pytest.raises(ModelSelectionError, match="target changed"):
            await pending
        return await selection.available_async()

    assert asyncio.run(run()) == [replacement_model]
    service.reasoning_efforts_async.assert_not_awaited()
    replacement.get_models_async.assert_awaited_once()


def test_async_selection_reuses_a_recent_catalog_and_updates_context_metadata(monkeypatch):
    """Async catalog and context requests preserve cache and assignment behavior."""
    models = [ModelInfo(id="first"), ModelInfo(id="second")]
    active_backend = backend(
        get_models_async=AsyncMock(return_value=models),
        get_context_window_async=AsyncMock(return_value=4096),
    )
    now = [10.0]
    monkeypatch.setattr("loop.model_selection.selection.monotonic", lambda: now[0])
    session_manager = SessionManager()
    persist_threads = []
    persist = Mock(side_effect=lambda model: persist_threads.append(get_ident()))
    selection = ModelSelection(active_backend, session_manager, on_select=persist)

    async def scenario():
        """Discover a catalog twice and select a model without sync backend calls."""
        owner_thread = get_ident()
        assert await selection.available_async() == models
        assert await selection.available_async() == models
        await selection.select_async("second")
        return owner_thread

    owner_thread = asyncio.run(scenario())

    active_backend.get_models_async.assert_awaited_once_with()
    active_backend.get_context_window_async.assert_awaited_once_with("second")
    active_backend.get_models.assert_not_called()
    active_backend.get_context_window.assert_called_once_with("default")
    assert selection.selected == "second"
    assert session_manager.model == "second"
    assert session_manager.context_window == 4096
    persist.assert_called_once_with(ModelPreference(model="second"))
    assert persist_threads[0] != owner_thread


def test_async_selection_restoration_and_resolution_use_async_context_metadata():
    """Async selection lifecycle resolves context metadata through native backend calls."""
    active_backend = backend(
        get_context_window_async=AsyncMock(return_value=4096),
    )
    session_manager = SessionManager()
    selection = ModelSelection(active_backend, session_manager)
    active_backend.get_context_window.reset_mock()

    async def scenario():
        """Restore selection and resolve provider metadata through the async backend."""
        await selection.restore_async("restored")
        return await selection.resolve_assignment_async(active_backend, "provider-alias")

    reported = asyncio.run(scenario())

    assert reported.model == "provider-alias"
    assert selection.selected == "restored"
    assert session_manager.model == "restored"
    assert session_manager.context_window == 4096
    assert active_backend.get_context_window_async.await_args_list == [
        call("restored"),
        call("provider-alias"),
    ]
    active_backend.get_context_window.assert_not_called()


@pytest.mark.parametrize("replace_backend", [False, True])
def test_async_session_synchronization_preserves_a_newer_assignment(replace_backend):
    """Context lookup results cannot replace a newer session target."""
    session = SessionManager()
    current = backend(get_context_window=Mock(return_value=8192))
    replacement = backend(get_context_window=Mock(return_value=16384))
    selection = ModelSelection(current, session, selected="previous")

    async def resolve(model):
        """Complete old metadata after a new assignment has already taken effect."""
        if replace_backend:
            selection.backend = replacement
        selection.select("current")
        return 4096

    current.get_context_window_async = AsyncMock(side_effect=resolve)

    asyncio.run(selection.synchronize_session_async())

    current.get_context_window_async.assert_awaited_once_with("previous")
    assert session.model == "current"
    assert session.context_window == (16384 if replace_backend else 8192)
    assert selection.context_window == session.context_window


def test_async_session_synchronization_uses_native_context_metadata():
    """Async request preparation refreshes the selected model through its async backend API."""
    active_backend = backend(
        default_model=None,
        get_context_window=Mock(return_value=2048),
        get_context_window_async=AsyncMock(return_value=4096),
    )
    session_manager = SessionManager()
    selection = ModelSelection(active_backend, session_manager, selected="selected")
    active_backend.get_context_window.reset_mock()

    asyncio.run(selection.synchronize_session_async())

    active_backend.get_context_window_async.assert_awaited_once_with("selected")
    active_backend.get_context_window.assert_not_called()
    assert session_manager.context_window == 4096


def test_async_selection_restoration_clears_an_unconfigured_assignment():
    """Async restoration clears session metadata when no selected or default model exists."""
    active_backend = backend(default_model=None)
    session_manager = SessionManager()
    selection = ModelSelection(active_backend, session_manager)

    asyncio.run(selection.restore_async(None))

    assert session_manager.assignment is None
    active_backend.get_context_window_async.assert_not_awaited()


@pytest.mark.parametrize("replace_backend", [False, True])
def test_async_selection_settles_durable_write_before_propagating_cancellation(replace_backend):
    """Cancellation waits for an off-loop preference write and keeps its selected model."""
    started = Event()
    release = Event()
    active_backend = backend(get_context_window_async=AsyncMock(return_value=4096))
    session_manager = SessionManager()

    def persist(_preference):
        """Hold the workspace write open until the test cancels the waiter."""
        started.set()
        return release.wait(timeout=1)

    selection = ModelSelection(
        active_backend,
        session_manager,
        on_select=persist,
    )

    async def scenario():
        """Cancel selection during its worker write, then allow its effect to settle."""
        pending = asyncio.create_task(selection.select_async("selected"))
        while not started.is_set():
            await deliver_callbacks()
        pending.cancel()
        await deliver_callbacks()
        assert not pending.done()
        pending.cancel()
        await deliver_callbacks()
        assert not pending.done()
        if replace_backend:
            selection.backend = backend(default_model="replacement")
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await pending

    asyncio.run(scenario())

    assert selection.selected == (None if replace_backend else "selected")
    assert session_manager.model == ("default" if replace_backend else "selected")
    active_backend.get_context_window_async.assert_awaited_once_with("selected")


@pytest.mark.parametrize("asynchronous", [False, True])
def test_selection_prepares_context_before_persisting_a_model(asynchronous):
    """A failed context lookup leaves both the durable preference and active model unchanged."""
    service = backend()
    session = SessionManager()
    persist = Mock()
    interaction = Mock(spec=Interaction)
    selection = ModelSelection(service, session, on_select=persist, interaction=interaction)
    interaction.warning.reset_mock()
    error = BackendConnectionError("offline", provider="test", operation="context")
    service.get_context_window.side_effect = error
    service.get_context_window_async.side_effect = error

    with pytest.raises(BackendConnectionError, match="offline"):
        if asynchronous:
            asyncio.run(selection.select_async("new"))
        else:
            selection.select("new")

    persist.assert_not_called()
    interaction.warning.assert_not_called()
    assert selection.effective == session.model == "default"


def test_async_selection_rejects_replaced_backend_before_updating_preferences():
    """Context metadata from a replaced backend cannot commit a model choice."""
    original = backend(get_context_window_async=AsyncMock())
    replacement = backend(default_model="replacement")
    persist = Mock()
    selection = ModelSelection(original, SessionManager(), on_select=persist)

    async def resolve(_model):
        """Replace the backend while resolving its former model."""
        selection.backend = replacement
        return 8192

    original.get_context_window_async.side_effect = resolve

    with pytest.raises(ModelSelectionError, match="backend changed"):
        asyncio.run(selection.select_async("new"))

    persist.assert_not_called()
    assert selection.effective == "replacement"


def test_async_selection_uses_the_injected_bounded_worker():
    """Application model persistence uses the command manager's bounded worker."""
    manager = CommandManager()
    writer_threads = []

    def persist(_preference):
        """Record where the synchronous workspace write ran."""
        writer_threads.append(get_ident())
        return True

    selection = ModelSelection(
        backend(get_context_window_async=AsyncMock(return_value=4096)),
        SessionManager(),
        on_select=persist,
        async_blocking_runner=manager.run_blocking_async,
    )

    async def scenario():
        """Select a model through the injected worker and retain its owner thread."""
        owner_thread = get_ident()
        await selection.select_async("selected")
        return owner_thread

    try:
        owner_thread = asyncio.run(scenario())
    finally:
        manager.close()

    assert len(writer_threads) == 1
    assert writer_threads[0] != owner_thread


def test_async_selection_keeps_cancellation_when_session_save_fails_while_settling(monkeypatch):
    """Cancellation remains primary when the settled preference writer also fails."""
    started = Event()
    release = Event()

    def persist(*args, **kwargs):
        """Block until cancellation is requested, then fail the durable write."""
        started.set()
        release.wait(timeout=1)
        raise OSError("disk full")

    store = MemorySessionStore()
    session_manager = SessionManager(session_store=store)
    session_manager.add_user_message("A saved conversation")
    writer = Mock(return_value=True)
    selection = ModelSelection(backend(), session_manager, on_select=writer)
    monkeypatch.setattr(store, "save", persist)

    async def scenario():
        """Cancel during persistence and release the worker with a storage failure."""
        pending = asyncio.create_task(selection.select_async("selected"))
        while not started.is_set():
            await deliver_callbacks()
        pending.cancel()
        await deliver_callbacks()
        assert not pending.done()
        release.set()
        with pytest.raises(asyncio.CancelledError) as captured:
            await pending
        assert any("ProblemException" in note for note in captured.value.__notes__)

    asyncio.run(scenario())

    assert selection.selected is None
    assert session_manager.model == "default"
    writer.assert_not_called()


def test_async_selection_preserves_cancellation_of_the_writer_task(monkeypatch):
    """A cancelled preference worker leaves model state unchanged."""
    session_manager = SessionManager()
    selection = ModelSelection(backend(), session_manager, on_select=Mock())

    async def cancelled_writer(*args, **kwargs):
        """Represent cancellation before the off-loop callback starts."""
        raise asyncio.CancelledError

    monkeypatch.setattr("loop.model_selection.selection.run_in_worker_async", cancelled_writer)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(selection.select_async("selected"))

    assert selection.selected is None
    assert session_manager.model == "default"


@pytest.mark.parametrize("context_window", [None, True, 0, -1, "4096", 4096])
def test_async_selection_normalizes_context_window_metadata(context_window):
    """Async selection persists only positive integer context capacities."""
    active_backend = backend(get_context_window_async=AsyncMock(return_value=context_window))
    session_manager = SessionManager()
    selection = ModelSelection(active_backend, session_manager)

    asyncio.run(selection.select_async("selected"))

    expected = (
        context_window
        if isinstance(context_window, int)
        and not isinstance(context_window, bool)
        and context_window > 0
        else None
    )
    assert session_manager.model == "selected"
    assert session_manager.context_window == expected


def test_async_selection_does_not_cache_empty_catalogs():
    """An empty asynchronous catalog is queried again on the next request."""
    active_backend = backend(get_models_async=AsyncMock(return_value=[]))
    selection = ModelSelection(active_backend, SessionManager())

    async def scenario():
        """Request an empty catalog twice."""
        assert await selection.available_async() == []
        assert await selection.available_async() == []

    asyncio.run(scenario())

    assert active_backend.get_models_async.await_count == 2


def test_async_fallback_prompts_and_selects_a_replacement_model():
    """Fallback selection uses native async input and records the selected assignment."""
    active_backend = backend(
        get_models_async=AsyncMock(return_value=[ModelInfo(id="first"), ModelInfo(id="second")]),
        get_context_window_async=AsyncMock(return_value=2048),
    )
    selection = ModelSelection(active_backend, SessionManager(), selected="unavailable")
    interaction = MagicMock(spec=ConsoleInteraction)
    interaction.prompt_async = AsyncMock(return_value="second")

    result = asyncio.run(selection.select_fallback_async(interaction))

    assert result is True
    interaction.prompt_async.assert_awaited_once_with(
        "Select a replacement model:",
        choices={"first": "first", "second": "second"},
    )
    interaction.prompt.assert_not_called()
    interaction.info.assert_called_once_with("Using model: second")
    assert selection.selected == "second"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_fallback_does_not_select_from_a_replaced_backend(asynchronous):
    """A recovery prompt cannot apply an old catalog choice to a replacement backend."""
    catalog = [ModelInfo(id="replacement")]
    active_backend = backend(
        get_models=Mock(return_value=catalog),
        get_models_async=AsyncMock(return_value=catalog),
    )
    next_backend = backend()
    persist = Mock()
    selection = ModelSelection(
        active_backend,
        SessionManager(),
        selected="unavailable",
        on_select=persist,
    )

    def choose(*args, **kwargs):
        """Replace the backend while the recovery prompt is open."""
        selection.backend = next_backend
        return "replacement"

    interaction = MagicMock(spec=ConsoleInteraction)
    interaction.prompt.side_effect = choose
    interaction.prompt_async = AsyncMock(side_effect=choose)

    result = (
        asyncio.run(selection.select_fallback_async(interaction))
        if asynchronous
        else selection.select_fallback(interaction)
    )

    assert result is False
    assert selection.selected == "unavailable"
    persist.assert_not_called()
    next_backend.get_context_window.assert_not_called()
    next_backend.get_context_window_async.assert_not_awaited()
    interaction.warning.assert_called_once_with(
        "The backend changed while preparing the model selection.",
    )


def test_async_fallback_retries_the_unavailable_choice_after_confirmation():
    """The unavailable-model warning and explicit confirmation match sync fallback behavior."""
    active_backend = backend(
        get_models_async=AsyncMock(return_value=[ModelInfo(id="unavailable")]),
        get_context_window_async=AsyncMock(return_value=2048),
    )
    selection = ModelSelection(active_backend, SessionManager(), selected="unavailable")
    interaction = MagicMock(spec=ConsoleInteraction)
    interaction.prompt_async = AsyncMock(side_effect=["unavailable"])
    interaction.confirm_async = AsyncMock(return_value=True)

    result = asyncio.run(selection.select_fallback_async(interaction))

    assert result is True
    interaction.warning.assert_called_once_with(
        "Model 'unavailable' was already unavailable; the same failure is likely to re-occur "
        "unless the backend is updated.",
    )
    interaction.confirm_async.assert_awaited_once_with(
        "Continue with this model, or select a different one?",
        default=True,
    )
    assert selection.selected == "unavailable"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("decision", [True, False, "invalid"])
def test_fallback_requires_a_boolean_to_retry_an_unavailable_model(asynchronous, decision):
    """Only explicit approval retries; a decline permits another selection."""
    models = [ModelInfo(id="unavailable"), ModelInfo(id="replacement")]
    active_backend = backend(
        get_models=Mock(return_value=models),
        get_models_async=AsyncMock(return_value=models),
    )
    selection = ModelSelection(active_backend, SessionManager(), selected="unavailable")
    interaction = MagicMock(spec=ConsoleInteraction)
    interaction.prompt.side_effect = ["unavailable", "replacement"]
    interaction.prompt_async = AsyncMock(side_effect=["unavailable", "replacement"])
    interaction.confirm.return_value = decision
    interaction.confirm_async = AsyncMock(return_value=decision)

    result = (
        asyncio.run(selection.select_fallback_async(interaction))
        if asynchronous
        else selection.select_fallback(interaction)
    )

    assert result is (decision != "invalid")
    assert selection.selected == ("replacement" if decision is False else "unavailable")
    assert (
        interaction.prompt_async.await_count if asynchronous else interaction.prompt.call_count
    ) == (2 if decision is False else 1)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_yolo_fallback_refuses_an_unavailable_model_without_confirming(asynchronous):
    """No-prompt mode asks for a different model instead of guessing a repeated failure."""
    models = [ModelInfo(id="unavailable")]
    active_backend = backend(
        get_models=Mock(return_value=models),
        get_models_async=AsyncMock(return_value=models),
    )
    selection = ModelSelection(active_backend, SessionManager(), selected="unavailable")
    interaction = MagicMock(spec=ConsoleInteraction)
    interaction.yolo = True
    interaction.prompt.return_value = "unavailable"
    interaction.prompt_async = AsyncMock(return_value="unavailable")

    result = (
        asyncio.run(selection.select_fallback_async(interaction))
        if asynchronous
        else selection.select_fallback(interaction)
    )

    assert result is False
    assert selection.selected == "unavailable"
    interaction.confirm.assert_not_called()
    interaction.confirm_async.assert_not_called()
    assert "Select a different model" in interaction.warning.call_args.args[0]


def test_async_fallback_reprompts_when_the_user_declines_the_same_model():
    """Declining the unavailable model keeps the recovery loop open for another choice."""
    active_backend = backend(
        get_models_async=AsyncMock(
            return_value=[ModelInfo(id="unavailable"), ModelInfo(id="replacement")],
        ),
        get_context_window_async=AsyncMock(return_value=2048),
    )
    selection = ModelSelection(active_backend, SessionManager(), selected="unavailable")
    interaction = MagicMock(spec=ConsoleInteraction)
    interaction.prompt_async = AsyncMock(side_effect=["unavailable", "replacement"])
    interaction.confirm_async = AsyncMock(return_value=False)

    result = asyncio.run(selection.select_fallback_async(interaction))

    assert result is True
    assert interaction.prompt_async.await_count == 2
    interaction.confirm_async.assert_awaited_once_with(
        "Continue with this model, or select a different one?",
        default=True,
    )
    assert selection.selected == "replacement"


def test_async_fallback_requires_native_async_interactions():
    """Async model recovery refuses to invoke synchronous input on its event loop."""
    active_backend = backend(
        get_models_async=AsyncMock(return_value=[ModelInfo(id="unavailable"), ModelInfo(id="new")]),
        get_context_window_async=AsyncMock(return_value=2048),
    )
    selection = ModelSelection(active_backend, SessionManager(), selected="unavailable")
    interaction = MagicMock(spec=Interaction)
    with pytest.raises(ProblemException) as captured:
        asyncio.run(selection.select_fallback_async(interaction))

    assert captured.value.problem.code == "interaction.async_required"
    interaction.prompt.assert_not_called()
    interaction.confirm.assert_not_called()


def test_async_fallback_handles_cancel_empty_and_listing_failure():
    """Fallback declines cancelled selection, empty catalogs, and failed discovery safely."""
    interaction = MagicMock(spec=ConsoleInteraction)
    interaction.prompt_async = AsyncMock(return_value=False)
    empty_selection = ModelSelection(
        backend(get_models_async=AsyncMock(return_value=[])),
        SessionManager(),
    )
    failed_selection = ModelSelection(
        backend(
            get_models_async=AsyncMock(
                side_effect=BackendConnectionError("offline", provider="test", operation="list"),
            ),
        ),
        SessionManager(),
    )
    cancelled_selection = ModelSelection(
        backend(get_models_async=AsyncMock(return_value=[ModelInfo(id="model")])),
        SessionManager(),
    )

    async def scenario():
        """Exercise each non-selection exit from async fallback."""
        return (
            await empty_selection.select_fallback_async(interaction),
            await failed_selection.select_fallback_async(interaction),
            await cancelled_selection.select_fallback_async(interaction),
        )

    assert asyncio.run(scenario()) == (False, False, False)
    interaction.warning.assert_called_once_with("The backend reported no available models.")
    interaction.report.assert_called_once()
    interaction.prompt_async.assert_awaited_once()
