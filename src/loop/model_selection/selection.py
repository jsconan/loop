"""Manage model selection for one active conversation session."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from time import monotonic
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from .. import constants
from ..backend import BackendError, GenerationHyperparameters
from ..errors import Problem, ProblemException, log_problem
from ..interaction import Interaction, require_async_interaction
from ..models import (
    ModelAssignment,
    ModelInfo,
    ModelPreference,
    ReasoningConfiguration,
    ReasoningEffort,
)
from ..utils import run_in_worker_async, settle_future_async

if TYPE_CHECKING:
    from ..backend import Backend
    from ..session import SessionManager

_LOGGER = logging.getLogger(__name__)


class ModelSelectionError(ValueError):
    """Identify a model-selection failure at the request-preparation boundary."""


class ModelSelection:
    """Own model selection and resolve backend model metadata.

    Args:
        backend (Backend): Backend supplying the default model, catalog, and context metadata.
        session_manager (SessionManager): Active session whose context capacity can be refreshed.
        selected (str | None): Explicit model selection, or ``None`` to use the backend default.
        on_select (Callable[[ModelPreference], bool] | None): Save the workspace preference and
            return whether it was written. Defaults to an in-process preference only.
        hyperparameters (GenerationHyperparameters | None): Shared live request settings.
        interaction (Interaction | None): Output for reasoning and context capacity notices.
        async_blocking_runner (Callable[..., Awaitable[Any]] | None): Optional application-owned
            worker for the synchronous preference writer. Defaults to a shared bounded process
            worker.
        defer_initial_metadata (bool): Wait for model work before consulting the backend for
            the initial model's context capacity and reasoning options.
    """

    _backend: Backend
    _session_manager: SessionManager
    _selected: str | None
    _on_select: Callable[[ModelPreference], bool] | None
    _async_blocking_runner: Callable[..., Awaitable[Any]] | None
    _catalog: tuple[Backend, float, list[ModelInfo]] | None
    _resolved_assignment: tuple[Backend, ModelAssignment] | None
    _last_context_warning: tuple[str, int] | None
    _initial_metadata_pending: bool
    preference: str | None
    preferred_reasoning_effort: ReasoningEffort | None
    _hyperparameters: GenerationHyperparameters
    _interaction: Interaction | None

    def __init__(
        self,
        backend: Backend,
        session_manager: SessionManager,
        selected: str | None = None,
        on_select: Callable[[ModelPreference], bool] | None = None,
        async_blocking_runner: Callable[..., Awaitable[Any]] | None = None,
        *,
        hyperparameters: GenerationHyperparameters | None = None,
        interaction: Interaction | None = None,
        defer_initial_metadata: bool = False,
    ) -> None:
        self._backend = backend
        self._session_manager = session_manager
        self._hyperparameters = hyperparameters or GenerationHyperparameters()
        self._interaction = interaction
        self.preference = selected
        self.preferred_reasoning_effort = self._hyperparameters.reasoning_effort
        self._selected = selected
        self._on_select = on_select
        self._async_blocking_runner = async_blocking_runner
        self._catalog = None
        self._resolved_assignment = None
        self._last_context_warning = None
        self._initial_metadata_pending = defer_initial_metadata
        if defer_initial_metadata:
            self._selected, saved = self._session_selection()
            same_model = saved is not None and saved.model == (
                self._selected or backend.default_model
            )
            self._hyperparameters.reasoning_effort = saved.reasoning_effort if same_model else None
        else:
            self.restore_session()

    @property
    def selected(self) -> str | None:
        """Return the explicitly selected model.

        Returns:
            str | None: Explicit model identifier, or ``None`` when using the backend default.
        """
        return self._selected

    @property
    def reasoning_effort(self) -> ReasoningEffort | None:
        """Return the effort configured for the next request.

        Returns:
            ReasoningEffort | None: Selected effort, or None for Provider default.
        """
        return self._hyperparameters.reasoning_effort

    def active_preference(self) -> ModelPreference | None:
        """Return the active model and its configured request effort.

        Returns:
            ModelPreference | None: Next request settings, if a model is selected.
        """
        model = self._selected or self._backend.default_model
        if model is None:
            return None
        return ModelPreference(model=model, reasoning_effort=self.reasoning_effort)

    @property
    def backend(self) -> Backend:
        """Return the backend supplying model information.

        Returns:
            Backend: Active model backend.
        """
        return self._backend

    @backend.setter
    def backend(self, backend: Backend) -> None:
        """Replace the model backend and discard its cached metadata.

        Args:
            backend (Backend): Fully configured replacement backend.
        """
        self._backend = backend
        self._catalog = None
        self._resolved_assignment = None
        self._last_context_warning = None

    @property
    def effective(self) -> str:
        """Return the explicit or backend-default model.

        Returns:
            str: Model identifier to use for backend operations.

        Raises:
            ModelSelectionError: If neither this selection nor the backend provides a model.
        """
        model = self._selected or self._backend.default_model
        if not model:
            raise ModelSelectionError("No model was selected and the backend has no default model.")
        return model

    @property
    def assignment(self) -> ModelAssignment:
        """Return the backend-resolved assignment for the next operation.

        Returns:
            ModelAssignment: Exact model and known context capacity for the operation.

        Raises:
            ModelSelectionError: If neither this selection nor the backend provides a model.
        """
        return self.resolve_assignment(self._backend, self.effective)

    @property
    def context_window(self) -> int | None:
        """Return the already resolved capacity of the selected target.

        Returns:
            int | None: Capacity for the current backend and requested model, if known.
        """
        resolved = self._resolved_assignment
        if resolved is not None and resolved[0] is self._backend:
            assignment = resolved[1]
            if assignment.model == (self._selected or self._backend.default_model):
                return assignment.context_window
        return None

    @classmethod
    def resolve_assignment(cls, backend: Backend, model: str) -> ModelAssignment:
        """Resolve model metadata from the backend that owns the operation.

        Args:
            backend (Backend): Backend selected for the operation.
            model (str): Model identifier whose capacity should be resolved.

        Returns:
            ModelAssignment: Model and its known context capacity.

        Raises:
            BackendError: If the backend fails while looking up context capacity.
        """
        return ModelAssignment(
            model=model,
            context_window=cls._normalize_context_window(backend.get_context_window(model)),
        )

    @classmethod
    async def resolve_assignment_async(cls, backend: Backend, model: str) -> ModelAssignment:
        """Resolve model metadata from the owning backend asynchronously.

        Args:
            backend (Backend): Backend selected for the operation.
            model (str): Model identifier whose capacity should be resolved.

        Returns:
            ModelAssignment: Model and its known context capacity.

        Raises:
            BackendError: If the backend fails while looking up context capacity.
            asyncio.CancelledError: If the metadata lookup is cancelled.
        """
        context_window = await backend.get_context_window_async(model)
        return ModelAssignment(
            model=model,
            context_window=cls._normalize_context_window(context_window),
        )

    @staticmethod
    def _normalize_context_window(context_window: int | None) -> int | None:
        """Return a positive context window, otherwise ``None``."""
        if (
            isinstance(context_window, int)
            and not isinstance(context_window, bool)
            and context_window > 0
        ):
            return context_window
        return None

    def available(self) -> list[ModelInfo]:
        """Return models currently available from the backend.

        Returns:
            list[ModelInfo]: Available backend models, reusing a recent non-empty catalog.

        Raises:
            BackendError: If the backend cannot list its models.
            asyncio.CancelledError: If the asynchronous catalog request is cancelled.
        """
        backend = self._backend
        return self._cached_catalog(backend) or self._remember_catalog(
            backend,
            backend.get_models(),
        )

    async def available_async(self) -> list[ModelInfo]:
        """Return models using the backend's asynchronous catalog operation.

        Returns:
            list[ModelInfo]: Available models, reusing a recent non-empty catalog.

        Raises:
            BackendError: If the backend cannot list its models.
        """
        backend = self._backend
        return self._cached_catalog(backend) or self._remember_catalog(
            backend,
            await backend.get_models_async(),
        )

    def _cached_catalog(self, backend: Backend) -> list[ModelInfo] | None:
        """Read only catalog data belonging to the caller's backend snapshot."""
        cached = self._catalog
        if cached is not None and cached[0] is backend and monotonic() < cached[1]:
            return cached[2]
        return None

    def _remember_catalog(self, backend: Backend, models: list[ModelInfo]) -> list[ModelInfo]:
        """Publish a non-empty catalog under the backend that returned it."""
        if models and self._backend is backend:
            self._catalog = backend, monotonic() + constants.MODEL_CATALOG_CACHE_SECONDS, models
        return models

    def reasoning_model(self, name: str | None = None) -> ModelInfo:
        """Return a model with its discovered reasoning effort choices.

        Args:
            name (str | None): Exact identifier, or None for the active model.

        Returns:
            ModelInfo: The requested model, including its selectable efforts if known.

        Raises:
            BackendError: If the backend catalog or effort lookup fails.
            ModelSelectionError: If the target is unknown, changed, or returned invalid efforts.
        """
        backend, model = self._backend, name or self.effective
        info = self._reasoning_target(backend, name, model, self.available())
        efforts = backend.reasoning_efforts(info)
        return self._resolved_reasoning_model(backend, name, info, efforts)

    async def reasoning_model_async(self, name: str | None = None) -> ModelInfo:
        """Resolve a model's effort choices through asynchronous metadata.

        Args:
            name (str | None): Exact identifier, or None for the active model.

        Returns:
            ModelInfo: The requested model, including its selectable efforts if known.

        Raises:
            BackendError: If the backend catalog or effort lookup fails.
            ModelSelectionError: If the target is unknown, changed, or returned invalid efforts.
        """
        backend, model = self._backend, name or self.effective
        info = self._reasoning_target(backend, name, model, await self.available_async())
        efforts = await backend.reasoning_efforts_async(info)
        return self._resolved_reasoning_model(backend, name, info, efforts)

    def _verify_reasoning_target(self, backend: Backend, name: str | None, model: str) -> None:
        """Detect a stale target without requiring the current model for named lookups."""
        if self._backend is not backend or (name is None and self.effective != model):
            raise ModelSelectionError(
                "The model target changed while looking up reasoning options.",
            )

    def _reasoning_target(
        self,
        backend: Backend,
        name: str | None,
        model: str,
        catalog: list[ModelInfo],
    ) -> ModelInfo:
        """Resolve the target and avoid probing a name not offered by the catalog."""
        self._verify_reasoning_target(backend, name, model)
        for item in catalog:
            if item.id == model:
                return item
        if name is not None:
            raise ModelSelectionError("The named model is unavailable.")
        return ModelInfo(id=model)

    def _resolved_reasoning_model(
        self,
        backend: Backend,
        name: str | None,
        info: ModelInfo,
        efforts: tuple[str, ...] | None,
    ) -> ModelInfo:
        """Validate backend-discovered choices before they enter the command grammar."""
        self._verify_reasoning_target(backend, name, info.id)
        try:
            return ModelInfo.model_validate({**info.model_dump(), "reasoning_efforts": efforts})
        except ValidationError:
            raise ModelSelectionError("The backend returned invalid reasoning options.") from None

    def select(self, model: str) -> None:
        """Select a model and carry over its compatible reasoning effort.

        Args:
            model (str): Exact backend model identifier to select.

        Raises:
            BackendError: If context metadata cannot be retrieved from the backend.
            ModelSelectionError: If the backend changed before publishing the selection.
            ProblemException: If the active session preference cannot be saved.
        """
        backend = self._backend
        session_id = self._session_manager.session.id
        assignment = self.resolve_assignment(backend, model)
        requested = self.reasoning_effort
        effort = requested
        if model != (self._selected or backend.default_model):
            effort = self._match_effort(model, effort, same_model=False)
        self._require_selection_backend(backend)
        preference = ModelPreference(model=model, reasoning_effort=effort)
        remembered, warning = self._persist_selection(session_id, preference)
        self._publish_selection(model, preference, backend, remembered, warning)
        self._refresh_model_context(backend, assignment)
        self._warn_effort_fallback(model, requested, effort)

    async def select_async(
        self,
        model: str | None,
        reasoning: ReasoningConfiguration | None = None,
    ) -> None:
        """Select a model and apply its validated explicit or compatible reasoning effort.

        Args:
            model (str | None): Selected model or None to keep using the backend default.
            reasoning (ReasoningConfiguration | None): Explicit validated setting, if supplied.

        Raises:
            BackendError: If context metadata cannot be retrieved from the backend.
            ProblemException: If the active session preference cannot be saved.
            asyncio.CancelledError: If lookup or preference publication is cancelled.
            ModelSelectionError: If the backend changed before the selection could be applied.
        """
        backend = self._backend
        session_id = self._session_manager.session.id
        current = self._selected or backend.default_model
        target = model or backend.default_model
        if not target:
            raise ModelSelectionError("No model was selected and the backend has no default model.")
        assignment = (
            None
            if reasoning is not None and target == current and not self._initial_metadata_pending
            else await self.resolve_assignment_async(backend, target)
        )
        requested = self.reasoning_effort if reasoning is None else reasoning.effort
        effort = requested
        if reasoning is None and target != current:
            effort = await self._match_effort_async(target, requested, same_model=False)
        self._require_selection_backend(backend)
        preference = ModelPreference(model=target, reasoning_effort=effort)
        remembered, warning, cancellation = await self._persist_selection_async(
            session_id,
            preference,
        )
        if cancellation is not None and backend is not self._backend:
            raise cancellation
        self._publish_selection(model, preference, backend, remembered, warning)
        if assignment is not None:
            self._refresh_model_context(backend, assignment)
        self._warn_effort_fallback(target, requested, effort)
        if cancellation is not None:
            raise cancellation

    def _publish_selection(
        self,
        selected: str | None,
        preference: ModelPreference,
        backend: Backend,
        remembered: bool,
        warning: Problem | None,
    ) -> None:
        """Publish the session choice and keep workspace defaults aligned with the file."""
        self._require_selection_backend(backend)
        self._selected = selected
        self._hyperparameters.reasoning_effort = preference.reasoning_effort
        self._initial_metadata_pending = False
        if remembered:
            self.preference = preference.model
            self.preferred_reasoning_effort = preference.reasoning_effort
        if warning is not None and self._interaction is not None:
            self._interaction.report(warning)

    def _match_effort(
        self,
        name: str | None,
        effort: ReasoningEffort | None,
        *,
        same_model: bool,
    ) -> ReasoningEffort | None:
        """Keep known compatible settings and preserve saved intent on unknown metadata."""
        if effort is None:
            return None
        try:
            choices = self.reasoning_model(name).reasoning_efforts
        except (BackendError, ModelSelectionError) as error:
            self._log_effort_lookup(error)
            choices = None
        return self._compatible_effort(effort, choices, same_model)

    async def _match_effort_async(
        self,
        name: str | None,
        effort: ReasoningEffort | None,
        *,
        same_model: bool,
    ) -> ReasoningEffort | None:
        """Match reasoning with the backend's native asynchronous model discovery."""
        if effort is None:
            return None
        try:
            info = await self.reasoning_model_async(name)
            choices = info.reasoning_efforts
        except (BackendError, ModelSelectionError) as error:
            self._log_effort_lookup(error)
            choices = None
        return self._compatible_effort(effort, choices, same_model)

    @staticmethod
    def _log_effort_lookup(error: BackendError | ModelSelectionError) -> None:
        """Keep discovery failures diagnosable without treating them as rejections."""
        problem = Problem.from_exception(
            error,
            code="reasoning.discovery_failed",
            title="Could not discover reasoning options",
            operation="discover_reasoning",
        )
        log_problem(_LOGGER, problem, error)

    @staticmethod
    def _compatible_effort(
        effort: ReasoningEffort,
        choices: tuple[ReasoningEffort, ...] | None,
        same_model: bool,
    ) -> ReasoningEffort | None:
        """Keep verified matches or an existing model's choice when metadata is unknown."""
        if (choices is None and same_model) or (choices is not None and effort in choices):
            return effort
        return None

    def _warn_effort_fallback(
        self,
        target: str,
        requested: ReasoningEffort | None,
        effort: ReasoningEffort | None,
    ) -> None:
        """Report a reasoning change made while applying model preferences."""
        if requested != effort and self._interaction is not None:
            self._interaction.warning(
                f"Could not match reasoning '{requested}' for model '{target}'. "
                "Using Provider default.",
            )

    def _require_selection_backend(self, backend: Backend) -> None:
        """Stop a model publication when its backend has been replaced."""
        if self._backend is not backend:
            raise ModelSelectionError("The backend changed while preparing the model selection.")

    def _persist_selection(
        self,
        session_id: str,
        preference: ModelPreference,
    ) -> tuple[bool, Problem | None]:
        """Save the session first, then try to remember the choice for subsequent sessions."""
        if self._session_manager.session.id != session_id:
            raise ModelSelectionError("The active session changed while preparing the selection.")
        self._session_manager.save_model_preference(session_id, preference)
        if self._on_select is None:
            return True, None
        try:
            return self._on_select(preference), None
        except (OSError, ValueError) as error:
            warning = Problem.from_exception(
                error,
                code="model_selection.preference_save_failed",
                title="Could not save workspace model settings",
                detail=(
                    "The change is active for this session. "
                    "The workspace preference could not be saved."
                ),
                severity="warning",
                operation="save_model_preference",
            )
            log_problem(_LOGGER, warning, error)
            return False, warning

    async def _persist_selection_async(
        self,
        session_id: str,
        preference: ModelPreference,
    ) -> tuple[bool, Problem | None, asyncio.CancelledError | None]:
        """Run the durable preference writers off-loop and settle caller cancellation."""
        run_blocking = self._async_blocking_runner or run_in_worker_async
        pending = asyncio.ensure_future(
            run_blocking(self._persist_selection, session_id, preference),
        )
        cancellation = None
        try:
            result = await asyncio.shield(pending)
        except asyncio.CancelledError as cancelled:
            cancellation = cancelled
            await settle_future_async(pending)
            try:
                result = pending.result()
            except BaseException as error:
                cancelled.add_note(
                    f"Model preference writer also stopped with {type(error).__name__}.",
                )
                raise cancelled from error
        return (*result, cancellation)

    def _session_selection(self) -> tuple[str | None, ModelPreference | None]:
        """Resolve the saved session selection, using app settings for a new session."""
        session = self._session_manager.session
        saved = session.model_preference
        if saved is not None:
            return saved.model, saved
        default = self._backend.default_model
        window = session.window
        if window is None:
            historical_model = session.model
            selected = historical_model or self.preference
        else:
            historical_model = window.model
            selected = None if window.follows_default and default else window.model
        if historical_model:
            saved = session.saved_reasoning(historical_model)
        app_model = self.preference or default
        if saved is None and app_model:
            saved = ModelPreference(
                model=app_model,
                reasoning_effort=self.preferred_reasoning_effort,
            )
        return selected, saved

    def restore_session(self) -> None:
        """Restore the active session's model and effort or use the app preference."""
        selected, saved = self._session_selection()
        if saved is None:
            self._hyperparameters.reasoning_effort = None
        self.restore(selected, saved)

    def resolve_initial_metadata(self) -> None:
        """Resolve deferred startup metadata before preparing a synchronous model operation."""
        if self._initial_metadata_pending:
            self.restore_session()

    async def restore_session_async(self) -> None:
        """Restore active session preferences using native async backend metadata."""
        selected, saved = self._session_selection()
        if saved is None:
            self._hyperparameters.reasoning_effort = None
        await self.restore_async(selected, saved)

    async def resolve_initial_metadata_async(self) -> None:
        """Resolve deferred startup metadata before preparing an asynchronous model operation."""
        if self._initial_metadata_pending:
            await self.restore_session_async()

    def restore(self, model: str | None, reasoning: ModelPreference | None = None) -> None:
        """Restore a session model and synchronize its available metadata.

        Args:
            model (str | None): Session model to restore, or ``None`` to use the backend default.
            reasoning (ModelPreference | None): Source model and settings to restore or match.
        """
        self._selected = model
        target = model or self._backend.default_model
        if target is None:
            self._hyperparameters.reasoning_effort = None
            self._session_manager.refresh_model_context(self._backend.route, None)
            self._last_context_warning = None
            self._initial_metadata_pending = False
            return
        self.synchronize_session()
        if reasoning is not None:
            effort = self._match_effort(
                None,
                reasoning.reasoning_effort,
                same_model=target == reasoning.model,
            )
            self._apply_restored_effort(target, reasoning, effort)
        self._initial_metadata_pending = False

    async def restore_async(
        self,
        model: str | None,
        reasoning: ModelPreference | None = None,
    ) -> None:
        """Restore a session model and resolve its metadata through async backend calls.

        Args:
            model (str | None): Session model to restore, or ``None`` to use the backend default.
            reasoning (ModelPreference | None): Source model and settings to restore or match.

        Raises:
            BackendError: If the backend cannot retrieve model context metadata.
            asyncio.CancelledError: If the backend metadata request is cancelled.
        """
        backend = self._backend
        self._selected = model
        target = model or backend.default_model
        if target is None:
            self._hyperparameters.reasoning_effort = None
            self._session_manager.refresh_model_context(backend.route, None)
            self._last_context_warning = None
            self._initial_metadata_pending = False
            return
        await self.synchronize_session_async()
        if reasoning is not None:
            effort = await self._match_effort_async(
                None,
                reasoning.reasoning_effort,
                same_model=target == reasoning.model,
            )
        if self._backend is backend and (self._selected or backend.default_model) == target:
            if reasoning is not None:
                self._apply_restored_effort(target, reasoning, effort)
            self._initial_metadata_pending = False

    def _apply_restored_effort(
        self,
        target: str,
        reasoning: ModelPreference,
        effort: ReasoningEffort | None,
    ) -> None:
        """Apply the compatible effort while keeping the stored preference available."""
        self._hyperparameters.reasoning_effort = effort
        self._warn_effort_fallback(target, reasoning.reasoning_effort, effort)

    def synchronize_session(self) -> None:
        """Refresh the selected model's normalized context capacity for the active session.

        Raises:
            ModelSelectionError: If neither the selection nor backend defines a model.
        """
        backend = self._backend
        self._refresh_model_context(backend, self.resolve_assignment(backend, self.effective))

    async def synchronize_session_async(self) -> None:
        """Synchronize the active session using native asynchronous model metadata.

        Returns:
            None: The active session assignment is synchronized.

        Raises:
            ModelSelectionError: If neither the selection nor backend defines a model.
            BackendError: If context metadata cannot be retrieved from the backend.
            asyncio.CancelledError: If the backend metadata request is cancelled.
        """
        backend = self._backend
        assignment = await self.resolve_assignment_async(backend, self.effective)
        self._refresh_model_context(backend, assignment)

    def _refresh_model_context(self, backend: Backend, assignment: ModelAssignment) -> None:
        """Publish resolved context only while its backend and model remain selected."""
        if backend is not self._backend or assignment.model != (
            self._selected or backend.default_model
        ):
            return
        self._resolved_assignment = (backend, assignment)
        self._session_manager.refresh_model_context(backend.route, assignment)
        self.warn_small_context_window(backend, assignment.model, assignment.context_window)

    def warn_small_context_window(self, backend: Backend, model: str, capacity: int | None) -> None:
        """Report a newly observed small context window for the active target.

        Args:
            backend (Backend): Client that resolved the capacity.
            model (str): Requested model identifier, including when it is a provider alias.
            capacity (int | None): Resolved positive context capacity, or None if unknown.
        """
        if (
            self._interaction is None
            or backend is not self._backend
            or model != (self._selected or backend.default_model)
        ):
            return
        if capacity is None or capacity >= constants.MINIMUM_CONTEXT_WINDOW_TOKENS:
            self._last_context_warning = None
        elif self._last_context_warning != (model, capacity):
            self._last_context_warning = model, capacity
            self._interaction.warning(
                f"Model {model!r} has a context window of {capacity:,} tokens, "
                f"below {constants.MINIMUM_CONTEXT_WINDOW_TOKENS:,} tokens.",
            )

    @staticmethod
    def _report_replacement_failure(
        interaction: Interaction,
        error: BackendError | ProblemException,
    ) -> None:
        """Report a failed replacement without aborting the owning conversation."""
        problem = (
            error.problem
            if isinstance(error, ProblemException)
            else Problem.from_exception(
                error,
                code="backend.replacement_model_failed",
                title="Could not select the replacement model",
                detail="The backend could not provide metadata for the replacement model.",
                retryable=error.recoverable,
                operation="select_model",
            )
        )
        log_problem(_LOGGER, problem, error)
        interaction.report(problem)

    def select_fallback(self, interaction: Interaction) -> bool:
        """Let the user replace a model rejected by the backend.

        Args:
            interaction (Interaction): Service used to show recovery choices and receive input.

        Returns:
            bool: ``True`` when a replacement model was selected, otherwise ``False``.

        Raises:
            asyncio.CancelledError: If model lookup or user input is cancelled.
        """
        backend = self._backend
        try:
            models = self.available()
        except BackendError as error:
            problem = Problem.from_exception(
                error,
                code="backend.model_listing_failed",
                title="Could not list available models",
                detail="The backend is not reachable.",
                retryable=error.recoverable,
                operation="list_models",
            )
            log_problem(_LOGGER, problem, error)
            interaction.report(problem)
            return False
        if not models:
            interaction.warning("The backend reported no available models.")
            return False
        failing_model = self.selected or backend.default_model
        while True:
            selection = interaction.prompt(
                "Select a replacement model:",
                choices={model.id: model.id for model in models},
            )
            if selection is False:
                return False
            if selection != failing_model:
                break
            interaction.warning(
                f"Model '{selection}' was already unavailable; the same "
                "failure is likely to re-occur unless the backend is updated.",
            )
            if getattr(interaction, "yolo", False):
                interaction.warning("Select a different model to continue recovery.")
                return False
            confirmed = interaction.confirm(
                "Continue with this model, or select a different one?",
                default=True,
            )
            if confirmed is True:
                break
            if confirmed is not False:
                return False
        try:
            self._require_selection_backend(backend)
            self.select(selection)
        except ModelSelectionError as error:
            interaction.warning(str(error))
            return False
        except (BackendError, ProblemException) as error:
            self._report_replacement_failure(interaction, error)
            return False
        interaction.info(f"Using model: {selection}")
        return True

    async def select_fallback_async(self, interaction: Interaction) -> bool:
        """Asynchronously replace a model rejected by the backend.

        Args:
            interaction (Interaction): Service used to show recovery choices and receive input.

        Returns:
            bool: ``True`` when a replacement model was selected, otherwise ``False``.

        Raises:
            ProblemException: If the interaction does not provide asynchronous input.
            asyncio.CancelledError: If model lookup or user input is cancelled.
        """
        async_interaction = require_async_interaction(interaction, "model selection")
        backend = self._backend
        try:
            models = await self.available_async()
        except BackendError as error:
            problem = Problem.from_exception(
                error,
                code="backend.model_listing_failed",
                title="Could not list available models",
                detail="The backend is not reachable.",
                retryable=error.recoverable,
                operation="list_models",
            )
            log_problem(_LOGGER, problem, error)
            interaction.report(problem)
            return False
        if not models:
            interaction.warning("The backend reported no available models.")
            return False
        failing_model = self.selected or backend.default_model
        while True:
            prompt_kwargs = {"choices": {model.id: model.id for model in models}}
            selection = await async_interaction.prompt_async(
                "Select a replacement model:",
                **prompt_kwargs,
            )
            if selection is False:
                return False
            if selection != failing_model:
                break
            interaction.warning(
                f"Model '{selection}' was already unavailable; the same "
                "failure is likely to re-occur unless the backend is updated.",
            )
            if getattr(interaction, "yolo", False):
                interaction.warning("Select a different model to continue recovery.")
                return False
            prompt = "Continue with this model, or select a different one?"
            confirmed = await async_interaction.confirm_async(prompt, default=True)
            if confirmed is True:
                break
            if confirmed is not False:
                return False
        try:
            self._require_selection_backend(backend)
            await self.select_async(selection)
        except ModelSelectionError as error:
            interaction.warning(str(error))
            return False
        except (BackendError, ProblemException) as error:
            self._report_replacement_failure(interaction, error)
            return False
        interaction.info(f"Using model: {selection}")
        return True
