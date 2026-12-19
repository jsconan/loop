"""Manage model selection for one active conversation session."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from time import monotonic
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from .. import constants
from ..backend import BackendError
from ..errors import Problem, log_problem
from ..interaction import Interaction, require_async_interaction
from ..models import ModelAssignment, ModelInfo
from ..utils import run_in_worker_async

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
        on_select (Callable[[str], None] | None): Durable preference writer invoked before an
            explicit selection takes effect. Defaults to no durable writer.
        async_blocking_runner (Callable[..., Awaitable[Any]] | None): Optional application-owned
            worker for the synchronous preference writer. Defaults to a shared bounded process
            worker.
    """

    _backend: Backend
    _session_manager: SessionManager
    _selected: str | None
    _on_select: Callable[[str], None] | None
    _async_blocking_runner: Callable[..., Awaitable[Any]] | None
    _catalog: tuple[Backend, float, list[ModelInfo]] | None
    _resolved_assignment: tuple[Backend, ModelAssignment] | None
    preference: str | None

    def __init__(
        self,
        backend: Backend,
        session_manager: SessionManager,
        selected: str | None = None,
        on_select: Callable[[str], None] | None = None,
        async_blocking_runner: Callable[..., Awaitable[Any]] | None = None,
    ) -> None:
        self._backend = backend
        self._session_manager = session_manager
        self.preference = selected
        self._selected = selected
        self._on_select = on_select
        self._async_blocking_runner = async_blocking_runner
        self._catalog = None
        self._resolved_assignment = None
        if self._selected is not None or backend.default_model is not None:
            self.synchronize_session()

    @property
    def selected(self) -> str | None:
        """Return the explicitly selected model.

        Returns:
            str | None: Explicit model identifier, or ``None`` when using the backend default.
        """
        return self._selected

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
        """Select a model and synchronize its active-session metadata.

        Args:
            model (str): Exact backend model identifier to select.

        Raises:
            BackendError: If context metadata cannot be retrieved from the backend.
            ModelSelectionError: If the backend changed before publishing the selection.
            OSError: If the configured durable preference writer fails.
        """
        backend = self._backend
        assignment = self.resolve_assignment(backend, model)
        self._require_selection_backend(backend)
        if self._on_select is not None:
            self._on_select(model)
        self._require_selection_backend(backend)
        self._selected = model
        self.preference = model
        self._refresh_model_context(backend, assignment)

    async def select_async(self, model: str) -> None:
        """Select a model and asynchronously refresh its active-session context metadata.

        Args:
            model (str): Exact backend model identifier to select.

        Raises:
            BackendError: If context metadata cannot be retrieved from the backend.
            OSError: If the configured durable preference writer fails.
            asyncio.CancelledError: If lookup or preference publication is cancelled.
            ModelSelectionError: If the backend changed before the selection could be applied.
        """
        backend = self._backend
        assignment = await self.resolve_assignment_async(backend, model)
        self._require_selection_backend(backend)
        cancellation = await self._persist_selection_async(model)
        if cancellation is not None and backend is not self._backend:
            raise cancellation
        self._require_selection_backend(backend)
        self._selected = model
        self.preference = model
        if cancellation is not None:
            raise cancellation
        self._refresh_model_context(backend, assignment)

    def _require_selection_backend(self, backend: Backend) -> None:
        """Stop a model publication when its backend has been replaced."""
        if self._backend is not backend:
            raise ModelSelectionError("The backend changed while preparing the model selection.")

    async def _persist_selection_async(self, model: str) -> asyncio.CancelledError | None:
        """Run the synchronous durable preference writer off-loop and settle cancellation."""
        if self._on_select is None:
            return None
        pending = asyncio.ensure_future(
            self._async_blocking_runner(self._on_select, model)
            if self._async_blocking_runner is not None
            else run_in_worker_async(self._on_select, model),
        )
        try:
            await asyncio.shield(pending)
        except asyncio.CancelledError as cancellation:
            failure = None
            while not pending.done():
                try:
                    await asyncio.shield(pending)
                except asyncio.CancelledError:
                    continue
                except BaseException as error:  # noqa: BLE001  # settle the owned worker
                    failure = error
                    break
            if pending.cancelled():
                failure = asyncio.CancelledError()
            elif failure is None:
                failure = pending.exception()
            if failure is not None:
                cancellation.add_note(
                    f"Model preference writer also stopped with {type(failure).__name__}.",
                )
                raise
            return cancellation
        return None

    def restore(self, model: str | None) -> None:
        """Restore a session model and synchronize its available metadata.

        Args:
            model (str | None): Session model to restore, or ``None`` to use the backend default.
        """
        self._selected = model
        if model is not None or self._backend.default_model is not None:
            self.synchronize_session()
        else:
            self._session_manager.refresh_model_context(self._backend.route, None)

    async def restore_async(self, model: str | None) -> None:
        """Restore a session model and resolve its metadata through async backend calls.

        Args:
            model (str | None): Session model to restore, or ``None`` to use the backend default.

        Raises:
            BackendError: If the backend cannot retrieve model context metadata.
            asyncio.CancelledError: If the backend metadata request is cancelled.
        """
        self._selected = model
        if model is not None or self._backend.default_model is not None:
            await self.synchronize_session_async()
        else:
            self._session_manager.refresh_model_context(self._backend.route, None)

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

    def select_fallback(self, interaction: Interaction) -> bool:
        """Let the user replace a model rejected by the backend.

        Args:
            interaction (Interaction): Service used to show recovery choices and receive input.

        Returns:
            bool: ``True`` when a replacement model was selected, otherwise ``False``.

        Raises:
            BackendError: If selecting the replacement cannot retrieve its context metadata.
            OSError: If the configured durable preference writer fails.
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
            BackendError: If the backend cannot retrieve the replacement model's context metadata.
            OSError: If persisting the replacement model preference fails.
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
        interaction.info(f"Using model: {selection}")
        return True
