"""Expose active model selection through user commands."""

import logging
from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Annotated

from pydantic import BaseModel, Field, create_model

from ..backend import BackendError
from ..commands import CommandArgumentError, CommandContext, CommandRegistration
from ..completion import CommandCompletion, CompletionProviderRegistration, CompletionValue
from ..errors import Problem, log_problem
from ..models import ModelInfo, ReasoningEffort
from .selection import ModelSelection, ModelSelectionError

_LOGGER = logging.getLogger(__name__)
DEFAULT_REASONING_OPTION = "default"
type ModelEffortSetter = Callable[
    [CommandContext, str, str, Callable[[], Awaitable[None]]],
    Awaitable[None],
]


def reasoning_choices(efforts: tuple[ReasoningEffort, ...] | None) -> tuple[CompletionValue, ...]:
    """Provide display and completion values for one model's effort options.

    Args:
        efforts (tuple[ReasoningEffort, ...] | None): Advertised levels, or None when unknown.

    Returns:
        tuple[CompletionValue, ...]: Provider default followed by the advertised levels.
    """
    values = (
        DEFAULT_REASONING_OPTION,
        *(effort for effort in efforts or () if effort != DEFAULT_REASONING_OPTION),
    )
    return tuple(
        CompletionValue(
            value,
            display="Provider default" if value == DEFAULT_REASONING_OPTION else value,
            sort_order=index,
        )
        for index, value in enumerate(values)
    )


def reasoning_completion(
    selection: ModelSelection,
    name: str | None = None,
) -> tuple[CompletionValue, ...]:
    """Complete known reasoning options for a model.

    Args:
        selection (ModelSelection): Active conversation model selection.
        name (str | None): Exact model identifier, or None for the active model.

    Returns:
        tuple[CompletionValue, ...]: Provider default and any successfully discovered efforts.
    """
    try:
        efforts = selection.reasoning_model(name).reasoning_efforts
    except BackendError, ModelSelectionError:
        efforts = None
    return reasoning_choices(efforts)


class ModelCommands:
    """Expose one model selection through interactive commands.

    Args:
        model_selection (ModelSelection): Active conversation model selection to inspect or change.
        on_select (Callable[[], None] | None): Notify the request owner of an explicit selection.
        set_effort (ModelEffortSetter | None): Validate and apply a model and effort together
            through the runtime session settings.
        reasoning_effort (Callable[[], ReasoningEffort | None] | None): Read the current
            reasoning setting, which defaults to the provider default when omitted.
    """

    _model_selection: ModelSelection
    _on_select: Callable[[], None] | None
    _set_effort: ModelEffortSetter | None
    _reasoning_effort: Callable[[], ReasoningEffort | None] | None

    def __init__(
        self,
        model_selection: ModelSelection,
        on_select: Callable[[], None] | None = None,
        set_effort: ModelEffortSetter | None = None,
        *,
        reasoning_effort: Callable[[], ReasoningEffort | None] | None = None,
    ) -> None:
        self._model_selection = model_selection
        self._on_select = on_select
        self._set_effort = set_effort
        self._reasoning_effort = reasoning_effort

    def get_commands(self) -> tuple[CommandRegistration, ...]:
        """Return model discovery and selection command registrations.

        Returns:
            tuple[CommandRegistration, ...]: Model discovery and selection commands.
        """
        return (
            CommandRegistration(self.check_async, name="check"),
            CommandRegistration(self.models_async, name="models"),
            CommandRegistration(
                self.model_async,
                name="model",
                completion=CommandCompletion(
                    provider="models",
                    next=(
                        CommandCompletion(schema_provider=self._effort_arguments)
                        if self._set_effort is not None
                        else None
                    ),
                ),
            ),
        )

    def get_completion_providers(self) -> tuple[CompletionProviderRegistration, ...]:
        """Return dynamic model completion sources.

        Returns:
            tuple[CompletionProviderRegistration, ...]: Named model completion source.
        """
        return (CompletionProviderRegistration("models", self._model_values),)

    def _model_values(self) -> tuple[CompletionValue, ...]:
        """Return models currently available from the backend."""
        return tuple(
            CompletionValue(
                model.id,
                f"{model.context_window:,} tokens"
                if model.context_window is not None
                else "Not reported",
            )
            for model in self._available()
        )

    def _effort_arguments(self, tokens: tuple[str, ...]) -> type[BaseModel]:
        """Complete the effort field using the model already entered on the command line."""
        name = tokens[0].removeprefix("name=")
        completion = CommandCompletion(
            values=reasoning_completion(self._model_selection, name),
            limit_results=False,
        )
        return create_model(
            "ModelEffortArguments",
            effort=(Annotated[str | None, completion], None),
        )

    async def check_async(self, context: CommandContext) -> None:
        """Check backend reachability and the effective model's availability.

        Args:
            context (CommandContext): Interaction used to report status and select a fallback.

        Returns:
            None: After reporting backend and selected-model status.
        """
        try:
            models = await self._model_selection.available_async()
        except BackendError as error:
            self._log_unavailable(error)
            context.interaction.warning("The backend is not reachable.")
            return
        try:
            model = self._model_selection.effective
        except ModelSelectionError:
            context.interaction.warning("Backend is available, but no model is selected.")
            await self._select_fallback_async(context)
            return
        if model in {available_model.id for available_model in models}:
            context.interaction.info(f"Backend is available. Model '{model}' is available.")
            return
        context.interaction.warning(f"Backend is available, but model '{model}' is not available.")
        await self._select_fallback_async(context)

    async def models_async(self, context: CommandContext) -> None:
        """List all models available from the backend.

        Args:
            context (CommandContext): Interaction used to display the model catalog.

        Returns:
            None: After displaying the available models or reporting an empty catalog.
        """
        try:
            models = await self._model_selection.available_async()
        except BackendError as error:
            self._report_unavailable(context, error)
            return
        if not models:
            context.interaction.info("No models available.")
            return
        context.interaction.table(
            [
                SimpleNamespace(
                    id=model.id,
                    context_window=(
                        f"{model.context_window:,} tokens"
                        if model.context_window is not None
                        else "Not reported"
                    ),
                    reasoning_efforts=(
                        "Not reported"
                        if model.reasoning_efforts is None
                        else ", ".join(model.reasoning_efforts) or "Provider default"
                    ),
                )
                for model in models
            ],
            title="Available models:",
            columns=("id", "context_window", "reasoning_efforts"),
        )

    async def model_async(
        self,
        context: CommandContext,
        name: Annotated[
            str | None,
            Field(description="Exact backend model ID, or omit it to show the selection."),
        ] = None,
        effort: Annotated[
            str | None,
            Field(description="Advertised reasoning effort or default for the selected model."),
        ] = None,
    ) -> None:
        """Show the current model and reasoning setting or update the selection.

        Args:
            context (CommandContext): Interaction used to display model selection status.
            name (str | None): Exact backend model ID, or ``None`` to show the selection.
            effort (str | None): An advertised effort, default, or None to keep the current setting.

        Raises:
            CommandArgumentError: If an effort is invalid, or the session cannot set it.
        """
        if name is None:
            if effort is not None:
                raise CommandArgumentError(
                    "Supply a model name when setting its effort.",
                )
            try:
                model = self._model_selection.effective
            except ModelSelectionError:
                model = "Not selected"
            else:
                if self._model_selection.selected is None:
                    model += " (backend default)"
            setting = self._reasoning_effort() if self._reasoning_effort is not None else None
            context.interaction.info(f"Model: {model} · Reasoning: {setting or 'default'}")
            return
        backend = self._model_selection.backend
        try:
            available = await self._model_selection.available_async()
        except BackendError as error:
            self._report_unavailable(context, error)
            return
        if self._model_selection.backend is not backend:
            raise CommandArgumentError("The backend changed. Choose the model again.")
        if name not in {model.id for model in available}:
            context.interaction.warning(f"Model '{name}' is not available.")
            return

        async def select_async() -> None:
            """Select the requested model and allow the next request to use its route."""
            await self._model_selection.select_async(name)
            if self._on_select is not None:
                self._on_select()

        try:
            if effort is None:
                await select_async()
            elif self._set_effort is None:
                raise CommandArgumentError("Reasoning settings are unavailable.")
            else:
                await self._set_effort(context, name, effort, select_async)
        except (BackendError, OSError) as error:
            self._report_selection_failure(context, error)
            return
        except ModelSelectionError as error:
            raise CommandArgumentError(str(error)) from error
        context.interaction.info(f"Using model: {name}")

    def _available(self) -> list[ModelInfo]:
        """Return models currently available from the backend."""
        return self._model_selection.available()

    async def _select_fallback_async(self, context: CommandContext) -> None:
        """Select a replacement model and report expected persistence failures."""
        try:
            selected = await self._model_selection.select_fallback_async(context.interaction)
        except (BackendError, OSError) as error:
            self._report_selection_failure(context, error)
        else:
            if selected and self._on_select is not None:
                self._on_select()

    @classmethod
    def _report_selection_failure(
        cls,
        context: CommandContext,
        error: BackendError | OSError,
    ) -> None:
        """Present model lookup or preference persistence failures without stopping the app."""
        if isinstance(error, BackendError):
            cls._report_unavailable(context, error)
            return
        problem = Problem.from_exception(
            error,
            code="model_selection.preference_save_failed",
            title="Model preference could not be saved",
            detail=(
                "The model preference could not be saved. Check configuration access and try again."
            ),
            operation="select_model",
        )
        log_problem(_LOGGER, problem, error)
        context.interaction.report(problem)

    @staticmethod
    def _report_unavailable(context: CommandContext, error: BackendError) -> None:
        """Report a model-catalog failure without exposing provider error text."""
        problem = Problem.from_exception(
            error,
            code="backend.unavailable",
            title="Backend unavailable",
            detail="The backend is not reachable.",
            severity="warning" if error.recoverable else "error",
            retryable=error.recoverable,
            operation="list_models",
        )
        log_problem(_LOGGER, problem, error)
        if error.recoverable:
            context.interaction.warning(problem.detail)
        else:
            context.interaction.report(problem)

    @staticmethod
    def _log_unavailable(error: BackendError) -> None:
        """Record a sanitized model-catalog failure."""
        problem = Problem.from_exception(
            error,
            code="backend.unavailable",
            title="Backend unavailable",
            detail="The backend is not reachable.",
            severity="warning" if error.recoverable else "error",
            retryable=error.recoverable,
            operation="list_models",
        )
        log_problem(_LOGGER, problem, error)
