"""Expose application configuration through interactive commands."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import AbstractContextManager, asynccontextmanager, nullcontext
from dataclasses import replace
from functools import partial
from threading import Lock
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, Field, ValidationError

from ..backend import BackendError
from ..commands import CommandArgumentError, CommandContext, CommandRegistration
from ..completion import (
    CommandCompletion,
    CompletionProviderRegistration,
    CompletionValue,
    SchemaCompletionProviderRegistration,
)
from ..errors import Problem, ProblemException, log_problem, safe_error_detail
from ..interaction import prompt_recovery_async, require_async_interaction
from ..model_selection import (
    DEFAULT_REASONING_OPTION,
    ModelSelectionError,
    reasoning_choices,
    reasoning_completion,
)
from ..models import CommandCapability
from .manager import _CONFIGURATION_ERROR_POLICY, ApplicationSettings, ConfigurationManager

if TYPE_CHECKING:
    from ..model_selection import ModelSelection

_CONFIG_LOCK_POLL_SECONDS = 0.01
_REASONING_SETTING = "app.reasoning_effort"
_LOGGER = logging.getLogger(__name__)
_YOLO_ACTIVATION_WARNING = (
    "Enabling YOLO: eligible requests will proceed without confirmation. "
    "The agent can request private data, change or delete files, "
    "use networks, and run commands directly on the host. "
    "Host execution can alter or bypass the sandbox. "
    "Hard policy denies and unavailable enforcement still apply."
)


class ConfigurationReloadFailure(Exception):
    """Carry a configuration read or validation failure to its recovery boundary.

    Args:
        error (OSError | ValueError): Original configuration loading error.
    """

    error: OSError | ValueError

    def __init__(self, error: OSError | ValueError) -> None:
        self.error = error
        super().__init__(type(error).__name__)


class ConfigurationGetArguments(BaseModel):
    """Describe the setting and source accepted by configuration get.

    Args:
        path (str | None): Public configuration path, or all values in an explicit scope.
        scope (Literal["session", "user", "workspace"] | None): Scope to inspect, or ``None`` for
            the effective value.
    """

    path: Annotated[
        str | None,
        Field(description="Setting to display, or omit to list a selected scope."),
        CommandCompletion(provider="configuration_read_entries"),
    ] = None
    scope: Annotated[
        Literal["session", "user", "workspace"] | None,
        Field(description="Scope to inspect, or omit to display the effective value."),
    ] = None


class ConfigurationSetArguments(BaseModel):
    """Describe arguments accepted by configuration set.

    Args:
        path (str): Public configuration path to update.
        value (str): New setting value.
        scope (Literal["session", "user", "workspace"] | None): Override scope, or ``None`` to
            choose interactively.
    """

    path: Annotated[
        str,
        Field(description="Public configuration path to update."),
        CommandCompletion(provider="configuration_public_entries"),
    ]
    value: Annotated[str, Field(description="New setting value.")]
    scope: Annotated[
        Literal["session", "user", "workspace"] | None,
        Field(description="Override scope, or omit it to choose interactively."),
    ] = None


class ConfigurationSecretArguments(BaseModel):
    """Describe arguments accepted by configuration secret.

    Args:
        path (str): Secret configuration path to update.
        scope (Literal["session", "user", "workspace"] | None): Override scope, or ``None`` to
            choose interactively.
    """

    path: Annotated[
        str,
        Field(description="Secret configuration path to update."),
        CommandCompletion(provider="configuration_secret_entries"),
    ]
    scope: Annotated[
        Literal["session", "user", "workspace"] | None,
        Field(description="Override scope, or omit it to choose interactively."),
    ] = None


class ConfigurationResetArguments(BaseModel):
    """Describe arguments accepted by configuration reset.

    Args:
        path (str | None): Configuration path, or ``None`` to reset every entry.
        scope (Literal["session", "user", "workspace"] | None): Override scope, or ``None`` to
            choose interactively.
    """

    path: Annotated[
        str | None,
        Field(description="Configuration path, or omit to reset every entry."),
        CommandCompletion(provider="configuration_all_entries"),
    ] = None
    scope: Annotated[
        Literal["session", "user", "workspace"] | None,
        Field(description="Override scope, or omit it to choose interactively."),
    ] = None


class ConfigurationCommands:
    """Expose one configuration manager through interactive commands.

    Args:
        configuration (ConfigurationManager): Configuration owner for the active application.
        apply (Callable[[str, ApplicationSettings], str]): Applies a validated effective setting
            snapshot and returns its user-facing effect status.
        apply_many (Callable[[tuple[str, ...], ApplicationSettings], Mapping[str, str]] | None):
            Applies multiple changed settings as one reload operation. Defaults to applying each
            setting separately.
        apply_async (Callable[[str, ApplicationSettings], Awaitable[str]] | None): Applies a
            validated setting through native asynchronous services when provided. Defaults to
            the synchronous callback.
        apply_many_async (Callable[[tuple[str, ...], ApplicationSettings], Awaitable[
            Mapping[str, str]]] | None): Applies multiple changed settings through native async
            services when provided. Defaults to applying settings individually.
        validate_yolo (Callable[[], None] | None): Validate managed authority before activation.
        yolo_active (Callable[[], bool] | None): Return the active managed-adjusted mode.
        yolo_gate (Callable[[], AbstractContextManager[Callable[[], None]]] | None): Withhold
            newly granted automatic decisions and provide a policy-aware rollback operation.
        pending (Callable[[str], str | None] | None): Report a pending configuration effect.
        model_selection (ModelSelection | None): Resolve reasoning options for the current model.
    """

    _pending: Callable[[str], str | None] | None
    _configuration: ConfigurationManager
    _model_selection: ModelSelection | None
    _mutation_lock: Lock
    _apply: Callable[[str, ApplicationSettings], str]
    _apply_many: Callable[[tuple[str, ...], ApplicationSettings], Mapping[str, str]] | None
    _apply_async: Callable[[str, ApplicationSettings], Awaitable[str]] | None
    _validate_yolo: Callable[[], None] | None
    _yolo_active: Callable[[], bool] | None
    _yolo_gate: Callable[[], AbstractContextManager[Callable[[], None]]] | None
    _apply_many_async: (
        Callable[[tuple[str, ...], ApplicationSettings], Awaitable[Mapping[str, str]]] | None
    )

    def __init__(
        self,
        configuration: ConfigurationManager,
        apply: Callable[[str, ApplicationSettings], str],
        apply_many: Callable[[tuple[str, ...], ApplicationSettings], Mapping[str, str]]
        | None = None,
        *,
        apply_async: Callable[[str, ApplicationSettings], Awaitable[str]] | None = None,
        apply_many_async: (
            Callable[[tuple[str, ...], ApplicationSettings], Awaitable[Mapping[str, str]]] | None
        ) = None,
        validate_yolo: Callable[[], None] | None = None,
        yolo_active: Callable[[], bool] | None = None,
        yolo_gate: Callable[[], AbstractContextManager[Callable[[], None]]] | None = None,
        pending: Callable[[str], str | None] | None = None,
        model_selection: ModelSelection | None = None,
    ) -> None:
        self._configuration = configuration
        self._model_selection = model_selection
        self._mutation_lock = Lock()
        self._apply = apply
        self._apply_many = apply_many
        self._apply_async = apply_async
        self._apply_many_async = apply_many_async
        self._validate_yolo = validate_yolo
        self._yolo_active = yolo_active
        self._yolo_gate = yolo_gate
        self._pending = pending

    def get_commands(self) -> tuple[CommandRegistration, ...]:
        """Return configuration and model reasoning command registrations.

        Returns:
            tuple[CommandRegistration, ...]: Configuration commands available to this runtime.
        """
        commands = (
            CommandRegistration(
                self.config_async,
                name="config",
                capabilities=frozenset(
                    {CommandCapability.CONTEXT_READ, CommandCapability.CONTEXT_UPDATE},
                ),
                completion=CommandCompletion(
                    values=(
                        CompletionValue(
                            "get",
                            "Display a setting or a selected configuration layer.",
                            required_capabilities=frozenset({CommandCapability.CONTEXT_READ}),
                        ),
                        CompletionValue(
                            "set",
                            "Update a setting for subsequent runtime operations.",
                            required_capabilities=frozenset({CommandCapability.CONTEXT_UPDATE}),
                        ),
                        CompletionValue(
                            "secret",
                            "Update one secret configuration entry.",
                            required_capabilities=frozenset({CommandCapability.SESSION_IDLE}),
                        ),
                        CompletionValue(
                            "reset",
                            "Reset one entry or every entry.",
                            required_capabilities=frozenset({CommandCapability.SESSION_IDLE}),
                        ),
                        CompletionValue(
                            "reload",
                            "Reload configuration files from disk.",
                            required_capabilities=frozenset({CommandCapability.SESSION_IDLE}),
                        ),
                    ),
                    children={
                        "get": CommandCompletion(schema_provider="configuration_arguments"),
                        "set": CommandCompletion(schema_provider="configuration_arguments"),
                        "secret": CommandCompletion(schema_provider="configuration_arguments"),
                        "reset": CommandCompletion(schema_provider="configuration_arguments"),
                        "reload": CommandCompletion(schema_provider="configuration_arguments"),
                    },
                ),
            ),
        )
        selection = self._model_selection
        if selection is None:
            return commands
        completion = CommandCompletion(
            provider=partial(reasoning_completion, selection),
            limit_results=False,
        )
        return (
            *commands,
            *(
                CommandRegistration(self.reasoning_async, name=name, completion=completion)
                for name in ("reasoning", "effort", "thinking")
            ),
        )

    async def reasoning_async(
        self,
        context: CommandContext,
        level: Annotated[
            str | None,
            Field(description="Supported reasoning effort or default. Omit to show the setting."),
        ] = None,
    ) -> None:
        """Show or change the reasoning effort for subsequent requests.

        Args:
            context (CommandContext): Interaction and capability snapshot for this invocation.
            level (str | None): An advertised effort, default, or None to show the current setting.

        Raises:
            CommandArgumentError: If the effort is unavailable or the active model changed.
            ProblemException: If effort discovery fails.
            asyncio.CancelledError: If capability discovery or the settings update is cancelled.
        """
        if level is None:
            configured = self._configuration.effective.app.reasoning_effort
            context.interaction.info(f"Reasoning: {configured or 'Provider default'}")
            return
        await self.apply_reasoning_async(context, level)

    async def apply_reasoning_async(
        self,
        context: CommandContext,
        level: str,
        *,
        model_name: str | None = None,
        select: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        """Validate and apply a reasoning setting, optionally selecting its model first.

        Args:
            context (CommandContext): Command invocation and output.
            level (str): An advertised effort or the provider default option.
            model_name (str | None): Target model, or None to use the current selection.
            select (Callable[[], Awaitable[None]] | None): Commit the target model selection
                after effort validation and before publishing the effort override.

        Raises:
            CommandArgumentError: If the effort is unavailable or the active model changed.
            ProblemException: If effort discovery fails.
            BackendError: If model selection fails while synchronizing metadata.
            OSError: If model selection fails while persisting its preference.
            asyncio.CancelledError: If discovery is cancelled or after an admitted change settles.
        """
        selection = self._model_selection
        if selection is None:
            raise CommandArgumentError("Reasoning selection is unavailable.")
        model = None
        backend = selection.backend
        if level != DEFAULT_REASONING_OPTION:
            try:
                model = await selection.reasoning_model_async(model_name)
            except (BackendError, ModelSelectionError) as error:
                backend_error = isinstance(error, BackendError)
                raise ProblemException(
                    Problem.from_exception(
                        error,
                        code="reasoning.discovery_failed",
                        title="Could not discover reasoning options",
                        detail=(
                            "The backend could not provide model metadata. "
                            "Retry discovery or use Provider default."
                            if backend_error
                            else str(error)
                        ),
                        retryable=backend_error and error.recoverable,
                        operation="discover_reasoning",
                    ),
                ) from error
        model_id, efforts = (
            (model.id, model.reasoning_efforts) if model is not None else (None, None)
        )
        choices = {choice.value: choice.display for choice in reasoning_choices(efforts)}
        if level not in choices:
            raise CommandArgumentError(
                "Choose an effort advertised for this model or use default.",
            )

        async def commit_async() -> None:
            """Set the model and effort without leaving a cancelled command half-applied."""
            if select is not None:
                if selection.backend is not backend:
                    raise CommandArgumentError(
                        "The backend changed. Choose the model and effort again.",
                    )
                await select()
            if level != DEFAULT_REASONING_OPTION:
                try:
                    same_model = selection.backend is backend and selection.effective == model_id
                except ModelSelectionError:
                    same_model = False
                if not same_model:
                    raise CommandArgumentError(
                        "The active model changed. Choose its reasoning effort again.",
                    )
            await self._set_session_async(
                context,
                _REASONING_SETTING,
                None if level == DEFAULT_REASONING_OPTION else level,
            )

        async with self._mutation_async():
            await self._apply_effect_settled_async(commit_async)
        context.interaction.info(f"Reasoning: {choices[level]}")

    def get_completion_providers(
        self,
    ) -> tuple[CompletionProviderRegistration | SchemaCompletionProviderRegistration, ...]:
        """Return dynamic configuration values and action-specific argument schemas.

        Returns:
            tuple[CompletionProviderRegistration | SchemaCompletionProviderRegistration, ...]:
                Current setting paths and configuration argument schemas.
        """
        return (
            CompletionProviderRegistration(
                "configuration_public_entries",
                self._public_entry_values,
            ),
            CompletionProviderRegistration("configuration_read_entries", self._read_entry_values),
            CompletionProviderRegistration("configuration_all_entries", self._all_entry_values),
            CompletionProviderRegistration(
                "configuration_secret_entries",
                self._secret_entry_values,
            ),
            SchemaCompletionProviderRegistration(
                "configuration_arguments",
                self._configuration_arguments,
            ),
        )

    @staticmethod
    def _configuration_arguments(tokens: tuple[str, ...]) -> type[BaseModel] | None:
        """Return the argument schema for the selected configuration operation."""
        return {
            ("get",): ConfigurationGetArguments,
            ("set",): ConfigurationSetArguments,
            ("secret",): ConfigurationSecretArguments,
            ("reset",): ConfigurationResetArguments,
        }.get(tokens)

    def _public_entry_values(self) -> tuple[CompletionValue, ...]:
        """Return paths that are safe to update in the current execution context."""
        return tuple(
            CompletionValue(
                entry.path,
                entry.description,
                required_capabilities=entry.required_capabilities,
            )
            for entry in self._configuration.entries
            if not entry.secret
        )

    def _read_entry_values(self) -> tuple[CompletionValue, ...]:
        """Return non-secret configuration paths available for inspection during a run."""
        return tuple(
            CompletionValue(
                entry.path,
                entry.description,
                required_capabilities=frozenset({CommandCapability.CONTEXT_READ}),
            )
            for entry in self._configuration.entries
            if not entry.secret
        )

    def _all_entry_values(self) -> tuple[CompletionValue, ...]:
        """Return dynamically current configuration paths for reset completion."""
        return tuple(
            CompletionValue(
                entry.path,
                entry.description,
                required_capabilities=frozenset({CommandCapability.SESSION_IDLE}),
            )
            for entry in self._configuration.entries
        )

    def _secret_entry_values(self) -> tuple[CompletionValue, ...]:
        """Return dynamically current secret configuration paths for completion."""
        return tuple(
            CompletionValue(
                entry.path,
                entry.description,
                required_capabilities=frozenset({CommandCapability.SESSION_IDLE}),
            )
            for entry in self._configuration.entries
            if entry.secret
        )

    async def config_async(
        self,
        context: CommandContext,
        action: Annotated[
            Literal["get", "set", "secret", "reset", "reload"] | None,
            Field(description="Operation to perform, or omit to display all settings."),
        ] = None,
        path: Annotated[
            str | None,
            Field(description="Setting path such as app.temperature."),
        ] = None,
        value: Annotated[
            str | None,
            Field(description="New value for set, or positional scope for get."),
        ] = None,
        scope: Annotated[
            Literal["session", "user", "workspace"] | None,
            Field(description="Scope to inspect or update. app.yolo edits default to session."),
        ] = None,
    ) -> None:
        """Show, update, reset, or reload configuration. Enabling app.yolo skips eligible
        confirmation prompts: the agent can access private data, change or delete files,
        use networks, and run host commands that can alter or bypass the sandbox.

        Args:
            context (CommandContext): Interaction and capability snapshot for this invocation.
            action (Literal["get", "set", "secret", "reset", "reload"] | None): Configuration
                operation, or ``None`` to show every setting.
            path (str | None): Setting path such as ``app.temperature``.
            value (str | None): New setting value for set or positional scope for get.
            scope (Literal["session", "user", "workspace"] | None): Scope to inspect or modify.
                Reads default to effective settings. Unscoped edits prompt for a scope, with YOLO
                and direct host execution edits defaulting to session.

        Returns:
            None: After displaying or applying the requested configuration operation.

        Raises:
            CommandArgumentError: If the operation is unavailable or its arguments are invalid.
            ValidationError: If a positional scope is invalid.
            ProblemException: If an interactive prompt requires unavailable asynchronous input.
            asyncio.CancelledError: If asynchronous prompt input is cancelled.
        """
        if CommandCapability.RUN_ACTIVE in (context.capabilities or frozenset()):
            if action in {"secret", "reset", "reload"}:
                raise CommandArgumentError(
                    f"'/config {action}' cannot run while the agent is working because it may "
                    "prompt or replace active runtime settings. Wait for the run to pause.",
                )
            if action == "set" and path is not None and context.capabilities is not None:
                entry = next(
                    (item for item in self._configuration.entries if item.path == path),
                    None,
                )
                if entry is not None and not entry.required_capabilities <= context.capabilities:
                    raise CommandArgumentError(
                        f"Configuration field '{path}' cannot be changed while the agent is "
                        "working; its owner requires an idle session.",
                    )
        if action is None:
            self._show(context, None, scope)
            return
        if action == "get":
            if value is not None:
                if scope is not None:
                    raise CommandArgumentError("Supply the get scope only once.")
                scope = ConfigurationGetArguments.model_validate({"scope": value}).scope
            if path is None and scope is None:
                raise CommandArgumentError("The get operation requires a setting path.")
            self._show(context, path, scope)
            return
        if action == "reload":
            if path is not None or value is not None or scope is not None:
                raise CommandArgumentError("The reload operation does not accept arguments.")
            await self._reload_async(context)
            return
        if action == "secret":
            await self._set_secret_async(context, path, value, scope)
            return
        if action == "reset" and path is None:
            selected_scope = await self._select_scope_async(context, scope)
            if selected_scope is not None and await self._confirm_reset_async(
                context,
                path=None,
                scope=selected_scope,
                explicit_scope=scope is not None,
            ):
                async with self._mutation_async():
                    await self._reset_all_async(context, selected_scope)
            return
        if action == "reset":
            selected_scope = await self._select_scope_async(
                context,
                "session"
                if path in {"app.yolo", "app.allow_direct_host_execution"} and scope is None
                else scope,
            )
            if selected_scope is not None and await self._confirm_reset_async(
                context,
                path=path,
                scope=selected_scope,
                explicit_scope=scope is not None,
            ):
                async with self._mutation_async():
                    await self._reset_async(context, path, selected_scope)
            return
        if path is None:
            raise CommandArgumentError("The set operation requires a setting path.")
        if value is None:
            raise CommandArgumentError("The set operation requires a value.")
        selected_scope = await self._select_scope_async(
            context,
            "session"
            if path in {"app.yolo", "app.allow_direct_host_execution"} and scope is None
            else scope,
        )
        if selected_scope is not None:
            async with self._mutation_async():
                await self._set_async(context, path, value, selected_scope)

    @asynccontextmanager
    async def _mutation_async(self) -> AsyncGenerator[None]:
        """Serialize configuration publication and runtime application across dispatch modes."""
        while not self._mutation_lock.acquire(blocking=False):
            await asyncio.sleep(_CONFIG_LOCK_POLL_SECONDS)
        try:
            yield
        finally:
            self._mutation_lock.release()

    @staticmethod
    async def _select_scope_async(
        context: CommandContext,
        scope: Literal["session", "user", "workspace"] | None,
    ) -> Literal["session", "user", "workspace"] | None:
        """Return an explicit or letter-selected configuration scope.

        Args:
            context (CommandContext): Interaction used to select a scope.
            scope (Literal["session", "user", "workspace"] | None): Explicit scope, when supplied.

        Returns:
            Literal["session", "user", "workspace"] | None: Selected scope, or ``None`` when
                cancelled.

        Raises:
            ProblemException: If the interaction does not provide asynchronous input.
            asyncio.CancelledError: If asynchronous prompt input is cancelled.
        """
        if scope is not None:
            return scope
        selected = await require_async_interaction(
            context.interaction,
            "configuration scope selection",
        ).prompt_async(
            "Choose configuration scope:",
            choices={
                "user": "Save for current user",
                "workspace": "Save for current workspace",
                "session": "This session only",
                "cancel": "Cancel",
            },
            index={"user": "u", "workspace": "w", "session": "s", "cancel": "c"},
        )
        return selected if selected in {"session", "user", "workspace"} else None

    @staticmethod
    async def _confirm_reset_async(
        context: CommandContext,
        path: str | None,
        scope: Literal["session", "user", "workspace"],
        *,
        explicit_scope: bool,
    ) -> bool:
        """Confirm a reset when its scope was provided directly.

        The letter-based scope picker already acts as confirmation when the scope is
        omitted. An explicit scope needs a separate confirmation because it would
        otherwise make a destructive reset execute immediately.
        """
        if not explicit_scope:
            return True
        target = path if path is not None else "all configuration entries"
        return (
            await require_async_interaction(
                context.interaction,
                "configuration reset confirmation",
            ).confirm_async(f"Reset {target} for {scope}?", default=False)
            is True
        )

    async def _reset_all_async(
        self,
        context: CommandContext,
        scope: Literal["session", "user", "workspace"],
    ) -> None:
        """Reset every setting in one selected scope to its built-in default."""
        paths = tuple(entry.path for entry in self._configuration.entries)
        if scope == "session":
            settings = self._configuration.reset_all(scope=scope)
            applied = await self._apply_effect_settled_async(
                lambda: self._apply_paths_async(context, paths, settings),
            )
            statuses = set(applied.values())
        else:
            _, applied = await self._run_blocking_with_effect_async(
                context,
                self._configuration.reset_all,
                lambda settings: self._apply_paths_async(context, paths, settings),
                scope=scope,
            )
            statuses = set(applied.values())
        detail = ", ".join(sorted(statuses)) if statuses else "no overrides existed"
        context.interaction.info(f"Reset all configuration entries for {scope}: {detail}.")

    async def _reload_async(self, context: CommandContext) -> None:
        """Reload disk configuration and apply only effective changes."""
        while True:
            try:
                async with self._mutation_async():
                    previous = self._configuration.effective
                    _, statuses = await self._run_blocking_with_effect_async(
                        context,
                        self._load_reload,
                        lambda settings, prior=previous: self._apply_changes_async(
                            context,
                            prior,
                            settings,
                        ),
                    )
                break
            except ConfigurationReloadFailure as failure:
                error = failure.error
                problem = Problem(
                    code="configuration.reload_failed",
                    title="Configuration reload failed",
                    detail=safe_error_detail(
                        error,
                        ApplicationSettings,
                        **_CONFIGURATION_ERROR_POLICY,
                    ),
                    operation="config.reload",
                )
                log_problem(_LOGGER, problem, error)
                context.interaction.report(problem)
                candidate = self._configuration.recovery_candidate(error)
                choice = await prompt_recovery_async(
                    context.interaction,
                    "Configuration recovery:",
                    operation="configuration recovery",
                    continue_label="Keep the current configuration for this session",
                    reset_label=(
                        f"Archive {candidate.path} and reset it to defaults" if candidate else None
                    ),
                )
                if choice == "retry":
                    continue
                if choice == "reset" and candidate is not None:
                    try:
                        backup = self._configuration.reset_invalid_file(candidate)
                    except OSError as failure:
                        choice = await self._configuration.recover_reset_failure_async(
                            context.interaction,
                            failure,
                            "Keep the current configuration",
                        )
                        if choice == "retry":
                            continue
                    else:
                        context.interaction.info(f"Archived invalid configuration at {backup}.")
                        continue
                context.interaction.warning("Keeping the current configuration.")
                return
            except (OSError, ValueError) as error:
                raise CommandArgumentError(str(error)) from error
        paths = tuple(statuses)
        if not paths:
            context.interaction.info("Configuration reloaded: no effective changes.")
            return
        grouped = {}
        for path in paths:
            grouped.setdefault(statuses[path], []).append(path)
        detail = "; ".join(f"{status}: {', '.join(paths)}" for status, paths in grouped.items())
        context.interaction.info(f"Configuration reloaded: {detail}.")

    def _load_reload(self) -> ApplicationSettings:
        """Distinguish failed configuration loading from failed runtime application."""
        try:
            return self._configuration.reload()
        except (OSError, ValueError) as error:
            raise ConfigurationReloadFailure(error) from error

    async def _apply_changes_async(
        self,
        context: CommandContext,
        previous: ApplicationSettings,
        current: ApplicationSettings,
    ) -> Mapping[str, str]:
        """Apply only runtime settings whose effective values changed."""
        paths = self._changed_paths(previous, current)
        if not previous.app.yolo and current.app.yolo:
            context.interaction.warning(_YOLO_ACTIVATION_WARNING)
        return await self._apply_paths_async(context, paths, current)

    async def _apply_paths_async(
        self,
        context: CommandContext,
        paths: tuple[str, ...],
        settings: ApplicationSettings,
    ) -> Mapping[str, str]:
        """Apply one set of paths using the callback matching the dispatch owner."""
        if not paths:
            return {}
        if context.execution_mode == "async" and self._apply_many_async is not None:
            return await self._apply_many_async(paths, settings)
        if self._apply_many is not None and not (
            context.execution_mode == "async" and self._apply_async is not None
        ):
            return self._apply_many(paths, settings)
        return {path: await self._apply_setting_async(context, path, settings) for path in paths}

    async def _apply_setting_async(
        self,
        context: CommandContext,
        path: str,
        settings: ApplicationSettings,
    ) -> str:
        """Apply one setting through the callback selected for its dispatch owner."""
        if context.execution_mode == "async" and self._apply_async is not None:
            return await self._apply_async(path, settings)
        return self._apply(path, settings)

    async def _run_blocking_with_effect_async[Result, Effect](
        self,
        context: CommandContext,
        function: Callable[..., Result],
        apply: Callable[[Result], Awaitable[Effect]],
        *args: object,
        **kwargs: object,
    ) -> tuple[Result, Effect]:
        """Settle sync persistence before applying its result on the owner, even on cancellation."""
        pending = asyncio.create_task(context.run_blocking_async(function, *args, **kwargs))
        try:
            result = await asyncio.shield(pending)
        except asyncio.CancelledError as cancellation:
            while not pending.done():
                try:
                    await asyncio.shield(pending)
                except asyncio.CancelledError:
                    continue
                except BaseException:  # noqa: BLE001 - inspect the settled worker outcome below
                    break
            try:
                result = pending.result()
            except BaseException as error:
                cancellation.add_note(
                    f"Configuration persistence also stopped with {type(error).__name__}.",
                )
                raise cancellation from error
            await self._apply_effect_settled_async(lambda: apply(result), cancellation=cancellation)
        effect = await self._apply_effect_settled_async(lambda: apply(result))
        return result, effect

    async def _apply_effect_settled_async[Effect](
        self,
        apply: Callable[[], Awaitable[Effect]],
        *,
        cancellation: asyncio.CancelledError | None = None,
    ) -> Effect:
        """Apply owner state and settle it before propagating caller cancellation."""
        pending = asyncio.create_task(apply())
        while not pending.done():
            try:
                await asyncio.wait({pending})
            except asyncio.CancelledError as error:
                cancellation = cancellation or error
        try:
            effect = pending.result()
        except BaseException as error:
            if cancellation is not None:
                cancellation.add_note(
                    f"Configuration application also stopped with {type(error).__name__}.",
                )
                raise cancellation from error
            raise
        if cancellation is not None:
            raise cancellation
        return effect

    @staticmethod
    def _changed_paths(
        previous: ApplicationSettings,
        current: ApplicationSettings,
    ) -> tuple[str, ...]:
        """Return effective paths whose values differ between two snapshots."""
        paths = []
        for section_name, section in ApplicationSettings.model_fields.items():
            if section_name == "config_version":
                continue
            for field_name in section.annotation.model_fields:
                if getattr(getattr(previous, section_name), field_name) != getattr(
                    getattr(current, section_name),
                    field_name,
                ):
                    paths.append(f"{section_name}.{field_name}")
        return tuple(paths)

    def _show(
        self,
        context: CommandContext,
        path: str | None,
        scope: Literal["session", "user", "workspace"] | None,
    ) -> None:
        """Display scoped or effective settings without showing secret fields."""
        all_entries = self._configuration.entries
        entries = tuple(entry for entry in all_entries if not entry.secret)
        if path is not None:
            entry = next((entry for entry in all_entries if entry.path == path), None)
            if entry is None:
                raise CommandArgumentError(f"Unknown configuration field '{path}'.")
            if entry.secret:
                raise CommandArgumentError(
                    "Secret fields are not displayed with 'get'. Use 'secret' to update them.",
                )
            entries = (entry,)
        scoped = self._configuration.scoped_values(scope) if scope is not None else None
        if scoped is not None and path is None:
            entries = tuple(entry for entry in entries if entry.path in scoped)
            if not entries:
                context.interaction.info(f"No public settings in {scope} scope.")
                return
        requested = self._configuration.effective.app.yolo
        active = requested
        if scoped is None and (path is None or path == "app.yolo"):
            active = self._yolo_active() if self._yolo_active is not None else requested
        displayed_entries = []
        for entry in entries:
            if scoped is not None and entry.path not in scoped:
                displayed_entries.append(replace(entry, value="Not set", source="—"))
                continue
            value = entry.value if scoped is None else scoped[entry.path]
            if scoped is None and entry.path == "app.yolo":
                if requested and not active:
                    value = "No (blocked by administrator policy)"
                else:
                    value = "Yes" if active else "No"
            elif isinstance(value, bool):
                value = "Yes" if value else "No"
            elif isinstance(value, str):
                value = repr(value)
            elif value is None:
                value = "None"
            status = (
                self._pending(entry.path) if scoped is None and self._pending is not None else None
            )
            if status is not None:
                value = f"{value} ({status})"
            displayed_entries.append(replace(entry, value=value, source=scope or entry.source))
        entries = tuple(displayed_entries)
        context.interaction.table(
            entries,
            title=f"{scope.title()} configuration:" if scope else "Application configuration:",
            columns=("path", "value", "source", "description"),
        )

    async def _set_async(
        self,
        context: CommandContext,
        path: str,
        value: str,
        scope: str,
        *,
        allow_secret: bool = False,
    ) -> None:
        """Validate, store, and apply one setting."""
        if path == "app.allow_direct_host_execution" and value.strip().lower() == "true":
            context.interaction.warning(
                "Host commands run unrestricted. With YOLO enabled, eligible host requests "
                "run without a prompt; sandbox resource denials do not apply.",
            )
        if self._is_secret(path) and not allow_secret:
            raise CommandArgumentError(
                "Use the secret operation to update secret configuration fields.",
            )
        if path == "app.yolo":
            if scope == "workspace":
                raise CommandArgumentError("app.yolo supports session and user scopes only.")
            if value.strip().lower() == "true":
                if self._validate_yolo is not None:
                    try:
                        await context.run_blocking_async(self._validate_yolo)
                    except ValueError as error:
                        raise CommandArgumentError(str(error)) from error
                context.interaction.warning(_YOLO_ACTIVATION_WARNING)
        try:
            if path == "app.yolo" and value.strip().lower() == "true":
                was_active = (
                    self._yolo_active()
                    if self._yolo_active is not None
                    else self._configuration.effective.app.yolo
                )
                with (
                    self._yolo_gate()
                    if self._yolo_gate is not None
                    else nullcontext(None) as rollback
                ):
                    status = await self._apply_effect_settled_async(
                        lambda: self._activate_yolo_async(context, scope, was_active, rollback),
                    )
            elif scope == "session":
                status = await self._set_session_async(context, path, value)
            else:
                _, status = await self._run_blocking_with_effect_async(
                    context,
                    self._configuration.set,
                    lambda settings: self._apply_setting_async(context, path, settings),
                    path,
                    value,
                    scope=scope,
                )
        except (ValueError, ValidationError) as error:
            raise CommandArgumentError(str(error)) from error
        context.interaction.info(f"Updated {path} for {scope}: {status}")
        if path == "app.yolo":
            self._show(context, path, None)
            if not self._configuration.effective.app.yolo and CommandCapability.RUN_ACTIVE in (
                context.capabilities or frozenset()
            ):
                context.interaction.warning(
                    "An active run may retain authority already admitted to running jobs; "
                    "stop the run to withdraw that authority immediately.",
                )

    async def _set_session_async(
        self,
        context: CommandContext,
        path: str,
        value: str | None,
    ) -> str:
        """Publish an in-memory override and settle its live effect under the mutation lock."""
        settings = self._configuration.set_session(path, value)
        return await self._apply_effect_settled_async(
            lambda: self._apply_setting_async(context, path, settings),
        )

    async def _activate_yolo_async(
        self,
        context: CommandContext,
        scope: str,
        was_active: bool,
        rollback: Callable[[], None] | None,
    ) -> str:
        """Apply before publication and validate again under the durable destination lock."""
        previous = self._configuration.effective
        previous_runtime = previous.model_copy(
            update={"app": previous.app.model_copy(update={"yolo": was_active})},
        )
        enabled = scope == "session" or self._configuration.source_for("app.yolo") != "session"
        candidate = previous.model_copy(
            update={"app": previous.app.model_copy(update={"yolo": enabled or previous.app.yolo})},
        )
        try:
            status = await self._apply_setting_async(context, "app.yolo", candidate)
            if scope == "session":
                if self._validate_yolo is not None:
                    await context.run_blocking_async(self._validate_yolo)
                self._configuration.set_session("app.yolo", True)
            else:
                await context.run_blocking_async(
                    self._configuration.set,
                    "app.yolo",
                    True,
                    scope="user",
                    before_save=self._validate_yolo,
                )
            return status
        except BaseException as error:
            try:
                if rollback is not None:
                    rollback()
                else:
                    await self._apply_setting_async(context, "app.yolo", previous_runtime)
            except BaseException as rollback_error:  # noqa: BLE001 - retain the original failure.
                error.add_note(f"Runtime rollback failed: {rollback_error}")
            raise

    async def _set_secret_async(
        self,
        context: CommandContext,
        path: str | None,
        value: str | None,
        scope: Literal["session", "user", "workspace"] | None,
    ) -> None:
        """Prompt for and persist one secret configuration value."""
        if path is None:
            raise CommandArgumentError("The secret operation requires a setting path.")
        if value is not None:
            raise CommandArgumentError("The secret operation accepts its value only by prompt.")
        if not self._is_secret(path):
            raise CommandArgumentError(f"Configuration field '{path}' is not a secret.")
        secret_value = await require_async_interaction(
            context.interaction,
            "secret configuration input",
        ).prompt_async(f"Enter {path}:", secret=True)
        if secret_value is False:
            context.interaction.info(f"Secret {path} was not changed.")
            return
        selected_scope = await self._select_scope_async(context, scope)
        if selected_scope is not None:
            async with self._mutation_async():
                await self._set_async(
                    context,
                    path,
                    str(secret_value),
                    selected_scope,
                    allow_secret=True,
                )

    def _is_secret(self, path: str) -> bool:
        """Return whether a known configuration path is secret."""
        entry = next((entry for entry in self._configuration.entries if entry.path == path), None)
        if entry is None:
            raise CommandArgumentError(f"Unknown configuration field '{path}'.")
        return entry.secret

    async def _reset_async(self, context: CommandContext, path: str, scope: str) -> None:
        """Reset one selected-scope value and apply the resulting setting."""
        try:
            if scope == "session":
                settings = self._configuration.reset_session(path)
                status = await self._apply_effect_settled_async(
                    lambda: self._apply_setting_async(context, path, settings),
                )
            else:
                _, status = await self._run_blocking_with_effect_async(
                    context,
                    self._configuration.reset,
                    lambda settings: self._apply_setting_async(context, path, settings),
                    path,
                    scope=scope,
                )
        except (ValueError, ValidationError) as error:
            raise CommandArgumentError(str(error)) from error
        context.interaction.info(f"Reset {path} for {scope}: {status}")
