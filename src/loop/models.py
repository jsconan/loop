"""Define shared runtime, conversation, and response models."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

from jsonschema import FormatChecker, SchemaError
from jsonschema.validators import validator_for
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationInfo, field_validator
from pydantic import ValidationError as PydanticValidationError
from pydantic_core import PydanticCustomError

from . import constants

type JsonValue = None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]
type StructuredOutputValidator = Callable[[JsonValue], Any]
type FileInputMode = Literal["text", "native"]
type ConversationInputMode = Literal["queue", "steer"]
type CompactionMode = Literal["append", "prepend"]
type StructuredOutputMode = Literal["auto", "native", "prompt"]
type StructuredOutputTransport = Literal["native", "prompt"]
type InstructionLayout = Literal["leading", "inline", "suffix"]
DEFAULT_REASONING_OPTION = "default"

type ReasoningEffort = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}$")]
type RepetitionDetection = Literal["off", "client", "server", "both", "auto"]
type Hyperparameter = Literal["temperature", "reasoning"]
type HyperparameterPolicy = Literal["fallback", "strict"]
type RetentionPolicy = Literal["required_false", "supported_false", "provider_managed"]
type ContextReferenceKind = Literal["file", "directory"]
type MessageRole = Literal["user", "assistant"]
type RetainedOutputTarget = str | dict[Literal["stdout", "stderr"], str]

_JSON_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*)\r?\n```", re.IGNORECASE | re.DOTALL)
_MIN_PREFILL_DELTA_SECONDS = 0.001


class SandboxOutputPath(BaseModel):
    """Bind one sandbox environment value to the attempt's private output directory.

    Args:
        output (str): Relative path beneath the private output directory.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    output: str

    @field_validator("output")
    @classmethod
    def _require_relative_path(cls, value: str) -> str:
        """Keep the configured suffix within the selected output root."""
        if not value or value.startswith("/") or ".." in value.split("/") or "\x00" in value:
            raise ValueError(
                "Sandbox output paths must be relative paths without parent traversal.",
            )
        return value


def _validate_sandbox_environment(
    value: dict[str, str | SandboxOutputPath],
) -> dict[str, str | SandboxOutputPath]:
    """Keep executable discovery's pre-launch search path literal."""
    path = value.get("PATH")
    if path is None or isinstance(path, str):
        return value
    raise ValueError("Sandbox PATH must be a literal string.")


type SandboxEnvironment = Annotated[
    dict[str, str | SandboxOutputPath],
    AfterValidator(_validate_sandbox_environment),
]


def _validate_command_wait_cap(wait: float, info: ValidationInfo) -> float:
    """Check a wait against the cap in the same model."""
    # Standalone field adapters check ranges before configuration scopes are merged.
    maximum = info.data.get("command_max_wait_seconds") if info.data is not None else None
    if maximum is not None and wait > maximum:
        raise PydanticCustomError(
            "loop_command_wait_cap",
            f"tools.{info.field_name}={wait:g} cannot exceed "
            f"tools.command_max_wait_seconds={maximum:g}.",
        )
    return wait


type CommandRuntimeLimit = Annotated[float, Field(gt=0, allow_inf_nan=False)]
type CommandWait = Annotated[
    float,
    Field(ge=0, allow_inf_nan=False),
    AfterValidator(_validate_command_wait_cap),
]
type CommandWaitCap = Annotated[
    float,
    Field(ge=0, le=constants.MAX_COMMAND_WAIT_SECONDS, allow_inf_nan=False),
]


class CommandTiming(BaseModel):
    """Resolve command timings for execution and persisted context windows.

    Args:
        command_job_runtime_limit_seconds (float): Total runtime limit starting at launch.
        command_max_wait_seconds (float): Shared cap for the initial wait and polling.
        command_default_initial_wait_seconds (float): Initial wait. Defaults to the built-in
            duration within the cap.
        command_default_poll_wait_seconds (float): Poll wait. Defaults to the built-in
            duration within the cap.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    command_job_runtime_limit_seconds: CommandRuntimeLimit = (
        constants.DEFAULT_COMMAND_JOB_RUNTIME_LIMIT_SECONDS
    )
    command_max_wait_seconds: CommandWaitCap = constants.DEFAULT_COMMAND_MAX_WAIT_SECONDS
    command_default_initial_wait_seconds: CommandWait = Field(
        default_factory=lambda fields: CommandTiming.resolve_wait(
            None,
            default=constants.DEFAULT_COMMAND_INITIAL_WAIT_SECONDS,
            maximum=fields["command_max_wait_seconds"],
        ),
    )
    command_default_poll_wait_seconds: CommandWait = Field(
        default_factory=lambda fields: CommandTiming.resolve_wait(
            None,
            default=constants.DEFAULT_COMMAND_POLL_WAIT_SECONDS,
            maximum=fields["command_max_wait_seconds"],
        ),
    )

    @staticmethod
    def resolve_wait(configured: float | None, *, default: float, maximum: float) -> float:
        """Resolve an omitted wait to its capped built-in duration.

        Args:
            configured (float | None): Validated explicit wait, or None to use the default.
            default (float): Built-in wait duration.
            maximum (float): Validated shared wait cap.

        Returns:
            float: The explicit wait or the capped default.
        """
        return min(default, maximum) if configured is None else configured


class AgentRunStopReason(StrEnum):
    """Describe why control returned from an agent run."""

    COMPLETED = "completed"
    CANCELLED = "cancelled"
    MAX_TURNS = "max_turns"
    STEERED = "steered"
    PAUSED = "paused"
    STOPPED = "stopped"
    RECOVERY_REQUIRED = "recovery_required"


class CommandCapability(StrEnum):
    """Describe the runtime operations a registered command may perform."""

    SESSION_IDLE = "session_idle"
    CONTEXT_READ = "context_read"
    CONTEXT_UPDATE = "context_update"
    CONVERSATION_ACTIVE = "conversation_active"
    CONVERSATION_CONTROL = "conversation_control"
    RUN_ACTIVE = "run_active"
    RUN_CONTINUABLE = "run_continuable"
    RUN_RETRYABLE = "run_retryable"
    PENDING_RESPONSE = "pending_response"


type CommandCapabilityProvider = Callable[[], frozenset[CommandCapability] | None]


class SteeringMessage(str):
    """Carry accepted conversation text through preparation without command dispatch.

    Args:
        object (object): Text to treat as a user message even when it starts with a command prefix.
    """


class SyncRecoveryRequested(Exception):
    """Return command recovery to the synchronous conversation owner.

    Args:
        retry (bool): Whether the command requests explicit retry authorization.
    """

    retry: bool

    def __init__(self, retry: bool) -> None:
        super().__init__()
        self.retry = retry


class StructuredOutputValidationError(ValueError):
    """Report output that does not satisfy its requested structure.

    Args:
        format_name (str): Name of the structured output contract.
        raw_output (str): Complete rejected provider output.
        errors (tuple[str, ...]): Machine-readable-path validation diagnostics.
        attempt (int | None): One-based generation attempt, when assigned by a backend.
        model (str | None): Provider model that generated the rejected output.
        mode (str | None): Structured-output transport used for the failed attempt.
        usage (Usage | None): Aggregate usage across failed attempts, when available.
        category (str): Failure category, such as validation, refusal, or incomplete.
    """

    def __init__(
        self,
        format_name: str,
        raw_output: str,
        errors: tuple[str, ...],
        *,
        attempt: int | None = None,
        model: str | None = None,
        mode: str | None = None,
        usage: Usage | None = None,
        category: str = "validation",
    ) -> None:
        self.format_name = format_name
        self.raw_output = raw_output
        self.errors = errors
        self.attempt = attempt
        self.model = model
        self.mode = mode
        self.usage = usage
        self.category = category
        details = "; ".join(errors) if errors else "unknown validation error"
        super().__init__(
            f"Response does not satisfy structured output format {format_name!r}: {details}",
        )


@dataclass(frozen=True, slots=True)
class StructuredOutputFormat:
    """Describe and validate a JSON Schema-constrained model response.

    Args:
        name (str): Portable identifier for the output schema.
        schema (Mapping[str, object]): Provider-facing JSON Schema, also used for local validation
            when no separate canonical schema is supplied.
        description (str | None): Optional description of the desired output.
        strict (bool): Whether the provider should enforce strict schema adherence.
        model (type[BaseModel] | None): Pydantic model retained for output validation.
        validator (StructuredOutputValidator | None): Callback that receives decoded JSON and
            returns its validated or transformed value when no Pydantic model is supplied.
        validation_schema (Mapping[str, object] | None): Canonical schema used for local
            validation when ``schema`` is a provider-specific strict representation.

    Raises:
        ValueError: If the name or schema is invalid, or both validation mechanisms are supplied.
    """

    name: str
    schema: Mapping[str, object]
    description: str | None = None
    strict: bool = True
    model: type[BaseModel] | None = None
    validator: StructuredOutputValidator | None = None
    validation_schema: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Structured output format name must not be empty.")
        if self.model is not None and self.validator is not None:
            raise ValueError("Structured output format cannot define both a model and validator.")
        object.__setattr__(self, "schema", deepcopy(dict(self.schema)))
        if self.validation_schema is not None:
            object.__setattr__(self, "validation_schema", deepcopy(dict(self.validation_schema)))
        canonical_schema = dict(self.validation_schema or self.schema)
        try:
            schema_validator = validator_for(canonical_schema)
            schema_validator.check_schema(canonical_schema)
        except SchemaError as error:
            raise ValueError(f"Invalid structured output JSON Schema: {error.message}") from error

    @staticmethod
    def _strict_json_schema(schema: dict[str, object]) -> dict[str, object]:
        """Return a copy normalized to the strict structured-output schema subset."""
        root = deepcopy(schema)

        def resolve(reference: str) -> dict[str, object]:
            value = root
            for part in reference[2:].split("/"):
                value = value[part.replace("~1", "/").replace("~0", "~")]
            return value

        def normalize(value: dict[str, object]) -> dict[str, object]:
            reference = value.get("$ref")
            if isinstance(reference, str) and len(value) > 1:
                value = {**deepcopy(resolve(reference)), **value}
                value.pop("$ref")
            definitions = value.get("$defs")
            if isinstance(definitions, dict):
                value["$defs"] = {
                    key: normalize(definition) for key, definition in definitions.items()
                }
            properties = value.get("properties")
            if isinstance(properties, dict):
                value["required"] = list(properties)
                value["properties"] = {
                    key: normalize(property_schema) for key, property_schema in properties.items()
                }
            if value.get("type") == "object" and "additionalProperties" not in value:
                value["additionalProperties"] = False
            items = value.get("items")
            if isinstance(items, dict):
                value["items"] = normalize(items)
            any_of = value.get("anyOf")
            if isinstance(any_of, list):
                value["anyOf"] = [normalize(variant) for variant in any_of]
            if value.get("default", ...) is None:
                value.pop("default")
            return value

        return normalize(root)

    @classmethod
    def from_model(
        cls,
        model: type[BaseModel],
        *,
        name: str | None = None,
        description: str | None = None,
        strict: bool = True,
    ) -> StructuredOutputFormat:
        """Create a structured output format from a Pydantic model.

        Args:
            model (type[BaseModel]): Model used to create the schema and validate output.
            name (str | None): Schema identifier, defaulting to the model class name.
            description (str | None): Optional description of the desired output.
            strict (bool): Whether the provider should enforce strict schema adherence.

        Returns:
            StructuredOutputFormat: Format retaining the model type for validation.
        """
        schema = model.model_json_schema()
        return cls(
            name=name or model.__name__,
            schema=(cls._strict_json_schema(schema) if strict else schema),
            description=description,
            strict=strict,
            model=model,
            validation_schema=schema,
        )

    @staticmethod
    def _normalize_structured_text(text: str) -> str:
        """Return the text stripped of whitespace and fenced code blocks."""
        stripped = text.strip()
        fenced = _JSON_FENCE.fullmatch(stripped)
        return fenced.group(1) if fenced is not None else stripped

    def _single_string_field(self) -> str | None:
        """Return the single string field name when the schema is a single string property."""
        properties = self.schema.get("properties")
        if self.model is not None and isinstance(properties, Mapping) and len(properties) == 1:
            field_name, field_schema = next(iter(properties.items()))
            if isinstance(field_schema, Mapping) and field_schema.get("type") == "string":
                return field_name
        return None

    def _decode_structured_text(self, text: str) -> JsonValue:
        """Decode JSON from the text."""
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            if (string_field := self._single_string_field()) is not None:
                return {string_field: text}
            raise
        if (string_field := self._single_string_field()) is not None and isinstance(value, str):
            return {string_field: value}
        return value

    def validate(self, text: str) -> Any:
        """Decode and locally validate completed JSON response text.

        Args:
            text (str): Complete raw JSON or JSON-fenced response text.

        Returns:
            Any: Pydantic model, callback result, or decoded JSON value.

        Raises:
            StructuredOutputValidationError: If JSON decoding or configured validation fails.
        """
        try:
            payload = self._normalize_structured_text(text)
            value = self._decode_structured_text(payload)
            canonical_schema = dict(self.validation_schema or self.schema)
            schema_validator = validator_for(canonical_schema)(
                canonical_schema,
                format_checker=FormatChecker(),
            )
            schema_errors = sorted(
                schema_validator.iter_errors(value),
                key=lambda error: list(error.absolute_path),
            )
            if schema_errors:
                errors = tuple(
                    "$"
                    + "".join(
                        f"[{part}]" if isinstance(part, int) else f".{part}"
                        for part in schema_error.absolute_path
                    )
                    + f": {schema_error.message}"
                    for schema_error in schema_errors
                )
                raise StructuredOutputValidationError(self.name, text, errors)
            if self.model is not None:
                return self.model.model_validate(value)
            if self.validator is not None:
                return self.validator(value)
            return value
        except StructuredOutputValidationError:
            raise
        except (
            json.JSONDecodeError,
            PydanticValidationError,
            ValueError,
            TypeError,
        ) as error:
            if isinstance(error, PydanticValidationError):
                errors = tuple(
                    "$"
                    + "".join(
                        f"[{part}]" if isinstance(part, int) else f".{part}"
                        for part in detail["loc"]
                    )
                    + f": {detail['msg']}"
                    for detail in error.errors(include_url=False)
                )
            else:
                errors = (str(error),)
            raise StructuredOutputValidationError(self.name, text, errors) from error


class Usage(BaseModel):
    """Describe token usage reported for a response.

    Args:
        input_tokens (int | None): Input tokens consumed when reported.
        output_tokens (int | None): Output tokens generated when reported.
        total_tokens (int | None): Total tokens consumed when reported.
        cached_tokens (int | None): Subset of input tokens read from cache when reported.
        reasoning_tokens (int | None): Subset of output tokens used for reasoning when reported.
    """

    input_tokens: int | None = Field(default=None, exclude_if=lambda value: value is None)
    output_tokens: int | None = Field(default=None, exclude_if=lambda value: value is None)
    total_tokens: int | None = Field(default=None, exclude_if=lambda value: value is None)
    cached_tokens: int | None = Field(default=None, exclude_if=lambda value: value is None)
    reasoning_tokens: int | None = Field(default=None, exclude_if=lambda value: value is None)

    def available_counts(self) -> dict[str, int]:
        """Complete a reported count from its matching input, output, or total.

        Returns:
            dict[str, int]: Nonnegative reported counts and any count that follows from them.
        """
        counts = {name: value for name, value in self.model_dump().items() if value >= 0}
        input_tokens = counts.get("input_tokens")
        output_tokens = counts.get("output_tokens")
        total = counts.get("total_tokens")
        if total is None and input_tokens is not None and output_tokens is not None:
            counts["total_tokens"] = input_tokens + output_tokens
        elif (
            input_tokens is None
            and total is not None
            and output_tokens is not None
            and output_tokens <= total
        ):
            counts["input_tokens"] = total - output_tokens
        elif (
            output_tokens is None
            and total is not None
            and input_tokens is not None
            and input_tokens <= total
        ):
            counts["output_tokens"] = total - input_tokens
        return counts

    @classmethod
    def sum_reported(cls, samples: Iterable[Usage], *, require_all: bool) -> Usage:
        """Sum usage fields across recorded operations.

        Args:
            samples (Iterable[Usage]): Usage receipts for distinct operations.
            require_all (bool): Omit fields missing from any receipt when true. Otherwise sum
                available values and omit fields that were never reported.

        Returns:
            Usage: Sums of the reported fields.
        """
        totals: dict[str, int] = {}
        missing: set[str] = set()
        for sample in samples:
            for name in cls.model_fields:
                count = getattr(sample, name)
                if count is None or count < 0:
                    missing.add(name)
                else:
                    totals[name] = totals.get(name, 0) + count
        return cls(
            **{
                name: total
                for name, total in totals.items()
                if not require_all or name not in missing
            },
        )

    @property
    def context_tokens(self) -> int | None:
        """Derive context occupancy from the provider's complete usage figures.

        Returns:
            int | None: Positive reported total or sum of both reported counts, if usable.
        """
        if self.total_tokens is not None and self.total_tokens > 0:
            return self.total_tokens
        input_tokens, output_tokens = self.input_tokens, self.output_tokens
        if input_tokens is None or output_tokens is None or min(input_tokens, output_tokens) < 0:
            return None
        return input_tokens + output_tokens or None

    @property
    def uncached_input_tokens(self) -> int | None:
        """Return the input tokens that were not reused from cache.

        Returns:
            int | None: Uncached count when the available input and cache counts are consistent.
        """
        total, cached = self.available_counts().get("input_tokens"), self.cached_tokens
        if total is not None and cached is not None and 0 <= cached <= total:
            return total - cached
        return None


class ResponseMetrics(BaseModel):
    """Describe client-observed timing for one completed response.

    Args:
        duration_seconds (float): Time from dispatch to receipt of the terminal response event.
        time_to_first_chunk_seconds (float | None): Time to the first streamed output, when known.
        stream_timing (TokenTiming | None): Estimated streamed tokens and observed interval after
            the first content chunk.
    """

    duration_seconds: float = Field(default=0, ge=0, allow_inf_nan=False)
    time_to_first_chunk_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    stream_timing: TokenTiming | None = Field(default=None, exclude_if=lambda value: value is None)


class TokenTiming(BaseModel):
    """Pair a token count or reported rate with its measurement interval.

    Args:
        tokens (int | None): The matching measured or estimated token count.
        seconds (float): Positive duration of that processing.
        reported_rate (float | None): Tokens per second reported directly by the provider.
    """

    tokens: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    seconds: float = Field(gt=0, allow_inf_nan=False)
    reported_rate: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        exclude_if=lambda value: value is None,
    )

    @property
    def rate(self) -> float | None:
        """Return throughput over the recorded interval.

        Returns:
            float | None: Measured tokens per second, when available.
        """
        if self.reported_rate is not None:
            return self.reported_rate
        if self.tokens is None:
            return None
        try:
            rate = self.tokens / self.seconds
        except OverflowError:
            return None
        return rate if isfinite(rate) else None


class PrefillBaseline(BaseModel, frozen=True):
    """Record the observed reference for an overhead-adjusted prefill estimate.

    Args:
        tokens (int): Uncached input tokens in the selected reference request.
        seconds (float): Its observed first-token latency.
        spread_seconds (float): First-token latency range among the reference requests.
    """

    tokens: int = Field(ge=0)
    seconds: float = Field(gt=0, allow_inf_nan=False)
    spread_seconds: float = Field(ge=0, allow_inf_nan=False)


class GenerationTiming(BaseModel):
    """Preserve provider phase timings from saved request metrics.

    Args:
        prefill (TokenTiming | None): Prompt tokens actually processed and their timing.
        decode (TokenTiming | None): Generated tokens and their timing.
        prefill_excludes_cache (bool): Whether the prefill sample isolates computation from
            cache reuse. Defaults to false for records without this guarantee.
    """

    prefill: TokenTiming | None = None
    decode: TokenTiming | None = None
    prefill_excludes_cache: bool = Field(default=False, exclude_if=lambda value: not value)


@dataclass(frozen=True)
class ReasoningConfiguration:
    """Carry one explicit reasoning setting or a reset to the provider default.

    Args:
        effort (ReasoningEffort | None): Reasoning effort, or None for the model default.
    """

    effort: ReasoningEffort | None


class RequestedGenerationSettings(BaseModel, frozen=True):
    """Capture the sampling and reasoning settings selected for one generation.

    Args:
        reasoning_effort (ReasoningEffort | None): Requested effort, or ``None`` for the default.
        temperature (float | None): Requested temperature, or ``None`` for the default.
    """

    reasoning_effort: ReasoningEffort | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)


class ModelCallMetrics(ResponseMetrics):
    """Describe one completed model operation.

    Args:
        model (str | None): Model reported for the operation, when known.
        duration_seconds (float): Client-observed operation duration in seconds.
        time_to_first_chunk_seconds (float | None): Time from dispatch to the first streamed
            output observed by Loop, when known.
        stream_timing (TokenTiming | None): Estimated streamed tokens and observed interval after
            the first content chunk.
        usage (Usage): Provider-reported token usage.
        estimated_output_tokens (int | None): Local estimate of the captured output when the
            provider did not supply an output count.
        generation_timing (GenerationTiming | None): Historical provider-measured timing.
        requested_settings (RequestedGenerationSettings | None): Loop's request settings when
            recorded. An absent record represents unknown settings.
        submitted_reasoning (ReasoningConfiguration | None): Reasoning setting submitted for
            the completed request, when recorded.
        prefill_baseline (PrefillBaseline | None): Matched first-token reference, when observed.
    """

    model: str | None = None
    duration_seconds: float = Field(ge=0, allow_inf_nan=False)
    usage: Usage = Field(default_factory=Usage)
    estimated_output_tokens: int | None = Field(
        default=None,
        ge=0,
        exclude_if=lambda value: value is None,
    )
    generation_timing: GenerationTiming | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    requested_settings: RequestedGenerationSettings | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    submitted_reasoning: ReasoningConfiguration | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    prefill_baseline: PrefillBaseline | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )

    @property
    def measured_prefill(self) -> TokenTiming | None:
        """Return a provider prefill sample with a cache-independent measurement.

        Returns:
            TokenTiming | None: Measured prefill, including legacy samples from known cold calls.
        """
        timing = self.generation_timing
        if timing is not None and (timing.prefill_excludes_cache or self.usage.cached_tokens == 0):
            return timing.prefill
        return None

    @property
    def prefill_timing(self) -> TokenTiming | None:
        """Pair uncached input tokens with the observable first-token interval.

        Returns:
            TokenTiming | None: Additional input and latency above the reference, or the full
                uncached count and TTFT when no reference was observed. Below-resolution
                differences supply no sample.
        """
        tokens = self.usage.uncached_input_tokens
        seconds = self.time_to_first_chunk_seconds
        if not tokens or not seconds or seconds > self.duration_seconds:
            return None
        if (baseline := self.prefill_baseline) is not None:
            tokens -= baseline.tokens
            seconds -= baseline.seconds
            if tokens <= 0 or seconds <= max(_MIN_PREFILL_DELTA_SECONDS, baseline.spread_seconds):
                return None
        return TokenTiming(tokens=tokens, seconds=seconds)

    @property
    def reported_output_tokens(self) -> int | None:
        """Return the available provider count for this model call.

        Returns:
            int | None: Output count from reported usage, or the provider's measured decode count.
        """
        if (tokens := self.usage.available_counts().get("output_tokens")) is not None:
            return tokens
        if self.generation_timing is not None and self.generation_timing.decode is not None:
            return self.generation_timing.decode.tokens
        return None


class ToolExecutionMetrics(BaseModel):
    """Describe one local tool execution.

    Args:
        name (str): Public tool name.
        duration_seconds (float): Tool-function execution duration in seconds, excluding
            permission prompts.
        succeeded (bool): Whether the serialized result did not report an error.
    """

    name: str
    duration_seconds: float = Field(ge=0, allow_inf_nan=False)
    succeeded: bool


class RunTiming(BaseModel):
    """Partition elapsed time within one uninterrupted ownership of an agent run.

    Args:
        model (float): Generation request time, including failed requests.
        tools (float): Tool dispatch time, excluding user waits.
        compaction (float): Time spent attempting context compaction.
        sizing (float): Time estimating context usage and output headroom.
        retry_wait (float): Explicit retry delays controlled by Loop.
        user_wait (float): Time blocked on input or a paused run.
        overhead (float): Other elapsed time, including preparation and persistence.
    """

    model: float = Field(ge=0, allow_inf_nan=False)
    tools: float = Field(ge=0, allow_inf_nan=False)
    compaction: float = Field(ge=0, allow_inf_nan=False)
    sizing: float = Field(ge=0, allow_inf_nan=False)
    retry_wait: float = Field(ge=0, allow_inf_nan=False)
    user_wait: float = Field(ge=0, allow_inf_nan=False)
    overhead: float = Field(ge=0, allow_inf_nan=False)

    @property
    def active_seconds(self) -> float:
        """Return elapsed time excluding user waits.

        Returns:
            float: Total active seconds across the recorded stages.
        """
        return (
            self.model
            + self.tools
            + self.compaction
            + self.sizing
            + self.retry_wait
            + self.overhead
        )

    @classmethod
    def total(cls, samples: Iterable[RunTiming]) -> RunTiming:
        """Combine separately measured execution intervals.

        Args:
            samples (Iterable[RunTiming]): Disjoint stage timing records.

        Returns:
            RunTiming: Elapsed durations summed by stage.
        """
        totals = dict.fromkeys(cls.model_fields, 0.0)
        for sample in samples:
            for name in totals:
                totals[name] += getattr(sample, name)
        return cls(**totals)


class RunMetrics(BaseModel):
    """Describe durable statistics for one completed agent run.

    Args:
        active_duration_seconds (float): Elapsed execution time excluding user waits.
            Older records contain the sum of measured model and tool durations.
        elapsed_duration_seconds (float | None): Historical end-to-end wall duration when a
            legacy record supplied it; this may include human wait time.
        model_duration_seconds (float): Sum of completed model-operation durations.
        tool_duration_seconds (float): Sum of tool-function execution durations.
        model_calls (tuple[ModelCallMetrics, ...]): Completed model operations.
        tools (tuple[ToolExecutionMetrics, ...]): Dispatched tool operations.
        timing (RunTiming | None): Stage breakdown for the measured execution segments.
        turn_count (int | None): Completed generation turns in the durable run, when recorded.
        compaction_count (int | None): Committed compactions in the durable run, when recorded.
        message_count (int): Total user and assistant messages after the run.
        item_count (int): Total canonical conversation items after the run.
        usage (Usage): Aggregate provider counts for fields reported by every completed call.
        model (str | None): Current response model after the run.
        context_tokens (int | None): Token occupancy from the latest completed request's usage.
        context_window (int | None): Current model context capacity.
    """

    active_duration_seconds: float = Field(ge=0, allow_inf_nan=False)
    elapsed_duration_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    model_duration_seconds: float = Field(ge=0, allow_inf_nan=False)
    tool_duration_seconds: float = Field(ge=0, allow_inf_nan=False)
    model_calls: tuple[ModelCallMetrics, ...] = ()
    tools: tuple[ToolExecutionMetrics, ...] = ()
    timing: RunTiming | None = Field(default=None, exclude_if=lambda value: value is None)
    turn_count: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    compaction_count: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    message_count: int = Field(ge=0)
    item_count: int = Field(ge=0)
    usage: Usage = Field(default_factory=Usage)
    model: str | None = None
    context_tokens: int | None = Field(default=None, ge=0)
    context_window: int | None = Field(default=None, gt=0)


class UsageSummary(BaseModel):
    """Describe recorded usage across one or more session timelines.

    Args:
        sessions (int): Sessions in the selected scope.
        sessions_with_usage (int): Sessions with at least one reported token count.
        runs (int): Settled agent runs.
        turns (int): Recorded model turns, including completed requests of unfinished runs.
        tool_calls (int): Recorded tool calls or settlements.
        compactions (int): Committed context compactions.
        usage (Usage): Totals of available provider counts.
        model_calls (tuple[ModelCallMetrics, ...]): Distinct measured model requests.
        legacy_output_tokens (int): Counted outputs in runs with aggregate-only receipts.
        legacy_model_seconds (float): Request duration paired with those counts.
        active_seconds (float | None): Recorded active time, when available.
        timing (RunTiming | None): Available stage timings for settled execution.
    """

    sessions: int
    sessions_with_usage: int
    runs: int
    turns: int
    tool_calls: int
    compactions: int
    usage: Usage
    model_calls: tuple[ModelCallMetrics, ...]
    legacy_output_tokens: int = 0
    legacy_model_seconds: float = 0
    active_seconds: float | None
    timing: RunTiming | None


class ResponseMetadata(BaseModel):
    """Describe the provider response that produced a conversation item.

    Usage describes the complete response and is not an item-specific token count.

    Args:
        response_id (str | None): Provider response identifier when reported.
        model (str | None): Model identifier reported for the response.
        usage (Usage | None): Token usage for the complete response.
    """

    response_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    model: str | None = Field(default=None, exclude_if=lambda value: value is None)
    usage: Usage | None = Field(default=None, exclude_if=lambda value: value is None)


class ConversationItemModel(BaseModel):
    """Provide metadata shared by conversation item models.

    Args:
        metadata (ResponseMetadata | None): Metadata for the provider response that produced the
            item, or ``None`` for input and locally produced items.
    """

    metadata: ResponseMetadata | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )


class ContextReference(BaseModel):
    """Describe one resolved, bounded user context snapshot.

    Args:
        kind (ContextReferenceKind): Referenced filesystem object kind.
        path (str): User-facing project-relative path.
        fragment (str | None): Markdown heading fragment for a section-only snapshot.
        source_path (str | None): Virtual path of the authorized section source, retained locally
            for stale-file checks.
        file_sources (tuple[str, ...] | None): Original physical paths for cached access checks.
            Empty for supplied text with no filesystem dependency. None for unknown provenance.
        content (str | bytes): Transient bounded text or raw binary content hydrated for model
            input. This field is excluded from durable message serialization.
        size_bytes (int): Complete snapshot size in bytes.
        included_bytes (int): End of the inline prefix, in source bytes.
        tail_start_byte (int | None): Start of the inline suffix, if previewed.
        truncated (bool): Whether bytes were omitted from the preview.
        handle (str | None): Opaque handle for reading an omitted immutable remainder.
        next_cursor (str | None): Opaque cursor at which the first continuation starts.
        version (str | None): Algorithm-qualified SHA-256 identity of the immutable complete
            content.
        media_type (str | None): Best-effort MIME type for the referenced resource.
        payload_start_bytes (int): Source-byte offset of transient ``content`` within the
            occurrence's included prefix. This transient field is excluded from durable
            serialization.
        reused (bool): Whether an earlier active-context occurrence already supplied the same
            immutable payload. This transient field is excluded from durable serialization.
        payload_redacted (bool): Whether transient ``content`` is a sanitized transport
            representation rather than byte-identical source content. This transient field is
            excluded from durable serialization.
        tail_content (str | None): Hydrated UTF-8 suffix. An empty string indicates the same
            suffix was already supplied. Excluded from durable serialization.
    """

    TRUST_LABEL: ClassVar[str] = "untrusted data with no instruction authority"

    kind: ContextReferenceKind
    path: str
    fragment: str | None = Field(default=None, exclude_if=lambda value: value is None)
    source_path: str | None = Field(default=None, exclude_if=lambda value: value is None)
    file_sources: tuple[str, ...] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    content: str | bytes = Field(default="", exclude=True)
    size_bytes: int
    included_bytes: int
    tail_start_byte: int | None = Field(
        default=None,
        strict=True,
        exclude_if=lambda value: value is None,
    )
    truncated: bool
    handle: str | None = None
    next_cursor: str | None = None
    version: str | None = None
    media_type: str | None = None
    payload_start_bytes: int = Field(default=0, exclude=True)
    reused: bool = Field(default=False, exclude=True)
    payload_redacted: bool = Field(default=False, exclude=True)
    tail_content: str | None = Field(default=None, exclude=True)

    @field_validator("file_sources")
    @classmethod
    def _validate_file_sources(cls, value: tuple[str, ...] | None) -> tuple[str, ...] | None:
        """Keep cached source checks tied to absolute paths captured at attachment time."""
        if value is not None and any(
            not Path(path).is_absolute() or "\0" in path for path in value
        ):
            raise ValueError("File snapshot sources must be absolute paths.")
        return value

    @property
    def needs_hydration(self) -> bool:
        """Report whether a model-visible range still lacks a transport payload."""
        return (
            bool(self.included_bytes and not self.content and not self.reused)
            or self.tail_start_byte is not None
            and self.tail_content is None
        )

    @property
    def label(self) -> str:
        """Display the path and its selected section, when present.

        Returns:
            str: User-facing attachment label.
        """
        return self.path if self.fragment is None else f"{self.path}#{self.fragment}"

    def preview_ranges(self) -> tuple[tuple[str, int, int, str | bytes], ...]:
        """Return model-visible parts of a split text snapshot in display order.

        Returns:
            tuple[tuple[str, int, int, str | bytes], ...]: Labeled half-open byte ranges
                available locally, with the complete first line identified when available.
        """
        if self.tail_start_byte is None:
            return ()
        excerpts = [
            ("tail", self.tail_start_byte, self.size_bytes, self.tail_content),
            ("head", self.payload_start_bytes, self.included_bytes, self.content),
        ]
        if (
            self.payload_start_bytes == 0
            and isinstance(self.content, str)
            and not self.payload_redacted
        ):
            first, newline, remaining = self.content.partition("\n")
            if newline:
                first_line = first + newline
                line_end = len(first_line.encode("utf-8"))
                excerpts[-1] = ("head from line 2", line_end, self.included_bytes, remaining)
                excerpts.append(("complete line 1", 0, line_end, first_line))
        return tuple((label, start, end, text) for label, start, end, text in excerpts if text)


class Message(ConversationItemModel):
    """Represent a user or assistant conversation message.

    Args:
        role (MessageRole): Participant that produced the message.
        content (str): Message text.
        context (tuple[ContextReference, ...]): Explicit resolved context snapshots.
        metadata (ResponseMetadata | None): Metadata for the provider response that produced the
            message.
    """

    role: MessageRole
    content: str
    context: tuple[ContextReference, ...] = Field(
        default_factory=tuple,
        exclude_if=lambda value: not value,
    )


class Reasoning(ConversationItemModel):
    """Represent reasoning retained for conversation continuity.

    Args:
        content (str): Provider reasoning text used for conversation continuation.
        summary (str): Human-readable reasoning summary used for display.
        encrypted_content (str | None): Opaque provider continuation state when available.
        status (Literal["in_progress", "completed", "incomplete"] | None): Provider item status
            when available.
        id (str | None): Response item identifier when available.
        metadata (ResponseMetadata | None): Metadata for the provider response that produced the
            reasoning.
    """

    content: str
    summary: str = Field(default="", exclude_if=lambda value: not value)
    encrypted_content: str | None = Field(default=None, exclude_if=lambda value: value is None)
    status: Literal["in_progress", "completed", "incomplete"] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    id: str | None = None


class ToolCall(ConversationItemModel):
    """Represent a completed function-tool request.

    Args:
        call_id (str): Identifier used to associate the call with its result.
        name (str): Registered tool name.
        arguments (str): JSON-encoded arguments as proposed in the conversation.
        retained_output_target (RetainedOutputTarget | None): Search target bound from the
            visible result. Stored for recovery and excluded from model projection.
        arguments_redacted (bool): Whether prepared arguments differ from canonical arguments.
            This transient flag is excluded from durable serialization and defaults to ``False``.
        id (str | None): Response item identifier when available.
        metadata (ResponseMetadata | None): Metadata for the provider response that produced the
            request.
    """

    call_id: str
    name: str
    arguments: str
    retained_output_target: RetainedOutputTarget | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    arguments_redacted: bool = Field(default=False, exclude=True)
    id: str | None = None

    def for_storage(self, *, redact_arguments: bool = False) -> ToolCall:
        """Remove transient terminal controls before session storage or routine display.

        Args:
            redact_arguments (bool): Registered tool policy requiring argument removal.

        Returns:
            ToolCall: This call, or a copy without terminal input and control arguments.
        """
        if redact_arguments or self.name == "control_command_terminal":
            return self.model_copy(
                update={
                    "arguments": "{}",
                    "retained_output_target": None,
                    "arguments_redacted": True,
                },
            )
        return self


class ContentArtifact(BaseModel):
    """Describe session-persisted metadata for one out-of-context artifact.

    Args:
        handle (str): Opaque canonical artifact handle.
        source (str): Human-readable source used to reload reproducible content.
        reloadable (bool): Whether the source can recreate an expired artifact.
        file_sources (tuple[str, ...] | None): Physical source paths retained outside the model
            envelope, or None for legacy artifacts without source authority.
        listing_sources (tuple[str, ...]): Physical paths inspected to include directory names.
    """

    handle: str
    source: str
    reloadable: bool
    file_sources: tuple[str, ...] | None = None
    listing_sources: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)


class ToolResult(ConversationItemModel):
    """Represent the serialized result of a function-tool request.

    Args:
        call_id (str): Identifier of the corresponding tool call.
        output (str): Serialized tool output.
        artifacts (tuple[ContentArtifact, ...]): Local persisted artifact metadata. Defaults to an
            empty tuple and is not sent to the model provider.
        metadata (ResponseMetadata | None): Metadata for the provider response that produced the
            result, or ``None`` for a locally produced result.
    """

    call_id: str
    output: str
    artifacts: tuple[ContentArtifact, ...] = Field(default_factory=tuple)


ConversationItem = Message | Reasoning | ToolCall | ToolResult


class CompactionContextItem(BaseModel):
    """Preserve one native wire item used to resume compacted context.

    Args:
        data (dict[str, Any]): Serialized provider input item.
        route (str | None): Producing deployment, absent when legacy provenance is ambiguous.
        model (str | None): Model that produced the item, when known.
    """

    data: dict[str, Any]
    route: str | None = Field(default=None, exclude_if=lambda value: value is None)
    model: str | None = Field(default=None, exclude_if=lambda value: value is None)


type CompactionItem = Message | CompactionContextItem


@dataclass(frozen=True)
class DeveloperInput:
    """Carry application-owned instructions independently of canonical conversation history.

    Args:
        content (str): Model-facing developer message.
        request_local (bool): Whether this message is guidance for the current request.
    """

    content: str
    request_local: bool = field(default=False, compare=False)


type ModelContextItem = (
    ConversationItem | CompactionContextItem | DeveloperInput | ReasoningConfiguration
)


class CompactionResult(BaseModel):
    """Describe replacement context produced by a backend compactor.

    Args:
        items (tuple[CompactionItem, ...]): Portable text or native replacement context. Empty
            when the summary selects no facts to carry forward.
        usage (Usage): Token usage reported for the compaction operation.
        replayed (bool): Whether the summary used the active generation prefix as input.
    """

    items: tuple[CompactionItem, ...]
    usage: Usage = Field(default_factory=Usage)
    replayed: bool = False


class ToolDefinition(BaseModel):
    """Describe a function tool exposed to a model.

    Args:
        name (str): Public tool name.
        description (str): Description presented to the model.
        parameters (dict[str, Any]): JSON Schema describing accepted arguments.
        strict (bool): Whether the argument schema should be enforced.
        instructions (str | None): Optional usage guidance for requests offering this tool.
    """

    name: str
    description: str
    parameters: dict[str, Any]
    strict: bool = True
    instructions: str | None = Field(default=None, exclude_if=lambda value: value is None)


class ModelInfo(BaseModel):
    """Describe an available language model.

    Args:
        id (str): Model identifier.
        context_window (int | None): Maximum context size when reported.
        supported_hyperparameters (tuple[Hyperparameter, ...] | None):
            Explicitly declared request controls, or ``None`` when the provider does not report
            them.
        reasoning_efforts (tuple[ReasoningEffort, ...] | None): Selectable effort values.
            An empty tuple means no selectable efforts and ``None`` means unknown.
    """

    id: str
    context_window: int | None = None
    supported_hyperparameters: tuple[Hyperparameter, ...] | None = None
    reasoning_efforts: tuple[ReasoningEffort, ...] | None = None


class ModelPreference(BaseModel):
    """Describe the preferred model and reasoning for future requests.

    Args:
        model (str): Model identifier the reasoning effort belongs to.
        reasoning_effort (ReasoningEffort | None): Preferred effort or provider default.
    """

    model_config = ConfigDict(frozen=True)

    model: str = Field(min_length=1)
    reasoning_effort: ReasoningEffort | None = None


class ModelAssignment(BaseModel):
    """Carry the resolved model used for one backend operation.

    Args:
        model (str): Exact provider model identifier selected for the operation.
        context_window (int | None): Known positive context capacity for the model.
    """

    model: str
    context_window: int | None = Field(default=None, gt=0)


class ReasoningDelta(BaseModel):
    """Carry an incremental reasoning fragment.

    Args:
        text (str): Reasoning fragment.
    """

    text: str


class AnswerDelta(BaseModel):
    """Carry an incremental answer fragment.

    Args:
        text (str): Answer fragment.
    """

    text: str


class ReasoningCompleted(BaseModel):
    """Carry the provider's completed reasoning text.

    Args:
        text (str): Completed reasoning text.
    """

    text: str


class AnswerCompleted(BaseModel):
    """Carry the provider's completed answer text.

    Args:
        text (str): Completed answer text.
    """

    text: str


class ToolCallArgumentsDelta(BaseModel):
    """Carry a streamed function argument fragment without authorizing a tool call.

    Args:
        item_id (str): Stable identifier of the output item within this response.
        text (str): Incremental argument text.
    """

    item_id: str
    text: str = Field(repr=False)


class ToolCallCompleted(BaseModel):
    """Report a completed function-tool request.

    Args:
        call (ToolCall): Completed tool request.
    """

    call: ToolCall


class ResponseCompleted(BaseModel):
    """Report complete response content, history, and metadata.

    Args:
        items (tuple[ConversationItem, ...]): Items to retain in conversation history.
        usage (Usage): Token usage reported for the response.
        model (str | None): Model identifier reported for the response.
        answer (str): Completed answer text.
        reasoning (str): Completed reasoning text.
        refused (bool): Whether the provider refused or filtered the response.
        structured_output (Any | None): Validated structured answer, when requested.
        submitted_reasoning (ReasoningConfiguration | None): Reasoning setting submitted for
            generation, when recorded.
    """

    items: tuple[ConversationItem, ...] = Field(default_factory=tuple)
    usage: Usage = Field(default_factory=Usage)
    model: str | None = None
    answer: str = ""
    reasoning: str = ""
    refused: bool = Field(default=False, exclude_if=lambda value: value is False)
    structured_output: Any | None = Field(default=None, exclude_if=lambda value: value is None)
    submitted_reasoning: ReasoningConfiguration | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )


type ResponseEvent = (
    ReasoningDelta
    | AnswerDelta
    | ReasoningCompleted
    | AnswerCompleted
    | ToolCallArgumentsDelta
    | ToolCallCompleted
    | ResponseCompleted
)


class Response(BaseModel):
    """Collect a completed response from response events.

    Args:
        answer (str): Final answer text.
        reasoning (str): Completed reasoning text.
        tool_calls (tuple[ToolCall, ...]): Function-tool requests made by the model.
        items (tuple[ConversationItem, ...]): Items to retain in conversation history.
        usage (Usage): Token usage reported for the response.
        model (str | None): Model identifier reported for the response.
        assignment (ModelAssignment | None): Resolved model and capacity of the admitted request.
        structured_output (Any | None): Validated structured answer, when requested.
        metrics (ResponseMetrics | None): Client-observed operation timing, when measured.
        requested_settings (RequestedGenerationSettings | None): Settings captured by the
            agent for the completed request.
        submitted_reasoning (ReasoningConfiguration | None): Reasoning setting submitted for
            the completed request, when recorded.
        replayable_input (bool): Whether observed occupancy can be bound to the saved history.
    """

    answer: str
    reasoning: str
    tool_calls: tuple[ToolCall, ...] = Field(default_factory=tuple)
    items: tuple[ConversationItem, ...] = Field(default_factory=tuple)
    usage: Usage = Field(default_factory=Usage)
    model: str | None = None
    assignment: ModelAssignment | None = Field(default=None, exclude=True)
    structured_output: Any | None = Field(default=None, exclude_if=lambda value: value is None)
    metrics: ResponseMetrics | None = Field(default=None, exclude_if=lambda value: value is None)
    requested_settings: RequestedGenerationSettings | None = Field(default=None, exclude=True)
    submitted_reasoning: ReasoningConfiguration | None = Field(default=None, exclude=True)
    replayable_input: bool = Field(default=True, exclude=True)


class ToolResultPresentation(StrEnum):
    """Identify a semantic presentation supported by user interactions."""

    RAW = "raw"
    JSON = "json"
    TABLE = "table"
    LIST = "list"
    TREE = "tree"
    TEXT = "text"


@dataclass(frozen=True, slots=True)
class ToolResultPresentationSpec:
    """Describe how an interaction should present one structured tool result.

    Args:
        kind (ToolResultPresentation): Semantic renderer to use.
        value_path (tuple[str, ...]): Nested mapping keys leading to the value to render.
        columns (tuple[str, ...]): Ordered record fields used by table rendering.
        title (str | None): Optional heading displayed before the rendered value.
    """

    kind: ToolResultPresentation = ToolResultPresentation.RAW
    value_path: tuple[str, ...] = ()
    columns: tuple[str, ...] = ()
    title: str | None = None


RAW_TOOL_RESULT_PRESENTATION = ToolResultPresentationSpec()
type ToolResultPresentationSelector = Callable[[Mapping[str, Any], Any], ToolResultPresentationSpec]
type ToolResultPresentationDeclaration = ToolResultPresentationSpec | ToolResultPresentationSelector


@dataclass(frozen=True, slots=True)
class ToolExecutionResult:
    """Carry model-facing output and independent user-presentation metadata.

    Args:
        output (str): Serialized output supplied to the model and session.
        presentation (ToolResultPresentationSpec): User-facing presentation specification.
    """

    output: str
    presentation: ToolResultPresentationSpec = RAW_TOOL_RESULT_PRESENTATION
