"""Define validated workspace configuration models."""

from __future__ import annotations

from dataclasses import dataclass
from threading import TIMEOUT_MAX
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SecretStr,
)
from pydantic_core import PydanticCustomError

from .. import constants
from ..models import (
    DEFAULT_REASONING_OPTION,
    CommandCapability,
    CommandRuntimeLimit,
    CommandTiming,
    CommandWait,
    CommandWaitCap,
    CompactionMode,
    ConversationInputMode,
    FileInputMode,
    HyperparameterPolicy,
    ReasoningEffort,
    RepetitionDetection,
    RetentionPolicy,
    SandboxEnvironment,
    StructuredOutputMode,
)
from ..utils import validate_timezone

CONFIGURATION_VERSION = 1
CONFIG_COMPACT_CHOICES_PATH = "app.compact_choices"
CONFIG_ALLOW_DIRECT_HOST_EXECUTION_PATH = "app.allow_direct_host_execution"
CONFIG_ALLOW_DIRECT_HOST_FALLBACK_PATH = "app.allow_direct_host_fallback"
CONFIG_YOLO_PATH = "app.yolo"
CONFIG_YOLO_HOST_FALLBACK_PATH = "app.yolo_auto_approve_host_fallback"

TRUSTED_EXECUTION_FIELDS = frozenset(
    {
        CONFIG_ALLOW_DIRECT_HOST_EXECUTION_PATH,
        CONFIG_ALLOW_DIRECT_HOST_FALLBACK_PATH,
        CONFIG_YOLO_PATH,
        CONFIG_YOLO_HOST_FALLBACK_PATH,
    },
)


def _validate_compaction_reserve(value: object) -> object:
    """Accept integer input and decimal strings from the environment."""
    if value is not None and type(value) not in (int, str):
        raise ValueError("Compaction reserve must be a positive integer.")
    return value


class BackendSettings(BaseModel):
    """Configure the OpenAI-compatible backend."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: str = constants.DEFAULT_BASE_URL
    default_model: str = constants.DEFAULT_MODEL
    api_key: SecretStr = SecretStr(constants.DEFAULT_API_KEY)
    context_window: int | None = Field(default=None, gt=0)
    max_retries: int = Field(default=constants.DEFAULT_MAX_RETRIES, ge=0)
    request_timeout_seconds: float = Field(
        default=constants.DEFAULT_REQUEST_TIMEOUT_SECONDS,
        gt=0,
        allow_inf_nan=False,
    )
    max_generation_seconds: float | None = Field(
        default=constants.DEFAULT_MAX_GENERATION_SECONDS,
        gt=0,
        allow_inf_nan=False,
    )
    max_response_chars: int | None = Field(default=constants.DEFAULT_MAX_RESPONSE_CHARS, gt=0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    repetition_detection: RepetitionDetection = constants.DEFAULT_REPETITION_DETECTION
    repetition_penalty: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    repetition_min_pattern_size: int = Field(
        default=constants.DEFAULT_REPETITION_MIN_PATTERN_SIZE,
        ge=0,
    )
    repetition_max_pattern_size: int = Field(
        default=constants.DEFAULT_REPETITION_MAX_PATTERN_SIZE,
        ge=0,
    )
    repetition_min_count: int = Field(default=constants.DEFAULT_REPETITION_MIN_COUNT, ge=0)
    file_input_mode: FileInputMode | None = None
    structured_output_mode: StructuredOutputMode = constants.DEFAULT_STRUCTURED_OUTPUT_MODE
    structured_output_max_retries: int = Field(
        default=constants.DEFAULT_STRUCTURED_OUTPUT_MAX_RETRIES,
        ge=0,
    )
    hyperparameter_policy: HyperparameterPolicy = constants.DEFAULT_HYPERPARAMETER_POLICY
    retention_policy: RetentionPolicy | None = constants.DEFAULT_RETENTION_POLICY

    def model_post_init(self, __context: object, /) -> None:
        """Validate coherent repetition thresholds."""
        partial = isinstance(__context, dict) and __context.get("partial_source") is True
        fields = self.model_fields_set
        if (
            not partial or {"repetition_min_pattern_size", "repetition_max_pattern_size"} <= fields
        ) and self.repetition_min_pattern_size > self.repetition_max_pattern_size:
            raise PydanticCustomError(
                "loop_repetition_pattern",
                "Minimum repetition pattern size cannot exceed the maximum.",
            )
        if (
            (not partial or {"repetition_max_pattern_size", "repetition_min_count"} <= fields)
            and self.repetition_max_pattern_size > 0
            and self.repetition_min_count < 2
        ):
            raise PydanticCustomError(
                "loop_repetition_count",
                "Repetition minimum count must be at least two when enabled.",
            )


def _parse_reasoning_effort(value: object) -> object:
    """Interpret the saved provider default without deleting a TOML override."""
    return None if value == DEFAULT_REASONING_OPTION else value


class AppSettings(BaseModel):
    """Configure application behavior."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    agent_name: str = constants.DEFAULT_AGENT_NAME
    model: str | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    reasoning_effort: Annotated[
        ReasoningEffort | None,
        BeforeValidator(_parse_reasoning_effort),
    ] = None
    stream: bool = Field(
        default=True,
        json_schema_extra={"required_capabilities": [CommandCapability.CONTEXT_UPDATE.value]},
    )
    debug: bool = Field(
        default=False,
        json_schema_extra={"required_capabilities": [CommandCapability.CONTEXT_UPDATE.value]},
    )
    startup_diagnostics: bool = Field(
        default=True,
        description="Check the configured backend and native sandbox before the first prompt.",
    )
    compact_choices: bool = Field(
        default=True,
        description="Show choices on the question line and browse full labels with Tab.",
    )
    allow_direct_host_execution: bool = Field(
        default=False,
        description="Allow separately approved unrestricted host commands; disabled by default.",
        json_schema_extra={"required_capabilities": [CommandCapability.CONTEXT_UPDATE.value]},
    )
    allow_direct_host_fallback: bool = Field(
        default=True,
        description="Allow approved harness-owned host retries after eligible sandbox failures.",
        json_schema_extra={"required_capabilities": [CommandCapability.CONTEXT_UPDATE.value]},
    )
    yolo: bool = Field(
        default=False,
        description="Approve eligible requests without confirmation; "
        "host commands can bypass the sandbox.",
        json_schema_extra={"required_capabilities": [CommandCapability.CONTEXT_UPDATE.value]},
    )
    yolo_auto_approve_host_fallback: bool = Field(
        default=False,
        description="With YOLO active, "
        "approve eligible sandbox failures for a one-time host retry.",
        json_schema_extra={"required_capabilities": [CommandCapability.CONTEXT_UPDATE.value]},
    )
    compaction_mode: CompactionMode = Field(
        default=constants.DEFAULT_COMPACTION_MODE,
        description="Use a reusable generation prefix or an isolated portable summary.",
        json_schema_extra={"required_capabilities": [CommandCapability.CONTEXT_UPDATE.value]},
    )
    compaction_reserve_tokens: Annotated[
        int | None,
        BeforeValidator(_validate_compaction_reserve),
    ] = Field(
        default=None,
        gt=0,
        description="Optional minimum context headroom before automatic compaction.",
        json_schema_extra={"required_capabilities": [CommandCapability.CONTEXT_UPDATE.value]},
    )
    prompt_on_recoverable_error: bool = Field(
        default=True,
        json_schema_extra={"required_capabilities": [CommandCapability.CONTEXT_UPDATE.value]},
    )
    max_agent_turns: int = Field(
        default=constants.DEFAULT_AGENT_MAX_TURNS,
        ge=0,
        json_schema_extra={"required_capabilities": [CommandCapability.CONTEXT_UPDATE.value]},
    )


class ConversationSettings(BaseModel):
    """Configure how plain text is admitted while an agent run is active.

    Args:
        input_mode (ConversationInputMode): Whether active-run text is queued or steers the run.
            Defaults to ``queue``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_mode: ConversationInputMode = Field(
        default=constants.DEFAULT_CONVERSATION_INPUT_MODE,
        description="Route plain text during an active run to the queue or steering priority.",
        json_schema_extra={"required_capabilities": [CommandCapability.SESSION_IDLE.value]},
    )


class WebSettings(BaseModel):
    """Configure web-content retrieval."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    user_agent: str = Field(
        default=constants.DEFAULT_USER_AGENT,
        json_schema_extra={"required_capabilities": [CommandCapability.CONTEXT_UPDATE.value]},
    )


class ContextSettings(BaseModel):
    """Configure automatic environment disclosure and the clock default.

    Args:
        mode (Literal["basic", "off"]): Whether to supply automatic environment facts.
        show_timezone (bool): Include the timezone name and offset in the environment suffix.
        show_country (bool): Include the configured or detected locale country when available.
        show_workspace_path (bool): Include the resolved tool directory when disclosure is on.
        timezone (str | None): IANA timezone override, or None to use the client or host timezone.
        country (str | None): Two-letter country override, or None to use the locale region.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["basic", "off"] = "basic"
    show_timezone: bool = True
    show_country: bool = False
    show_workspace_path: bool = False
    timezone: Annotated[str, AfterValidator(validate_timezone)] | None = None
    country: Annotated[str, Field(pattern=r"^[A-Za-z]{2}$"), AfterValidator(str.upper)] | None = (
        None
    )


class ToolSettings(BaseModel):
    """Configure built-in tool execution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sandbox_environment: SandboxEnvironment = Field(
        default_factory=dict,
        description="Literal variables and private output paths for sandboxed commands.",
        json_schema_extra={"required_capabilities": [CommandCapability.CONTEXT_UPDATE.value]},
    )
    sandbox_path_aliases: tuple[str, ...] = Field(
        default=(),
        description="Exact directory aliases into already approved readable roots.",
        json_schema_extra={"required_capabilities": [CommandCapability.CONTEXT_UPDATE.value]},
    )

    command_job_runtime_limit_seconds: CommandRuntimeLimit = Field(
        default=constants.DEFAULT_COMMAND_JOB_RUNTIME_LIMIT_SECONDS,
        json_schema_extra={"required_capabilities": [CommandCapability.CONTEXT_UPDATE.value]},
    )
    command_max_wait_seconds: CommandWaitCap = Field(
        default=constants.DEFAULT_COMMAND_MAX_WAIT_SECONDS,
        json_schema_extra={"required_capabilities": [CommandCapability.CONTEXT_UPDATE.value]},
    )
    command_default_initial_wait_seconds: CommandWait | None = Field(
        default=None,
        description="Initial command wait. Leave unset to use the built-in wait within the cap.",
        json_schema_extra={"required_capabilities": [CommandCapability.CONTEXT_UPDATE.value]},
    )
    command_default_poll_wait_seconds: CommandWait | None = Field(
        default=None,
        description="Command poll wait. Leave unset to use the built-in wait within the cap.",
        json_schema_extra={"required_capabilities": [CommandCapability.CONTEXT_UPDATE.value]},
    )

    def command_timing(self) -> dict[str, float]:
        """Resolve timings for execution and model-visible tool definitions.

        Returns:
            dict[str, float]: The job runtime limit, both resolved waits, and the per-call cap.
        """
        maximum = self.command_max_wait_seconds
        return {
            "command_job_runtime_limit_seconds": self.command_job_runtime_limit_seconds,
            "command_max_wait_seconds": maximum,
            "command_default_initial_wait_seconds": CommandTiming.resolve_wait(
                self.command_default_initial_wait_seconds,
                default=constants.DEFAULT_COMMAND_INITIAL_WAIT_SECONDS,
                maximum=maximum,
            ),
            "command_default_poll_wait_seconds": CommandTiming.resolve_wait(
                self.command_default_poll_wait_seconds,
                default=constants.DEFAULT_COMMAND_POLL_WAIT_SECONDS,
                maximum=maximum,
            ),
        }


class LoggingSettings(BaseModel):
    """Configure operational logging."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = (
        constants.DEFAULT_OPERATIONAL_LOG_LEVEL
    )
    max_bytes: int = Field(default=constants.DEFAULT_OPERATIONAL_LOG_BYTES, gt=0)
    backup_count: int = Field(default=constants.DEFAULT_OPERATIONAL_LOG_BACKUPS, ge=0)


class TelemetrySettings(BaseModel):
    """Configure telemetry batching and shutdown."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    queue_capacity: int = Field(default=constants.DEFAULT_TELEMETRY_QUEUE_CAPACITY, gt=0)
    batch_size: int = Field(default=constants.DEFAULT_TELEMETRY_BATCH_SIZE, gt=0)
    flush_seconds: float = Field(
        default=constants.DEFAULT_TELEMETRY_FLUSH_SECONDS,
        gt=0,
        le=TIMEOUT_MAX,
    )
    shutdown_timeout: float = Field(
        default=constants.DEFAULT_TELEMETRY_SHUTDOWN_TIMEOUT,
        gt=0,
        le=TIMEOUT_MAX,
    )
    sqlite_busy_timeout_ms: int = Field(
        default=constants.DEFAULT_TELEMETRY_SQLITE_BUSY_TIMEOUT_MS,
        gt=0,
    )


class ApplicationSettings(BaseModel):
    """Represent the immutable effective application configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    config_version: int = Field(
        default=CONFIGURATION_VERSION,
        ge=CONFIGURATION_VERSION,
        le=CONFIGURATION_VERSION,
        strict=True,
    )
    backend: BackendSettings = BackendSettings()
    conversation: ConversationSettings = ConversationSettings()
    app: AppSettings = AppSettings()
    context: ContextSettings = ContextSettings()
    web: WebSettings = WebSettings()
    tools: ToolSettings = ToolSettings()
    logging: LoggingSettings = LoggingSettings()
    telemetry: TelemetrySettings = TelemetrySettings()


@dataclass(frozen=True)
class ConfigurationEntry:
    """Describe one user-configurable effective value.

    Args:
        path (str): Dot-separated setting path.
        value (object): Redacted effective value.
        source (str): Source currently supplying the effective value.
        default (object): Redacted built-in default value.
        description (str): Human-readable setting description.
        choices (tuple[object, ...]): Finite allowed values, when applicable.
        secret (bool): Whether input and output must be treated as sensitive.
        required_capabilities (frozenset[CommandCapability]): Runtime capabilities required to
            change this setting. Defaults to requiring an idle session.
    """

    path: str
    value: object
    source: str
    default: object
    description: str
    choices: tuple[object, ...]
    secret: bool
    required_capabilities: frozenset[CommandCapability] = frozenset(
        {CommandCapability.SESSION_IDLE},
    )
