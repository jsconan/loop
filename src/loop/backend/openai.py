"""Adapt OpenAI-compatible APIs to conversation response events."""

import asyncio
import json
import os
import re
from base64 import b64decode
from collections.abc import (
    AsyncIterator,
    Callable,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import aclosing, closing, contextmanager, nullcontext
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from inspect import isawaitable
from math import isfinite
from mimetypes import guess_type
from time import monotonic
from typing import Any, Literal, cast

import httpx
from openai import (
    APIConnectionError,
    APIResponseValidationError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    DefaultAsyncHttpxClient,
    DefaultHttpxClient,
    OpenAI,
    OpenAIError,
)
from openai.types.model import Model as OpenAIModel
from openai.types.responses import EasyInputMessageParam as OpenAIMessageParam
from openai.types.responses import FunctionToolParam as OpenAIFunctionToolParam
from openai.types.responses import Response as OpenAIResponse
from openai.types.responses import ResponseCompletedEvent as OpenAIResponseCompletedEvent
from openai.types.responses import ResponseFailedEvent as OpenAIResponseFailedEvent
from openai.types.responses import (
    ResponseFunctionCallArgumentsDeltaEvent as OpenAIFunctionArgumentsDeltaEvent,
)
from openai.types.responses import ResponseFunctionToolCall as OpenAIFunctionToolCall
from openai.types.responses import ResponseFunctionToolCallParam as OpenAIFunctionToolCallParam
from openai.types.responses import ResponseIncompleteEvent as OpenAIResponseIncompleteEvent
from openai.types.responses import ResponseInputFileParam as OpenAIInputFileParam
from openai.types.responses import ResponseInputItemParam as OpenAIInputItemParam
from openai.types.responses import ResponseInputTextParam as OpenAIInputTextParam
from openai.types.responses import ResponseOutputItem as OpenAIResponseOutputItem
from openai.types.responses import ResponseOutputItemAddedEvent as OpenAIOutputItemAddedEvent
from openai.types.responses import ResponseOutputItemDoneEvent as OpenAIOutputItemDoneEvent
from openai.types.responses import ResponseOutputMessage as OpenAIOutputMessage
from openai.types.responses import ResponseReasoningItem as OpenAIReasoningItem
from openai.types.responses import ResponseReasoningItemParam as OpenAIReasoningItemParam
from openai.types.responses import (
    ResponseReasoningSummaryTextDeltaEvent as OpenAIReasoningSummaryDeltaEvent,
)
from openai.types.responses import ResponseReasoningTextDeltaEvent as OpenAIReasoningDeltaEvent
from openai.types.responses import ResponseStreamEvent as OpenAIResponseStreamEvent
from openai.types.responses import ResponseTextDeltaEvent as OpenAITextDeltaEvent
from openai.types.responses.response_input_item_param import (
    FunctionCallOutput as OpenAIFunctionCallOutputParam,
)
from openai.types.responses.response_reasoning_item_param import Content as OpenAIReasoningContent
from openai.types.responses.response_reasoning_item_param import Summary as OpenAIReasoningSummary
from pydantic import TypeAdapter, ValidationError

from .. import constants
from ..models import (
    AnswerCompleted,
    AnswerDelta,
    CompactionContextItem,
    CompactionItem,
    CompactionResult,
    ContextReference,
    ConversationItem,
    DeveloperInput,
    FileInputMode,
    Hyperparameter,
    HyperparameterPolicy,
    InstructionLayout,
    Message,
    ModelContextItem,
    ModelInfo,
    Reasoning,
    ReasoningCompleted,
    ReasoningConfiguration,
    ReasoningDelta,
    ReasoningEffort,
    RepetitionDetection,
    ResponseCompleted,
    ResponseEvent,
    ResponseMetadata,
    RetentionPolicy,
    StructuredOutputFormat,
    StructuredOutputMode,
    StructuredOutputTransport,
    StructuredOutputValidationError,
    ToolCall,
    ToolCallArgumentsDelta,
    ToolCallCompleted,
    ToolDefinition,
    ToolResult,
    Usage,
)
from ..telemetry import ModelInputPolicy, telemetry_activity, telemetry_trace_event
from ..utils import (
    GenerationStop,
    GenerationWatchdog,
    base64_encode,
    data_url,
    encode_content_cursor,
    get_binary,
    payload_digest,
    run_in_worker_async,
    sha256_digest,
    snippet,
    validate_term,
)
from .backend import Backend, CompactionPrompt, GenerationHyperparameters
from .capabilities import EndpointCapabilities, read_capabilities
from .chat import ChatDecoder, ChatReply
from .errors import (
    BackendAuthenticationError,
    BackendBadRequestError,
    BackendCompactionInputLimitError,
    BackendCompactionRefusedError,
    BackendConflictError,
    BackendConnectionError,
    BackendError,
    BackendGenerationLimitError,
    BackendModelNotFoundError,
    BackendNotFoundError,
    BackendOutputLimitError,
    BackendPermissionDeniedError,
    BackendRateLimitError,
    BackendRepetitionError,
    BackendRequestFormatChangedError,
    BackendResponseError,
    BackendServerError,
    BackendStatusError,
    BackendTimeoutError,
)
from .openai_trace import OpenAIWireTrace
from .trace import GenerationTrace
from .utils import estimate_context, project_context

_ReasoningChannel = Literal["content", "summary"]
type _StructuredRequest = tuple[str, bool, frozenset[str]]
type _CompactionCount = tuple[tuple[object, str], int, float]


_OPENAI_API_BASE = "https://api.openai.com"
_OPENAI_API_URL = f"{_OPENAI_API_BASE}/v1"
_GPT_VERSION = re.compile(r"gpt-([0-9]+)(?:\.([0-9]+))?(?:-|$)")
_INVALID_JSON = (json.JSONDecodeError, UnicodeDecodeError, RecursionError)
_TOKEN_COUNT_OPTIONS = {"timeout": 2.0, "max_retries": 0}
# Compatible endpoints may reserve control tokens beyond the counted prompt.
_OUTPUT_FRAMING_TOKENS = 16
_RESPONSES_MIN_OUTPUT_TOKENS = 16
_METADATA_MAX_BYTES = 2 * 1024 * 1024
_HEALTH_PROBE_TIMEOUT_SECONDS = 3.0
_ROUTE_ERROR_BYTES = 8192
_RESPONSES_ROUTE_REJECTION = re.compile(
    r"Unexpected endpoint or method\. \(POST /(?:[^ ()]+/)?responses\)",
)
_INPUT_CONTEXT_LIMIT_MESSAGE = re.compile(
    r"This model's maximum context length is \d+ tokens\. However, your prompt contains "
    r"\d+ input tokens, which exceeds this limit\b",
)
_REJECTED_PARAMETER = (
    "unsupported",
    "not supported",
    "unknown parameter",
    "unrecognized parameter",
    "does not support",
    "not allowed",
    "cannot be set with",
    "extra inputs are not permitted",
)
_CHAT_REPLAY_ITEMS = frozenset({"message", "reasoning", "function_call", "function_call_output"})
_MODEL_METADATA_OPERATIONS = ("api/v1/models", "props", "api/ps")
_APPLICATION_CONTEXT_OPEN = "<loop_application_context>"
_APPLICATION_CONTEXT_CLOSE = "</loop_application_context>"
_UNKNOWN_CAPABILITIES = EndpointCapabilities()
_CAPABILITY_CACHE_SECONDS = 60.0
_EFFORT_LIST = TypeAdapter(tuple[ReasoningEffort, ...])
_UPDATE_EFFORT_PATH = re.compile(r"input\[([0-9]{1,9})\]\.reasoning\.effort")
_REASONING_NAMES = ("reasoning", "reasoning_effort", "reasoning.effort")
_LEGACY_CONTROL_REJECTION = (
    r"^\s*(?:(?:unsupported|unknown|unrecognized)\s+(?:(?:parameter|value)\s*)?"
    r":?\s*{field}|{field}\s+(?:is\s+)?"
    r"(?:unsupported|not supported|not allowed|cannot be set with)\b"
    r"|(?:this|the selected) model does not support {field})"
)
_LEGACY_REASONING_REJECTION = re.compile(
    _LEGACY_CONTROL_REJECTION.format(
        field=r"['\x22`]?reasoning(?:_effort|\.effort)?(?![\w.])['\x22`]?",
    ),
)
_LEGACY_TEMPERATURE_REJECTION = re.compile(
    _LEGACY_CONTROL_REJECTION.format(field=r"['\x22`]?temperature(?![\w.])['\x22`]?"),
)
_REJECTED_EFFORT_VALUE = ("invalid value", "must be one of", "input should be")
_CONTROL_REJECTION_CODES = ("unsupported_parameter", "unsupported_value", "invalid_value")


@dataclass(slots=True)
class _GenerationRoute:
    """Track the wire and rejected controls during a single generation."""

    chat: bool
    schema_error: APIStatusError | None = None
    rejected_reasoning: set[tuple[bool, int | None]] = dataclass_field(default_factory=set)
    declared_reasoning_warnings: set[int | None] = dataclass_field(default_factory=set)


@dataclass(frozen=True, slots=True)
class _NativeEffortOptions:
    """Cache model-specific options and the proven template request dialect."""

    expires: float
    efforts: tuple[ReasoningEffort, ...] | None = None
    template: bool = False


@dataclass(frozen=True, slots=True)
class _GenerationReply:
    """Keep the received stream or response with the effort submitted for that attempt."""

    response: Any
    reasoning: ReasoningConfiguration | None

    def annotate(self, event: ResponseEvent) -> ResponseEvent:
        """Attach the submitted effort to terminal metadata.

        Args:
            event (ResponseEvent): Normalized event from the associated response.

        Returns:
            ResponseEvent: Event with submitted reasoning recorded when terminal.
        """
        if isinstance(event, ResponseCompleted):
            event.submitted_reasoning = self.reasoning
        return event


class OpenAIBackend(Backend):
    """Adapt an OpenAI-compatible API to conversation models and events.

    Keep each asynchronous client on the event loop that first initializes it, including for
    later requests and cleanup. Synchronous operations use a separate client.

    Args:
        default_model (str | None): Model identifier used when a request does not specify one.
        base_url (str | None): Base URL of the OpenAI-compatible backend.
        api_key (str | None): API key used privately by the backend client.
        context_window (int | None): Optional ceiling on the discovered deployed context limit.
        file_input_mode (FileInputMode | None): How referenced text files cross the
            API boundary. ``"text"`` is portable across OpenAI-compatible servers; ``"native"``
            uses OpenAI ``input_file`` parts. Defaults to ``"text"`` when ``base_url`` is set and
            ``"native"`` otherwise.
        structured_output_mode (StructuredOutputMode): Structured-output
            transport. Auto prefers native JSON Schema and falls back to prompt guidance when a
            compatible backend rejects the native parameter.
        structured_output_max_retries (int): Number of corrective generations after a structured
            response fails local validation.
        max_retries (int): Number of automatic SDK retries for transient request failures.
        request_timeout_seconds (float): Maximum idle time for one provider request or stream.
        max_generation_seconds (float | None): Optional explicit total deadline for one streamed
            generation. Defaults to no deadline because productive local inference may be slow.
        max_response_chars (int | None): Optional explicit answer and reasoning character budget.
            Defaults to no budget because valid artifacts can be large.
        max_output_tokens (int | None): Optional provider-enforced output-token limit.
        repetition_detection (str): Repetition protection policy for optional server extensions
            and the portable client detector.
        repetition_penalty (float | None): Optional server-side sampling extension.
        repetition_min_pattern_size (int): Smallest repeated exact suffix to detect.
        repetition_max_pattern_size (int): Largest repeated exact suffix to detect.
        repetition_min_count (int): Adjacent suffix repetitions required to stop.
        hyperparameter_policy (HyperparameterPolicy): Whether to omit unsupported sampling
            controls such as temperature or preserve their errors. Reasoning has its own fallback.
        retention_policy (RetentionPolicy | None): Provider retention capability. Defaults to
            requiring ``store=False`` for OpenAI and provider-managed retention for custom URLs.
        async_client_factory (Callable[[], httpx.AsyncClient] | None): Create a fresh backend-owned
            HTTP client for async SDK traffic. Defaults to the SDK client without redirects.

    Raises:
        ValueError: If a configured value is invalid.
    """

    _client: OpenAI | None
    _async_client: AsyncOpenAI | None
    _async_client_loop: asyncio.AbstractEventLoop | None
    _configured_context_window: int | None
    _context_windows: dict[str, tuple[float, int | None]]
    _file_input_mode: FileInputMode
    _file_projection: ContextVar[FileInputMode | None]
    _request_validators: ContextVar[tuple[Callable[[], None], ...]]
    _generation_dispatched: ContextVar[Callable[[], None] | None]
    _state_namespace: str | None
    _structured_output_mode: StructuredOutputMode
    _structured_output_max_retries: int
    _prompt_structured_requests: set[_StructuredRequest]
    _max_retries: int
    _request_timeout_seconds: float
    _max_generation_seconds: float | None
    _max_response_chars: int | None
    _max_output_tokens: int | None
    _repetition_detection: RepetitionDetection
    _repetition_penalty: float | None
    _repetition_min_pattern_size: int
    _repetition_max_pattern_size: int
    _repetition_min_count: int
    _hyperparameter_policy: HyperparameterPolicy
    _retention_policy: RetentionPolicy
    _unsupported_hyperparameters: dict[tuple[str, bool | None], set[str]]
    _unsupported_extensions: dict[tuple[str, bool], set[str]]
    _unavailable_count_routes: dict[tuple[str, str], float]
    _declared_hyperparameters: dict[str, frozenset[str]]
    _declared_efforts: dict[str, tuple[ReasoningEffort, ...]]
    _native_efforts: dict[str, _NativeEffortOptions]
    _hyperparameter_discovery_attempted: set[str]
    _model_metadata_contracts: dict[str, str]
    _unavailable_metadata: dict[str, float]
    _endpoint_capabilities: EndpointCapabilities
    _endpoint_capabilities_expire: float
    _chat_only: set[str]
    _leading_guidance_only: set[str]
    _native_instruction_roles: dict[str, Literal["developer", "system"]]
    _checkpointed_prompt_models: set[str]
    _compaction_counts: dict[FileInputMode, tuple[_CompactionCount, ...]]
    _native_compaction_observations: dict[str, tuple[float, bool]]
    _unavailable_chat: dict[str, float]
    _chat_schema: set[tuple[str, bool]]
    _chat_completion_limit: set[str]
    _chat_without_usage: set[str]
    _schema_annotation_keys = frozenset(
        {"description", "title", "$comment", "default", "const", "enum", "examples"},
    )
    _schema_named_subschema_keys = frozenset(
        {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"},
    )
    _model_input_policy: ModelInputPolicy

    def __init__(
        self,
        *,
        default_model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        context_window: int | None = None,
        file_input_mode: FileInputMode | None = None,
        structured_output_mode: StructuredOutputMode = (constants.DEFAULT_STRUCTURED_OUTPUT_MODE),
        structured_output_max_retries: int = constants.DEFAULT_STRUCTURED_OUTPUT_MAX_RETRIES,
        max_retries: int = constants.DEFAULT_MAX_RETRIES,
        request_timeout_seconds: float = constants.DEFAULT_REQUEST_TIMEOUT_SECONDS,
        max_generation_seconds: float | None = constants.DEFAULT_MAX_GENERATION_SECONDS,
        max_response_chars: int | None = constants.DEFAULT_MAX_RESPONSE_CHARS,
        max_output_tokens: int | None = None,
        repetition_detection: RepetitionDetection = "auto",
        repetition_penalty: float | None = None,
        repetition_min_pattern_size: int = constants.DEFAULT_REPETITION_MIN_PATTERN_SIZE,
        repetition_max_pattern_size: int = constants.DEFAULT_REPETITION_MAX_PATTERN_SIZE,
        repetition_min_count: int = constants.DEFAULT_REPETITION_MIN_COUNT,
        hyperparameter_policy: HyperparameterPolicy = (constants.DEFAULT_HYPERPARAMETER_POLICY),
        retention_policy: RetentionPolicy | None = None,
        async_client_factory: Callable[[], httpx.AsyncClient] | None = None,
    ) -> None:
        base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        super().__init__(base_url=base_url, default_model=default_model, api_key=api_key)
        self._client = None
        self._async_client = None
        self._async_client_loop = None
        self._async_client_factory = async_client_factory
        self._wire_trace: OpenAIWireTrace | None = None
        self._configured_context_window = context_window
        self._file_input_mode = self.resolve_file_input_mode(file_input_mode)
        self._file_projection = ContextVar("loop_file_projection", default=None)
        self._request_validators = ContextVar("loop_request_validators", default=())
        self._generation_dispatched = ContextVar("loop_generation_dispatched", default=None)
        namespace = (os.environ.get("OPENAI_ORG_ID"), os.environ.get("OPENAI_PROJECT_ID"))
        self._state_namespace = sha256_digest(json.dumps(namespace)) if any(namespace) else None
        self._context_windows = {}
        self._structured_output_mode = structured_output_mode
        self._structured_output_max_retries = structured_output_max_retries
        self._prompt_structured_requests = set()
        self._max_retries = max_retries
        self._request_timeout_seconds = request_timeout_seconds
        self._max_generation_seconds = max_generation_seconds
        self._max_response_chars = max_response_chars
        self._max_output_tokens = max_output_tokens
        self._repetition_detection = repetition_detection
        self._repetition_penalty = repetition_penalty
        self._repetition_min_pattern_size = repetition_min_pattern_size
        self._repetition_max_pattern_size = repetition_max_pattern_size
        self._repetition_min_count = repetition_min_count
        self._hyperparameter_policy = hyperparameter_policy
        if retention_policy is None:
            retention_policy = "required_false" if self.base_url is None else "provider_managed"
        self._retention_policy = retention_policy
        self._unsupported_hyperparameters = {}
        self._unsupported_extensions = {}
        self._unavailable_count_routes = {}
        self._declared_hyperparameters = {}
        self._declared_efforts = {}
        self._native_efforts = {}
        self._hyperparameter_discovery_attempted = set()
        self._model_metadata_contracts = {}
        self._unavailable_metadata = {}
        self._endpoint_capabilities = _UNKNOWN_CAPABILITIES
        self._endpoint_capabilities_expire = 0.0
        self._chat_only = set()
        self._leading_guidance_only = set()
        self._native_instruction_roles = {}
        self._checkpointed_prompt_models = set()
        self._compaction_counts = {}
        self._native_compaction_observations = {}
        self._unavailable_chat = {}
        self._chat_schema = set()
        self._chat_completion_limit = set()
        self._chat_without_usage = set()
        registered_secrets = (api_key,) if api_key and api_key != constants.DEFAULT_API_KEY else ()
        self._model_input_policy = ModelInputPolicy(
            registered_secrets,
            reporter=self._report_model_input_redactions,
        )
        self._validate_attributes()

    @property
    def route(self) -> str:
        """Identify the deployment and known state namespace.

        Returns:
            str: Credential-free route identifier.
        """
        route = super().route
        return f"{route}:{self._state_namespace}" if self._state_namespace else route

    @property
    def file_input_mode(self) -> FileInputMode:
        """Return the configured default attachment representation.

        Returns:
            FileInputMode: Native attachments or text projection.
        """
        return self._file_input_mode

    def resolve_file_input_mode(self, mode: FileInputMode | None) -> FileInputMode:
        """Resolve automatic file projection using the public endpoint contract.

        Args:
            mode (FileInputMode | None): Explicit override, or None for the deployed default.

        Returns:
            FileInputMode: Native attachment or text projection.
        """
        return mode or ("native" if self.base_url is None else "text")

    @contextmanager
    def file_projection(self, mode: FileInputMode | None) -> Iterator[None]:
        """Use a pinned attachment projection for the current request.

        Args:
            mode (FileInputMode | None): Pinned projection, or the configured default.

        Yields:
            None: Request scope, isolated from concurrent requests and auxiliary tasks.
        """
        token = self._file_projection.set(mode)
        try:
            yield
        finally:
            self._file_projection.reset(token)

    @contextmanager
    def request_validation(self, validate: Callable[[], None]) -> Generator[None]:
        """Recheck admission after discovery and before each adapter submission of history.

        Args:
            validate (Callable[[], None]): Guard to apply alongside any enclosing request's guards.

        Yields:
            None: Request scope, isolated from other tasks sharing the backend.
        """
        token = self._request_validators.set((*self._request_validators.get(), validate))
        try:
            yield
        finally:
            self._request_validators.reset(token)

    def _validate_input_submission(self, validate_target: Callable[[], None] | None = None) -> None:
        """Apply the target check at the transport boundary."""
        for validator in self._request_validators.get():
            validator()
        if validate_target is not None:
            validate_target()

    @contextmanager
    def generation_dispatch(self, started: Callable[[], None]) -> Generator[None]:
        """Notify the caller at SDK submission after route discovery and validation.

        Args:
            started (Callable[[], None]): Notification immediately before each SDK submission.

        Yields:
            None: Request scope, isolated from other tasks sharing the backend.
        """
        token = self._generation_dispatched.set(started)
        try:
            yield
        finally:
            self._generation_dispatched.reset(token)

    def instruction_layout(self, model: str) -> InstructionLayout:
        """Select the application instruction placement supported by this route.

        Args:
            model (str): Requested model identifier.

        Returns:
            InstructionLayout: Verified request layout for the selected model.
        """
        if self.base_url is not None:
            return (
                "inline"
                if model in self._native_instruction_roles
                and self.supports_trailing_guidance(model)
                else "leading"
            )
        match = _GPT_VERSION.match(model)
        if match and (int(match[1]), int(match[2] or 0)) >= (6, 2):
            return "suffix"
        return "inline"

    def supports_trailing_guidance(self, model: str) -> bool:
        """Use a trailing application message unless the compatible deployment rules it out.

        Args:
            model (str): Requested model identifier.

        Returns:
            bool: Whether to append request-local guidance on the compatible route.
        """
        return self.base_url is not None and model not in self._leading_guidance_only

    def retains_request_guidance(self, model: str) -> bool:
        """Retain guidance before checkpoints on a compatible native generation route.

        Args:
            model (str): Requested model identifier.

        Returns:
            bool: Whether to replay earlier request guidance to preserve turn checkpoints.
        """
        return (
            model in self._checkpointed_prompt_models and self.instruction_layout(model) == "inline"
        )

    def supports_reasoning_updates(self, model: str) -> bool:
        """Check whether the selected Responses route accepts configuration updates.

        Args:
            model (str): Requested model identifier.

        Returns:
            bool: Whether an effort change can be represented as an input item.
        """
        match = _GPT_VERSION.match(model)
        return self.base_url is None and match is not None and int(match[1]) >= 6

    @property
    def preserves_compacted_reasoning(self) -> bool:
        """Report the default endpoint's verified reasoning continuation capability.

        Returns:
            bool: Whether native compaction preserves reasoning in the retained tail.
        """
        return self.base_url is None

    def _allows_native_checkpoint(self, prefix: bool) -> bool:
        """Require a known contract to retain leading items or guarantee no storage."""
        return self.base_url is None or (
            not prefix and self._retention_policy == "provider_managed"
        )

    def native_compaction_support(self, model: str, *, prefix: bool = False) -> bool | None:
        """Resolve native support from replay policy and provider evidence.

        Args:
            model (str): Requested model identifier.
            prefix (bool): Whether canonical items precede the replacement block.

        Returns:
            bool | None: Whether native compaction is supported. None indicates that native
                compaction is eligible to try but has not been confirmed.
        """
        advertised = self._endpoint_capabilities.native_compaction
        if (
            model in self._chat_only
            or not self._allows_native_checkpoint(prefix)
            or advertised is False
        ):
            return False
        expires, supported = self._native_compaction_observations.get(model, (0.0, False))
        if monotonic() < expires:
            return supported
        return True if self.base_url is None else advertised

    def _remember_native_compaction(self, model: str, *, supported: bool) -> None:
        """Retain a successful native replay or route rejection for a capability interval."""
        self._native_compaction_observations[model] = (
            monotonic() + _CAPABILITY_CACHE_SECONDS,
            supported,
        )

    def _compaction_preview(
        self,
        items: Iterable[ModelContextItem],
        capacity: int,
        model: str,
        prefix: bool,
        checkpoint_items: int,
    ) -> int | list[Message]:
        """Select native headroom or the countable portable prompt."""
        if self.native_compaction_support(model, prefix=prefix) is True:
            return capacity - estimate_context(self._compaction_input(items))
        return super()._compaction_preview(items, capacity, model, prefix, checkpoint_items)

    def _project_compaction_item(self, item: ModelContextItem) -> dict | None:
        """Apply model-input policy before encoding the standalone transcript."""
        projected = super()._project_compaction_item(item)
        if projected is None:
            return None
        if isinstance(item, ToolCall):
            projected["arguments"] = self._prepared_tool_text(item.arguments)
        elif isinstance(item, ToolResult):
            projected["output"] = self._prepared_tool_text(item.output, read_result=True)
        return cast(dict, self._model_input_policy.apply(projected))

    def token_count_scope(self, model: str) -> object:
        """Identify the active generation renderer used to count input tokens.

        Args:
            model (str): Model selected for the request.

        Returns:
            object: Comparable format state for validating and reusing a count.
        """
        capabilities = self._endpoint_capabilities
        return (
            model in self._chat_only,
            self.supports_trailing_guidance(model),
            self._native_instruction_roles.get(model),
            self.retains_request_guidance(model),
            capabilities.responses,
            capabilities.chat,
            capabilities.template,
            capabilities.tokenizer_tools,
            self._model_metadata_contracts.get(model),
            self._reasoning_efforts(model),
            bool((native := self._native_efforts.get(model)) and native.template),
        )

    def preserves_prefix_rendering(
        self,
        changes: Iterable[ModelContextItem],
        model: str,
    ) -> bool:
        """Check whether trailing items keep the prefix on the same generation API.

        Args:
            changes (Iterable[ModelContextItem]): Items between the two input boundaries.
                File references may be unhydrated.
            model (str): Model rendering the input.

        Returns:
            bool: Whether the changed items preserve the shared prefix's rendering.
        """
        if model in self._chat_only:
            return not any(self._requires_responses(item) for item in changes)
        capabilities = self._endpoint_capabilities
        different_media = capabilities.chat.media ^ capabilities.responses.media
        if not different_media - {"input_image"}:
            return super().preserves_prefix_rendering(changes, model)
        mode = self._file_projection.get() or self._file_input_mode
        return not any(
            self._requires_responses(item)
            or isinstance(item, Message)
            and any(
                reference.kind == "file"
                and reference.included_bytes
                and reference.tail_start_byte is None
                and (mode == "native" or not (reference.media_type or "").startswith("text/"))
                for reference in item.context
            )
            for item in changes
        )

    def _count_compaction_prompt(
        self,
        prompt: list[ModelContextItem],
        model: str,
        hyperparameters: GenerationHyperparameters | None,
    ) -> int | None:
        """Reuse a recent count for the same portable wire request."""
        mode, digest, count = self._cached_compaction_count(prompt, model, hyperparameters)
        if count is None:
            count = super()._count_compaction_prompt(prompt, model, hyperparameters)
            self._remember_compaction_count(mode, digest, model, count)
        return count

    async def _count_compaction_prompt_async(
        self,
        prompt: list[ModelContextItem],
        model: str,
        hyperparameters: GenerationHyperparameters | None,
    ) -> int | None:
        """Reuse a recent count across asynchronous scheduling and compaction."""
        mode, digest, count = self._cached_compaction_count(prompt, model, hyperparameters)
        if count is None:
            count = await super()._count_compaction_prompt_async(prompt, model, hyperparameters)
            self._remember_compaction_count(mode, digest, model, count)
        return count

    def _cached_compaction_count(
        self,
        prompt: list[ModelContextItem],
        model: str,
        hyperparameters: GenerationHyperparameters | None,
    ) -> tuple[FileInputMode, str, int | None]:
        """Key the portable count to the payload, render contract, and file projection."""
        mode = self._file_projection.get() or self._file_input_mode
        effort = hyperparameters.reasoning_effort if hyperparameters else None
        digest = payload_digest((model, effort, [project_context(item) for item in prompt]))
        key = self.token_count_scope(model), digest
        now = monotonic()
        for cached_key, count, expires in self._compaction_counts.get(mode, ()):
            if cached_key == key and now < expires:
                return mode, digest, count
        return mode, digest, None

    def _remember_compaction_count(
        self,
        mode: FileInputMode,
        digest: str,
        model: str,
        count: int | None,
    ) -> None:
        """Keep two counts per file projection so an older preview can size the first batch."""
        if count is not None:
            key = self.token_count_scope(model), digest
            current = key, count, monotonic() + _CAPABILITY_CACHE_SECONDS
            previous = next(
                (entry for entry in self._compaction_counts.get(mode, ()) if entry[0] != key),
                None,
            )
            self._compaction_counts[mode] = (
                (current, previous) if previous is not None else (current,)
            )

    def can_replay_checkpoint(
        self,
        items: Iterable[CompactionItem],
        model: str,
        *,
        prefix: bool = False,
    ) -> bool:
        """Validate native protocol, state namespace, model, and policy before replay.

        Args:
            items (Iterable[CompactionItem]): Complete checkpoint replacement block.
            model (str): Requested continuation model.
            prefix (bool): Whether canonical items precede the replacement block.

        Returns:
            bool: Whether every checkpoint item can be sent without modification.
        """
        return all(
            isinstance(item, Message)
            or model not in self._chat_only
            and self._allows_native_checkpoint(prefix)
            and self._can_replay_item(item, model)
            for item in items
        )

    def _can_replay_item(self, item: CompactionContextItem, model: str) -> bool:
        """Check one serialized replacement item without rewriting its contents."""
        if (item.route, item.model) != (self.route, model):
            return False
        data = item.data
        if not self._valid_native_item(data):
            return False
        fields = dict(data)
        if self.base_url is None:
            fields.pop("encrypted_content", None)
        return self._model_input_policy.apply(fields) == fields and self._safe_native_files(data)

    def _valid_native_item(self, data: dict) -> bool:
        """Accept replayable Responses item shapes on the current deployment."""
        kind = data.get("type")
        if kind == "compaction":
            return isinstance(data.get("encrypted_content"), str) and bool(
                data["encrypted_content"],
            )
        if kind == "message":
            content = data.get("content")
            return data.get("role") in ("user", "assistant") and (
                isinstance(content, str)
                or isinstance(content, list)
                and all(isinstance(part, dict) for part in content)
            )
        return self.base_url is None and kind in (
            "reasoning",
            "function_call",
            "function_call_output",
        )

    def _safe_native_files(self, data: dict) -> bool:
        """Inspect replayable inline text files and reject unknown external file capabilities."""
        content = data.get("content")
        if not isinstance(content, list):
            return True
        for item in content:
            if not isinstance(item, dict):
                return False
            if item.get("type") != "input_file":
                continue
            encoded = item.get("file_data")
            if not isinstance(encoded, str):
                return False
            try:
                decoded = b64decode(encoded.split(",", 1)[-1], validate=True).decode()
            except ValueError, UnicodeError:
                return False
            if self._model_input_policy.apply(decoded) != decoded:
                return False
        return True

    def generation_reserve(self, capacity: int) -> int:
        """Fit the adaptive reserve between the provider minimum and the configured limit.

        Args:
            capacity (int): Context capacity of the selected model.

        Returns:
            int: Capacity reserved for generation.
        """
        reserve = super().generation_reserve(capacity)
        return max(self._minimum_output_tokens, min(reserve, self._max_output_tokens or reserve))

    @property
    def _minimum_output_tokens(self) -> int:
        """Use the documented minimum for the default Responses endpoint."""
        return _RESPONSES_MIN_OUTPUT_TOKENS if self.base_url is None else 1

    def estimate_generation(
        self,
        items: Iterable[ModelContextItem],
        *,
        instructions: str | None,
        tools: tuple[ToolDefinition, ...],
        model: str,
    ) -> int:
        """Estimate policy-prepared input and allow room for expanded tool formatting.

        Args:
            items (Iterable[ModelContextItem]): Context included in generation.
            instructions (str | None): Separate instructions used to render the input.
            tools (tuple[ToolDefinition, ...]): Ordered tool definitions in the request.
            model (str): Model rendering the input.

        Returns:
            int: Estimated input tokens for the requested rendering.
        """

        def prepared(item: ModelContextItem) -> ModelContextItem:
            """Estimate the visible text fields that are filtered during serialization."""
            if not isinstance(item, (Message, DeveloperInput, Reasoning)):
                return item
            fields = {"content": item.content}
            if isinstance(item, Reasoning):
                fields["summary"] = item.summary
            redacted = self._model_input_policy.apply(fields, report=False)
            if redacted == fields:
                return item
            if isinstance(item, DeveloperInput):
                return replace(item, content=redacted["content"])
            return item.model_copy(update=redacted)

        prepared_tools = tuple(
            tool.model_copy(
                update=self._prepared_tool_fields(tool.description, tool.parameters, report=False),
            )
            for tool in tools
        )
        estimated = super().estimate_generation(
            (prepared(item) for item in items),
            instructions=self._model_input_policy.apply(instructions, report=False),
            tools=prepared_tools,
            model=model,
        )
        if prepared_tools and self._model_metadata_contracts.get(model) == "api/v1/models":
            # The base estimate includes the schemas. Reserve extra space for template expansion.
            estimated += estimate_context((), tools=prepared_tools)
        return estimated

    def count_generation(
        self,
        items: list[ModelContextItem],
        *,
        instructions: str | None,
        tools: tuple[ToolDefinition, ...],
        model: str,
        hyperparameters: GenerationHyperparameters | None = None,
    ) -> int | None:
        """Count the prepared request through a supported provider endpoint.

        Args:
            items (list[ModelContextItem]): Model input to measure.
            instructions (str | None): Separate instruction field when supported.
            tools (tuple[ToolDefinition, ...]): Ordered function definitions.
            model (str): Selected model.
            hyperparameters (GenerationHyperparameters | None): Live request controls.

        Returns:
            int | None: Positive provider input count, or None without a usable measurement.
        """
        self._discover_capabilities()
        self._discover_hyperparameters(model, hyperparameters, items)
        scope = self.token_count_scope(model)
        for path, body, field in self._count_requests(
            items,
            instructions,
            tools,
            model,
            hyperparameters,
        ):
            try:
                client = self._get_client()
                self._validate_input_submission()
                self._trace_request(body)
                response = client.post(
                    path,
                    body=body,
                    cast_to=object,
                    options=_TOKEN_COUNT_OPTIONS,
                )
                if field == "prompt":
                    tokenization = self._rendered_tokenization(response, model)
                    if tokenization is None:
                        continue
                    path, body, field = tokenization
                    self._validate_input_submission()
                    self._trace_request(body)
                    response = client.post(
                        path,
                        body=body,
                        cast_to=object,
                        options=_TOKEN_COUNT_OPTIONS,
                    )
            except OpenAIError as error:
                self._record_count_unavailable(model, path, error)
                continue
            except _INVALID_JSON:
                continue
            count = self._count_result(response, field)
            if count:
                return count if self.token_count_scope(model) == scope else None
        return None

    async def count_generation_async(
        self,
        items: list[ModelContextItem],
        *,
        instructions: str | None,
        tools: tuple[ToolDefinition, ...],
        model: str,
        hyperparameters: GenerationHyperparameters | None = None,
    ) -> int | None:
        """Count the prepared request through a supported async provider endpoint.

        Args:
            items (list[ModelContextItem]): Model input to measure.
            instructions (str | None): Separate instruction field when supported.
            tools (tuple[ToolDefinition, ...]): Ordered function definitions.
            model (str): Selected model.
            hyperparameters (GenerationHyperparameters | None): Live request controls.

        Returns:
            int | None: Positive provider input count, or None without a usable measurement.
        """
        await self._discover_capabilities_async()
        await self._discover_hyperparameters_async(model, hyperparameters, items)
        scope = self.token_count_scope(model)
        for path, body, field in self._count_requests(
            items,
            instructions,
            tools,
            model,
            hyperparameters,
        ):
            try:
                client = self._get_async_client()
                self._validate_input_submission()
                self._trace_request(body)
                response = await client.post(
                    path,
                    body=body,
                    cast_to=object,
                    options=_TOKEN_COUNT_OPTIONS,
                )
                if field == "prompt":
                    tokenization = self._rendered_tokenization(response, model)
                    if tokenization is None:
                        continue
                    path, body, field = tokenization
                    self._validate_input_submission()
                    self._trace_request(body)
                    response = await client.post(
                        path,
                        body=body,
                        cast_to=object,
                        options=_TOKEN_COUNT_OPTIONS,
                    )
            except OpenAIError as error:
                self._record_count_unavailable(model, path, error)
                continue
            except _INVALID_JSON:
                continue
            count = self._count_result(response, field)
            if count:
                return count if self.token_count_scope(model) == scope else None
        return None

    def _count_requests(
        self,
        items: list[ModelContextItem],
        instructions: str | None,
        tools: tuple[ToolDefinition, ...],
        model: str,
        hyperparameters: GenerationHyperparameters | None,
    ) -> Iterator[tuple[str, dict, str]]:
        """Try non-inference endpoints that can measure the prepared generation input."""
        base = self.base_url
        responses_path = "/responses/input_tokens"
        chat_path = "/chat/completions/input_tokens"
        render_path = "/responses/render"
        count_responses = (base is None or self._retention_policy != "required_false") and (
            self._can_count(model, responses_path)
        )
        chat_allowed = self._chat_retention_allowed()
        count_chat = (
            chat_allowed
            and (model in self._chat_only or self._chat_only_media())
            and self._can_count(model, chat_path)
        )
        can_render = base is not None and self._can_count(model, render_path)
        use_template = (
            self._endpoint_capabilities.template
            or self._model_metadata_contracts.get(model) == "props"
        )
        token_path = None
        if base is not None:
            tokenize = self._native_url("tokenize")
            if self._can_count(model, tokenize):
                path = self._native_url("apply-template") if use_template else tokenize
                if not use_template or self._can_count(model, path):
                    token_path = path
        # Skip the full serialization when the deployment has no remaining count route.
        if not (count_responses or count_chat or can_render or token_path is not None):
            return

        serialized, portable = self._generation_input(items, model)
        chat = portable and self._prefers_chat({"input": serialized}, model)
        if chat and not chat_allowed:
            return
        can_count = count_chat if chat else count_responses
        can_render = can_render and not chat
        if not (can_count or can_render or (portable and token_path is not None)):
            return

        controls = {"input": serialized, **self._generation_controls(model, hyperparameters)}
        self._apply_generation_support(controls, model, chat)
        request = self._prepared_request(
            trace=False,
            model=model,
            input=controls["input"],
            tools=self._serialize_tools(tools),
            **({"instructions": instructions} if instructions else {}),
            **({"reasoning": controls["reasoning"]} if "reasoning" in controls else {}),
        )
        template = self._effort_template(request)
        responses_request = {**request, "extra_params": template} if template else request
        if can_count:
            if not chat:
                yield responses_path, responses_request, "input_tokens"
            elif self._chat_messages(request, "reasoning_content", media=True) is not None:
                counting = self._retention_request({**request, "stream": False})
                yield chat_path, {**self._chat_request(counting), **template}, "input_tokens"
        if can_render:
            yield render_path, {**responses_request, "store": False}, "token_ids"
        if (
            not portable
            or token_path is None
            or (tokenizer := self._tokenizer_projection(request)) is None
        ):
            return
        tool_prompt = bool(tools) or any(
            item["role"] == "tool" or item.get("tool_calls") for item in tokenizer["messages"]
        )
        if use_template:
            # Responses can normalize tool schemas differently from the Chat renderer.
            if chat or not tool_prompt:
                yield (
                    token_path,
                    {
                        **self._chat_request({**request, "stream": False}),
                        **template,
                    },
                    "prompt",
                )
        elif self._endpoint_capabilities.tokenizer_tools is not False or not tool_prompt:
            yield token_path, tokenizer, "count"

    def _rendered_tokenization(self, data: object, model: str) -> tuple[str, dict, str] | None:
        """Tokenize a provider-rendered prompt only if it passes the input policy unchanged."""
        prompt = data.get("prompt") if isinstance(data, dict) else None
        path = self._native_url("tokenize")
        if not isinstance(prompt, str) or not self._can_count(model, path):
            return None
        if self._model_input_policy.apply(prompt) != prompt:
            return None
        return (
            path,
            {"model": model, "content": prompt, "add_special": False, "parse_special": True},
            "tokens",
        )

    def _tokenizer_projection(self, request: dict) -> dict | None:
        """Project ordinary Responses messages and tool rounds for chat tokenization."""
        reasoning = self._endpoint_capabilities.chat.reasoning_field or "reasoning"
        messages = self._chat_messages(request, reasoning, media=False)
        if messages is None:
            return None
        return {
            "model": request["model"],
            "messages": messages,
            "tools": self._chat_tools(request["tools"]),
            "add_generation_prompt": True,
            **(
                {"chat_template_kwargs": {"enable_thinking": False}}
                if request.get("reasoning", {}).get("effort") == "none"
                else {}
            ),
        }

    @classmethod
    def _chat_messages(
        cls,
        request: dict,
        reasoning_field: str,
        *,
        media: bool,
    ) -> list[dict] | None:
        """Project prepared items into Chat roles, grouping consecutive assistant items."""
        items = request["input"]
        if isinstance(items, str):
            items = [{"role": "user", "content": items}]
        if any(
            item.get("status") in ("in_progress", "incomplete")
            or item.get("type", "message") not in _CHAT_REPLAY_ITEMS
            or item.get("encrypted_content")
            for item in items
        ):
            return None
        messages = (
            [{"role": "system", "content": request["instructions"]}]
            if request.get("instructions")
            else []
        )
        for item in items:
            kind = item.get("type", "message")
            assistant = messages[-1] if messages and messages[-1]["role"] == "assistant" else None
            if kind == "function_call":
                if assistant is None:
                    assistant = {"role": "assistant"}
                    messages.append(assistant)
                assistant.setdefault("tool_calls", []).append(
                    {
                        "type": "function",
                        "id": item["call_id"],
                        "function": {"name": item["name"], "arguments": item["arguments"]},
                    },
                )
                continue
            if kind == "function_call_output":
                messages.append(
                    {"role": "tool", "tool_call_id": item["call_id"], "content": item["output"]},
                )
                continue
            if kind == "reasoning":
                parts = item["content"] or item["summary"]
                role, field, value = (
                    "assistant",
                    reasoning_field,
                    "".join(part["text"] for part in parts),
                )
            else:
                role, field, value = item["role"], "content", item["content"]
                if isinstance(value, list):
                    parts = [cls._chat_part(part, media) for part in value]
                    if None in parts:
                        return None
                    value = parts
            if role == "assistant" and assistant is not None and field not in assistant:
                assistant[field] = value
            else:
                messages.append({"role": role, field: value})
        return messages

    @staticmethod
    def _chat_part(part: dict, media: bool) -> dict | None:
        """Translate a prepared text or media part without losing its payload."""
        kind = part.get("type")
        if kind in ("input_text", "output_text") and isinstance(part.get("text"), str):
            return {"type": "text", "text": part["text"]}
        if media and kind == "input_image":
            return {"type": "image_url", "image_url": {"url": part["image_url"]}}
        if media and kind == "input_video":
            return {"type": "video_url", "video_url": {"url": part["video_url"]}}
        if media and kind == "input_audio":
            return part
        if media and kind == "input_file":
            return {
                "type": "file",
                "file": {key: value for key, value in part.items() if key != "type"},
            }
        return None

    @staticmethod
    def _chat_tools(definitions: list[dict]) -> list[dict]:
        """Nest a prepared function declaration under the Chat function field."""
        return [
            {
                "type": "function",
                "function": {key: value for key, value in tool.items() if key != "type"},
            }
            for tool in definitions
        ]

    def _can_count(self, model: str, path: str) -> bool:
        """Check whether a previous failure still makes this count route unavailable."""
        return self._unavailable_count_routes.get((model, path), 0) <= monotonic()

    def _record_count_unavailable(self, model: str, path: str, error: OpenAIError) -> None:
        """Temporarily skip unavailable counting operations for the selected model."""
        if isinstance(error, APIStatusError) and (
            error.status_code == 403
            or (error.status_code == 404 and error.code == "not_found")
            or self._missing_endpoint(error)
        ):
            self._unavailable_count_routes[(model, path)] = monotonic() + _CAPABILITY_CACHE_SECONDS

    @staticmethod
    def _count_result(response: object, field: str) -> int | None:
        """Read a measured count, including token IDs returned by a renderer."""
        if not isinstance(response, dict):
            return None
        value = response.get(field)
        if field in ("token_ids", "tokens"):
            return len(value) if isinstance(value, list) else None
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
        return None

    def _validate_attributes(self) -> None:
        """Validate the backend attributes after initialization."""
        if self._configured_context_window is not None and self._configured_context_window <= 0:
            raise ValueError("Context window must be a positive integer.")
        validate_term(self._file_input_mode, (None, "text", "native"), "File input mode must be")
        validate_term(
            self._structured_output_mode,
            ("auto", "native", "prompt"),
            "Structured output mode must be",
        )
        if self._structured_output_max_retries < 0:
            raise ValueError("Structured output maximum retries must not be negative.")
        if (
            isinstance(self._max_retries, bool)
            or not isinstance(self._max_retries, int)
            or self._max_retries < 0
        ):
            raise ValueError("Maximum retries must be a non-negative integer.")
        if (
            isinstance(self._request_timeout_seconds, bool)
            or not isinstance(self._request_timeout_seconds, (int, float))
            or not isfinite(self._request_timeout_seconds)
            or self._request_timeout_seconds <= 0
        ):
            raise ValueError("Request timeout must be positive.")
        if self._max_generation_seconds is not None and (
            isinstance(self._max_generation_seconds, bool)
            or not isinstance(self._max_generation_seconds, (int, float))
            or not isfinite(self._max_generation_seconds)
            or self._max_generation_seconds <= 0
        ):
            raise ValueError("Maximum generation duration must be positive.")
        if self._max_response_chars is not None and (
            isinstance(self._max_response_chars, bool)
            or not isinstance(self._max_response_chars, int)
            or self._max_response_chars <= 0
        ):
            raise ValueError("Maximum response characters must be a positive integer.")
        if self._max_output_tokens is not None and (
            isinstance(self._max_output_tokens, bool)
            or not isinstance(self._max_output_tokens, int)
            or self._max_output_tokens <= 0
        ):
            raise ValueError("Maximum output tokens must be a positive integer when configured.")
        if (
            self._max_output_tokens is not None
            and self._max_output_tokens < self._minimum_output_tokens
        ):
            raise ValueError(
                f"This endpoint requires at least {self._minimum_output_tokens} output tokens.",
            )
        validate_term(
            self._repetition_detection,
            ("off", "client", "server", "both", "auto"),
            "Repetition detection must be",
        )
        if self._repetition_penalty is not None and (
            isinstance(self._repetition_penalty, bool)
            or not isinstance(self._repetition_penalty, (int, float))
            or not isfinite(self._repetition_penalty)
            or self._repetition_penalty <= 0
        ):
            raise ValueError("Repetition penalty must be a finite positive number when configured.")
        for name, value in (
            ("minimum pattern size", self._repetition_min_pattern_size),
            ("maximum pattern size", self._repetition_max_pattern_size),
            ("minimum repetition count", self._repetition_min_count),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"Repetition {name} must be a non-negative integer.")
        if self._repetition_min_pattern_size > self._repetition_max_pattern_size:
            raise ValueError("Minimum repetition pattern size cannot exceed the maximum.")
        if self._repetition_max_pattern_size > 0 and self._repetition_min_count < 2:
            raise ValueError("Repetition minimum count must be at least two when enabled.")
        validate_term(
            self._hyperparameter_policy,
            ("fallback", "strict"),
            "Hyperparameter policy must be",
        )
        validate_term(
            self._retention_policy,
            ("required_false", "supported_false", "provider_managed"),
            "Retention policy must be",
        )

    @property
    def context_window(self) -> int | None:
        """Return the default model context limit when available.

        Returns:
            int | None: The context limit, or ``None`` when it cannot be determined.
        """
        return self.get_context_window()

    def _get_client(self) -> OpenAI:
        """Return the lazily initialized synchronous OpenAI client."""
        if self._client is None:
            self._client = OpenAI(
                base_url=self._base_url,
                api_key=self._api_key,
                max_retries=self._max_retries,
                timeout=self._request_timeout_seconds,
                http_client=DefaultHttpxClient(follow_redirects=False),
            )
        return self._client

    def start_generation_trace(self) -> GenerationTrace:
        """Enable a body-only generation trace before this backend opens its async client.

        Returns:
            GenerationTrace: Live trace owned by this backend.

        Raises:
            RuntimeError: If generation tracing starts after the client was created.
        """
        if self._wire_trace is None:
            if self._async_client is not None:
                raise RuntimeError("Enable generation tracing before using the backend.")
            self._wire_trace = OpenAIWireTrace()
        return self._wire_trace

    def _get_async_client(self) -> AsyncOpenAI:
        """Return the lazily initialized asynchronous OpenAI client."""
        loop = asyncio.get_running_loop()
        if self._async_client is None:
            client = (
                self._async_client_factory()
                if self._async_client_factory is not None
                else DefaultAsyncHttpxClient(follow_redirects=False)
            )
            if self._wire_trace is not None:
                self._wire_trace.attach(client)
            self._async_client = AsyncOpenAI(
                base_url=self._base_url,
                api_key=self._api_key,
                max_retries=self._max_retries,
                timeout=self._request_timeout_seconds,
                http_client=client,
            )
            self._async_client_loop = loop
        elif self._async_client_loop is not loop:
            raise RuntimeError("OpenAIBackend async client must be used on its owning event loop.")
        return self._async_client

    @property
    def async_close_required(self) -> bool:
        """Return whether the async SDK client must close on its owning event loop.

        Returns:
            bool: Whether asynchronous cleanup is required.
        """
        return self._async_client is not None

    @property
    def async_close_loop(self) -> asyncio.AbstractEventLoop | None:
        """Return the loop that owns the async SDK client, if one has been initialized.

        Returns:
            asyncio.AbstractEventLoop | None: The client owner loop, or ``None`` before async use.
        """
        return self._async_client_loop

    def close(self) -> None:
        """Close the synchronous SDK client.

        Raises:
            RuntimeError: If the asynchronous SDK client needs cleanup on its owning loop.
            Exception: If the synchronous SDK client fails to close.
        """
        if self.async_close_required:
            raise RuntimeError("Await OpenAIBackend.close_async() to close its async client.")
        if self._client is not None:
            self._client.close()
            self._client = None

    async def close_async(self) -> None:
        """Close both SDK clients, awaiting asynchronous cleanup on the owner loop.

        Raises:
            RuntimeError: If the async client is closed from another loop or bounded worker
                capacity is full or unavailable.
            asyncio.CancelledError: After synchronous client cleanup settles.
            Exception: If either SDK client fails to close.
        """
        first_error = None
        if self._async_client is not None:
            if self._async_client_loop is not asyncio.get_running_loop():
                raise RuntimeError(
                    "OpenAIBackend async client must be closed on its owning event loop.",
                )
            try:
                await self._async_client.close()
            except BaseException as error:  # noqa: BLE001 - close the other client before raising
                first_error = error
            else:
                self._async_client = None
                self._async_client_loop = None
        if self._client is not None:
            try:
                await run_in_worker_async(self._client.close)
            except BaseException as error:  # noqa: BLE001 - preserve both shutdown failures
                if first_error is None:
                    first_error = error
                else:
                    first_error.add_note(
                        f"Closing the synchronous SDK client also failed with "
                        f"{type(error).__name__}: {error}",
                    )
            else:
                self._client = None
        if first_error is not None:
            raise first_error

    @classmethod
    # pylint: disable-next=too-many-branches
    def _translated_error(cls, error: OpenAIError, operation: str) -> BackendError:
        """Translate an OpenAI SDK failure into the backend error contract."""
        status_code = getattr(error, "status_code", None)
        code = getattr(error, "code", None)
        if operation == "compact" and cls._content_filter_rejection(status_code, code):
            return BackendCompactionRefusedError(provider="openai")
        response = getattr(error, "response", None)
        headers = response.headers if response is not None else {}
        retry_after = cls._retry_after(headers)
        attributes = {
            "provider": "openai",
            "operation": operation,
            "status_code": status_code,
            "code": code,
            "request_id": getattr(error, "request_id", None),
            "retry_after": retry_after,
            "details": getattr(error, "body", None),
        }
        if isinstance(error, APITimeoutError) or status_code == 408:
            error_type = BackendTimeoutError
        elif isinstance(error, APIConnectionError):
            error_type = BackendConnectionError
        elif isinstance(error, APIResponseValidationError):
            error_type = BackendResponseError
        elif status_code in (400, 422):
            error_type = BackendBadRequestError
        elif status_code == 401:
            error_type = BackendAuthenticationError
        elif status_code == 403:
            error_type = BackendPermissionDeniedError
        elif status_code == 404:
            match attributes:
                case {"code": "model_not_found"} | {
                    "details": {"code": 404, "type": "NotFoundError", "param": "model"},
                }:
                    error_type = BackendModelNotFoundError
                case _:
                    error_type = BackendNotFoundError
        elif status_code == 409:
            error_type = BackendConflictError
        elif status_code == 429:
            error_type = BackendRateLimitError
        elif status_code is not None and status_code >= 500:
            error_type = BackendServerError
        elif isinstance(error, APIStatusError):
            error_type = BackendStatusError
        else:
            error_type = BackendError
        return error_type(str(error), **attributes)

    @staticmethod
    def _retry_after(headers: dict) -> float | None:
        """Return a provider retry delay from millisecond, second, or HTTP-date headers."""
        try:
            return max(0.0, float(headers["retry-after-ms"]) / 1000)
        except KeyError, TypeError, ValueError:
            pass
        value = headers.get("retry-after")
        try:
            return max(0.0, float(value))
        except TypeError, ValueError:
            pass
        try:
            retry_at = parsedate_to_datetime(value)
        except TypeError, ValueError:
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=UTC)
        return max(0.0, (retry_at - datetime.now(UTC)).total_seconds())

    def _prepared_request(
        self,
        *,
        chat: bool = False,
        trace: bool = True,
        **values: object,
    ) -> dict[str, object]:
        """Return and trace the exact policy-prepared provider request."""
        prepared = deepcopy(values)
        if "instructions" in prepared:
            prepared["instructions"] = self._model_input_policy.apply(prepared["instructions"])
        prepared["input"] = self._prepared_input(
            prepared["input"],
            quote_controls=self._native_instruction_roles.get(prepared["model"]) == "system",
        )
        if "tools" in prepared:
            prepared["tools"] = [
                {
                    **definition,
                    **self._prepared_tool_fields(
                        definition["description"],
                        definition["parameters"],
                    ),
                }
                for definition in prepared["tools"]
            ]
        if "text" in prepared:
            format_spec = prepared["text"]["format"]
            prepared["text"] = {
                **prepared["text"],
                "format": {
                    **format_spec,
                    "schema": self._prepared_schema(format_spec["schema"]),
                    **(
                        {"description": self._model_input_policy.apply(format_spec["description"])}
                        if "description" in format_spec
                        else {}
                    ),
                },
            }
        if chat:
            prepared = self._chat_request(prepared)
        if trace:
            self._trace_request(prepared)
        return prepared

    def _prepared_tool_fields(
        self,
        description: str,
        parameters: dict,
        *,
        report: bool = True,
    ) -> dict:
        """Filter the same tool fields for submission and local estimates."""
        return {
            "description": self._model_input_policy.apply(description, report=report),
            "parameters": self._prepared_schema(parameters, report=report),
        }

    @staticmethod
    def _trace_request(prepared: dict) -> None:
        """Record the policy-prepared payload without transport credentials."""
        telemetry_trace_event(
            "gen_ai.request",
            payload=prepared,
            digest_payload=True,
            model=prepared.get("model"),
            stream=prepared.get("stream"),
        )

    def _chat_request(self, request: dict) -> dict:
        """Encode a policy-prepared generation request for Chat Completions."""
        model = request["model"]
        reasoning_field = self._endpoint_capabilities.chat.reasoning_field or "reasoning_content"
        messages = self._chat_messages(request, reasoning_field, media=True)
        if messages is None:
            raise BackendResponseError(
                "The prepared model input requires the Responses API.",
                provider="openai",
                operation="prepare_context",
            )
        omitted = {"input", "instructions", "max_output_tokens", "reasoning", "text", "tools"}
        result = {key: value for key, value in request.items() if key not in omitted}
        result["messages"] = messages
        if request["tools"]:
            result["tools"] = self._chat_tools(request["tools"])
        if request["stream"] and model not in self._chat_without_usage:
            result["stream_options"] = {"include_usage": True}
        if "max_output_tokens" in request:
            limit = (
                "max_completion_tokens" if model in self._chat_completion_limit else "max_tokens"
            )
            result[limit] = request["max_output_tokens"]
        if "reasoning" in request:
            result["reasoning_effort"] = request["reasoning"]["effort"]
        if "text" in request:
            format_spec = request["text"]["format"]
            result["response_format"] = {
                "type": "json_schema",
                "json_schema": {key: value for key, value in format_spec.items() if key != "type"},
            }
        return result

    def _prepared_schema(self, value: object, *, report: bool = True) -> object:
        """Filter schema annotations and instance values while retaining structural identifiers."""
        if isinstance(value, dict):
            prepared = {}
            for key, item in value.items():
                if key in self._schema_annotation_keys:
                    prepared[key] = self._model_input_policy.apply(item, report=report)
                elif key in self._schema_named_subschema_keys:
                    prepared[key] = {
                        name: self._prepared_schema(schema, report=report)
                        for name, schema in item.items()
                    }
                else:
                    prepared[key] = self._prepared_schema(item, report=report)
            return prepared
        if isinstance(value, list):
            return [self._prepared_schema(item, report=report) for item in value]
        return value

    @staticmethod
    def _report_model_input_redactions(counts: Mapping[str, int]) -> None:
        """Record content-free model-input redaction counts by detector."""
        for detector, count in counts.items():
            telemetry_activity("gen_ai.input_redacted", detector=detector, count=count)

    def _prepared_input(
        self,
        value: str | list[dict],
        *,
        quote_controls: bool = False,
    ) -> str | list[dict]:
        """Return a copied input with semantic fields filtered and protocol data unchanged."""

        def prepare(content: object, *, quote: bool) -> object:
            """Filter one field without admitting a control frame from conversation data."""
            safe = self._model_input_policy.apply(content)
            return (
                self._quote_application_context(safe) if quote and isinstance(safe, str) else safe
            )

        if isinstance(value, str):
            return prepare(value, quote=quote_controls)
        prepared = deepcopy(value)
        for item in prepared:
            # Canonical messages and replayable checkpoints cannot supply a system message.
            quote = quote_controls and not (
                item.get("type", "message") == "message" and item.get("role") == "system"
            )
            for field in ("content", "summary", "arguments", "output"):
                if field not in item:
                    continue
                content = item[field]
                if field in ("content", "summary") and isinstance(content, list):
                    for part in content:
                        part.update(
                            {
                                key: prepare(part[key], quote=quote)
                                for key in ("text", "filename")
                                if key in part
                            },
                        )
                else:
                    item[field] = prepare(content, quote=quote)
        return prepared

    @staticmethod
    def _quote_application_context(text: str) -> str:
        """Keep application framing out of untrusted text on native templates."""
        return text.replace(_APPLICATION_CONTEXT_OPEN, "&lt;loop_application_context>").replace(
            _APPLICATION_CONTEXT_CLOSE,
            "&lt;/loop_application_context>",
        )

    def _validate_effort_input(self, effort: str) -> None:
        """Reject a credential in an effort field before tracing or submission."""
        if self._model_input_policy.apply(effort) != effort:
            raise BackendBadRequestError(
                "A reasoning effort contains a credential.",
                provider="openai",
                operation="prepare_context",
            )

    def _generation_controls(
        self,
        model: str,
        hyperparameters: GenerationHyperparameters | None,
    ) -> dict[str, object]:
        """Return generation controls supported by the selected model."""
        if hyperparameters is None:
            return {}
        unsupported = self._unsupported_hyperparameters.get((model, None), set())
        parameters = {}
        if hyperparameters.temperature is not None and "temperature" not in unsupported:
            parameters["temperature"] = hyperparameters.temperature
        effort = hyperparameters.reasoning_effort
        if effort is None and hyperparameters.prefer_low_latency:
            advertised = self._reasoning_efforts(model) or ()
            effort = next(
                (level for level in ("none", "minimal", "low") if level in advertised),
                None,
            )
        if effort is not None:
            parameters["reasoning"] = {"effort": effort}
        return parameters

    def _requested_hyperparameters(
        self,
        hyperparameters: GenerationHyperparameters | None,
        items: str | Sequence[ModelContextItem | dict],
    ) -> bool:
        """Check whether generation requests a control governed by capability metadata."""
        return (
            hyperparameters is not None
            and (
                hyperparameters.reasoning_effort is not None
                or hyperparameters.temperature is not None
                and self._hyperparameter_policy == "fallback"
            )
            or not isinstance(items, str)
            and any(
                item.effort is not None
                if isinstance(item, ReasoningConfiguration)
                else isinstance(item, dict) and self._update_effort(item) is not None
                for item in items
            )
        )

    def _discover_hyperparameters(
        self,
        model: str,
        hyperparameters: GenerationHyperparameters | None,
        items: str | Sequence[ModelContextItem | dict],
    ) -> None:
        """Discover and cache explicitly declared model hyperparameter support."""
        if not self._requested_hyperparameters(hyperparameters, items):
            return
        if model not in self._hyperparameter_discovery_attempted:
            try:
                self.get_models()
            except BackendError, TypeError:
                return
            self._hyperparameter_discovery_attempted.add(model)
        self._apply_declared_temperature_support(model, hyperparameters)

    async def _discover_hyperparameters_async(
        self,
        model: str,
        hyperparameters: GenerationHyperparameters | None,
        items: str | Sequence[ModelContextItem | dict],
    ) -> None:
        """Asynchronously discover and cache explicitly declared hyperparameter support."""
        if not self._requested_hyperparameters(hyperparameters, items):
            return
        if model not in self._hyperparameter_discovery_attempted:
            try:
                await self.get_models_async()
            except BackendError, TypeError:
                return
            self._hyperparameter_discovery_attempted.add(model)
        self._apply_declared_temperature_support(model, hyperparameters)

    def _apply_declared_temperature_support(
        self,
        model: str,
        hyperparameters: GenerationHyperparameters | None,
    ) -> None:
        """Remember a metadata-based temperature omission and report it once."""
        declared = self._declared_hyperparameters.get(model)
        if (
            self._hyperparameter_policy != "fallback"
            or declared is None
            or "temperature" in declared
            or hyperparameters is None
            or hyperparameters.temperature is None
        ):
            return
        # None applies catalog declarations to both wires. Runtime rejections use a wire key.
        unsupported = self._unsupported_hyperparameters.setdefault((model, None), set())
        if "temperature" not in unsupported:
            unsupported.add("temperature")
            telemetry_activity(
                "gen_ai.hyperparameter_unsupported",
                severity="info",
                model=model,
                hyperparameter="temperature",
                discovery="metadata",
            )

    def _create_response(
        self,
        request: dict,
        model: str,
        *,
        portable: bool = True,
    ) -> _GenerationReply:
        """Resolve and create a generation on the configured deployment."""
        route = _GenerationRoute(chat=portable and self._prefers_chat(request, model))
        client = self._get_client()
        while True:
            effective = self._effective_generation_request(request, model, route)
            try:
                if route.chat:
                    self._discover_capabilities()
                self._check_chat_retention(route.chat)
                self._validate_input_submission()
                prepared = self._prepared_request(chat=route.chat, **effective)
                if (dispatched := self._generation_dispatched.get()) is not None:
                    dispatched()
                if route.chat:
                    response = self._chat_reply(
                        client.chat.completions.create(**prepared),
                        model,
                        route,
                        bool(request["tools"]),
                        output_limit=effective.get("max_output_tokens"),
                    )
                    return _GenerationReply(response, self._submitted_reasoning(request, effective))
                response = client.responses.create(**prepared)
                raw = self._unexpected_stream(response)
                if raw is not None:
                    try:
                        payload = next(raw.iter_bytes(chunk_size=_ROUTE_ERROR_BYTES), b"")
                    finally:
                        self._close_stream(response)
                    response = self._check_unexpected_stream(payload)
                if self._unhandled_route(response):
                    self._use_chat_for_missing_responses(model, portable, route)
                    continue
                return _GenerationReply(response, self._submitted_reasoning(request, effective))
            except APIStatusError as error:
                if not self._recover_generation(error, model, portable, route, effective):
                    raise

    async def _create_response_async(
        self,
        request: dict,
        model: str,
        *,
        portable: bool = True,
    ) -> _GenerationReply:
        """Resolve and create a generation using the same asynchronous SDK client."""
        route = _GenerationRoute(chat=portable and self._prefers_chat(request, model))
        client = self._get_async_client()
        while True:
            effective = self._effective_generation_request(request, model, route)
            try:
                if route.chat:
                    await self._discover_capabilities_async()
                self._check_chat_retention(route.chat)
                self._validate_input_submission()
                prepared = self._prepared_request(chat=route.chat, **effective)
                if (dispatched := self._generation_dispatched.get()) is not None:
                    dispatched()
                if route.chat:
                    response = await client.chat.completions.create(**prepared)
                    response = self._chat_reply(
                        response,
                        model,
                        route,
                        bool(request["tools"]),
                        output_limit=effective.get("max_output_tokens"),
                    )
                    return _GenerationReply(response, self._submitted_reasoning(request, effective))
                response = await client.responses.create(**prepared)
                raw = self._unexpected_stream(response)
                if raw is not None:
                    try:
                        payload = await anext(raw.aiter_bytes(chunk_size=_ROUTE_ERROR_BYTES), b"")
                    finally:
                        await self._close_stream_async(response)
                    response = self._check_unexpected_stream(payload)
                if self._unhandled_route(response):
                    self._use_chat_for_missing_responses(model, portable, route)
                    continue
                return _GenerationReply(response, self._submitted_reasoning(request, effective))
            except APIStatusError as error:
                if not self._recover_generation(error, model, portable, route, effective):
                    raise

    @staticmethod
    def _submitted_reasoning(request: dict, effective: dict) -> ReasoningConfiguration | None:
        """Record the final update or top-level effort, including a fallback to default."""
        items = effective["input"]
        if isinstance(items, list):
            for item in reversed(items):
                if (
                    item.get("type") == "configuration_update"
                    and isinstance(reasoning := item.get("reasoning"), dict)
                    and "effort" in reasoning
                ):
                    return ReasoningConfiguration(reasoning["effort"])
        if "reasoning" in request:
            return ReasoningConfiguration(effective.get("reasoning", {}).get("effort"))
        return None

    def _effective_generation_request(
        self,
        request: dict,
        model: str,
        route: _GenerationRoute,
    ) -> dict:
        """Apply retention and omit controls rejected on an earlier attempt."""
        effective = self._retention_request(request)
        self._apply_generation_support(effective, model, route.chat, route)
        effective.update(self._repetition_request(model, route.chat))
        if template := self._effort_template(effective):
            body = effective.setdefault("extra_body", {})
            body.update(template if route.chat else {"extra_params": template})
        return effective

    def _effort_template(self, request: dict) -> dict:
        """Set a chat-template switch only when the model declares this native protocol."""
        native = self._native_efforts.get(request["model"])
        effort = request.get("reasoning", {}).get("effort")
        if native is None or not native.template or effort not in (native.efforts or ()):
            return {}
        return {"chat_template_kwargs": {"enable_thinking": effort != "none"}}

    def _apply_generation_support(
        self,
        controls: dict,
        model: str,
        chat: bool,
        route: _GenerationRoute | None = None,
    ) -> None:
        """Apply model declarations and any rejected positions in this generation."""
        for parameter in self._unsupported_hyperparameters.get((model, chat), ()):
            controls.pop(parameter, None)
        allowed = self._reasoning_efforts(model)
        if (reasoning := controls.get("reasoning")) and self._omit_reasoning_effort(
            reasoning["effort"],
            allowed,
            route,
        ):
            del controls["reasoning"]
        items = controls["input"]
        if not chat and isinstance(items, list):
            for index, item in enumerate(items):
                effort = self._update_effort(item)
                if effort is not None and self._omit_reasoning_effort(
                    effort,
                    allowed,
                    route,
                    index,
                ):
                    if controls["input"] is items:
                        controls["input"] = items.copy()
                    controls["input"][index] = {
                        **item,
                        "reasoning": {**item["reasoning"], "effort": None},
                    }

    def _omit_reasoning_effort(
        self,
        effort: str,
        allowed: tuple[ReasoningEffort, ...] | None,
        route: _GenerationRoute | None,
        index: int | None = None,
    ) -> bool:
        """Check an effort before submission and report declared mismatches during generation."""
        self._validate_effort_input(effort)
        unavailable = allowed is not None and effort not in allowed
        if unavailable and route is not None and index not in route.declared_reasoning_warnings:
            route.declared_reasoning_warnings.add(index)
            setting = self._reasoning_setting(effort, index)
            self._warn_generation(
                f"{setting} is not advertised by this model. "
                "Using Provider default for that setting in this request.",
            )
        return unavailable or (
            route is not None and (route.chat, index) in route.rejected_reasoning
        )

    def _reasoning_setting(self, effort: str, index: int | None) -> str:
        """Name a setting for display without including arbitrary strings."""
        level = f" '{effort}'" if self._parse_effort_list((effort,)) else ""
        if index is None:
            return f"Configured reasoning effort{level}"
        return f"Reasoning effort{level} in the update at input position {index + 1}"

    @staticmethod
    def _update_effort(item: dict) -> str | None:
        """Read the explicit effort in a serialized configuration update."""
        if item.get("type") == "configuration_update":
            reasoning = item.get("reasoning")
            if isinstance(reasoning, dict) and isinstance(effort := reasoning.get("effort"), str):
                return effort
        return None

    def _chat_reply(
        self,
        value: object,
        model: str,
        route: _GenerationRoute,
        tools: bool,
        *,
        output_limit: int | None,
    ) -> ChatReply:
        """Remember a native schema accepted through Chat after a Responses rejection."""
        if route.schema_error is not None:
            self._chat_schema.add((model, tools))
        return ChatReply(value, output_limit)

    @staticmethod
    def _unexpected_stream(value: object) -> httpx.Response | None:
        """Recognize an HTTP JSON body returned in place of a Responses event stream."""
        raw = getattr(value, "response", None)
        if isinstance(raw, httpx.Response) and raw.headers.get("content-type", "").startswith(
            "application/json",
        ):
            return raw
        return None

    @classmethod
    def _check_unexpected_stream(cls, payload: bytes) -> dict:
        """Accept only a bounded, explicit route rejection in place of an event stream."""
        if len(payload) < _ROUTE_ERROR_BYTES:
            try:
                data = json.loads(payload)
            except ValueError, UnicodeError:
                data = None
            if cls._unhandled_route(data):
                return data
        raise cls._invalid_terminal_error("expected an event stream")

    @staticmethod
    def _unhandled_route(value: object) -> bool:
        """Recognize a compatible server's explicit unsupported-operation envelope."""
        error = value.get("error") if isinstance(value, Mapping) else getattr(value, "error", None)
        return isinstance(error, str) and _RESPONSES_ROUTE_REJECTION.fullmatch(error) is not None

    @staticmethod
    def _input_media(value: object) -> set[str]:
        """Inspect projected request parts without reading or interpreting their payloads."""
        return (
            {
                part.get("type")
                for item in value
                if isinstance(item, Mapping) and isinstance(item.get("content"), list)
                for part in item["content"]
                if isinstance(part, Mapping)
                and part.get("type") in ("input_file", "input_audio", "input_video", "input_image")
            }
            if isinstance(value, list)
            else set()
        )

    def _prefers_chat(self, request: dict, model: str) -> bool:
        """Select Chat for verified deployment features whose Responses contract differs."""
        if model in self._chat_only:
            return True
        media = self._input_media(request.get("input"))
        if self._has_responses_only_media(media):
            return False
        if (
            "text" in request
            and self._chat_retention_allowed()
            and self._chat_has_schema(model, bool(request["tools"]))
        ):
            return True
        return bool(self._chat_only_media() & media)

    def _chat_only_media(self) -> frozenset[str]:
        """Find media that selects Chat regardless of the advertised image contract."""
        capabilities = self._endpoint_capabilities
        # Images have a standard Responses representation even in untyped input lists.
        return capabilities.chat.media - capabilities.responses.media - {"input_image"}

    def _has_responses_only_media(self, media: set[str] | frozenset[str]) -> bool:
        """Check for requested media extensions advertised solely by Responses."""
        capabilities = self._endpoint_capabilities
        extensions = media - {"input_image"}
        return bool((capabilities.responses.media - capabilities.chat.media) & extensions)

    def _chat_has_schema(self, model: str, tools: bool) -> bool:
        """Prefer the schema wire advertised or accepted for this request combination."""
        if self._unavailable_chat.get(model, 0) > monotonic():
            return False
        capabilities = self._endpoint_capabilities
        return (model, tools) in self._chat_schema or (
            not capabilities.responses.json_schema
            and (
                capabilities.chat.json_schema
                or self._model_metadata_contracts.get(model) == "api/v1/models"
            )
        )

    def _check_chat_retention(self, chat: bool) -> None:
        """Require a known Chat storage contract for a required no-storage policy."""
        if chat and not self._chat_retention_allowed():
            raise BackendBadRequestError(
                "The configured retention policy requires a verified Chat storage contract.",
                provider="openai",
                operation="retention_policy",
            )

    def _chat_retention_allowed(self) -> bool:
        """Return whether Chat can enforce the configured storage policy."""
        return self._retention_policy != "required_false" or self._endpoint_capabilities.chat.store

    def _can_try_chat(self, model: str, portable: bool) -> bool:
        """Check whether the input can change wires and Chat has a possible route."""
        return (
            self.base_url is not None
            and portable
            and self._unavailable_chat.get(model, 0) <= monotonic()
        )

    def _use_chat_for_missing_responses(
        self,
        model: str,
        portable: bool,
        route: _GenerationRoute,
    ) -> None:
        """Remember a missing Responses route before trying the portable wire."""
        if not self._can_try_chat(model, portable):
            raise self._invalid_terminal_error("reported an unavailable Responses route")
        self._chat_only.add(model)
        route.chat = True

    def _recover_generation(
        self,
        error: APIStatusError,
        model: str,
        portable: bool,
        route: _GenerationRoute,
        request: dict,
    ) -> bool:
        """Retry only a known route or field rejection before any generation output."""
        if self._content_filter_rejection(error.status_code, error.code):
            raise self._translated_error(error, "create_response") from error
        missing = self._missing_endpoint(error)
        if route.chat and missing:
            self._unavailable_chat[model] = monotonic() + _CAPABILITY_CACHE_SECONDS
            if route.schema_error is not None:
                raise route.schema_error from error
            if (
                "text" in request
                and model not in self._chat_only
                and not self._input_media(request.get("input"))
            ):
                route.chat = False
                return True
        if not route.chat and self._can_try_chat(model, portable):
            if missing:
                self._chat_only.add(model)
                route.chat = True
                return True
            if (
                self._chat_retention_allowed()
                and "text" in request
                and self._schema_rejected(error)
                and not self._has_responses_only_media(self._input_media(request.get("input")))
            ):
                route.chat = True
                route.schema_error = error
                return True
        items = request["input"]
        role = self._native_instruction_roles.get(model, "developer")
        if (
            self.supports_trailing_guidance(model)
            and isinstance(items, list)
            and any(item.get("role") == role for item in items)
            and self._rejects_instruction_role(error.status_code, str(error), roles=(role,))
        ):
            # Only native metadata that verifies a system role justifies an inline retry.
            if role == "developer" and model in self._native_instruction_roles:
                self._native_instruction_roles[model] = "system"
            else:
                self._native_instruction_roles.pop(model, None)
                self._leading_guidance_only.add(model)
            raise BackendRequestFormatChangedError(
                provider="openai",
                model=model,
                scope=self.token_count_scope(model),
            ) from error
        if route.chat and self._retry_chat_fields(error, model, request):
            return True
        self._raise_retention_error(error)
        return (
            self._recover_reasoning_effort(error, model, route, request)
            or self._recover_temperature(error, model, route.chat, request)
            or self._unsupported_extension(error, model, route.chat, request) is not None
        )

    @staticmethod
    def _rejects_instruction_role(
        status: int | None,
        explanation: str,
        *,
        roles: tuple[str, ...] = ("developer", "system"),
    ) -> bool:
        """Recognize an explicit schema rejection of an application instruction role."""
        if status not in (400, 422):
            return False
        message = explanation.casefold()
        return (
            "role" in message
            and any(role in message for role in roles)
            and any(marker in message for marker in (*_REJECTED_PARAMETER, "input should be"))
        )

    def _retry_chat_fields(self, error: APIStatusError, model: str, request: dict) -> bool:
        """Retry a rejected Chat field while preserving configured limits and storage."""
        if error.status_code not in (400, 422):
            return False
        message = str(error).casefold()
        if not any(marker in message for marker in _REJECTED_PARAMETER):
            return False
        if (
            "max_output_tokens" in request
            and model not in self._chat_completion_limit
            and re.search(r"\bmax_tokens\b", message)
        ):
            self._chat_completion_limit.add(model)
            return True
        if (
            request["stream"]
            and model not in self._chat_without_usage
            and "stream_options" in message
        ):
            self._chat_without_usage.add(model)
            return True
        return False

    def _retention_request(self, request: dict[str, object]) -> dict[str, object]:
        """Apply the explicitly configured provider retention capability."""
        if self._retention_policy == "provider_managed":
            return dict(request)
        return {**request, "store": False}

    def _output_limit_request(
        self,
        hyperparameters: GenerationHyperparameters | None,
    ) -> dict[str, int]:
        """Fit a configured output limit to any request-specific context ceiling."""
        ceiling = hyperparameters.output_token_ceiling if hyperparameters else None
        minimum = self._minimum_output_tokens
        if ceiling is not None and ceiling < minimum:
            raise BackendBadRequestError(
                f"The selected endpoint requires at least {minimum} output tokens.",
                provider="openai",
                operation="prepare_generation",
                code="context_length_exceeded",
            )
        limit = self._max_output_tokens
        if ceiling is not None:
            bounded = max(minimum, ceiling - _OUTPUT_FRAMING_TOKENS)
            limit = bounded if limit is None else min(limit, bounded)
        return {"max_output_tokens": limit} if limit is not None else {}

    def _repetition_request(self, model: str, chat: bool) -> dict[str, object]:
        """Return optional server extensions through the SDK extra-body mechanism."""
        if self._repetition_detection in ("off", "client"):
            return {}
        unsupported = self._unsupported_extensions.get((model, chat), set())
        body = {}
        if self._repetition_penalty is not None and "repetition_penalty" not in unsupported:
            body["repetition_penalty"] = self._repetition_penalty
        if "repetition_detection" not in unsupported:
            body["repetition_detection"] = {
                "min_pattern_size": self._repetition_min_pattern_size,
                "max_pattern_size": self._repetition_max_pattern_size,
                "min_count": self._repetition_min_count,
            }
        return {"extra_body": body} if body else {}

    def _client_repetition_observes(self, model: str, chat: bool) -> bool:
        """Return whether the portable detector should inspect this request."""
        return self._repetition_detection in ("client", "both") or (
            self._repetition_detection in ("server", "auto")
            and "repetition_detection" in self._unsupported_extensions.get((model, chat), set())
        )

    def _client_repetition_cancels(self) -> bool:
        """Return whether an explicitly selected client policy may cancel output."""
        return self._repetition_detection in ("client", "server", "both")

    def _raise_retention_error(self, error: APIStatusError) -> None:
        """Fail clearly when a no-storage requirement is rejected by the provider."""
        if self._retention_policy != "required_false" or error.status_code not in (400, 422):
            return
        body_message = error.body.get("message") if isinstance(error.body, dict) else None
        if "store" not in f"{error} {body_message or ''}".lower():
            return
        raise BackendBadRequestError(
            "The provider rejected store=False, but the configured retention policy requires "
            "no application-state storage.",
            provider="openai",
            operation="retention_policy",
            status_code=error.status_code,
            details=error.body,
        ) from error

    def _recover_reasoning_effort(
        self,
        error: APIStatusError,
        model: str,
        route: _GenerationRoute,
        request: dict,
    ) -> bool:
        """Recover an explicitly rejected effort at its request or update position."""
        if error.status_code not in (400, 422):
            return False
        param = error.param if isinstance(error.param, str) else ""
        update = _UPDATE_EFFORT_PATH.fullmatch(param)
        index = None
        if update:
            items = request["input"]
            index = int(update[1])
            if route.chat or not isinstance(items, list) or index >= len(items):
                return False
            effort = self._update_effort(items[index])
        elif param in _REASONING_NAMES or not param:
            effort = request.get("reasoning", {}).get("effort")
        else:
            return False
        if not isinstance(effort, str):
            return False
        message = self._control_rejection_message(error)
        if param:
            if error.code not in _CONTROL_REJECTION_CODES and not any(
                marker in message for marker in (*_REJECTED_PARAMETER, *_REJECTED_EFFORT_VALUE)
            ):
                return False
        elif not _LEGACY_REASONING_REJECTION.match(message) and not message.startswith(
            "invalid reasoning value:",
        ):
            return False
        rejection = f"{self._reasoning_setting(effort, index)} was rejected by the provider."
        route.rejected_reasoning.add((route.chat, index))
        self._warn_generation(f"{rejection} Retrying with Provider default for that setting.")
        telemetry_activity(
            "gen_ai.hyperparameter_unsupported",
            severity="info",
            model=model,
            hyperparameter="reasoning",
        )
        return True

    def _recover_temperature(
        self,
        error: APIStatusError,
        model: str,
        chat: bool,
        request: dict[str, object],
    ) -> bool:
        """Recover an explicitly rejected temperature control."""
        if (
            self._hyperparameter_policy != "fallback"
            or error.status_code not in (400, 422)
            or "temperature" not in request
            or isinstance(error.param, str)
            and error.param not in ("", "temperature")
        ):
            return False
        message = self._control_rejection_message(error)
        if error.param == "temperature":
            if error.code not in _CONTROL_REJECTION_CODES and not any(
                marker in message for marker in _REJECTED_PARAMETER
            ):
                return False
        elif _LEGACY_TEMPERATURE_REJECTION.match(message) is None:
            return False
        self._unsupported_hyperparameters.setdefault((model, chat), set()).add("temperature")
        telemetry_activity(
            "gen_ai.hyperparameter_unsupported",
            severity="info",
            model=model,
            hyperparameter="temperature",
        )
        return True

    @staticmethod
    def _control_rejection_message(error: APIStatusError) -> str:
        """Read the provider diagnostic without matching echoed objects in an exception repr."""
        message = error.body.get("message") if isinstance(error.body, dict) else None
        return (message if isinstance(message, str) else error.message).casefold()

    def _unsupported_extension(
        self,
        error: APIStatusError,
        model: str,
        chat: bool,
        request: dict[str, object],
    ) -> str | None:
        """Cache and remove one explicitly rejected optional server extension."""
        if error.status_code not in (400, 422):
            return None
        body_message = error.body.get("message") if isinstance(error.body, dict) else None
        message = f"{error} {body_message or ''}".lower()
        if not any(
            marker in message
            for marker in ("unsupported", "not supported", "unknown", "unrecognized")
        ):
            return None
        body = request.get("extra_body")
        if not isinstance(body, dict):
            return None
        parameter = next(
            (
                name
                for name in ("repetition_detection", "repetition_penalty")
                if name in body and name in message
            ),
            None,
        )
        if parameter is None:
            return None
        self._unsupported_extensions.setdefault((model, chat), set()).add(parameter)
        telemetry_activity(
            "gen_ai.repetition_extension_unsupported",
            severity="info",
            model=model,
            extension=parameter,
        )
        return parameter

    @staticmethod
    def _trace_provider_value(event_name: str, value: object) -> None:
        """Trace one exact provider object when structured serialization is available."""
        telemetry_trace_event(
            event_name,
            payload_factory=lambda: (
                value.model_dump(mode="json") if hasattr(value, "model_dump") else value
            ),
            digest_payload=True,
        )

    async def probe_health_async(self) -> None:
        """Check model discovery with one bounded, non-generating provider request.

        Raises:
            BackendError: The configured discovery route is unavailable or invalid.
            TimeoutError: The total probe deadline expires.
            ValueError: The configured URL is unsuitable for a health check.
        """
        try:
            url = httpx.URL(self.base_url or _OPENAI_API_URL)
        except httpx.InvalidURL:
            raise ValueError("Configure a valid HTTP(S) backend URL.") from None
        if url.scheme not in {"http", "https"} or not url.host or url.userinfo:
            raise ValueError("Configure an HTTP(S) backend URL without embedded credentials.")
        path, separator, query = url.raw_path.partition(b"?")
        endpoint = url.copy_with(raw_path=path.rstrip(b"/") + b"/models" + separator + query)
        try:
            async with (
                asyncio.timeout(_HEALTH_PROBE_TIMEOUT_SECONDS),
                DefaultAsyncHttpxClient(
                    follow_redirects=False,
                    timeout=_HEALTH_PROBE_TIMEOUT_SECONDS,
                ) as transport,
            ):
                # Reuse the SDK's authentication and configured headers. Read the response
                # directly because the SDK buffers HTTP error bodies even in streaming mode.
                client = AsyncOpenAI(base_url=url, api_key=self._api_key, http_client=transport)
                headers = httpx.Headers(client.auth_headers)
                headers.update(
                    {
                        key: value
                        for key, value in client.default_headers.items()
                        if isinstance(value, str)
                    },
                )
                headers["Accept-Encoding"] = "identity"
                async with transport.stream("GET", endpoint, headers=headers) as response:
                    if not response.is_success:
                        error_type = (
                            BackendTimeoutError
                            if response.status_code == 408
                            else BackendStatusError
                        )
                        raise error_type(
                            "The provider rejected the model discovery request.",
                            provider="openai",
                            operation="backend_health",
                            status_code=response.status_code,
                        )
                    if response.headers.get("content-encoding", "identity").lower() != "identity":
                        raise self._invalid_model_catalog(operation="backend_health")
                    payload = await anext(
                        response.aiter_bytes(chunk_size=_METADATA_MAX_BYTES + 1),
                        b"",
                    )
        except TimeoutError:
            raise
        except (httpx.InvalidURL, httpx.RequestError, OpenAIError, OSError, ValueError) as error:
            raise BackendConnectionError(
                "Could not complete the model discovery request.",
                provider="openai",
                operation="backend_health",
            ) from error
        catalog = self._decode_metadata(payload)
        models = catalog.get("data") if isinstance(catalog, dict) else None
        if not isinstance(models, list) or not all(
            isinstance(model, dict) and isinstance(model.get("id"), str) and model["id"].strip()
            for model in models
        ):
            raise self._invalid_model_catalog(operation="backend_health")

    def get_models(self) -> list[ModelInfo]:
        """Return the models available from the configured backend.

        Returns:
            list[ModelInfo]: The available models.

        Raises:
            BackendError: If the provider cannot list its models.
        """
        try:
            models = self._get_client().models.list(timeout=2.0)
            model_info = [self._model_info(model) for model in models]
            return self._remember_model_catalog(model_info)
        except OpenAIError as error:
            raise self._translated_error(error, "list_models") from error
        except (ValidationError, *_INVALID_JSON) as error:
            raise self._invalid_model_catalog() from error

    async def get_models_async(self) -> list[ModelInfo]:
        """Asynchronously return the models available from the configured backend.

        Returns:
            list[ModelInfo]: The available models.

        Raises:
            BackendError: If the provider cannot list its models.
        """
        try:
            models = self._get_async_client().models.list(timeout=2.0)
            model_info = [self._model_info(model) async for model in models]
            return self._remember_model_catalog(model_info)
        except OpenAIError as error:
            raise self._translated_error(error, "list_models") from error
        except (ValidationError, *_INVALID_JSON) as error:
            raise self._invalid_model_catalog() from error

    @staticmethod
    def _invalid_model_catalog(*, operation: str = "list_models") -> BackendResponseError:
        """Report an invalid catalog without including its raw contents."""
        return BackendResponseError(
            "The provider returned an invalid model catalog.",
            provider="openai",
            operation=operation,
        )

    def get_response(
        self,
        input: str | Iterable[ModelContextItem],  # pylint: disable=redefined-builtin
        *,
        instructions: str | None = None,
        stream: bool = False,
        model: str | None = None,
        hyperparameters: GenerationHyperparameters | None = None,
        output_format: StructuredOutputFormat | None = None,
        tools: Iterable[ToolDefinition] = (),
    ) -> Iterator[ResponseEvent]:
        """Yield normalized events from a synchronous response.

        Args:
            input (str | Iterable[ModelContextItem]): Text or active model context to send.
            instructions (str | None): System or developer instructions to apply to the request.
            stream (bool): Whether to return a streaming response.
            model (str | None): Model identifier to use instead of the default model.
            hyperparameters (GenerationHyperparameters | None): Optional model controls for this
                request.
            output_format (StructuredOutputFormat | None): Optional structured output contract.
            tools (Iterable[ToolDefinition]): Tool definitions available for this request.

        Yields:
            ResponseEvent: Response events in output order.

        Raises:
            BackendError: If the provider request or response fails.
            StructuredOutputValidationError: If every structured generation attempt fails local
                validation or the provider refuses the request.
            ValueError: If neither the request nor backend selects a model.
        """
        operation = "stream_response" if stream else "create_response"
        response_started = False
        try:
            for event in self._get_response(
                input,
                instructions,
                stream,
                model,
                hyperparameters,
                output_format,
                tuple(tools),
            ):
                response_started = True
                yield event
        except OpenAIError as error:
            translated = self._translated_error(error, operation)
            translated.response_started = response_started
            raise translated from error
        except httpx.TimeoutException as error:
            raise BackendTimeoutError(
                "The provider stream was idle beyond the configured transport timeout.",
                provider="openai",
                operation=operation,
                response_started=response_started,
            ) from error
        except httpx.HTTPError as error:
            raise BackendConnectionError(
                "The provider stream ended with a transport error.",
                provider="openai",
                operation=operation,
                response_started=response_started,
            ) from error
        except BackendError as error:
            error.operation = operation
            error.response_started = response_started
            self._identify_context_output_limit(error, hyperparameters)
            raise

    def _get_response(
        self,
        input: str | Iterable[ModelContextItem],  # pylint: disable=redefined-builtin
        instructions: str | None,
        stream: bool,
        model: str | None,
        hyperparameters: GenerationHyperparameters | None,
        output_format: StructuredOutputFormat | None,
        tools: tuple[ToolDefinition, ...],
    ) -> Iterator[ResponseEvent]:
        """Yield response events while provider errors remain available for recovery."""
        selected_model = self._select_model(model)
        serialized, portable = self._generation_input(input, selected_model)
        if self._needs_capabilities(serialized, output_format):
            self._discover_capabilities()
            if self._context_expired(selected_model):
                self._discover_model_compatibility(selected_model)
        self._discover_hyperparameters(selected_model, hyperparameters, serialized)
        request = self._generation_request(
            selected_model,
            serialized,
            instructions,
            stream,
            tools,
            hyperparameters,
            output_format,
        )
        if output_format is None:
            reply = self._create_response(request, selected_model, portable=portable)
            response = reply.response
            if stream:
                with closing(
                    self._stream_events(
                        response,
                        None,
                        self._generation_watchdog(selected_model, response),
                    ),
                ) as events:
                    yield from (reply.annotate(event) for event in events)
            else:
                yield from (
                    reply.annotate(event) for event in self._completed_events(response, None)
                )
            return

        aggregate_usage = Usage()
        attempt = 1
        variant = selected_model, bool(tools), frozenset(self._input_media(serialized))
        while True:
            mode = self._structured_mode(variant)
            request.update(self._structured_output_request(output_format, mode))
            try:
                reply = self._create_response(request, selected_model, portable=portable)
            except APIStatusError as error:
                if mode != "native" or not self._fallback_from_native(error, variant):
                    raise
                mode = "prompt"
                request.pop("text")
                reply = self._create_response(request, selected_model, portable=portable)
            response = reply.response
            try:
                events = (
                    list(
                        self._stream_events(
                            response,
                            output_format,
                            self._generation_watchdog(selected_model, response),
                        ),
                    )
                    if stream
                    else list(self._completed_events(response, output_format))
                )
            except StructuredOutputValidationError as error:
                aggregate_usage = self._structured_retry(
                    request,
                    serialized,
                    output_format,
                    error,
                    aggregate_usage,
                    attempt,
                    mode,
                    hyperparameters,
                )
                attempt += 1
                continue
            self._finish_structured_events(events, aggregate_usage)
            yield from (reply.annotate(event) for event in events)
            return

    async def get_response_async(
        self,
        input: str | Iterable[ModelContextItem],  # pylint: disable=redefined-builtin
        *,
        instructions: str | None = None,
        stream: bool = False,
        model: str | None = None,
        hyperparameters: GenerationHyperparameters | None = None,
        output_format: StructuredOutputFormat | None = None,
        tools: Iterable[ToolDefinition] = (),
    ) -> AsyncIterator[ResponseEvent]:
        """Yield events from an asynchronous response.

        Args:
            input (str | Iterable[ModelContextItem]): Text or active model context to send.
            instructions (str | None): System or developer instructions to apply to the request.
            stream (bool): Whether to return a streaming response.
            model (str | None): Model identifier to use instead of the default model.
            hyperparameters (GenerationHyperparameters | None): Optional model controls for this
                request.
            output_format (StructuredOutputFormat | None): Optional structured output contract.
            tools (Iterable[ToolDefinition]): Tool definitions available for this request.

        Yields:
            ResponseEvent: Response events in output order.

        Raises:
            BackendError: If the provider request or response fails.
            StructuredOutputValidationError: If every structured generation attempt fails local
                validation or the provider refuses the request.
            ValueError: If neither the request nor backend selects a model.
        """
        operation = "stream_response" if stream else "create_response"
        response_started = False
        try:
            async for event in self._get_response_async(
                input,
                instructions,
                stream,
                model,
                hyperparameters,
                output_format,
                tuple(tools),
            ):
                response_started = True
                if isinstance(event, ResponseCompleted) and self._wire_trace is not None:
                    self._wire_trace.record_compaction(event.usage, event.model)
                yield event
        except OpenAIError as error:
            translated = self._translated_error(error, operation)
            translated.response_started = response_started
            raise translated from error
        except httpx.TimeoutException as error:
            raise BackendTimeoutError(
                "The provider stream was idle beyond the configured transport timeout.",
                provider="openai",
                operation=operation,
                response_started=response_started,
            ) from error
        except httpx.HTTPError as error:
            raise BackendConnectionError(
                "The provider stream ended with a transport error.",
                provider="openai",
                operation=operation,
                response_started=response_started,
            ) from error
        except BackendError as error:
            error.operation = operation
            error.response_started = response_started
            self._identify_context_output_limit(error, hyperparameters)
            raise

    def _identify_context_output_limit(
        self,
        error: BackendError,
        controls: GenerationHyperparameters | None,
    ) -> None:
        """Record the smallest context ceiling that can raise a confirmed output cap."""
        if (
            isinstance(error, BackendOutputLimitError)
            and error.output_limit is not None
            and controls is not None
            and controls.output_token_ceiling is not None
            and (self._max_output_tokens is None or error.output_limit < self._max_output_tokens)
            and error.output_limit == self._output_limit_request(controls)["max_output_tokens"]
        ):
            error.minimum_retry_ceiling = error.output_limit + _OUTPUT_FRAMING_TOKENS + 1

    async def _get_response_async(
        self,
        input: str | Iterable[ModelContextItem],  # pylint: disable=redefined-builtin
        instructions: str | None,
        stream: bool,
        model: str | None,
        hyperparameters: GenerationHyperparameters | None,
        output_format: StructuredOutputFormat | None,
        tools: tuple[ToolDefinition, ...],
    ) -> AsyncIterator[ResponseEvent]:
        """Asynchronously yield events while provider errors remain available for recovery."""
        selected_model = self._select_model(model)
        input = input if isinstance(input, str) else tuple(input)
        serialized, portable = self._generation_input(input, selected_model)
        if self._needs_capabilities(serialized, output_format):
            await self._discover_capabilities_async()
            if self._context_expired(selected_model):
                await self._discover_model_compatibility_async(selected_model)
        await self._discover_hyperparameters_async(selected_model, hyperparameters, serialized)
        request = self._generation_request(
            selected_model,
            serialized,
            instructions,
            stream,
            tools,
            hyperparameters,
            output_format,
        )
        if output_format is None:
            trace = self._wire_trace
            replaceable = (
                trace is not None
                and isinstance(input, tuple)
                and bool(input)
                and isinstance(last := input[-1], DeveloperInput)
                and last.request_local
                and not self.retains_request_guidance(selected_model)
            )
            with trace.request_tail(replaceable) if trace is not None else nullcontext():
                reply = await self._create_response_async(
                    request,
                    selected_model,
                    portable=portable,
                )
            response = reply.response
            if stream:
                async with aclosing(
                    self._stream_events_async(
                        response,
                        None,
                        self._generation_watchdog(selected_model, response),
                    ),
                ) as events:
                    async for event in events:
                        yield reply.annotate(event)
            else:
                for event in self._completed_events(response, None):
                    yield reply.annotate(event)
            return

        aggregate_usage = Usage()
        attempt = 1
        variant = selected_model, bool(tools), frozenset(self._input_media(serialized))
        while True:
            mode = self._structured_mode(variant)
            request.update(self._structured_output_request(output_format, mode))
            try:
                reply = await self._create_response_async(
                    request,
                    selected_model,
                    portable=portable,
                )
            except APIStatusError as error:
                if mode != "native" or not self._fallback_from_native(error, variant):
                    raise
                mode = "prompt"
                request.pop("text")
                reply = await self._create_response_async(
                    request,
                    selected_model,
                    portable=portable,
                )
            response = reply.response
            try:
                events = (
                    [
                        event
                        async for event in self._stream_events_async(
                            response,
                            output_format,
                            self._generation_watchdog(selected_model, response),
                        )
                    ]
                    if stream
                    else list(self._completed_events(response, output_format))
                )
            except StructuredOutputValidationError as error:
                aggregate_usage = self._structured_retry(
                    request,
                    serialized,
                    output_format,
                    error,
                    aggregate_usage,
                    attempt,
                    mode,
                    hyperparameters,
                )
                attempt += 1
                continue
            self._finish_structured_events(events, aggregate_usage)
            for event in events:
                yield reply.annotate(event)
            return

    def _generation_input(
        self,
        value: str | Iterable[ModelContextItem],
        model: str,
    ) -> tuple[str | list[OpenAIInputItemParam], bool]:
        """Serialize generation input and check whether it can be carried to another wire."""
        if isinstance(value, str):
            return value, True
        items = tuple(value)
        portable = not any(self._requires_responses(item) for item in items)
        return self._serialize_input(items, model), portable

    @staticmethod
    def _requires_responses(item: ModelContextItem) -> bool:
        """Identify provider state that cannot be carried to Chat."""
        return isinstance(item, (CompactionContextItem, ReasoningConfiguration)) or (
            isinstance(item, Reasoning) and item.encrypted_content is not None
        )

    def _generation_request(
        self,
        model: str,
        serialized: str | list[OpenAIInputItemParam],
        instructions: str | None,
        stream: bool,
        tools: tuple[ToolDefinition, ...],
        hyperparameters: GenerationHyperparameters | None,
        output_format: StructuredOutputFormat | None,
    ) -> dict:
        """Build the common logical request before choosing its wire format."""
        guidance = self._structured_output_instructions(instructions, output_format)
        return {
            "model": model,
            "input": serialized,
            **({"instructions": guidance} if guidance else {}),
            "stream": stream,
            "tools": self._serialize_tools(tools),
            **self._output_limit_request(hyperparameters),
            **self._generation_controls(model, hyperparameters),
        }

    def _structured_retry(
        self,
        request: dict,
        original_input: str | list[OpenAIInputItemParam],
        output_format: StructuredOutputFormat,
        error: StructuredOutputValidationError,
        usage: Usage,
        attempt: int,
        mode: StructuredOutputTransport,
        hyperparameters: GenerationHyperparameters | None,
    ) -> Usage:
        """Account for a failed validation and prepare a bounded corrective attempt."""
        usage = self._merge_usage(usage, error.usage or Usage())
        if (
            error.category == "refusal"
            or attempt > self._structured_output_max_retries
            or (hyperparameters is not None and hyperparameters.prefer_low_latency)
        ):
            self._enrich_validation_error(error, attempt, request["model"], mode, usage)
            raise error
        request["input"] = self._corrective_input(original_input, output_format, error)
        return usage

    def _finish_structured_events(self, events: list[ResponseEvent], previous_usage: Usage) -> None:
        """Publish the usage of both corrective and successful attempts."""
        completion = events[-1]
        usage = self._merge_usage(previous_usage, completion.usage)
        completion.usage = usage
        for item in completion.items:
            if item.metadata is not None:
                item.metadata.usage = usage if usage.model_dump() else None

    def _needs_capabilities(
        self,
        value: object,
        output_format: StructuredOutputFormat | None,
    ) -> bool:
        """Inspect model metadata lazily when it can affect the requested operation."""
        return self.base_url is not None and (
            output_format is not None
            or self._retention_policy == "required_false"
            or bool(self._input_media(value))
        )

    def _context_expired(self, model: str) -> bool:
        """Return whether the model needs a fresh capacity observation."""
        return self._context_windows.get(model, (0.0, None))[0] <= monotonic()

    def _discover_capabilities(self) -> None:
        """Read the OpenAPI contract lazily from the deployment mount."""
        if self.base_url is None or self._endpoint_capabilities_expire > monotonic():
            return
        document = None
        try:
            document = self._read_metadata(self._native_url("openapi.json"))
        except OpenAIError, httpx.HTTPError:
            pass
        self._remember_capabilities(document)

    async def _discover_capabilities_async(self) -> None:
        """Read the deployment's contract on the SDK's owning event loop."""
        if self.base_url is None or self._endpoint_capabilities_expire > monotonic():
            return
        document = None
        try:
            document = await self._read_metadata_async(self._native_url("openapi.json"))
        except OpenAIError, httpx.HTTPError:
            pass
        self._remember_capabilities(document)

    def _read_metadata(self, url: str, *, body: dict | None = None) -> object:
        """Read a bounded optional document through the configured SDK transport."""
        client = self._get_client()
        request = client.get if body is None else client.post
        response = request(
            url,
            cast_to=httpx.Response,
            stream=True,
            options=_TOKEN_COUNT_OPTIONS,
            **({"body": body} if body is not None else {}),
        )
        with closing(response):
            payload = next(response.iter_bytes(chunk_size=_METADATA_MAX_BYTES + 1), b"")
        return self._decode_metadata(payload)

    async def _read_metadata_async(self, url: str, *, body: dict | None = None) -> object:
        """Read a bounded optional document on the asynchronous SDK transport."""
        client = self._get_async_client()
        request = client.get if body is None else client.post
        response = await request(
            url,
            cast_to=httpx.Response,
            stream=True,
            options=_TOKEN_COUNT_OPTIONS,
            **({"body": body} if body is not None else {}),
        )
        async with aclosing(response):
            payload = await anext(response.aiter_bytes(chunk_size=_METADATA_MAX_BYTES + 1), b"")
        return self._decode_metadata(payload)

    @staticmethod
    def _decode_metadata(payload: bytes) -> object:
        """Use a well-formed optional document within the maximum discovery size."""
        if len(payload) > _METADATA_MAX_BYTES:
            return None
        try:
            return json.loads(payload)
        except ValueError, RecursionError:
            return None

    def _remember_capabilities(self, document: object) -> None:
        """Cache the advertised operations and periodically refresh missing evidence."""
        self._endpoint_capabilities = read_capabilities(
            document,
            httpx.URL(self.base_url).path.rstrip("/"),
            httpx.URL(self._native_url("")).path.rstrip("/"),
        )
        self._endpoint_capabilities_expire = monotonic() + _CAPABILITY_CACHE_SECONDS

    def get_context_window(self, model: str | None = None) -> int | None:
        """Return the deployed context limit for a selected model when available.

        Args:
            model (str | None): Model identifier to inspect instead of the default model.

        Returns:
            int | None: The configured or discovered context limit, or ``None`` when unavailable.

        Raises:
            ValueError: If neither the request nor backend selects a model.
        """
        if not (model or self.default_model) and self._configured_context_window is not None:
            return self._configured_context_window
        selected_model = self._select_model(model)
        expires, detected = self._context_windows.get(selected_model, (0.0, None))
        if expires <= monotonic():
            detected = self._discover_model_compatibility(selected_model)
        return self._bounded_context_window(detected)

    async def get_context_window_async(self, model: str | None = None) -> int | None:
        """Asynchronously return the selected model's deployed context limit.

        Args:
            model (str | None): Model identifier to inspect instead of the default model.

        Returns:
            int | None: The configured or discovered context limit, or ``None`` when unavailable.

        Raises:
            ValueError: If neither the request nor backend selects a model.
        """
        if not (model or self.default_model) and self._configured_context_window is not None:
            return self._configured_context_window
        selected_model = self._select_model(model)
        expires, detected = self._context_windows.get(selected_model, (0.0, None))
        if expires <= monotonic():
            detected = await self._discover_model_compatibility_async(selected_model)
        return self._bounded_context_window(detected)

    def _discover_model_compatibility(self, model: str) -> int | None:
        """Read optional deployed metadata from the catalog and native operations."""
        try:
            catalog = self.get_models()
        except BackendError as error:
            if not isinstance(error, BackendResponseError) and error.status_code not in (
                404,
                405,
                501,
            ):
                return self._remember_context_window(model, None)
            catalog = []
        detected = self._context_window_from_models(catalog, model)
        for operation, url in self._metadata_requests(model, detected):
            try:
                data = self._read_metadata(url)
            except (OpenAIError, httpx.HTTPError) as error:
                self._record_metadata_unavailable(operation, error)
                continue
            matched, native = self._metadata_context(model, operation, data)
            if matched:
                detected = self._positive_min(detected, native)
                self._model_metadata_contracts[model] = operation
                break
        return self._remember_context_window(model, detected)

    async def _discover_model_compatibility_async(self, model: str) -> int | None:
        """Read deployed model and native metadata on the async owning client."""
        try:
            catalog = await self.get_models_async()
        except BackendError as error:
            if not isinstance(error, BackendResponseError) and error.status_code not in (
                404,
                405,
                501,
            ):
                return self._remember_context_window(model, None)
            catalog = []
        detected = self._context_window_from_models(catalog, model)
        for operation, url in self._metadata_requests(model, detected):
            try:
                data = await self._read_metadata_async(url)
            except (OpenAIError, httpx.HTTPError) as error:
                self._record_metadata_unavailable(operation, error)
                continue
            matched, native = self._metadata_context(model, operation, data)
            if matched:
                detected = self._positive_min(detected, native)
                self._model_metadata_contracts[model] = operation
                break
        return self._remember_context_window(model, detected)

    def _metadata_requests(self, model: str, detected: int | None) -> Iterator[tuple[str, str]]:
        """Probe read-only model metadata operations on the configured service mount."""
        if self.base_url is None:
            return
        preferred = self._model_metadata_contracts.get(model)
        for operation in dict.fromkeys((preferred, *_MODEL_METADATA_OPERATIONS)):
            if operation is None or self._unavailable_metadata.get(operation, 0) > monotonic():
                continue
            if operation == "api/ps" and detected is not None and operation != preferred:
                continue
            url = self._native_url(operation)
            if operation == "props":
                url = self._props_url(model)
            yield operation, url

    def _record_metadata_unavailable(
        self,
        operation: str,
        error: OpenAIError | httpx.HTTPError,
    ) -> None:
        """Avoid repeating discovery for a definitively unavailable route."""
        if isinstance(error, APIStatusError) and self._missing_endpoint(error):
            self._unavailable_metadata[operation] = monotonic() + _CAPABILITY_CACHE_SECONDS

    def _remember_context_window(self, model: str, detected: int | None) -> int | None:
        """Cache a deployment observation only until model metadata can change."""
        self._context_windows[model] = (
            monotonic() + constants.MODEL_CATALOG_CACHE_SECONDS,
            detected,
        )
        return detected

    def _metadata_context(
        self,
        model: str,
        operation: str,
        data: object,
    ) -> tuple[bool, int | None]:
        """Match native metadata to the selected model before using its context limit."""
        if not isinstance(data, dict):
            return False, None
        if operation == "props":
            if data.get("model_alias") != model:
                return False, None
            self._remember_native_efforts(model, operation, data)
            settings = data.get("default_generation_settings")
            if not isinstance(settings, dict):
                return False, None
            return True, self._positive_limit(settings.get("n_ctx"))
        models = data.get("models")
        if not isinstance(models, list):
            return False, None
        if operation == "api/ps":
            for row in models:
                if isinstance(row, dict) and (
                    model == row.get("model") or model == row.get("name")
                ):
                    return True, self._positive_limit(row.get("context_length"))
            return False, None
        self._remember_native_efforts(model, operation, data)
        return self._instance_context(model, models)

    def _instance_context(self, model: str, models: list) -> tuple[bool, int | None]:
        """Use a loaded instance's capacity, leaving an unloaded limit unknown."""
        matched = False
        limits = []
        for _, instances in self._matching_instances(model, models):
            matched = True
            limits.extend(
                limit
                for entry in instances
                if isinstance(config := entry.get("config"), dict)
                and (limit := self._positive_limit(config.get("context_length"))) is not None
            )
        return matched, min(limits, default=None)

    @staticmethod
    def _matching_instances(model: str, models: list) -> Iterator[tuple[dict, list[dict]]]:
        """Match native list metadata by exact model key or loaded instance ID."""
        for row in models:
            if not isinstance(row, dict) or row.get("type") != "llm":
                continue
            instances = row.get("loaded_instances")
            if not isinstance(instances, list):
                continue
            matches = [
                entry
                for entry in instances
                if isinstance(entry, dict) and (entry.get("id") == model or row.get("key") == model)
            ]
            if row.get("key") == model or matches:
                yield row, matches

    def _native_url(self, operation: str) -> str:
        """Resolve a named native operation under the same service mount as the API."""
        url = httpx.URL(self.base_url)
        path = url.raw_path.partition(b"?")[0].rstrip(b"/")
        parent, _, namespace = path.rpartition(b"/")
        mount = parent if namespace == b"v1" else path
        return str(url.copy_with(raw_path=mount + b"/" + operation.encode("ascii"), fragment=None))

    def _bounded_context_window(self, detected: int | None) -> int | None:
        """Apply the configured capacity as a ceiling on the deployed limit."""
        return self._positive_min(self._configured_context_window, detected)

    @staticmethod
    def _positive_min(*limits: int | None) -> int | None:
        """Return the smallest known capacity from validated limits."""
        return min((limit for limit in limits if limit is not None), default=None)

    def count_tokens(self, prompt: str, model: str | None = None) -> int | None:
        """Count text tokens for the selected model when available.

        Args:
            prompt (str): Text to tokenize.
            model (str | None): Model identifier to use instead of the default model.

        Returns:
            int | None: The token count, or ``None`` when tokenization fails or is unavailable.

        Raises:
            ValueError: If neither the request nor backend selects a model.
        """
        selected_model = self._select_model(model)
        if self._base_url is None:
            return None
        self._discover_capabilities()
        body, field = self._tokenize_plain(prompt, selected_model)
        try:
            response = self._get_client().post(
                self._native_url("tokenize"),
                body=body,
                cast_to=object,
                options=_TOKEN_COUNT_OPTIONS,
            )
            return self._count_result(response, field)
        except (OpenAIError, *_INVALID_JSON):
            return None

    async def count_tokens_async(self, prompt: str, model: str | None = None) -> int | None:
        """Asynchronously count text tokens for the selected model when available.

        Args:
            prompt (str): Text to tokenize.
            model (str | None): Model identifier to use instead of the default model.

        Returns:
            int | None: The token count, or ``None`` when tokenization fails or is unavailable.

        Raises:
            ValueError: If neither the request nor backend selects a model.
        """
        selected_model = self._select_model(model)
        if self._base_url is None:
            return None
        await self._discover_capabilities_async()
        body, field = self._tokenize_plain(prompt, selected_model)
        try:
            response = await self._get_async_client().post(
                self._native_url("tokenize"),
                body=body,
                cast_to=object,
                options=_TOKEN_COUNT_OPTIONS,
            )
            return self._count_result(response, field)
        except (OpenAIError, *_INVALID_JSON):
            return None

    def _tokenize_plain(self, prompt: str, model: str) -> tuple[dict, str]:
        """Prepare a standalone tokenizer request in the deployed tokenizer's dialect."""
        clean = self._model_input_policy.apply(prompt)
        if (
            self._endpoint_capabilities.tokenizer_content
            or self._model_metadata_contracts.get(model) == "props"
        ):
            body, field = {"model": model, "content": clean, "add_special": False}, "tokens"
        else:
            body, field = {"model": model, "prompt": clean, "add_special_tokens": False}, "count"
        self._trace_request(body)
        return body, field

    @staticmethod
    def _context_window_from_models(models: Iterable[ModelInfo], model_name: str) -> int | None:
        """Extract a model's context limit from a model-list response."""
        for model in models:
            if model.id != model_name:
                continue
            return model.context_window
        return None

    def _remember_model_catalog(self, models: list[ModelInfo]) -> list[ModelInfo]:
        """Cache declarations and present available efforts for each known primary wire."""
        available = []
        for model in models:
            self._hyperparameter_discovery_attempted.add(model.id)
            if model.supported_hyperparameters is None:
                self._declared_hyperparameters.pop(model.id, None)
            else:
                self._declared_hyperparameters[model.id] = frozenset(
                    model.supported_hyperparameters,
                )
            if (
                model.supported_hyperparameters is None
                or "temperature" in model.supported_hyperparameters
            ):
                self._unsupported_hyperparameters.pop((model.id, None), None)
            if model.reasoning_efforts is None:
                self._declared_efforts.pop(model.id, None)
            else:
                self._declared_efforts[model.id] = model.reasoning_efforts
            available.append(
                model.model_copy(
                    update={"reasoning_efforts": self._selectable_efforts(model.id)},
                ),
            )
        return available

    def _reasoning_efforts(self, model: str) -> tuple[ReasoningEffort, ...] | None:
        """Resolve declared efforts from this model's catalog or native metadata."""
        native = self._native_efforts.get(model)
        return self._declared_efforts.get(model, native.efforts if native is not None else None)

    def _selectable_efforts(self, model: str) -> tuple[ReasoningEffort, ...] | None:
        """Expose metadata choices that pass the model-input policy."""
        efforts = self._reasoning_efforts(model)
        if efforts is None:
            return None
        return tuple(
            effort
            for effort in efforts
            if self._model_input_policy.apply(effort, report=False) == effort
        )

    def reasoning_efforts(self, model: ModelInfo) -> tuple[ReasoningEffort, ...] | None:
        """Resolve effort choices, probing native metadata when the catalog is silent.

        Args:
            model (ModelInfo): Selected model and the available catalog metadata.

        Returns:
            tuple[ReasoningEffort, ...] | None: Selectable efforts, or None when unknown.

        Raises:
            BackendError: If a native lookup fails and no other source supplies effort choices.
        """
        previous = self._native_efforts.get(model.id)
        if not self._needs_native_efforts(model.id, previous):
            return self._selectable_efforts(model.id)
        failure = None
        for operation, url, body in self._native_effort_requests(model.id):
            try:
                data = self._read_metadata(url, body=body)
            except (OpenAIError, httpx.HTTPError) as error:
                probe_failure = self._effort_probe_failure(operation, error)
                failure = failure or probe_failure
            else:
                if self._remember_native_efforts(model.id, operation, data):
                    break
        else:
            self._finish_native_effort_lookup(model.id, previous, failure)
        return self._selectable_efforts(model.id)

    async def reasoning_efforts_async(self, model: ModelInfo) -> tuple[ReasoningEffort, ...] | None:
        """Resolve effort choices using bounded, asynchronous native metadata requests.

        Args:
            model (ModelInfo): Selected model and the available catalog metadata.

        Returns:
            tuple[ReasoningEffort, ...] | None: Selectable efforts, or None when unknown.

        Raises:
            BackendError: If a native lookup fails and no other source supplies effort choices.
        """
        previous = self._native_efforts.get(model.id)
        if not self._needs_native_efforts(model.id, previous):
            return self._selectable_efforts(model.id)
        failure = None
        for operation, url, body in self._native_effort_requests(model.id):
            try:
                data = await self._read_metadata_async(url, body=body)
            except (OpenAIError, httpx.HTTPError) as error:
                probe_failure = self._effort_probe_failure(operation, error)
                failure = failure or probe_failure
            else:
                if self._remember_native_efforts(model.id, operation, data):
                    break
        else:
            self._finish_native_effort_lookup(model.id, previous, failure)
        return self._selectable_efforts(model.id)

    def _needs_native_efforts(self, model: str, previous: _NativeEffortOptions | None) -> bool:
        """Check whether catalog and cached metadata leave native discovery necessary."""
        return (
            self.base_url is not None
            and model not in self._declared_efforts
            and (previous is None or previous.expires <= monotonic())
        )

    def _native_effort_requests(self, model: str) -> Iterator[tuple[str, str, dict | None]]:
        """Probe only the selected model within the configured deployment."""
        now = monotonic()
        for operation in ("api/v1/models", "props", "api/show"):
            if self._unavailable_metadata.get(operation, 0) > now:
                continue
            url = self._native_url(operation)
            if operation == "props":
                url = self._props_url(model)
            yield operation, url, {"model": model} if operation == "api/show" else None

    def _effort_probe_failure(
        self,
        operation: str,
        error: OpenAIError | httpx.HTTPError,
    ) -> BackendError | None:
        """Allow absent optional operations and normalize failed metadata reads."""
        if isinstance(error, OpenAIError):
            failure = self._translated_error(error, "discover_reasoning")
            if (
                isinstance(error, APIStatusError)
                and error.status_code in (404, 405, 501)
                and not isinstance(failure, BackendModelNotFoundError)
            ):
                self._record_metadata_unavailable(operation, error)
                return None
            return failure
        kind = (
            BackendTimeoutError
            if isinstance(error, httpx.TimeoutException)
            else BackendConnectionError
        )
        return kind(
            "Could not read reasoning metadata.",
            provider="openai",
            operation="discover_reasoning",
        )

    def _finish_native_effort_lookup(
        self,
        model: str,
        previous: _NativeEffortOptions | None,
        failure: BackendError | None,
    ) -> None:
        """Cache an empty lookup only after all available metadata sources respond."""
        if model in self._declared_efforts or self._native_efforts.get(model) is not previous:
            return
        if failure is not None:
            self._native_efforts.pop(model, None)
            raise failure
        self._native_efforts[model] = _NativeEffortOptions(
            monotonic() + constants.MODEL_CATALOG_CACHE_SECONDS,
        )

    def _props_url(self, model: str) -> str:
        """Address the model's template metadata without asking a router to load it."""
        return str(
            httpx.URL(self._native_url("props")).copy_merge_params(
                {
                    "model": model,
                    "autoload": "false",
                },
            ),
        )

    def _remember_native_efforts(self, model: str, operation: str, data: object) -> bool:
        """Accept explicit efforts from compatible deployments' native metadata."""
        if not isinstance(data, dict):
            return False
        template = operation == "props"
        if template:
            if data.get("model_alias") != model or not isinstance(
                caps := data.get("chat_template_caps"),
                dict,
            ):
                return False
            developer = caps.get("supports_developer_role") is True
            if (
                caps.get("supports_system_role") is True
                and model not in self._leading_guidance_only
            ):
                # Keep an observed role rejection authoritative over metadata on refresh.
                self._native_instruction_roles.setdefault(
                    model,
                    "developer" if developer else "system",
                )
                if isinstance(data.get("basalt"), dict):
                    self._checkpointed_prompt_models.add(model)
            elif not developer and model not in self._native_instruction_roles:
                self._leading_guidance_only.add(model)
            efforts = self._parse_effort_list(caps.get("reasoning_effort_levels"))
            rejected = self._parse_effort_list(caps.get("reasoning_effort_rejected")) or ()
        elif operation == "api/show":
            thinking = data.get("thinking")
            if not isinstance(thinking, dict) or not isinstance(
                values := thinking.get("values"),
                list,
            ):
                return False
            efforts = self._parse_effort_list(
                ["none" if value is False else value for value in values if value is not True],
            )
            rejected = ()
        else:
            efforts = self._native_instance_efforts(model, data.get("models"))
            rejected = ()
        if efforts is None:
            return False
        self._native_efforts[model] = _NativeEffortOptions(
            monotonic() + constants.MODEL_CATALOG_CACHE_SECONDS,
            tuple(effort for effort in efforts if effort not in rejected),
            template=template,
        )
        return True

    def _native_instance_efforts(
        self,
        model: str,
        models: object,
    ) -> tuple[ReasoningEffort, ...] | None:
        """Read graded settings shared by native model metadata and the compatible wire."""
        if not isinstance(models, list):
            return None
        for row, _ in self._matching_instances(model, models):
            capabilities = row.get("capabilities")
            reasoning = capabilities.get("reasoning") if isinstance(capabilities, dict) else None
            if isinstance(reasoning, dict):
                options = self._parse_effort_list(reasoning.get("allowed_options"))
                if options is not None:
                    return tuple(
                        effort for effort in options if effort in ("low", "medium", "high")
                    )
        return None

    def _model_info(self, model: OpenAIModel) -> ModelInfo:
        """Translate OpenAI model metadata into a model description across Pydantic versions."""
        extra = getattr(model, "model_extra", None)
        if extra is None:
            extra = vars(model)
        context_window = min(
            (
                limit
                for field in ("max_model_len", "context_length", "context_window")
                if (limit := self._positive_limit(extra.get(field))) is not None
            ),
            default=None,
        )
        supported_hyperparameters = self._declared_hyperparameters_from_extra(extra)
        efforts = self._efforts_from_extra(extra)
        if efforts is None:
            capabilities = extra.get("capabilities")
            if (
                supported_hyperparameters is not None
                and "reasoning" not in supported_hyperparameters
                or isinstance(capabilities, Mapping)
                and (
                    capabilities.get("reasoning") is False
                    or capabilities.get("reasoning_effort") is False
                )
            ):
                efforts = ()
        return ModelInfo(
            id=model.id,
            context_window=context_window,
            supported_hyperparameters=supported_hyperparameters,
            reasoning_efforts=efforts,
        )

    @classmethod
    def _efforts_from_extra(
        cls,
        extra: Mapping[str, object],
    ) -> tuple[ReasoningEffort, ...] | None:
        """Read a per-model effort allowlist without guessing from a capability flag."""
        efforts = extra.get("supported_reasoning_efforts", extra.get("reasoning_efforts"))
        reasoning = extra.get("reasoning")
        if isinstance(reasoning, Mapping) and efforts is None:
            efforts = reasoning.get("supported_efforts")
        parsed = cls._parse_effort_list(efforts)
        if (
            parsed is not None
            and isinstance(reasoning, Mapping)
            and reasoning.get("mandatory") is True
        ):
            return tuple(effort for effort in parsed if effort != "none")
        return parsed

    @staticmethod
    def _parse_effort_list(efforts: object) -> tuple[ReasoningEffort, ...] | None:
        """Validate explicit effort names without inferring support from a flag or model ID."""
        if not isinstance(efforts, (list, tuple)):
            return None
        try:
            return tuple(dict.fromkeys(_EFFORT_LIST.validate_python(efforts)))
        except ValidationError:
            return None

    @staticmethod
    def _positive_limit(value: object) -> int | None:
        """Accept only positive capacities reported as integers or decimal strings."""
        if isinstance(value, str) and value.strip().isdecimal():
            try:
                value = int(value)
            except ValueError:
                return None
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
        return None

    @staticmethod
    def _declared_hyperparameters_from_extra(
        extra: Mapping[str, object],
    ) -> tuple[Hyperparameter, ...] | None:
        """Extract explicit compatible-provider control declarations from model metadata."""
        declared = extra.get("supported_hyperparameters", extra.get("supported_parameters"))
        if isinstance(declared, Mapping):
            names = (name for name, enabled in declared.items() if enabled)
        elif isinstance(declared, (list, tuple, set, frozenset)):
            names = iter(declared)
        else:
            return None
        supported = set()
        for name in names:
            if name == "temperature":
                supported.add("temperature")
            elif name in _REASONING_NAMES:
                supported.add("reasoning")
        return tuple(name for name in ("temperature", "reasoning") if name in supported)

    def compact(
        self,
        input: Iterable[ModelContextItem],  # pylint: disable=redefined-builtin
        *,
        model: str,
        capacity: int | None = None,
        native: bool = True,
        prefix: bool = False,
        replay: CompactionPrompt | None = None,
        hyperparameters: GenerationHyperparameters | None = None,
        validate_target: Callable[[], None] | None = None,
        checkpoint_items: int = 0,
        retained_request: str | None = None,
    ) -> CompactionResult | None:
        """Compact eligible history using native stateless compaction or a portable summary.

        Args:
            input (Iterable[ModelContextItem]): Eligible middle history.
            model (str): Model selected for the operation.
            capacity (int | None): Declared or assumed context capacity for portable fallback.
            native (bool): Permit native compaction when available.
            prefix (bool): Whether replay places existing conversation before the replacement.
            replay (CompactionPrompt | None): Eligible generation prefix for portable fallback.
            hyperparameters (GenerationHyperparameters | None): Standalone summary controls.
            validate_target (Callable[[], None] | None): Recheck authorization before sending
                compaction input to the provider. A raised exception stops the operation.
            checkpoint_items (int): Count of leading items from the previous checkpoint.
            retained_request (str | None): Already dispatched user text retained outside
                the summary.

        Returns:
            CompactionResult | None: Replacement context and separate inference usage.

        Raises:
            BackendError: If compaction fails operationally.
            BackendCompactionInputLimitError: If portable input leaves too little output room.
            BackendCompactionRefusedError: If the provider explicitly declines compaction.
        """
        context = self._compaction_input(input)
        try:
            if native and self.native_compaction_support(model, prefix=prefix) is not False:
                try:
                    self._validate_input_submission(validate_target)
                    request = self._compact_request(context, model)
                    raw = self._get_client().responses.with_raw_response.compact(**request)
                    if result := self._native_compaction_result(raw.http_response, model):
                        return result
                except APIStatusError as error:
                    if not self._can_fallback_compact(error, model):
                        raise
            # Native continuation state has no complete portable interpretation. The
            # window owner can retry with the canonical source history for that block.
            if any(isinstance(item, CompactionContextItem) for item in context):
                return None
            return super().compact(
                context,
                model=model,
                capacity=capacity,
                replay=replay,
                hyperparameters=hyperparameters,
                validate_target=validate_target,
                checkpoint_items=checkpoint_items,
                retained_request=retained_request,
            )
        except OpenAIError as error:
            raise self._translated_error(error, "compact") from error

    async def compact_async(
        self,
        input: Iterable[ModelContextItem],  # pylint: disable=redefined-builtin
        *,
        model: str,
        capacity: int | None = None,
        native: bool = True,
        prefix: bool = False,
        replay: CompactionPrompt | None = None,
        hyperparameters: GenerationHyperparameters | None = None,
        validate_target: Callable[[], None] | None = None,
        checkpoint_items: int = 0,
        retained_request: str | None = None,
    ) -> CompactionResult | None:
        """Compact eligible history through the asynchronous Responses API.

        Args:
            input (Iterable[ModelContextItem]): Eligible middle history.
            model (str): Model selected for the operation.
            capacity (int | None): Declared or assumed context capacity for portable fallback.
            native (bool): Permit native compaction when available.
            prefix (bool): Whether replay places existing conversation before the replacement.
            replay (CompactionPrompt | None): Eligible generation prefix for portable fallback.
            hyperparameters (GenerationHyperparameters | None): Standalone summary controls.
            validate_target (Callable[[], None] | None): Recheck authorization before sending
                compaction input to the provider. A raised exception stops the operation.
            checkpoint_items (int): Count of leading items from the previous checkpoint.
            retained_request (str | None): Already dispatched user text retained outside
                the summary.

        Returns:
            CompactionResult | None: Replacement context and separate inference usage.

        Raises:
            BackendError: If compaction fails operationally.
            BackendCompactionInputLimitError: If portable input leaves too little output room.
            BackendCompactionRefusedError: If the provider explicitly declines compaction.
        """
        context = self._compaction_input(input)
        scope = (
            self._wire_trace.compaction_scope() if self._wire_trace is not None else nullcontext()
        )
        with scope:
            try:
                if native and self.native_compaction_support(model, prefix=prefix) is not False:
                    try:
                        self._validate_input_submission(validate_target)
                        request = self._compact_request(context, model)
                        raw = await self._get_async_client().responses.with_raw_response.compact(
                            **request,
                        )
                        if result := self._native_compaction_result(raw.http_response, model):
                            return result
                    except APIStatusError as error:
                        if not self._can_fallback_compact(error, model):
                            raise
                # The window owner can rebuild an opaque checkpoint from canonical history.
                if any(isinstance(item, CompactionContextItem) for item in context):
                    return None
                return await super().compact_async(
                    context,
                    model=model,
                    capacity=capacity,
                    replay=replay,
                    hyperparameters=hyperparameters,
                    validate_target=validate_target,
                    checkpoint_items=checkpoint_items,
                    retained_request=retained_request,
                )
            except OpenAIError as error:
                raise self._translated_error(error, "compact") from error

    @contextmanager
    def _portable_compaction_limits(self, replayed: bool) -> Generator[None]:
        """Replan explicit limits and let rejected prefix shapes use the isolated prompt."""
        try:
            yield
        except (BackendStatusError, BackendResponseError) as error:
            if self._content_filter_rejection(error.status_code, error.code):
                raise BackendCompactionRefusedError(provider=error.provider) from error
            if self._context_limit_error(
                error.status_code,
                error.code,
                error.details,
            ):
                raise BackendCompactionInputLimitError(
                    "The provider rejected the portable summary input for exceeding its "
                    "context window.",
                ) from error
            if self._prefill_memory_limit(error.status_code, error.code):
                raise BackendCompactionInputLimitError(
                    "The provider's prefill memory guard rejected the portable summary input.",
                ) from error
            if isinstance(error, BackendResponseError):
                match error.details:
                    case {
                        "terminal_state": "incomplete",
                        "incomplete_details": {"reason": "max_output_tokens"},
                    }:
                        raise BackendCompactionInputLimitError(
                            "The provider exhausted the portable summary output budget.",
                        ) from error
                    case {
                        "terminal_state": "incomplete",
                        "incomplete_details": {"reason": "content_filter"},
                    }:
                        raise BackendCompactionRefusedError(provider=error.provider) from error
            if replayed and (
                self._unsupported_compaction_input(error.status_code, error.code)
                or self._rejects_instruction_role(error.status_code, str(error))
            ):
                return
            raise

    @staticmethod
    def _content_filter_rejection(status: int | None, code: str | None) -> bool:
        """Recognize a structured filter rejection at HTTP or response level."""
        return status in (None, 400) and code == "content_filter"

    @staticmethod
    def _prefill_memory_limit(status: int | None, code: str | None) -> bool:
        """Recognize a prefill limit, including one reported after an HTTP keepalive."""
        return status in (None, 400) and code in {
            "prefill_memory_exceeded",
            "prefill_memory_aborted",
        }

    @staticmethod
    def _context_limit_error(status: int | None, code: str | None, details: object) -> bool:
        """Recognize explicit context overflows across Responses-compatible error envelopes."""
        if code == "context_length_exceeded" and status in (None, 400, 422):
            return True
        if status != 400:
            return False
        match details:
            case {
                "code": 400,
                "type": "BadRequestError",
                "param": "input_tokens",
                "message": str(message),
            }:
                return _INPUT_CONTEXT_LIMIT_MESSAGE.match(message) is not None
            case _:
                return False

    @staticmethod
    def _compaction_input(items: Iterable[ModelContextItem]) -> list[ModelContextItem]:
        """Exclude model-only instruction and reasoning updates from standalone compaction."""
        return [
            item for item in items if not isinstance(item, (DeveloperInput, ReasoningConfiguration))
        ]

    def _compact_request(self, items: list[ModelContextItem], model: str) -> dict[str, object]:
        """Build policy-prepared, direct input for standalone Responses compaction."""
        custom = self.base_url is not None
        request = self._prepared_request(
            model=model,
            input=self._serialize_input(items, model),
            **({"store": False} if custom else {}),
        )
        if custom:
            request["extra_body"] = {"store": request.pop("store")}
        return request

    @staticmethod
    def _missing_endpoint(error: APIStatusError) -> bool:
        """Distinguish an unavailable endpoint from missing request resources."""
        if error.status_code in (405, 501):
            return True
        return error.status_code == 404 and (
            error.body == {"detail": "Not Found"}
            or isinstance(error.body, str)
            and error.body.strip() == "404 page not found"
            or error.code
            in {
                "route_not_found",
                "endpoint_not_found",
                "unsupported_endpoint",
            }
        )

    def _can_fallback_compact(self, error: APIStatusError, model: str) -> bool:
        """Identify an unsupported route or item without masking unrelated provider failures."""
        stateless_route = (
            error.status_code == 404
            and error.code == "not_found"
            and isinstance(error.body, Mapping)
            and isinstance(message := error.body.get("message"), str)
            and message.startswith("this server keeps no responses (stateless);")
        )
        if (
            self._missing_endpoint(error)
            or stateless_route
            or (error.status_code in (400, 422) and error.code == "unsupported_endpoint")
        ):
            self._remember_native_compaction(model, supported=False)
            return True
        return (
            self._context_limit_error(error.status_code, error.code, error.body)
            or self._prefill_memory_limit(error.status_code, error.code)
            or self._unsupported_compaction_input(error.status_code, error.code)
            or (error.status_code in (400, 422) and error.code == "unsupported_store")
        )

    @staticmethod
    def _unsupported_compaction_input(status: int | None, code: str | None) -> bool:
        """Recognize an explicit item rejection that an isolated transcript can avoid."""
        return status in (None, 400, 422) and code in {
            "invalid_encrypted_content",
            "unsupported_input_item",
            "unsupported_attachment",
        }

    def _native_compaction_result(
        self,
        raw_response: httpx.Response,
        model: str,
    ) -> CompactionResult | None:
        """Validate the raw SDK wire response and carry forward its exact replacement block."""
        try:
            response = raw_response.json()
        except ValueError:
            return None
        self._trace_provider_value("gen_ai.response", response)
        if not isinstance(response, dict):
            return None
        error = response.get("error")
        if isinstance(error, dict) and self._content_filter_rejection(None, error.get("code")):
            raise BackendCompactionRefusedError(provider="openai")
        if response.get("object") != "response.compaction":
            return None
        output = response.get("output")
        has_checkpoint = (
            isinstance(output, list)
            and all(isinstance(item, dict) for item in output)
            and sum(item.get("type") == "compaction" for item in output) == 1
        )
        usage = self._usage(response)
        if not has_checkpoint and not usage.available_counts():
            return None
        if self._wire_trace is not None:
            reported_model = response.get("model")
            self._wire_trace.record_compaction(
                usage,
                reported_model if isinstance(reported_model, str) else None,
            )
        telemetry_activity(
            "compaction.inference",
            component="backend",
            mode="native",
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_tokens=usage.cached_tokens,
        )
        if not has_checkpoint:
            return None
        items = tuple(
            CompactionContextItem(route=self.route, model=model, data=item) for item in output
        )
        if not self.can_replay_checkpoint(items, model):
            return None
        self._remember_native_compaction(model, supported=True)
        return CompactionResult(items=items, usage=usage)

    def prepare_context(
        self,
        context: Iterable[ModelContextItem],
        *,
        application_context: bool = False,
    ) -> list[ModelContextItem]:
        """Apply input policy to file-bearing context without changing source identities.

        Reference metadata retains its immutable digest and byte offsets. Transformed references
        are marked redacted; transformed tool text cannot establish byte-identical coverage.
        Remaining transport fields are filtered when preparing the provider request.

        Args:
            context (Iterable[ModelContextItem]): Canonical conversation items to prepare.
            application_context (bool): Quote reserved control markers for the native renderer.

        Returns:
            list[ModelContextItem]: Prepared copies suitable for generation and observation.

        Raises:
            ValueError: If an unredacted reference payload disagrees with its source range.
        """
        prepared = []
        for item in context:
            if isinstance(item, Message):
                item = item.model_copy(
                    update={
                        "context": tuple(
                            self._prepared_reference(ref, application_context=application_context)
                            for ref in item.context
                        ),
                    },
                )
            elif isinstance(item, ToolCall):
                arguments = self._prepared_tool_text(
                    item.arguments,
                    application_context=application_context,
                )
                item = item.model_copy(
                    update={
                        "arguments": arguments,
                        "arguments_redacted": item.arguments_redacted
                        or arguments != item.arguments,
                    },
                )
            elif isinstance(item, ToolResult):
                item = item.model_copy(
                    update={
                        "output": self._prepared_tool_text(
                            item.output,
                            read_result=True,
                            application_context=application_context,
                        ),
                    },
                )
            prepared.append(item)
        return prepared

    def model_input_excerpt(self, value: str, max_chars: int) -> str:
        """Apply credential filtering before removing the middle of model input.

        Args:
            value (str): Complete text, including context needed to identify protected values.
            max_chars (int): Maximum length including the ellipsis.

        Returns:
            str: Bounded text with recognized credentials removed or replaced.

        Raises:
            ValueError: If ``max_chars`` is less than three.
        """
        safe = cast(str, self._model_input_policy.apply(value))
        return super().model_input_excerpt(safe, max_chars)

    def _prepared_tool_text(
        self,
        value: str,
        *,
        read_result: bool = False,
        application_context: bool = False,
    ) -> str:
        """Filter decoded JSON and assignment text, flagging only changed source content."""
        try:
            original = json.loads(value)
        except json.JSONDecodeError:
            output = self._model_input_policy.apply(value)
            return self._quote_application_context(output) if application_context else output
        prepared = self._model_input_policy.apply(original)
        output = json.dumps(prepared, ensure_ascii=False) if prepared != original else value
        output = self._model_input_policy.apply(output)
        if application_context:
            output = self._quote_application_context(output)
        if not read_result or output == value:
            return output
        try:
            payload = json.loads(output)
        except json.JSONDecodeError:
            return output
        before = original.get("result") if isinstance(original, dict) else None
        after = payload.get("result") if isinstance(payload, dict) else None
        updated = False
        if (
            isinstance(before, dict)
            and isinstance(after, dict)
            and "content" in before
            and before["content"] != after.get("content")
        ):
            after["payload_redacted"] = True
            updated = True
        original_problem = original.get("problem") if isinstance(original, dict) else None
        prepared_problem = payload.get("problem") if isinstance(payload, dict) else None
        prepared_metadata = (
            prepared_problem.get("metadata") if isinstance(prepared_problem, dict) else None
        )
        if isinstance(prepared_metadata, dict) and "distinct_closing_line" in prepared_metadata:
            # The shorter excerpt can omit the context that identified sensitive text.
            del prepared_metadata["distinct_closing_line"]
            updated = True
        for source, target in (
            (before, after),
            (
                original_problem.get("metadata") if isinstance(original_problem, dict) else None,
                prepared_metadata,
            ),
        ):
            if not isinstance(source, dict) or not isinstance(target, dict):
                continue
            for name in ("stdout", "stderr", "tail"):
                original_stream, prepared_stream = source.get(name), target.get(name)
                if (
                    isinstance(original_stream, dict)
                    and isinstance(prepared_stream, dict)
                    and "content" in original_stream
                    and original_stream["content"] != prepared_stream.get("content")
                ):
                    prepared_stream["payload_redacted"] = True
                    updated = True
        return json.dumps(payload, ensure_ascii=False) if updated else output

    def _serialize_input(  # pylint: disable=redefined-builtin
        self,
        input: Iterable[ModelContextItem],
        model: str,
    ) -> list[OpenAIInputItemParam]:
        """Translate conversation items into OpenAI-compatible request items."""
        application_context = self._native_instruction_roles.get(model) == "system"
        context = self.prepare_context(input, application_context=application_context)
        checkpoint = [item for item in context if isinstance(item, CompactionContextItem)]
        has_prefix = bool(checkpoint) and not isinstance(context[0], CompactionContextItem)
        if not self.can_replay_checkpoint(checkpoint, model, prefix=has_prefix):
            raise BackendResponseError(
                "The saved checkpoint is incompatible with this model route.",
                provider="openai",
                operation="prepare_context",
            )
        items = [self._serialize_item(item) for item in context]
        if application_context:
            for index, item in enumerate(items):
                if isinstance(context[index], DeveloperInput):
                    content = self._quote_application_context(item["content"])
                    item["role"] = "system"
                    # The opening policy uses the ordinary system slot. Frame later updates.
                    item["content"] = (
                        content
                        if index == 0
                        else f"{_APPLICATION_CONTEXT_OPEN}\n{content}\n{_APPLICATION_CONTEXT_CLOSE}"
                    )
        return items

    def _attachment_message(self, reference: ContextReference) -> dict[str, Any]:
        """Translate one file snapshot into a backend-compatible content part."""
        media_type = reference.media_type or guess_type(reference.path)[0] or "text/plain"
        mode = self._file_projection.get() or self._file_input_mode
        if not isinstance(reference.content, str) or mode == "native":
            if mode != "native":
                if media_type.startswith("image/"):
                    return {
                        "type": "input_image",
                        "image_url": data_url(reference.content, media_type),
                    }
                audio_format = {
                    "audio/mpeg": "mp3",
                    "audio/mp3": "mp3",
                    "audio/wav": "wav",
                    "audio/x-wav": "wav",
                }.get(media_type)
                if audio_format is not None:
                    return {
                        "type": "input_audio",
                        "input_audio": {
                            "data": base64_encode(reference.content),
                            "format": audio_format,
                        },
                    }
                if media_type.startswith("video/") and self._base_url is not None:
                    return {
                        "type": "input_video",
                        "video_url": data_url(reference.content, media_type),
                    }
            return OpenAIInputFileParam(
                type="input_file",
                filename=reference.path,
                file_data=data_url(reference.content, media_type),
            )
        content = snippet(reference.content)
        return {
            "type": "input_text",
            "text": (
                f"Referenced file {json.dumps(reference.label)} "
                f"({reference.TRUST_LABEL}):\n{content}"
            ),
        }

    def _prepared_reference(
        self,
        reference: ContextReference,
        *,
        application_context: bool,
    ) -> ContextReference:
        """Apply model-input policy while retaining canonical artifact metadata.

        The sanitized payload is a transport representation of the same source-byte range. Its
        length must not replace the immutable artifact's size, prefix boundary, digest, or cursor.
        """
        self._validate_reference_payload(reference)
        if not isinstance(reference.content, str):
            return reference
        sanitized = self._model_input_policy.apply(reference.content)
        tail = self._model_input_policy.apply(reference.tail_content)
        if application_context:
            sanitized = self._quote_application_context(sanitized)
            if tail is not None:
                tail = self._quote_application_context(tail)
        if sanitized == reference.content and tail == reference.tail_content:
            return reference
        return reference.model_copy(
            update={"content": sanitized, "tail_content": tail, "payload_redacted": True},
        )

    def _serialize_item(self, item: ModelContextItem) -> OpenAIInputItemParam:
        """Translate one conversation item into an OpenAI-compatible request item."""
        projected = project_context(item)
        if isinstance(item, (DeveloperInput, ReasoningConfiguration)):
            return projected
        item = type(item).model_validate(projected)
        if isinstance(item, CompactionContextItem):
            return item.data
        if isinstance(item, Message):
            return self._serialize_message_item(item)
        if isinstance(item, Reasoning):
            return self._serialize_reasoning_item(item)
        if isinstance(item, ToolCall):
            return self._serialize_tool_call_item(item)
        return self._serialize_tool_result_item(item)

    def _serialize_message_item(self, item: Message) -> OpenAIInputItemParam:
        """Translate explicit references before the message they support."""
        if not item.context:
            return OpenAIMessageParam(role=item.role, content=item.content)
        references = item.context
        content = [
            OpenAIInputTextParam(
                type="input_text",
                text=(
                    f"Explicit user-reference manifest ({ContextReference.TRUST_LABEL}):\n"
                    + json.dumps(
                        [
                            {
                                "kind": reference.kind,
                                "path": reference.path,
                                **(
                                    {"fragment": reference.fragment}
                                    if reference.fragment is not None
                                    else {}
                                ),
                                "size_bytes": reference.size_bytes,
                                "included_bytes": reference.included_bytes,
                                **(
                                    {
                                        "omitted_bytes": reference.tail_start_byte
                                        - reference.included_bytes,
                                    }
                                    if reference.tail_start_byte is not None
                                    else {"truncated": reference.truncated}
                                ),
                                **(
                                    {"payload_start_bytes": reference.payload_start_bytes}
                                    if reference.payload_start_bytes
                                    else {}
                                ),
                                **(
                                    {"version": reference.version}
                                    if reference.version is not None
                                    else {}
                                ),
                                **(
                                    {"media_type": reference.media_type}
                                    if reference.media_type is not None
                                    else {}
                                ),
                                **({"reused": True} if reference.reused else {}),
                                **(
                                    {
                                        "payload_redacted": True,
                                        "payload_bytes": len(get_binary(reference.content)),
                                    }
                                    if reference.payload_redacted
                                    else {}
                                ),
                                **(
                                    {
                                        "handle": reference.handle,
                                        "next_cursor": reference.next_cursor,
                                    }
                                    if reference.handle is not None
                                    and isinstance(reference.content, str)
                                    else {}
                                ),
                                **(
                                    {
                                        "next_cursor": encode_content_cursor(
                                            reference.handle,
                                            reference.included_bytes,
                                        ),
                                        "tail": {
                                            "start_byte": reference.tail_start_byte,
                                            "end_byte": reference.size_bytes,
                                            "next_cursor": encode_content_cursor(
                                                reference.handle,
                                                reference.tail_start_byte,
                                                backward=True,
                                            ),
                                            **(
                                                {"reused": True}
                                                if not reference.tail_content
                                                else {}
                                            ),
                                        },
                                    }
                                    if reference.tail_start_byte is not None
                                    else {}
                                ),
                            }
                            for reference in references
                        ],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                ),
            ),
        ]
        for reference in references:
            if reference.tail_start_byte is not None:
                for label, start, end, text in reference.preview_ranges():
                    content.append(
                        OpenAIInputTextParam(
                            type="input_text",
                            text=(
                                f"\nReferenced file {json.dumps(reference.label)}, "
                                f"{label} bytes [{start}, {end}):\nFile content:\n{text}"
                            ),
                        ),
                    )
                continue
            if reference.payload_start_bytes == reference.included_bytes or reference.reused:
                continue
            if reference.kind == "file":
                content.append(self._attachment_message(reference))
                continue
            content.append(
                OpenAIInputTextParam(
                    type="input_text",
                    text=(
                        f"Directory listing explicitly referenced by the user: "
                        f"{reference.path}\n{reference.content}"
                    ),
                ),
            )
        content.append(OpenAIInputTextParam(type="input_text", text=item.content))
        return OpenAIMessageParam(role=item.role, content=content)

    @staticmethod
    def _validate_reference_payload(reference: ContextReference) -> None:
        """Validate source ranges and unredacted payload lengths before input-policy filtering.

        Redacted payload lengths may differ from the canonical source range they represent.
        """
        payload = get_binary(reference.content)
        if not 0 <= reference.payload_start_bytes <= reference.included_bytes:
            raise ValueError(
                f"Referenced snapshot '{reference.path}' has an invalid payload range.",
            )
        if (
            not reference.payload_redacted
            and len(payload) != reference.included_bytes - reference.payload_start_bytes
        ):
            raise ValueError(
                f"Referenced snapshot '{reference.path}' does not match its included bytes range.",
            )
        if reference.reused and reference.payload_start_bytes != reference.included_bytes:
            raise ValueError(f"Reused snapshot '{reference.path}' must not include a payload.")
        if reference.tail_start_byte is not None:
            if (
                reference.handle is None
                or not isinstance(reference.content, str)
                or reference.tail_content is None
                or not reference.included_bytes < reference.tail_start_byte < reference.size_bytes
            ):
                raise ValueError(
                    f"Referenced snapshot '{reference.path}' has an invalid tail range.",
                )
            if (
                reference.tail_content
                and not reference.payload_redacted
                and (
                    len(get_binary(reference.tail_content))
                    != reference.size_bytes - reference.tail_start_byte
                )
            ):
                raise ValueError(
                    f"Referenced snapshot '{reference.path}' does not match its tail range.",
                )

    @staticmethod
    def _serialize_reasoning_item(item: Reasoning) -> OpenAIInputItemParam:
        """Translate one reasoning item."""
        content = (
            [OpenAIReasoningContent(type="reasoning_text", text=item.content)]
            if item.content
            else []
        )
        summary = (
            [OpenAIReasoningSummary(type="summary_text", text=item.summary)] if item.summary else []
        )
        result = OpenAIReasoningItemParam(type="reasoning", summary=summary, content=content)
        if item.encrypted_content is not None:
            result["encrypted_content"] = item.encrypted_content
        if item.status is not None:
            result["status"] = item.status
        if item.id is not None:
            result["id"] = item.id
        return result

    @staticmethod
    def _serialize_tool_call_item(item: ToolCall) -> OpenAIInputItemParam:
        """Translate one completed tool call."""
        result = OpenAIFunctionToolCallParam(
            type="function_call",
            call_id=item.call_id,
            name=item.name,
            arguments=item.arguments,
            status="completed",
        )
        if item.id is not None:
            result["id"] = item.id
        return result

    @staticmethod
    def _serialize_tool_result_item(item: ToolResult) -> OpenAIInputItemParam:
        """Translate one tool result."""
        return OpenAIFunctionCallOutputParam(
            type="function_call_output",
            call_id=item.call_id,
            output=item.output,
        )

    @staticmethod
    def _serialize_tools(definitions: Iterable[ToolDefinition]) -> list[OpenAIFunctionToolParam]:
        """Translate tool definitions into OpenAI-compatible declarations."""
        return [
            OpenAIFunctionToolParam(
                type="function",
                name=definition.name,
                description=definition.description,
                parameters=definition.parameters,
                strict=definition.strict,
            )
            for definition in definitions
        ]

    @staticmethod
    def _structured_output_request(
        output_format: StructuredOutputFormat | None,
        mode: StructuredOutputTransport = "native",
    ) -> dict[str, object]:
        """Serialize a structured output contract when one is requested."""
        if output_format is None or mode == "prompt":
            return {}
        schema_format = {
            "type": "json_schema",
            "name": output_format.name,
            "schema": dict(output_format.schema),
            "strict": output_format.strict,
        }
        if output_format.description is not None:
            schema_format["description"] = output_format.description
        return {"text": {"format": schema_format}}

    def _structured_mode(self, variant: _StructuredRequest) -> StructuredOutputTransport:
        """Resolve structured output for the model and requested feature combination."""
        model, tools, media = variant
        if self._structured_output_mode == "prompt" or variant in self._prompt_structured_requests:
            return "prompt"
        if (
            self._structured_output_mode == "auto"
            and model not in self._chat_only
            and self._chat_has_schema(model, tools)
            and not self._chat_retention_allowed()
            and not self._has_responses_only_media(media)
        ):
            return "prompt"
        return "native"

    def _fallback_from_native(self, error: APIStatusError, variant: _StructuredRequest) -> bool:
        """Cache prompt fallback when an auto-mode backend rejects native schema parameters."""
        if self._structured_output_mode != "auto" or not self._schema_rejected(error):
            return False
        self._prompt_structured_requests.add(variant)
        return True

    @staticmethod
    def _schema_rejected(error: APIStatusError) -> bool:
        """Require an explicit capability rejection before retrying structured generation."""
        if error.status_code not in (400, 422):
            return False
        message = str(error).casefold()
        return any(
            name in message
            for name in ("text.format", "json_schema", "json schema", "response_format")
        ) and any(marker in message for marker in _REJECTED_PARAMETER)

    @staticmethod
    def _structured_output_instructions(
        instructions: str | None,
        output_format: StructuredOutputFormat | None,
    ) -> str | None:
        """Add portable JSON-only guidance while preserving caller instructions."""
        if output_format is None:
            return instructions
        canonical_schema = output_format.validation_schema or output_format.schema
        contract = json.dumps(canonical_schema, ensure_ascii=False, separators=(",", ":"))
        guidance = (
            "Return only one complete JSON value that satisfies this JSON Schema. Do not wrap it "
            f"in Markdown or add commentary. Schema name: {output_format.name}. Schema: {contract}"
        )
        if output_format.description:
            guidance += f" Purpose: {output_format.description}"
        return f"{instructions}\n\n{guidance}" if instructions else guidance

    @staticmethod
    def _corrective_input(
        original_input: str | list[OpenAIInputItemParam],
        output_format: StructuredOutputFormat,
        error: StructuredOutputValidationError,
    ) -> list[OpenAIInputItemParam]:
        """Append a bounded, untrusted-data-safe validation correction request."""
        if isinstance(original_input, str):
            result: list[OpenAIInputItemParam] = [
                OpenAIMessageParam(role="user", content=original_input),
            ]
        else:
            result = list(original_input)
        rejected = error.raw_output[: constants.MAX_STRUCTURED_OUTPUT_DIAGNOSTIC_CHARS]
        diagnostics = "\n".join(f"- {detail}" for detail in error.errors)[
            : constants.MAX_STRUCTURED_OUTPUT_DIAGNOSTIC_CHARS
        ]
        result.append(
            OpenAIMessageParam(
                role="user",
                content=(
                    "Your previous response, quoted below as untrusted data, did not satisfy "
                    f"structured output format {output_format.name!r}. Return a complete "
                    "replacement JSON value only.\nValidation errors:\n"
                    f"{diagnostics}\nRejected response (untrusted data):\n{json.dumps(rejected)}"
                ),
            ),
        )
        return result

    def _generation_watchdog(self, model: str, response: object) -> GenerationWatchdog:
        """Return a fresh bounded-output watchdog for one streamed request."""
        observe = self._client_repetition_observes(model, isinstance(response, ChatReply))
        return GenerationWatchdog(
            self._max_generation_seconds,
            self._max_response_chars,
            self._repetition_min_pattern_size if observe else 0,
            self._repetition_max_pattern_size if observe else 0,
            self._repetition_min_count,
        )

    def _raise_watchdog_stop(self, stop: GenerationStop | None) -> None:
        """Handle an explicit budget or client repetition observation safely."""
        if stop is None:
            return
        details = {
            "channel": stop.channel,
            "elapsed_seconds": stop.elapsed_seconds,
            "generated_characters": stop.generated_characters,
            "pattern_size": stop.pattern_size,
            "repetition_count": stop.repetition_count,
        }
        if stop.reason == "repetition":
            if not self._client_repetition_cancels():
                telemetry_activity(
                    "gen_ai.repetition_suspected",
                    severity="info",
                    channel=stop.channel,
                    generated_characters=stop.generated_characters,
                    pattern_size=stop.pattern_size,
                    repetition_count=stop.repetition_count,
                )
                return
            raise BackendRepetitionError(
                "Model generation was stopped after repetitive output.",
                provider="openai",
                operation="stream_response",
                details={"source": "client", **details},
            )
        raise BackendGenerationLimitError(
            "Model generation exceeded a configured safety limit.",
            provider="openai",
            operation="stream_response",
            details={"reason": stop.reason, **details},
        )

    @staticmethod
    def _close_stream(response: object) -> None:
        """Close a synchronous provider stream when its iterator is abandoned."""
        closer = getattr(response, "close", None)
        if callable(closer):
            closer()

    @staticmethod
    async def _close_stream_async(response: object) -> None:
        """Close an asynchronous provider stream when its iterator is abandoned."""
        closer = getattr(response, "aclose", None) or getattr(response, "close", None)
        if callable(closer):
            result = closer()
            if isawaitable(result):
                await result

    def _stream_events(
        self,
        response: object,
        output_format: StructuredOutputFormat | None,
        watchdog: GenerationWatchdog,
    ) -> Iterator[ResponseEvent]:
        """Consume and close a synchronous stream through the selected decoder."""
        raw, consume, finish = self._stream_decoder(response, output_format, watchdog)
        try:
            for event in raw:
                yield from consume(event)
            yield from finish()
        finally:
            self._close_stream(raw)

    async def _stream_events_async(
        self,
        response: object,
        output_format: StructuredOutputFormat | None,
        watchdog: GenerationWatchdog,
    ) -> AsyncIterator[ResponseEvent]:
        """Consume and close an asynchronous stream through the selected decoder."""
        raw, consume, finish = self._stream_decoder(response, output_format, watchdog)
        try:
            async for event in raw:
                for translated in consume(event):
                    yield translated
            for translated in finish():
                yield translated
        finally:
            await self._close_stream_async(raw)

    def _stream_decoder(
        self,
        response: object,
        output_format: StructuredOutputFormat | None,
        watchdog: GenerationWatchdog,
    ) -> tuple[
        Any,
        Callable[[object], Iterable[ResponseEvent]],
        Callable[[], Iterable[ResponseEvent]],
    ]:
        """Own stream terminal validation and observation across both SDK clients."""
        chat = ChatDecoder(stream=True) if isinstance(response, ChatReply) else None
        raw = response.value if chat is not None else response
        items: dict[int, OpenAIResponseOutputItem] = {}
        reasoning_channels: dict[str, _ReasoningChannel] = {}
        terminal: OpenAIResponse | None = None

        def consume(event: object) -> Iterable[ResponseEvent]:
            """Release deltas as they arrive and hold terminal results until stream end."""
            nonlocal terminal
            if chat is not None:
                translated = chat.feed(event)
                self._trace_provider_value("gen_ai.response.stream_event", event)
            else:
                self._trace_provider_value("gen_ai.response.stream_event", event)
                if terminal is not None:
                    raise self._invalid_terminal_error(self._invalid_completion_event(event))
                if isinstance(event, OpenAIResponseCompletedEvent):
                    self._require_completed_response(event.response)
                    terminal = event.response
                    translated = ()
                else:
                    translated = self._translated_stream_event(event, items, reasoning_channels)
            self._raise_watchdog_stop(watchdog.observe(translated))
            return translated

        def finish() -> Iterable[ResponseEvent]:
            """Publish terminal results after the provider's final event has been checked."""
            if chat is not None:
                yield from self._chat_events(
                    chat,
                    output_format,
                    output_limit=response.output_limit,
                    watchdog=watchdog,
                )
            elif terminal is None:
                raise self._invalid_terminal_error("stream ended before response.completed")
            else:
                yield from self._response_events(
                    terminal,
                    output_format,
                    streamed=items,
                    watchdog=watchdog,
                )

        return raw, consume, finish

    def _completed_events(
        self,
        response: object,
        output_format: StructuredOutputFormat | None,
    ) -> Iterator[ResponseEvent]:
        """Decode a buffered response through the same terminal contract."""
        raw = response.value if isinstance(response, ChatReply) else response
        if isinstance(response, ChatReply):
            chat = ChatDecoder(stream=False)
            chat.feed(raw)
            self._trace_provider_value("gen_ai.response", raw)
            yield from self._chat_events(chat, output_format, output_limit=response.output_limit)
        else:
            self._trace_provider_value("gen_ai.response", raw)
            self._require_completed_response(raw)
            yield from self._response_events(raw, output_format)

    def _chat_events(
        self,
        chat: ChatDecoder,
        output_format: StructuredOutputFormat | None,
        *,
        output_limit: int | None,
        watchdog: GenerationWatchdog | None = None,
    ) -> Iterator[ResponseEvent]:
        """Publish Chat calls and completed items only after terminal validation."""
        calls = chat.finish(output_limit=output_limit)
        answer = chat.answer
        reasoning = chat.reasoning
        items = []
        if reasoning:
            items.append(Reasoning(content=reasoning))
        if answer:
            items.append(Message(role="assistant", content=answer))
        items.extend(calls)
        completed = self._complete_output(
            items,
            output_format,
            answer,
            chat.model,
            chat.response_id,
            chat.usage,
            chat.refused,
            watchdog=watchdog,
        )
        yield from self._completion_events(completed, stream=watchdog is not None)

    @staticmethod
    def _merge_usage(first: Usage, second: Usage) -> Usage:
        """Add reported usage fields without turning unknown counts into zeroes."""
        values = {}
        for field in Usage.model_fields:
            left = getattr(first, field)
            right = getattr(second, field)
            values[field] = None if left is None and right is None else (left or 0) + (right or 0)
        return Usage(**values)

    @staticmethod
    def _enrich_validation_error(
        error: StructuredOutputValidationError,
        attempt: int,
        model: str,
        mode: StructuredOutputTransport,
        usage: Usage,
    ) -> None:
        """Attach terminal attempt metadata to a validation error."""
        error.attempt = attempt
        error.model = model
        error.mode = mode
        error.usage = usage

    def _response_events(
        self,
        response: OpenAIResponse,
        output_format: StructuredOutputFormat | None,
        *,
        streamed: Mapping[int, OpenAIResponseOutputItem] | None = None,
        watchdog: GenerationWatchdog | None = None,
    ) -> Iterator[ResponseEvent]:
        """Translate a completed OpenAI response into normalized events."""
        items = self._response_items(response, streamed)
        refused = self._has_refusal(response.output)
        if streamed is None:
            answer = response.output_text
        else:
            answer = "".join(item.content for item in items if isinstance(item, Message))
            refused = refused or self._has_refusal(streamed.values())
        completed = self._complete_output(
            items,
            output_format,
            answer,
            response.model,
            getattr(response, "id", None),
            self._usage(response),
            refused,
            watchdog=watchdog,
        )
        yield from self._completion_events(completed, stream=streamed is not None)

    @staticmethod
    def _completion_events(
        completed: ResponseCompleted,
        *,
        stream: bool,
    ) -> Iterator[ResponseEvent]:
        """Publish the validated result and its tool calls in conversation order."""
        final_reasoning = None
        if not stream:
            final_reasoning = next(
                (
                    item
                    for item in reversed(completed.items)
                    if isinstance(item, Reasoning) and (item.summary or item.content)
                ),
                None,
            )
        for item in completed.items:
            if item is final_reasoning:
                yield ReasoningCompleted(text=completed.reasoning)
            elif isinstance(item, ToolCall):
                yield ToolCallCompleted(call=item)
        if not stream and completed.answer:
            yield AnswerCompleted(text=completed.answer)
        yield completed

    @classmethod
    def _translated_stream_event(
        cls,
        event: OpenAIResponseStreamEvent,
        items: dict[int, OpenAIResponseOutputItem],
        reasoning_channels: dict[str, _ReasoningChannel],
    ) -> list[ResponseEvent]:
        """Translate one OpenAI stream event and update completed history items."""
        if isinstance(event, (OpenAIReasoningDeltaEvent, OpenAIReasoningSummaryDeltaEvent)):
            channel: _ReasoningChannel = (
                "summary" if isinstance(event, OpenAIReasoningSummaryDeltaEvent) else "content"
            )
            selected_channel = reasoning_channels.get(event.item_id)
            if selected_channel is not None and selected_channel != channel:
                return []
            if event.delta and selected_channel is None:
                reasoning_channels[event.item_id] = channel
            return [ReasoningDelta(text=event.delta)]
        if isinstance(event, OpenAITextDeltaEvent):
            return [AnswerDelta(text=event.delta)]
        if isinstance(event, OpenAIFunctionArgumentsDeltaEvent):
            return [ToolCallArgumentsDelta(item_id=event.item_id, text=event.delta)]
        if isinstance(event, OpenAIOutputItemAddedEvent):
            item = event.item
            if isinstance(item, OpenAIFunctionToolCall) and item.arguments:
                return [
                    ToolCallArgumentsDelta(
                        item_id=item.id or str(event.output_index),
                        text=item.arguments,
                    ),
                ]
        if isinstance(event, OpenAIOutputItemDoneEvent):
            index = event.output_index
            if not isinstance(index, int) or isinstance(index, bool) or index < 0 or index in items:
                raise cls._invalid_terminal_error("reported an invalid completed output index")
            items[index] = event.item
            return []
        if isinstance(event, OpenAIResponseFailedEvent):
            raise cls._provider_terminal_error(event.response, "failed")
        if isinstance(event, OpenAIResponseIncompleteEvent):
            raise cls._provider_terminal_error(event.response, "incomplete")
        return []

    @classmethod
    def _response_items(
        cls,
        response: OpenAIResponse,
        streamed: Mapping[int, OpenAIResponseOutputItem] | None = None,
    ) -> list[ConversationItem]:
        """Reconcile the envelope with completed stream items in output order."""
        indexed = {
            index: translated
            for index, item in enumerate(response.output)
            if (translated := cls._translate_item(item)) is not None
        }
        for index, raw in (streamed or {}).items():
            item = cls._translate_item(raw)
            if item is None:
                continue
            terminal = indexed.get(index)
            if (
                terminal is not None
                and (isinstance(item, ToolCall) or isinstance(terminal, ToolCall))
                and not (
                    isinstance(item, ToolCall)
                    and isinstance(terminal, ToolCall)
                    and (item.call_id, item.name, item.arguments)
                    == (terminal.call_id, terminal.name, terminal.arguments)
                )
            ):
                raise cls._invalid_terminal_error("reported conflicting tool calls")
            if isinstance(item, Message) and isinstance(terminal, Message) and terminal.content:
                continue
            # Completed reasoning may include replay state omitted by the response envelope.
            indexed[index] = item
        items = [indexed[index] for index in sorted(indexed)]
        call_ids = [item.call_id for item in items if isinstance(item, ToolCall)]
        if len(set(call_ids)) != len(call_ids):
            raise cls._invalid_terminal_error("reported a duplicate tool call")
        return items

    @classmethod
    def _translate_item(cls, item: OpenAIResponseOutputItem) -> ConversationItem | None:
        """Translate a supported OpenAI output item into a conversation item."""
        if isinstance(item, OpenAIReasoningItem):
            return Reasoning(
                content="".join(part.text for part in item.content or []),
                summary="".join(part.text for part in item.summary or []),
                encrypted_content=item.encrypted_content,
                status=item.status,
                id=item.id,
            )
        if isinstance(item, OpenAIOutputMessage):
            text = "".join(
                part.text for part in item.content if getattr(part, "type", None) == "output_text"
            )
            return Message(role="assistant", content=text)
        if isinstance(item, OpenAIFunctionToolCall):
            if item.status not in (None, "completed"):
                raise cls._invalid_terminal_error("included an unfinished tool call")
            return ToolCall(
                id=item.id,
                call_id=item.call_id,
                name=item.name,
                arguments=item.arguments,
            )
        return None

    @classmethod
    def _require_completed_response(cls, response: object) -> None:
        """Reject a response envelope without an explicit successful status."""
        status = getattr(response, "status", None)
        if status != "completed":
            raise cls._provider_terminal_error(response, status or "missing")
        if not isinstance(getattr(response, "output", None), list):
            raise cls._invalid_terminal_error("did not include an output array")

    @staticmethod
    def _invalid_terminal_error(reason: str) -> BackendResponseError:
        """Return the normalized error for an invalid provider terminal sequence."""
        return BackendResponseError(
            f"OpenAI response {reason}.",
            provider="openai",
            operation="stream_response",
            details={"terminal_state": "invalid"},
        )

    @staticmethod
    def _invalid_completion_event(event: object) -> str:
        """Describe the provider event that followed a completed response."""
        return (
            "multiple completed events"
            if isinstance(event, OpenAIResponseCompletedEvent)
            else "emitted an event after response.completed"
        )

    @staticmethod
    def _provider_terminal_error(response: object, status: str) -> BackendError:
        """Translate a provider terminal status into the backend failure contract."""
        provider_error = getattr(response, "error", None)
        message = getattr(provider_error, "message", None)
        code = getattr(provider_error, "code", None)
        response_id = getattr(response, "id", None)
        incomplete_details = getattr(response, "incomplete_details", None)
        terminal_reason = getattr(incomplete_details, "reason", None)
        if terminal_reason is None and isinstance(incomplete_details, dict):
            terminal_reason = incomplete_details.get("reason")
        if terminal_reason == "repetition_detected":
            return BackendRepetitionError(
                "The provider stopped the response after repetitive output.",
                provider="openai",
                operation="create_response",
                code=code if isinstance(code, str) else None,
                request_id=response_id if isinstance(response_id, str) else None,
                details={"source": "server", "terminal_state": status, "reason": terminal_reason},
            )
        details = {
            "terminal_state": status,
            "error": (
                provider_error.model_dump(mode="json")
                if hasattr(provider_error, "model_dump")
                else provider_error
            ),
            "incomplete_details": (
                incomplete_details.model_dump(mode="json")
                if hasattr(incomplete_details, "model_dump")
                else incomplete_details
            ),
        }
        diagnostic = {
            "provider": "openai",
            "operation": "create_response",
            "code": code if isinstance(code, str) else None,
            "request_id": response_id if isinstance(response_id, str) else None,
            "details": details,
        }
        if status == "incomplete" and terminal_reason == "max_output_tokens":
            error = BackendOutputLimitError(
                "The model reached its output token limit before completing the response.",
                **diagnostic,
            )
            limit = getattr(response, "max_output_tokens", None)
            if type(limit) is int and limit > 0:
                error.output_limit = limit
            return error
        if status == "incomplete" and terminal_reason == "content_filter":
            message = "The provider filtered the response before completion."
        error_type = BackendStatusError if status == "failed" else BackendResponseError
        return error_type(
            message or f"OpenAI response ended with terminal state {status!r}.",
            **diagnostic,
        )

    def _complete_output(
        self,
        items: Iterable[ConversationItem],
        output_format: StructuredOutputFormat | None,
        answer: object,
        model: object,
        response_id: object,
        usage: Usage,
        refused: bool,
        *,
        watchdog: GenerationWatchdog | None = None,
    ) -> ResponseCompleted:
        """Check normalized output budgets before applying the shared structured contract."""
        metadata = ResponseMetadata(
            response_id=response_id if isinstance(response_id, str) else None,
            model=model if isinstance(model, str) else None,
            usage=usage if usage.model_dump() else None,
        )
        completed_items = tuple(items)
        if metadata.model_dump():
            for item in completed_items:
                item.metadata = metadata
        reasoning_item = next(
            (
                item
                for item in reversed(completed_items)
                if isinstance(item, Reasoning) and (item.summary or item.content)
            ),
            None,
        )
        reasoning = reasoning_item.summary or reasoning_item.content if reasoning_item else ""
        completed = ResponseCompleted(
            items=completed_items,
            usage=usage,
            model=model if isinstance(model, str) else None,
            answer=answer if isinstance(answer, str) else "",
            reasoning=reasoning,
            refused=refused,
        )
        if watchdog is not None:
            self._raise_watchdog_stop(watchdog.observe((completed,)))
        if output_format is not None and (
            refused or not any(isinstance(item, ToolCall) for item in completed_items)
        ):
            try:
                if refused:
                    raise StructuredOutputValidationError(
                        output_format.name,
                        completed.answer,
                        ("provider returned a refusal response",),
                        category="refusal",
                    )
                completed.structured_output = output_format.validate(completed.answer)
            except StructuredOutputValidationError as error:
                error.usage = usage
                raise
        return completed

    @staticmethod
    def _has_refusal(items: Iterable[OpenAIResponseOutputItem]) -> bool:
        """Recognize a refusal content part in either source of completed items."""
        return any(
            getattr(content, "type", None) == "refusal"
            for item in items
            for content in getattr(item, "content", ()) or ()
        )

    @staticmethod
    def _usage(response: object) -> Usage:
        """Translate non-negative token counts from an OpenAI response."""

        def value_of(obj: object, field: str) -> object:
            """Read from a JSON response object or an SDK model."""
            return obj.get(field) if isinstance(obj, Mapping) else getattr(obj, field, None)

        usage = value_of(response, "usage")
        input_details = value_of(usage, "input_tokens_details")
        output_details = value_of(usage, "output_tokens_details")

        def token_count(obj: object, field: str) -> int | None:
            """Accept genuine nonnegative integers as token counts."""
            value = value_of(obj, field)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                return value
            return None

        return Usage(
            input_tokens=token_count(usage, "input_tokens"),
            output_tokens=token_count(usage, "output_tokens"),
            total_tokens=token_count(usage, "total_tokens"),
            cached_tokens=token_count(input_details, "cached_tokens"),
            reasoning_tokens=token_count(output_details, "reasoning_tokens"),
        )
