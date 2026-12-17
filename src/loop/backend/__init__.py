"""Expose backend contracts and implementations."""

__all__ = [
    "Backend",
    "BackendAuthenticationError",
    "BackendBadRequestError",
    "BackendCompactionInputLimitError",
    "BackendCompactionRefusedError",
    "BackendConflictError",
    "BackendConnectionError",
    "BackendError",
    "BackendGenerationLimitError",
    "BackendModelNotFoundError",
    "BackendNotFoundError",
    "BackendPermissionDeniedError",
    "BackendRateLimitError",
    "BackendRepetitionError",
    "BackendRequestFormatChangedError",
    "BackendResponseError",
    "BackendServerError",
    "BackendStatusError",
    "BackendTimeoutError",
    "CompactionHeadroom",
    "CompactionPrompt",
    "GenerationHyperparameters",
    "OpenAIBackend",
    "estimate_context",
    "project_context",
    "project_portable_context",
]

from .backend import Backend, CompactionHeadroom, CompactionPrompt, GenerationHyperparameters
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
    BackendPermissionDeniedError,
    BackendRateLimitError,
    BackendRepetitionError,
    BackendRequestFormatChangedError,
    BackendResponseError,
    BackendServerError,
    BackendStatusError,
    BackendTimeoutError,
)
from .openai import OpenAIBackend
from .utils import estimate_context, project_context, project_portable_context
