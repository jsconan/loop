"""Provide recording test doubles for the model transport contract."""

from contextlib import contextmanager, nullcontext
from unittest.mock import AsyncMock, Mock

from loop.backend import Backend, CompactionHeadroom, estimate_context
from loop.utils import truncate_middle


async def _unavailable_async(*args, **kwargs):
    """Simulate a deployment without a token-count endpoint."""


@contextmanager
def _generation_dispatch(started):
    """Signal at the model double's logical generation boundary."""
    started()
    yield


def model_backend(backend=None, **properties):
    """Supply stable route capabilities and request scopes to an isolated transport mock."""
    defaults = {
        "default_model": "default-model",
        "route": "recording:model",
        "endpoint": "",
        "file_input_mode": None,
        "resolve_file_input_mode": lambda mode: mode,
        "file_projection": lambda mode: nullcontext(),
        "request_validation": lambda validate: nullcontext(),
        "generation_dispatch": _generation_dispatch,
        "generation_warnings": lambda report: nullcontext(),
        "instruction_layout": lambda model: "leading",
        "supports_trailing_guidance": lambda model: False,
        "retains_request_guidance": lambda model: False,
        "supports_reasoning_updates": lambda model: False,
        "native_compaction_support": lambda model, **kwargs: True,
        "can_replay_checkpoint": lambda items, model, **kwargs: True,
        "preserves_compacted_reasoning": False,
        "generation_reserve": lambda capacity: max(1, min(2048, capacity // 8)),
        "portable_compaction_budget": lambda capacity: capacity,
        "token_count_scope": lambda model: None,
        "preserves_prefix_rendering": lambda changes, model: True,
        "compaction_headroom": Mock(return_value=CompactionHeadroom(1)),
        "compaction_headroom_async": AsyncMock(return_value=CompactionHeadroom(1)),
        "prepare_context": list,
        "model_input_excerpt": truncate_middle,
        "estimate_generation": lambda items, instructions, tools, model: estimate_context(
            items,
            instructions=instructions,
            tools=tools,
        ),
        "count_generation": lambda *args, **kwargs: None,
        "count_generation_async": _unavailable_async,
        "get_context_window": Mock(return_value=None),
        "get_context_window_async": AsyncMock(return_value=None),
    }
    if backend is None:
        metadata = {
            "get_models": Mock(return_value=[]),
            "get_models_async": AsyncMock(return_value=[]),
            "reasoning_efforts": Mock(side_effect=lambda model: model.reasoning_efforts),
            "reasoning_efforts_async": AsyncMock(side_effect=lambda model: model.reasoning_efforts),
        }
        backend = Mock(spec=Backend, **(defaults | metadata | properties))
    else:
        for name, default in defaults.items():
            current = getattr(backend, name, None)
            if isinstance(current, Mock) and (
                name in ("prepare_context", "get_context_window", "default_model")
                or name == "get_context_window_async"
                and isinstance(current, AsyncMock)
            ):
                continue
            if current is None or isinstance(current, Mock):
                setattr(backend, name, default)
    return backend
