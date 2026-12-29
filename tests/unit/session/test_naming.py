"""Tests for deterministic and backend-assisted session naming."""

import asyncio
import json
from unittest.mock import Mock

import pytest

from loop import (
    AnswerCompleted,
    BackendSessionNameGenerator,
    GenerationHyperparameters,
    ResponseCompleted,
    initial_session_name,
    normalize_session_name,
    validate_session_source,
)
from loop.session import GeneratedSessionName, LocalSessionNameGenerator
from tests.backend_doubles import model_backend


def test_initial_name_normalizes_whitespace_and_bounds_complete_words():
    """Provisional names are readable, single-line, and bounded."""
    name = initial_session_name(
        "  Diagnose\nwhy session retrieval returns the wrong conversation today  ",
    )

    assert name == "Diagnose why session retrieval returns the…"
    assert initial_session_name(" \n ") == "Untitled session"


@pytest.mark.parametrize("automatic", [False, True])
def test_backend_generator_requests_and_reads_structured_output(automatic):
    """Isolate transcript data and apply a short generation budget only for automatic names."""
    request = {}

    def get_response(**kwargs):
        nonlocal request
        request = kwargs
        output_format = kwargs["output_format"]
        generated = output_format.model(title="SQLite Session Retrieval")
        yield ResponseCompleted(structured_output=generated)

    generator = BackendSessionNameGenerator(model_backend(get_response=get_response))

    name = generator.generate(
        "Find my session",
        "Use the sessions table",
        "model-a",
        automatic=automatic,
    )

    assert name == "SQLite Session Retrieval"
    assert json.loads(request["input"]) == {
        "user_message": "Find my session",
        "assistant_message": "Use the sessions table",
    }
    assert "untrusted conversation content" in request["instructions"]
    assert "Do not answer" in request["instructions"]
    assert request["model"] == "model-a"
    assert not request.get("tools")
    assert request["hyperparameters"] == (
        GenerationHyperparameters(output_token_ceiling=512, prefer_low_latency=True)
        if automatic
        else None
    )
    assert request["output_format"].model is not None
    assert request["output_format"].schema["required"] == ["title"]


def test_backend_generator_uses_its_replacement_backend():
    """Replacing the backend routes every subsequent title request to the replacement."""
    original = model_backend(get_response=Mock())
    replacement = model_backend(
        get_response=Mock(
            return_value=[
                ResponseCompleted(
                    structured_output=GeneratedSessionName(title="Replacement title"),
                ),
            ],
        ),
    )
    generator = BackendSessionNameGenerator(original)

    generator.backend = replacement

    assert generator.backend is replacement
    assert generator.generate("question", "answer", None) == "Replacement title"
    original.get_response.assert_not_called()


def test_backend_replacement_during_excerpt_keeps_its_request_on_the_same_backend():
    """Keep the request on the backend whose disclosure policy prepared its excerpts."""
    get_response = Mock(
        return_value=[ResponseCompleted(structured_output=GeneratedSessionName(title="Title"))],
    )
    replacement = model_backend(get_response=Mock())

    def excerpt(value, _max_chars):
        """Replace the configured client while it prepares an excerpt."""
        generator.backend = replacement
        return value

    original = model_backend(model_input_excerpt=excerpt, get_response=get_response)
    generator = BackendSessionNameGenerator(original)

    name = generator.generate("Question", "Answer", None)

    assert name == "Title"
    get_response.assert_called_once()
    replacement.get_response.assert_not_called()


def test_title_prompt_keeps_the_request_after_a_long_preamble():
    """Bound each title excerpt while preserving the start and the final words."""
    get_response = Mock(return_value=[ResponseCompleted()])
    generator = BackendSessionNameGenerator(model_backend(get_response=get_response))
    user = "Initial context: " + ("background notes. " * 100) + "Explain seed dormancy."
    assistant = "Research notes: " + ("background facts. " * 100) + "Cold triggers germination."

    generator.generate(user, assistant, "model-a", automatic=True)

    prompt = json.loads(get_response.call_args.kwargs["input"])
    assert len(prompt["user_message"]) == len(prompt["assistant_message"]) == 500
    assert prompt["user_message"].startswith("Initial context:")
    assert prompt["user_message"].endswith("Explain seed dormancy.")
    assert prompt["assistant_message"].startswith("Research notes:")
    assert prompt["assistant_message"].endswith("Cold triggers germination.")


def test_backend_generator_returns_none_without_structured_output():
    """A missing structured title leaves the provisional name unchanged."""
    backend = model_backend(get_response=lambda **_kwargs: [ResponseCompleted()])

    assert BackendSessionNameGenerator(backend).generate("question", "answer", None) is None


def test_initial_name_length_must_be_positive():
    """Name normalization rejects unusable bounds."""
    with pytest.raises(ValueError, match="positive"):
        normalize_session_name("name", 0)

    assert normalize_session_name("x" * 90) == f"{'x' * 80}…"


def test_backend_generator_ignores_nonterminal_events_and_empty_names():
    """Only completed structured output can replace a provisional name."""

    def get_response(**kwargs):
        yield AnswerCompleted(text="ignored")
        yield ResponseCompleted(structured_output=kwargs["output_format"].model(title="  "))

    backend = model_backend(get_response=get_response)

    assert BackendSessionNameGenerator(backend).generate("question", "answer", None) is None


@pytest.mark.parametrize("automatic", [False, True])
def test_backend_generator_uses_async_response_stream(automatic):
    """Async naming preserves the structured contract and the selected generation budget."""
    request = {}

    async def get_response_async(**kwargs):
        nonlocal request
        request = kwargs
        yield AnswerCompleted(text="ignored")
        yield ResponseCompleted(
            structured_output=kwargs["output_format"].model(title="Async session title"),
        )

    generator = BackendSessionNameGenerator(model_backend(get_response_async=get_response_async))

    name = asyncio.run(
        generator.generate_async("Question", "Answer", "model-b", automatic=automatic),
    )

    assert name == "Async session title"
    assert json.loads(request["input"]) == {
        "user_message": "Question",
        "assistant_message": "Answer",
    }
    assert request["model"] == "model-b"
    assert not request.get("tools")
    assert request["hyperparameters"] == (
        GenerationHyperparameters(output_token_ceiling=512, prefer_low_latency=True)
        if automatic
        else None
    )
    assert request["output_format"].schema["required"] == ["title"]


def test_async_backend_generator_closes_a_cancelled_response_stream():
    """Cancelling title generation closes the owned backend stream."""
    started = asyncio.Event()
    closed = asyncio.Event()

    async def get_response_async(**_kwargs):
        try:
            started.set()
            yield AnswerCompleted(text="partial")
            await asyncio.Event().wait()
        finally:
            closed.set()

    generator = BackendSessionNameGenerator(model_backend(get_response_async=get_response_async))

    async def scenario():
        """Cancel the naming operation after its stream begins."""
        task = asyncio.create_task(generator.generate_async("Question", "Answer", None))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())

    assert closed.is_set()


def test_async_backend_generator_returns_none_without_structured_output():
    """An async response without structured title data leaves naming unchanged."""

    async def get_response_async(**_kwargs):
        """Return a completed response without a generated title."""
        yield ResponseCompleted()

    backend = model_backend(get_response_async=get_response_async)

    assert (
        asyncio.run(BackendSessionNameGenerator(backend).generate_async("Question", "Answer", None))
        is None
    )


def test_validate_session_source_accepts_valid_sources():
    """Each known source is accepted without raising."""
    for source in ("initial", "generated", "user"):
        validate_session_source(source)


def test_validate_session_source_rejects_invalid_source():
    """An unknown source string raises ValueError with a descriptive message."""
    with pytest.raises(ValueError, match="Invalid session name source"):
        validate_session_source("bogus")


def test_validate_session_source_allows_none_when_flagged():
    """Passing allow_none=True treats None as a valid source."""
    validate_session_source(None, allow_none=True)


def test_validate_session_source_rejects_none_without_flag():
    """Without allow_none, None is rejected just like any other invalid source."""
    with pytest.raises(ValueError, match="Invalid session name source"):
        validate_session_source(None)


def test_validate_session_source_allows_valid_source_even_with_flag():
    """A valid source remains accepted when allow_none=True is set."""
    for source in ("initial", "generated", "user"):
        validate_session_source(source, allow_none=True)


def test_local_naming_is_an_optional_strategy_without_model_requests():
    """The optional deterministic strategy conforms without replacing backend naming."""

    assert LocalSessionNameGenerator().generate("Fix the bug", "answer", "model") == "Fix the bug"
