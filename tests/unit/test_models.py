"""Verify serialization and value semantics for loop models."""

import json

import pytest
from pydantic import BaseModel, Field, model_validator

from loop import (
    Message,
    ModelCallMetrics,
    Reasoning,
    Response,
    ResponseMetadata,
    ResponseMetrics,
    StructuredOutputFormat,
    StructuredOutputValidationError,
    ToolCall,
    ToolResult,
    Usage,
)
from loop.models import ContextReference, PrefillBaseline


class Person(BaseModel):
    """Represent a validated person response."""

    name: str
    age: int


class Directory(BaseModel):
    """Represent nested structures used to verify strict schema generation."""

    owner: Person = Field(description="Directory owner.")
    members: list[Person]
    contact: Person | str
    nickname: str | None = None


class Title(BaseModel):
    """Represent a one-field structured text response."""

    title: str


class Count(BaseModel):
    """Represent a one-field non-text response."""

    count: int


class OrderedRange(BaseModel):
    """Represent a semantic constraint not expressible by the generated schema."""

    start: int
    end: int

    @model_validator(mode="after")
    def validate_order(self):
        """Require the range end to follow its start."""
        if self.end <= self.start:
            raise ValueError("end must be greater than start")
        return self


def test_models_serialize_nested_values_to_python_and_json() -> None:
    """Models recursively expose their content as Python and JSON values."""
    response = Response(
        answer="done",
        reasoning="thought",
        tool_calls=(ToolCall(call_id="call", name="demo", arguments="{}"),),
        items=(Message(role="assistant", content="done"),),
        usage=Usage(total_tokens=12),
        model="served-model",
        metrics=ResponseMetrics(duration_seconds=1.25, time_to_first_chunk_seconds=0.5),
    )

    expected = {
        "answer": "done",
        "reasoning": "thought",
        "tool_calls": [{"call_id": "call", "name": "demo", "arguments": "{}", "id": None}],
        "items": [{"role": "assistant", "content": "done"}],
        "usage": {"total_tokens": 12},
        "model": "served-model",
        "metrics": {"duration_seconds": 1.25, "time_to_first_chunk_seconds": 0.5},
    }
    assert response.model_dump(mode="json") == expected
    assert json.loads(response.model_dump_json()) == expected


def test_unmeasured_responses_omit_timing_metadata() -> None:
    """A response without a recorded timer does not serialize a synthetic duration."""
    response = Response(answer="done", reasoning="")
    assert response.metrics is None
    assert "metrics" not in response.model_dump()


def test_unsplit_reference_has_no_split_preview_ranges():
    """A complete attachment remains a single transport payload."""
    snapshot = ContextReference(
        kind="file",
        path="manifest.txt",
        content="dock-9",
        size_bytes=6,
        included_bytes=6,
        truncated=False,
    )

    assert snapshot.preview_ranges() == ()


@pytest.mark.parametrize("source", ["relative.txt", "/invalid\0name"])
def test_reference_rejects_an_invalid_physical_source(source):
    """Persisted source checks cannot resolve relative or invalid path spellings at replay."""
    with pytest.raises(ValueError, match="File snapshot sources must be absolute paths"):
        ContextReference(
            kind="file",
            path="source.txt",
            file_sources=(source,),
            size_bytes=0,
            included_bytes=0,
            truncated=False,
        )


@pytest.mark.parametrize(
    ("tokens", "first_token", "spread", "expected"),
    [
        (105, 0.14, 0.004, (100, 0.1)),
        (5, 0.06, 0.004, None),
        (7, 0.043, 0.004, None),
        (7, 0.0401, 0, None),
        (105, 1.5, 0.004, None),
    ],
)
def test_prefill_timing_only_reports_resolvable_overhead_adjusted_measurements(
    tokens,
    first_token,
    spread,
    expected,
):
    """Use paired token and latency differences that clear the timing resolution."""
    call = ModelCallMetrics(
        usage=Usage(input_tokens=1200 + tokens, cached_tokens=1200),
        duration_seconds=1,
        time_to_first_chunk_seconds=first_token,
        prefill_baseline=PrefillBaseline(tokens=5, seconds=0.04, spread_seconds=spread),
    )

    timing = call.prefill_timing

    if expected is None:
        assert timing is None
    else:
        assert timing is not None
        assert (timing.tokens, timing.seconds) == pytest.approx(expected)
    assert call.time_to_first_chunk_seconds == first_token


def test_tool_argument_redaction_is_transient() -> None:
    """Prepared argument visibility stays local and does not change durable tool-call records."""
    call = ToolCall(call_id="call", name="demo", arguments="{}", arguments_redacted=True)
    assert call.arguments_redacted is True
    expected = {"call_id": "call", "name": "demo", "arguments": "{}", "id": None}
    assert call.model_dump() == expected
    assert json.loads(call.model_dump_json()) == expected
    assert ToolCall.model_validate(expected).arguments_redacted is False


def test_terminal_controls_remove_input_before_storage_or_display() -> None:
    """A transient terminal control cannot expose input through its saved call copy."""
    original = ToolCall(
        call_id="terminal",
        name="control_command_terminal",
        arguments='{"handle":"owned","action":"write","content":"secret"}',
    )
    redacted = original.for_storage()
    assert original.arguments.endswith('"secret"}')
    assert redacted.arguments == "{}"
    assert redacted.arguments_redacted
    assert (
        ToolCall(call_id="other", name="run_command", arguments="{}").for_storage().arguments
        == "{}"
    )


def test_conversation_items_expose_optional_response_metadata() -> None:
    """Every conversation item can retain response-level usage without changing local inputs."""
    metadata = ResponseMetadata(
        response_id="response_1",
        model="served-model",
        usage=Usage(input_tokens=10, output_tokens=2, total_tokens=12),
    )
    items = (
        Message(role="assistant", content="done", metadata=metadata),
        Reasoning(content="thought", metadata=metadata),
        ToolCall(call_id="call", name="demo", arguments="{}", metadata=metadata),
        ToolResult(call_id="call", output="done", metadata=metadata),
    )

    assert all(item.metadata == metadata for item in items)
    assert Message(role="user", content="hello").model_dump() == {
        "role": "user",
        "content": "hello",
    }
    assert items[0].model_dump()["metadata"] == {
        "response_id": "response_1",
        "model": "served-model",
        "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
    }


def test_structured_output_format_retains_and_uses_a_pydantic_model() -> None:
    """Model formats generate schemas and validate raw or fenced JSON responses."""
    output_format = StructuredOutputFormat.from_model(
        Person,
        name="person_record",
        description="A person.",
    )

    assert output_format.name == "person_record"
    assert output_format.description == "A person."
    assert output_format.strict is True
    assert output_format.model is Person
    assert output_format.schema["additionalProperties"] is False
    assert output_format.schema["required"] == ["name", "age"]
    assert output_format.validate('{"name":"Ada","age":36}') == Person(name="Ada", age=36)
    assert output_format.validate('\n```json\n{"name":"Grace","age":37}\n```\n') == Person(
        name="Grace",
        age=37,
    )
    assert output_format.validate('```\n{"name":"Linus","age":38}\n```') == Person(
        name="Linus",
        age=38,
    )
    assert StructuredOutputFormat.from_model(Person).name == "Person"
    assert StructuredOutputFormat.from_model(Person, strict=False).schema == (
        Person.model_json_schema()
    )


def test_structured_output_format_normalizes_nested_pydantic_schema() -> None:
    """Strict model schemas normalize definitions, references, arrays, unions, and defaults."""
    schema = StructuredOutputFormat.from_model(Directory).schema

    assert schema["additionalProperties"] is False
    assert schema["required"] == ["owner", "members", "contact", "nickname"]
    assert schema["$defs"]["Person"]["additionalProperties"] is False
    assert schema["properties"]["owner"]["description"] == "Directory owner."
    assert "$ref" not in schema["properties"]["owner"]
    assert schema["properties"]["members"]["items"] == {"$ref": "#/$defs/Person"}
    assert len(schema["properties"]["contact"]["anyOf"]) == 2
    assert "default" not in schema["properties"]["nickname"]


def test_structured_output_format_uses_a_callback_or_returns_decoded_json() -> None:
    """Raw schemas optionally transform decoded JSON through their validator callback."""
    schema = {"type": "array", "items": {"type": "integer"}}
    output_format = StructuredOutputFormat(
        name="numbers",
        schema=schema,
        validator=tuple,
    )

    assert output_format.validate("[1, 2]") == (1, 2)
    assert StructuredOutputFormat(name="numbers", schema=schema).validate("[1, 2]") == [1, 2]


def test_structured_output_format_locally_enforces_raw_json_schema() -> None:
    """Raw formats reject schema-invalid JSON even when no custom validator is supplied."""
    output_format = StructuredOutputFormat(
        name="numbers",
        schema={"type": "array", "items": {"type": "integer"}},
    )

    with pytest.raises(StructuredOutputValidationError) as captured:
        output_format.validate('[1, "two"]')

    assert captured.value.format_name == "numbers"
    assert captured.value.raw_output == '[1, "two"]'
    assert captured.value.errors == ("$[1]: 'two' is not of type 'integer'",)


def test_single_string_field_format_accepts_scalar_provider_fallbacks() -> None:
    """One-field text models tolerate JSON-string and plain-text provider fallbacks."""
    output_format = StructuredOutputFormat.from_model(Title, name="session_name")

    assert output_format.validate('"JSON string title"') == Title(title="JSON string title")
    assert output_format.validate("\n\nOverview of naming.py session generation'\n") == Title(
        title="Overview of naming.py session generation'",
    )
    assert output_format.validate("```\nPlain fenced title\n```") == Title(
        title="Plain fenced title",
    )
    with pytest.raises(StructuredOutputValidationError, match="Count"):
        StructuredOutputFormat.from_model(Count).validate("plain text")


@pytest.mark.parametrize(
    "output_format",
    [
        StructuredOutputFormat.from_model(Person),
        StructuredOutputFormat(
            name="person",
            schema={"type": "object"},
            validator=lambda value: int(value["age"]),
        ),
    ],
)
def test_structured_output_format_wraps_decoding_and_validation_errors(output_format) -> None:
    """Malformed or type-invalid output raises the public structured validation error."""
    text = "not-json" if output_format.model is not None else '{"age":"invalid"}'

    with pytest.raises(StructuredOutputValidationError, match=output_format.name):
        output_format.validate(text)


def test_structured_output_format_reports_pydantic_semantic_validation_paths() -> None:
    """Model-only semantic failures retain Pydantic diagnostics after schema validation."""
    with pytest.raises(StructuredOutputValidationError) as captured:
        StructuredOutputFormat.from_model(OrderedRange).validate('{"start":2,"end":1}')

    assert captured.value.errors == ("$: Value error, end must be greater than start",)


def test_structured_output_format_rejects_json_embedded_in_markdown() -> None:
    """Structured validation does not extract JSON from prose or non-JSON fences."""
    output_format = StructuredOutputFormat.from_model(Person)

    for text in (
        'Result: {"name":"Ada","age":36}',
        '```text\n{"name":"Ada","age":36}\n```',
        '```json\n{"name":"Ada","age":36}\n```\nMore text',
    ):
        with pytest.raises(StructuredOutputValidationError, match="Person"):
            output_format.validate(text)


def test_structured_output_format_rejects_invalid_configuration() -> None:
    """Formats require a name and exactly one optional validation mechanism."""
    with pytest.raises(ValueError, match="name must not be empty"):
        StructuredOutputFormat(name="", schema={})
    with pytest.raises(ValueError, match="both a model and validator"):
        StructuredOutputFormat(
            name="person",
            schema={},
            model=Person,
            validator=int,
        )
    with pytest.raises(ValueError, match="Invalid structured output JSON Schema"):
        StructuredOutputFormat(name="invalid", schema={"type": "not-a-json-type"})
