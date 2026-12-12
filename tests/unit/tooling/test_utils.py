"""Tests for tooling utility functions."""

import json
from typing import Annotated

import pytest
from pydantic import BaseModel, Field

from loop import Problem
from loop.tooling import (
    ToolContext,
    ToolRegistrationError,
    get_tool_arguments_model,
    get_tool_description,
    get_tool_schema,
    normalize_optional_null,
    serialize_tool_problem,
    serialize_tool_result,
    takes_tool_context,
)

# pylint: disable=unused-argument, redefined-outer-name


@pytest.mark.parametrize(
    "value",
    [None, " None ", "null ", "n" * 10000, 0, ["null"], {"value": "None"}],
)
def test_normalize_optional_null_preserves_other_values(value):
    """Non-sentinels and nested values remain unchanged."""
    assert normalize_optional_null(value) is value


@pytest.mark.parametrize("value", ["", "None", "none", "nOnE", "null", "NULL", "NuLl"])
def test_normalize_optional_null_accepts_empty_and_case_insensitive_spellings(value):
    """An empty string and either null-like spelling mean unset."""
    assert normalize_optional_null(value) is None


def test_get_tool_description_returns_flattened_summary():
    """Only the normalized first docstring paragraph becomes the description."""

    def documented() -> None:
        """First line
        continues here.

        Extra details are excluded.
        """

    assert get_tool_description(documented) == "First line continues here."


def test_get_tool_description_rejects_missing_docstring():
    """A callable without documentation cannot provide tool metadata."""

    def undocumented() -> None:
        pass

    with pytest.raises(ToolRegistrationError, match="must have a docstring"):
        get_tool_description(undocumented)


def test_get_tool_arguments_model_builds_strict_fields_and_defaults():
    """Annotations, constraints, defaults, and strict extra handling form the argument model."""

    def choose(
        value: Annotated[int, Field(gt=0)],
        note: str | None = None,
    ) -> None:
        pass

    model = get_tool_arguments_model(choose, "choose_value")

    assert model.__name__ == "ChooseValueArguments"
    assert model.model_validate({"value": 2}).model_dump() == {"value": 2, "note": None}
    with pytest.raises(ValueError):
        model.model_validate({"value": 0})
    with pytest.raises(ValueError):
        model.model_validate({"value": 1, "unexpected": True})


@pytest.mark.parametrize("context_annotation", [ToolContext, ToolContext | None])
def test_get_tool_arguments_model_omits_typed_tool_context(context_annotation):
    """The runtime tool context is not exposed as a model-supplied argument."""

    def contextual(context: context_annotation, value: int) -> None:
        pass

    model = get_tool_arguments_model(contextual, "contextual")

    assert model.model_json_schema()["properties"] == {
        "value": {"title": "Value", "type": "integer"},
    }
    assert model.model_validate({"value": 2}).model_dump() == {"value": 2}
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        model.model_validate({"value": 2, "context": None})


@pytest.mark.parametrize("context_annotation", [ToolContext, ToolContext | None])
def test_get_tool_arguments_model_rejects_tool_context_after_first_parameter(context_annotation):
    """Tool context cannot occupy a model-controlled argument position."""

    def misplaced(value: int, context: context_annotation) -> None:
        pass

    with pytest.raises(ToolRegistrationError, match="must declare ToolContext as its first"):
        get_tool_arguments_model(misplaced, "misplaced")


def test_takes_tool_context_identifies_only_a_typed_first_parameter():
    """Context injection is selected by annotation instead of parameter name."""

    def contextual(context: ToolContext) -> None:
        pass

    def ordinary(self: str) -> None:
        pass

    def empty() -> None:
        pass

    assert takes_tool_context(contextual)
    assert not takes_tool_context(ordinary)
    assert not takes_tool_context(empty)


@pytest.mark.parametrize(
    ("function", "parameter"),
    [
        (lambda value, /: None, "value"),
        (lambda *values: None, "values"),
        (lambda **values: None, "values"),
    ],
)
def test_get_tool_arguments_model_rejects_unsupported_parameter_kinds(function, parameter):
    """Parameters that cannot be supplied as JSON keyword fields are rejected."""
    with pytest.raises(ToolRegistrationError, match=f"unsupported parameter '{parameter}'"):
        get_tool_arguments_model(function, "invalid")


def test_get_tool_arguments_model_rejects_missing_annotation():
    """Every supported parameter requires an explicit type annotation."""

    def untyped(value):
        return value

    with pytest.raises(ToolRegistrationError, match="needs a type annotation"):
        get_tool_arguments_model(untyped, "untyped")


def test_get_tool_schema_recursively_applies_strict_object_rules():
    """Definitions, properties, arrays, and composition alternatives are adapted recursively."""
    schema = {
        "type": "object",
        "$defs": {"Nested": {"type": "object", "properties": {"name": {"type": "string"}}}},
        "properties": {
            "nested": {"$ref": "#/$defs/Nested"},
            "items": {"type": "array", "items": {"type": "object", "properties": {}}},
            "choice": {
                "anyOf": [{"type": "object", "properties": {"a": {"type": "string"}}}, True],
                "oneOf": [{"type": "object", "properties": {"b": {"type": "integer"}}}],
                "allOf": [{"type": "object", "properties": {"c": {"type": "boolean"}}}],
            },
            "optional": {"type": ["string", "null"], "default": None},
            "retained": {"type": "integer", "default": 3},
        },
    }

    result = get_tool_schema(schema)

    assert result is schema
    assert result["additionalProperties"] is False
    assert result["required"] == ["nested", "items", "choice", "optional", "retained"]
    assert result["$defs"]["Nested"]["additionalProperties"] is False
    assert result["properties"]["items"]["items"]["additionalProperties"] is False
    assert result["properties"]["choice"]["anyOf"][0]["additionalProperties"] is False
    assert result["properties"]["choice"]["oneOf"][0]["additionalProperties"] is False
    assert result["properties"]["choice"]["allOf"][0]["additionalProperties"] is False
    assert "default" not in result["properties"]["optional"]
    assert result["properties"]["retained"]["default"] == 3


def test_serialize_tool_result_supports_strings_models_and_json_values():
    """Supported result categories use the wire representation expected by tool outputs."""

    class Result(BaseModel):
        value: int

    assert json.loads(serialize_tool_result("plain")) == {"ok": True, "result": "plain"}
    assert json.loads(serialize_tool_result(Result(value=4))) == {
        "ok": True,
        "result": {"value": 4},
    }
    assert json.loads(serialize_tool_result({"ready": True})) == {
        "ok": True,
        "result": {"ready": True},
    }


def test_serialize_tool_result_rejects_non_json_values():
    """Unsupported result values preserve the JSON encoder's explicit failure."""
    with pytest.raises(TypeError):
        serialize_tool_result(object())


def test_serialize_tool_problem_includes_the_complete_problem():
    """Failed result envelopes retain the complete structured problem contract."""
    problem = Problem(
        code="tool.invalid_arguments",
        title="Invalid arguments",
        detail="Invalid payload.",
        instance="err_test",
        metadata={"fields": [{"field": "value"}]},
    )

    assert json.loads(serialize_tool_problem(problem)) == {
        "ok": False,
        "problem": problem.model_dump(mode="json"),
    }


def test_serialize_tool_result_treats_problems_as_failures():
    """Returning a problem from a tool selects the failed result envelope."""
    problem = Problem(code="tool.failed", title="Failed", detail="No result.")

    assert json.loads(serialize_tool_result(problem))["problem"]["code"] == "tool.failed"
