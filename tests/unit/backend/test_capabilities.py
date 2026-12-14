"""Verify capability discovery from compatible endpoint schemas."""

import pytest

from loop.backend.capabilities import EndpointCapabilities, WireCapabilities, read_capabilities


def operation(schema):
    """Build the JSON request description used by an OpenAPI POST operation."""
    return {"post": {"requestBody": {"content": {"application/json": {"schema": schema}}}}}


def test_read_capabilities_uses_mounted_or_canonical_operations_and_local_references():
    """Project advertised field variants without using component titles or owner names."""
    doc = {
        "info": {"title": "Arbitrary server"},
        "paths": {
            "/gateway/v1/chat/completions": operation({"$ref": "#/components/schemas/Chat"}),
            "/v1/chat/completions": operation({"properties": {"ignored": {}}}),
            "/v1/responses": operation(
                {
                    "properties": {
                        "input": {
                            "items": {
                                "properties": {
                                    "content": {
                                        "items": {"properties": {"type": {"const": "input_image"}}},
                                    },
                                },
                            },
                        },
                        "text": {"properties": {"format": {"properties": {"schema": {}}}}},
                    },
                },
            ),
            "/apply-template": operation({"properties": {"messages": {}}}),
            "/gateway/tokenize": operation(
                {
                    "anyOf": [
                        {"properties": {"content": {}}},
                        {
                            "properties": {"messages": {}, "tools": {}},
                            "additionalProperties": False,
                        },
                    ],
                },
            ),
        },
        "components": {
            "schemas": {
                "Chat": {
                    "allOf": [
                        {
                            "properties": {
                                "messages": {"items": {"$ref": "#/components/schemas/Message"}},
                                "store": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
                            },
                        },
                        {
                            "properties": {
                                "response_format": {
                                    "properties": {
                                        "type": {"enum": [None, "json_object", "json_schema"]},
                                    },
                                },
                            },
                        },
                    ],
                },
                "Message": {
                    "properties": {
                        "reasoning": {"type": "string"},
                        "content": {
                            "items": {
                                "oneOf": [
                                    {"properties": {"type": {"const": "video_url"}}},
                                    {"properties": {"input_audio": {}, "file": {}, "ignored": {}}},
                                    {"$ref": "#/components/schemas/Message"},
                                ],
                            },
                        },
                    },
                },
            },
        },
    }

    capabilities = read_capabilities(doc, "/gateway/v1", "/gateway")

    assert capabilities == EndpointCapabilities(
        chat=WireCapabilities(
            media=frozenset({"input_video", "input_audio", "input_file"}),
            json_schema=True,
            store=True,
            reasoning_field="reasoning",
        ),
        responses=WireCapabilities(media=frozenset({"input_image"}), json_schema=True),
        template=True,
        tokenizer_content=True,
        tokenizer_tools=True,
        native_compaction=False,
    )


def test_native_compaction_is_recognized_from_its_own_mounted_operation():
    """An advertised compact operation is independent of the generation schema."""
    document = {"paths": {"/gateway/v1/responses/compact": operation({"properties": {}})}}

    assert read_capabilities(document, "/gateway/v1", "/gateway").native_compaction is True


@pytest.mark.parametrize("document", [None, [], {"paths": []}, {"paths": {"https://foreign": {}}}])
def test_missing_or_unrecognized_schemas_supply_no_evidence(document):
    """Only known operations on the configured service can declare capabilities."""
    assert read_capabilities(document, "/v1", "") == EndpointCapabilities()


def test_external_references_and_nonboolean_storage_supply_no_retention_evidence():
    """An unrelated reference or permissive request schema cannot authorize storage fallback."""
    document = {
        "paths": {
            "/v1/chat/completions": operation(
                {
                    "properties": {
                        "messages": {"items": {"$ref": "https://foreign.test/contract#Message"}},
                        "store": {"type": "string"},
                        "response_format": {"properties": {"json_schema": {}}},
                    },
                },
            ),
            "/tokenize": operation({"properties": {"messages": {}, "tools": {}}}),
        },
    }

    capabilities = read_capabilities(document, "/v1", "")

    assert capabilities.chat == WireCapabilities(json_schema=True)
    assert capabilities.tokenizer_tools is False


def test_schema_walk_ignores_unbounded_variants():
    """A service cannot force unbounded work during schema traversal."""
    opts = [{"description": str(index)} for index in range(1024)]
    opts.append({"properties": {"store": {"type": "boolean"}}})
    document = {"paths": {"/v1/chat/completions": operation({"anyOf": opts})}}

    assert read_capabilities(document, "/v1", "").chat == WireCapabilities()


@pytest.mark.parametrize(
    "store",
    [
        {"type": "boolean", "readOnly": True},
        {"type": "boolean", "const": True},
        {"type": "boolean", "enum": [True]},
        {"type": "boolean", "enum": [0]},
        {"type": "boolean", "not": {"const": False}},
        {"type": "array", "items": {"type": "boolean"}},
        {"oneOf": [{"type": "boolean"}, {"const": False}]},
        {"allOf": [{"type": "boolean"}, {"$ref": "https://foreign.test/contract"}]},
        {"allOf": [{"type": "boolean"}, {"$ref": "#/components/schemas/Store%25"}]},
        {"allOf": [{"type": "boolean"}, {"$ref": "#/components/schemas/Missing"}]},
        {"allOf": [{"type": "boolean"}, {"$ref": "#/components/schemas/Store"}]},
        {"anyOf": []},
        {"anyOf": "boolean"},
        {"oneOf": [{"type": "boolean"}, {"type": "unknown"}]},
        {"type": "boolean", "enum": False},
        None,
    ],
)
def test_storage_control_must_accept_false(store):
    """A read-only control or a constraint requiring storage supplies no retention evidence."""
    document = {
        "paths": {
            "/v1/chat/completions": operation({"properties": {"store": store}}),
        },
        "components": {"schemas": {"Store": store}},
    }

    assert read_capabilities(document, "/v1", "").chat.store is False


@pytest.mark.parametrize(
    "root",
    [
        {"type": "array", "items": {"properties": {"store": {"type": "boolean"}}}},
        {"items": {"properties": {"store": {"type": "boolean"}}}},
        {"anyOf": [{"properties": {"store": {"type": "boolean"}}}, {"type": "object"}]},
        {
            "allOf": [
                {"properties": {"store": {"type": "boolean"}}},
                {"additionalProperties": False},
            ],
        },
        {"allOf": [{"properties": {"store": {"type": "boolean"}}}, False]},
        {
            "properties": {"store": {"type": "boolean"}},
            "patternProperties": {"^store$": {"const": True}},
        },
        {
            "properties": {"store": {"type": "boolean"}},
            "dependencies": {"store": {"properties": {"store": {"const": True}}}},
        },
        {
            "allOf": [
                {"properties": {"store": {"type": "boolean"}}},
                {"additionalProperties": {"const": True}},
            ],
        },
    ],
)
def test_storage_control_must_belong_to_the_request_object(root):
    """Nested or conditional controls cannot authorize strict retention on the request."""
    document = {"paths": {"/v1/chat/completions": operation(root)}}

    assert read_capabilities(document, "/v1", "").chat.store is False


@pytest.mark.parametrize(
    "store",
    [
        {"oneOf": [{"$ref": "#/components/schemas/Store"}, {"type": "null"}]},
        {"type": ["boolean", "null"], "if": {"const": False}, "then": {"enum": [False]}},
    ],
)
def test_storage_control_recognizes_nullable_boolean_and_local_scalar_references(store):
    """A local declaration can include another type or constraints while permitting false."""
    document = {
        "paths": {"/v1/chat/completions": operation({"properties": {"store": store}})},
        "components": {"schemas": {"Store": {"type": "boolean", "enum": [False]}}},
    }

    assert read_capabilities(document, "/v1", "").chat.store is True


def test_tokenizer_can_advertise_tool_aware_template_controls_without_strict_validation():
    """Find a full template contract even when the tokenizer accepts other fields."""
    document = {
        "paths": {
            "/tokenize": operation(
                {
                    "properties": {"messages": {}, "tools": {}, "response_format": {}},
                },
            ),
        },
    }

    assert read_capabilities(document, "/v1", "").tokenizer_tools is True
