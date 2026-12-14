"""Read capabilities from the schemas advertised by an OpenAI-compatible endpoint."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from string import ascii_letters, digits

from jsonschema import Draft202012Validator
from referencing import Registry

_MEDIA_PARTS = {
    "image_url": "input_image",
    "input_image": "input_image",
    "video_url": "input_video",
    "input_video": "input_video",
    "input_audio": "input_audio",
    "file": "input_file",
    "input_file": "input_file",
}
_SCHEMA_PREFIX = "#/components/schemas/"
_COMPONENT_NAME_CHARACTERS = frozenset(ascii_letters + digits + "._-")
_MAX_SCHEMA_NODES = 1024
_MAX_STORAGE_SCHEMA_NODES = 64
_SCHEMA_COMPOSITIONS = ("anyOf", "oneOf", "allOf")
_SCALAR_CONDITIONS = ("not", "if", "then", "else")
_SCHEMA_TYPES = ("array", "boolean", "integer", "null", "number", "object", "string")
_STORAGE_SCHEMA_ANNOTATIONS = frozenset(
    {
        "$comment",
        "title",
        "description",
        "example",
        "examples",
        "deprecated",
        "default",
        "readOnly",
        "writeOnly",
        "nullable",
    },
)
_STORAGE_REQUEST_FIELDS = _STORAGE_SCHEMA_ANNOTATIONS | {
    "$ref",
    "type",
    "properties",
    "required",
    "additionalProperties",
    "allOf",
}
_STORAGE_SCHEMA_FIELDS = _STORAGE_SCHEMA_ANNOTATIONS | {
    "$ref",
    "type",
    "const",
    "enum",
    *_SCHEMA_COMPOSITIONS,
    *_SCALAR_CONDITIONS,
}


@dataclass(frozen=True, slots=True)
class WireCapabilities:
    """Describe features found in one operation's request schema.

    Args:
        media (frozenset[str]): Supported attachment kinds in Loop's input vocabulary.
        json_schema (bool): Whether the operation declares a structured output schema.
        store (bool): Whether a writable storage control explicitly permits false.
        reasoning_field (str | None): The advertised reasoning field for history replay.
    """

    media: frozenset[str] = frozenset()
    json_schema: bool = False
    store: bool = False
    reasoning_field: str | None = None


@dataclass(frozen=True, slots=True)
class EndpointCapabilities:
    """Describe advertised operations on the configured service mount.

    Args:
        responses (WireCapabilities): Features advertised for Responses.
        chat (WireCapabilities): Features advertised for Chat Completions.
        template (bool): Whether the native renderer accepts Chat message lists.
        tokenizer_content (bool): Whether the native tokenizer accepts a content field.
        tokenizer_tools (bool | None): Whether the tokenizer advertises tool-aware counting.
            None means the tokenizer contract was unavailable.
        native_compaction (bool | None): Whether the published Responses API includes compaction.
            None means the route was not established by the published operations.
    """

    responses: WireCapabilities = field(default_factory=WireCapabilities)
    chat: WireCapabilities = field(default_factory=WireCapabilities)
    template: bool = False
    tokenizer_content: bool = False
    tokenizer_tools: bool | None = None
    native_compaction: bool | None = None


def read_capabilities(document: object, api_path: str, native_path: str) -> EndpointCapabilities:
    """Read request schemas for known operations, resolving only local component references.

    Args:
        document (object): Parsed OpenAPI document from the configured service.
        api_path (str): Path of the configured OpenAI-compatible base URL.
        native_path (str): Deployment path that contains native operations.

    Returns:
        EndpointCapabilities: Advertised features, with missing evidence left unspecified.
    """
    paths = _object(_object(document).get("paths"))
    components = _object(_object(_object(document).get("components")).get("schemas"))
    chat = _request_body(paths, api_path, "/v1", "/chat/completions")
    responses = _request_body(paths, api_path, "/v1", "/responses")
    template = _request_body(paths, native_path, "", "/apply-template")
    tokenizer = _request_body(paths, native_path, "", "/tokenize")
    native_compaction = bool(_post_operation(paths, api_path, "/v1", "/responses/compact"))
    responses_advertised = bool(_post_operation(paths, api_path, "/v1", "/responses"))
    messages = _property(chat, "messages", components)
    chat_format = _property(chat, "response_format", components)
    response_text = _property(responses, "text", components)
    response_format = _property(response_text, "format", components)
    return EndpointCapabilities(
        chat=WireCapabilities(
            media=_media_parts(messages, components),
            json_schema=_supports_json_schema(chat_format, components),
            store=_supports_storage_control(chat, components),
            reasoning_field=next(
                (
                    name
                    for name in ("reasoning", "reasoning_content")
                    if _property(messages, name, components)
                ),
                None,
            ),
        ),
        responses=WireCapabilities(
            media=_media_parts(_property(responses, "input", components), components),
            json_schema=_supports_json_schema(response_format, components),
            store=_supports_storage_control(responses, components),
        ),
        template=bool(_property(template, "messages", components)),
        tokenizer_content=bool(_property(tokenizer, "content", components)),
        tokenizer_tools=(
            any(
                {"messages", "tools"} <= (fields := _object(node.get("properties"))).keys()
                and (node.get("additionalProperties") is False or "response_format" in fields)
                for node in _variants(tokenizer, components)
            )
            if tokenizer[0] is not None
            else None
        ),
        native_compaction=native_compaction if native_compaction or responses_advertised else None,
    )


def _object(value: object) -> dict:
    """Return a JSON object or an empty object for a value of another shape."""
    return value if isinstance(value, dict) else {}


def _request_body(paths: dict, mount: str, root: str, operation: str) -> tuple[object, ...]:
    """Resolve the request schema for a fixed operation under a mounted or published path."""
    post = _post_operation(paths, mount, root, operation)
    request = _object(post.get("requestBody"))
    content = _object(request.get("content"))
    return (_object(content.get("application/json")).get("schema"),)


def _post_operation(paths: dict, mount: str, root: str, operation: str) -> dict:
    """Find one advertised POST operation under the configured mount or canonical root."""
    spec = paths.get(mount + operation, paths.get(root + operation))
    return _object(_object(spec).get("post"))


def _variants(
    roots: tuple[object, ...],
    components: dict,
    *,
    array_items: bool = True,
) -> Iterator[dict]:
    """Walk local unions, array elements, and references with a finite node budget."""
    pending = list(roots)
    visited = set()
    while pending and len(visited) < _MAX_SCHEMA_NODES:
        node = pending.pop()
        if not isinstance(node, dict) or id(node) in visited:
            continue
        visited.add(id(node))
        yield node
        if reference := _local_schema(node.get("$ref"), components):
            pending.append(reference)
        for key in _SCHEMA_COMPOSITIONS:
            choices = node.get(key)
            if isinstance(choices, list):
                pending.extend(choices[:_MAX_SCHEMA_NODES])
        if array_items:
            pending.append(node.get("items"))


def _property(roots: tuple[object, ...], name: str, components: dict) -> tuple[object, ...]:
    """Read a field across the advertised variants of a request object."""
    return tuple(
        properties[name]
        for node in _variants(roots, components)
        if name in (properties := _object(node.get("properties")))
    )


def _local_schema(reference: object, components: dict) -> dict | None:
    """Resolve a literal name in the advertised OpenAPI component registry."""
    if not isinstance(reference, str) or not reference.startswith(_SCHEMA_PREFIX):
        return None
    name = reference.removeprefix(_SCHEMA_PREFIX)
    if not name or not _COMPONENT_NAME_CHARACTERS.issuperset(name):
        return None
    value = components.get(name)
    return value if isinstance(value, dict) else None


def _type_names(roots: tuple[object, ...], components: dict) -> set[str]:
    """Return literal values permitted by the type discriminator."""
    literals = set()
    for node in _variants(_property(roots, "type", components), components):
        names = node.get("enum")
        if isinstance(names, list):
            literals.update(name for name in names if isinstance(name, str))
        name = node.get("const")
        if isinstance(name, str):
            literals.add(name)
    return literals


def _media_parts(messages: tuple[object, ...], components: dict) -> frozenset[str]:
    """Map named content part variants to the common attachment types."""
    content = _property(messages, "content", components)
    names = _type_names(content, components)
    for node in _variants(content, components):
        names.update(_object(node.get("properties")).keys())
    return frozenset(_MEDIA_PARTS[name] for name in names if name in _MEDIA_PARTS)


def _supports_json_schema(formats: tuple[object, ...], components: dict) -> bool:
    """Require evidence of a schema field or a JSON Schema discriminator."""
    return bool(
        "json_schema" in _type_names(formats, components)
        or _property(formats, "json_schema", components)
        or _property(formats, "schema", components),
    )


def _supports_storage_control(request: tuple[object, ...], components: dict) -> bool:
    """Require an unconditional writable boolean field that permits false as a scalar."""
    declarations = []
    for index, node in enumerate(_variants(request, components, array_items=False), start=1):
        fields = _object(node.get("properties"))
        parts = node.get("allOf", [])
        additional = node.get("additionalProperties", True)
        if (
            index == _MAX_SCHEMA_NODES
            or node.keys() - _STORAGE_REQUEST_FIELDS
            or node.get("type", "object") != "object"
            or node.get("readOnly") is True
            or ("store" not in fields and additional is not True and additional != {})
            or ("$ref" in node and _local_schema(node["$ref"], components) is None)
            or not isinstance(parts, list)
            or len(parts) >= _MAX_SCHEMA_NODES
            or any(not isinstance(part, dict) for part in parts)
        ):
            return False
        if "store" in fields:
            declarations.append(fields["store"])
    if not declarations or not _bounded_storage_schema(declarations, components):
        return False
    types = (
        node.get("type") for node in _variants(tuple(declarations), components, array_items=False)
    )
    if not any(
        value == "boolean" or isinstance(value, list) and "boolean" in value for value in types
    ):
        return False
    validator = Draft202012Validator(
        {"components": {"schemas": components}, "allOf": declarations},
        registry=Registry(),
    )
    return validator.is_valid(False)


def _bounded_storage_schema(declarations: list[object], components: dict) -> bool:
    """Admit only bounded scalar constraints and literal local references for validation."""
    pending = list(declarations)
    for _ in range(_MAX_STORAGE_SCHEMA_NODES):
        if not pending:
            return True
        node = pending.pop()
        if not isinstance(node, dict) or node.keys() - _STORAGE_SCHEMA_FIELDS:
            return False
        if node.get("readOnly") is True:
            return False
        if "type" in node:
            types = node["type"]
            names = types if isinstance(types, list) else [types]
            if not names or any(name not in _SCHEMA_TYPES for name in names):
                return False
        if "$ref" in node:
            reference = _local_schema(node["$ref"], components)
            if reference is None:
                return False
            pending.append(reference)
        for key in _SCHEMA_COMPOSITIONS:
            if key in node:
                choices = node[key]
                if (
                    not isinstance(choices, list)
                    or not 0 < len(choices) <= _MAX_STORAGE_SCHEMA_NODES
                ):
                    return False
                pending.extend(choices)
        pending.extend(node[key] for key in _SCALAR_CONDITIONS if key in node)
        if "enum" in node and not isinstance(node["enum"], list):
            return False
    return False
