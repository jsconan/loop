"""Verify the documentation graph and compare public contracts with their declarations."""

import ast
import inspect
import json
import re
import tomllib
from contextlib import closing
from pathlib import Path
from typing import get_args
from unittest.mock import Mock, patch
from uuid import UUID

from markdown_it import MarkdownIt

import loop
from loop import CommandManager, Session
from loop.commands import CommandRemainder
from loop.configuration import ApplicationSettings
from loop.conversation import ConversationCommands, ConversationRecoveryCommands
from loop.execution.sandbox.contracts import (
    NATIVE_POLICY_CAPABILITIES,
    NATIVE_REQUEST_FEATURES,
    NATIVE_REQUEST_FIELDS,
    NATIVE_REQUEST_OPTIONAL_FIELDS,
    CommandProcessResult,
    SandboxCapability,
    SandboxOutcome,
)
from loop.instructions import RuntimeEnvironment
from loop.models import CommandCapability, ResponseEvent
from loop.permissions.models import PERMISSION_POLICY_VERSION, Action, PermissionConfiguration
from loop.session import InstructionRevision
from loop.session.models import PermissionEvent, SessionEvent
from loop.tools import BUILTIN_TOOLS
from loop.utils import content_digest, load_unique_json, load_yaml, parse_content_cursor
from loop.utils.markdown import markdown_link_destinations, markdown_section_bounds

_ROOT = Path(__file__).resolve().parents[2]
_DOCS = _ROOT / "docs"
_WIKI = _DOCS / "wiki"
_HISTORY = _WIKI / "history"


def _section(path: Path, fragment: str) -> str:
    """Read the same heading range a project instruction can request."""
    content = path.read_bytes()
    start, end = markdown_section_bounds(content, fragment)
    return content[start:end].decode()


def _json_example(page: Path, fragment: str) -> str:
    """Extract the first JSON example under the identified heading."""
    return _section(page, fragment).split("```json\n")[1].split("```")[0]


def test_documentation_routes_resolve_inside_checkout():
    """Every maintained page is reachable and links resolve using Loop's Markdown semantics."""
    pages = set(_DOCS.rglob("*.md"))
    entry = _ROOT / "README.md"
    guides = _DOCS / "user"
    tasks = markdown_link_destinations((guides / "README.md").read_text(encoding="utf-8"))
    assert {p.name for p in guides.glob("*.md")} - {"README.md"} <= tasks
    assert {"docs/user/README.md", "docs/wiki/README.md"} <= markdown_link_destinations(
        entry.read_text(encoding="utf-8"),
    )
    pending = [entry, _ROOT / "AGENTS.md", _ROOT / "tests/README.md"]
    pending.extend(_ROOT / ".agents/skills" / skill / "SKILL.md" for skill in ("coding", "testing"))
    visited = set()

    while pending:
        page = pending.pop()
        if page in visited:
            continue
        visited.add(page)
        content = page.read_text(encoding="utf-8")
        if page in pages:
            assert not re.search(
                r"thread://|\.local/knowledge|graphify|/Users/|\.codex/(?:archived_)?sessions/",
                content,
                re.IGNORECASE,
            ), page
            paragraphs = [
                text for text in content.split("\n\n") if len(text) > 160 and text[0].isalpha()
            ]
            assert len(paragraphs) == len(set(paragraphs)), page
        for link in sorted(markdown_link_destinations(content)):
            if link.startswith(("https://", "http://")):
                continue
            path, _, fragment = link.partition("#")
            assert not Path(path).is_absolute(), (page, link)
            target = (page.parent / path).resolve() if path else page
            assert target.is_relative_to(_ROOT) and target.exists(), (page, link)
            if fragment:
                assert _section(target, fragment), (page, link)
            if target in pages or target.name == "README.md":
                pending.append(target)

    assert pages <= visited


def test_capability_index_owns_current_contracts():
    """Every capability has one owner and its scenarios name enforcement and checks."""
    index = _section(_WIKI / "README.md", "capabilities")
    entries = re.findall(r"^- \[([^]]+)\]\(([\w-]+\.md)\)", index, re.MULTILINE)
    names = [name for _, name in entries]
    owners = {p.name for p in _WIKI.glob("*.md")} - {
        "README.md",
        "architecture.md",
        "development.md",
    }
    cases = []

    assert sorted(names) == sorted(owners)
    for title, name in entries:
        page = _WIKI / name
        assert _section(page, "contract").strip() != "## Contract"
        assert _section(page, "implementation-and-limits").strip() != "## Implementation and limits"
        body = page.read_text(encoding="utf-8")
        assert body.startswith(f"# {title}\n"), page
        headings = re.findall(
            r"^## (Contract|Acceptance|Implementation and limits)$",
            body,
            re.MULTILINE,
        )
        assert headings == ["Contract", "Acceptance", "Implementation and limits"], page
        assert not any("history/" in link for link in markdown_link_destinations(body)), page
    for name in [*names, "development.md"]:
        page = _WIKI / name
        acceptance = _section(page, "acceptance")
        rows = []
        for block in acceptance.strip().split("\n\n"):
            if block.startswith("#"):
                assert "\n" not in block, page
                continue
            lines = block.splitlines()
            assert lines[:2] == [
                "| Scenario | Required observation | Enforcement | Checks |",
                "| --- | --- | --- | --- |",
            ], page
            assert lines[2:] and all(line.startswith("| `") for line in lines[2:]), page
            rows.extend(lines[2:])
        assert rows, page
        for row in rows:
            case = row.split("`")[1]
            assert re.fullmatch(rf"{page.stem}\.[a-z][a-z0-9-]*", case), row
            _, label, observation, enforcement, checks, _ = row.split("|")
            assert label.strip() == f"`{case}`" and observation.strip(), row
            labels = re.findall(r"\[([^]]+)\]\(", enforcement + checks)
            assert len(labels) == len(set(labels)), row
            assert markdown_link_destinations(enforcement), row
            if name != "development.md":
                assert "](../../src/loop/" in enforcement, row
            assert "](../../tests/" in checks, row
            cases.append(case)

    assert len(cases) == len(set(cases))
    examples = _section(_WIKI / "architecture.md", "verify-across-boundaries")
    assert set(re.findall(r"`([a-z]+\.[a-z-]+)`", examples)) <= set(cases)


def test_acceptance_links_cover_implementation_and_test_modules():
    """Trace executable modules back to scenarios and resolve each named example test."""
    source = _ROOT / "src/loop"
    mapped = set()
    suites = set()
    functions = {}
    markdown = MarkdownIt("commonmark")
    for page in _WIKI.glob("*.md"):
        if page.name in {"README.md", "architecture.md"}:
            continue
        for row in _section(page, "acceptance").splitlines():
            if not row.startswith("| `"):
                continue
            enforcement, checks = row.split("|")[3:5]
            for link in markdown_link_destinations(enforcement):
                if link.startswith("../../src/loop/"):
                    mapped.add((page.parent / link).resolve())
            tokens = markdown.parseInline(checks)[0].children
            links = [token for token in tokens if token.type == "link_open"]
            assert links and links[0].attrGet("title"), row
            for token in links:
                link = token.attrGet("href")
                assert link.startswith("../../tests/") and Path(link).match("test_*.py"), row
                path = (page.parent / link).resolve()
                suites.add(path)
                example = token.attrGet("title")
                if example is None:
                    continue
                assert re.fullmatch(r"test_\w+", example), row
                if path not in functions:
                    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                    functions[path] = {
                        node.name
                        for node in tree.body
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    }
                assert example in functions[path], row

    components = {
        path.name
        for path in source.iterdir()
        if path.suffix == ".py" or (path / "__init__.py").is_file()
    }
    assert components <= {path.relative_to(source).parts[0] for path in mapped}
    modules = {
        path
        for path in source.rglob("*")
        if path.suffix in {".py", ".c", ".h", ".sh", ".toml", ".yaml", ".patch", ".json", ".md"}
        and path.name not in {"__init__.py", "README.md"}
        and not path.is_relative_to(source / "benchmark/assets")
    }
    assert modules <= mapped
    for package in source.rglob("__init__.py"):
        if package in mapped or package.is_relative_to(source / "benchmark/assets"):
            continue
        for node in ast.parse(package.read_bytes(), filename=str(package)).body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                continue
            assert isinstance(node, ast.Assign) and all(
                isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets
            ), package
            assert isinstance(ast.literal_eval(node.value), (list, tuple)), package
    assert suites == set((_ROOT / "tests").rglob("test_*.py"))


def test_history_is_non_normative_and_indexed_by_affected_capability():
    """Historical entries and their feature links agree in both directions."""
    history = (_HISTORY / "README.md").read_text(encoding="utf-8")
    timeline = (_HISTORY / "changes.md").read_text(encoding="utf-8")
    periods = re.findall(r"^## (.+)$", timeline, re.MULTILINE)
    for index in (history, timeline):
        months = re.findall(r"\[([^]]+)\]\(changes\.md#([a-z]+-\d{4})\)", index)
        assert months == [(p.split()[0], p.lower().replace(" ", "-")) for p in periods]
    changes = re.split(r"^### ", timeline, flags=re.MULTILINE)[1:]
    bindings = {}
    for row in history.splitlines():
        if match := re.search(r"\]\(\.\./([\w-]+\.md)\)", row):
            name = match[1]
            assert name not in bindings, name
            references = re.findall(r"\[([^]]+)\]\(changes\.md#([^)]+)\)", row)
            for title, anchor in references:
                assert _section(_HISTORY / "changes.md", anchor).splitlines()[0] == f"### {title}"
            bindings[name] = [title for title, _ in references]

    for page in _HISTORY.glob("*.md"):
        assert "**Non-normative history.**" in page.read_text(encoding="utf-8"), page
    headings = [entry.splitlines()[0] for entry in changes]
    assert len(headings) == len(set(headings))
    for page in _WIKI.glob("*.md"):
        if page.name not in {"README.md", "architecture.md"}:
            expected = [entry.splitlines()[0] for entry in changes if f"](../{page.name})" in entry]
            assert expected and bindings[page.name] == expected, page
    assert set(headings) == {title for titles in bindings.values() for title in titles}


def test_documentation_examples_and_page_structure():
    """Parse fenced examples and verify one title per page without executing any examples."""
    markdown = MarkdownIt("commonmark")
    readme = markdown.parse((_ROOT / "README.md").read_text(encoding="utf-8"))
    quick_start = next(token.content for token in readme if token.type == "fence")
    assert "loop" in quick_start.splitlines(), "The quick start must launch a conversation."

    packages = {module.__name__: module for module in (loop, loop.conversation, loop.utils)}
    for page in _DOCS.rglob("*.md"):
        content = page.read_text(encoding="utf-8")
        tokens = markdown.parse(content)
        assert sum(t.type == "heading_open" and t.tag == "h1" for t in tokens) == 1, page
        for token in tokens:
            if token.type != "fence":
                continue
            assert token.content.strip(), page
            if token.info == "toml":
                tomllib.loads(token.content)
            elif token.info == "yaml":
                load_yaml(token.content)
            elif token.info == "json":
                load_unique_json(token.content, duplicate_message=f"Duplicate key in {page}")
            if token.info != "python":
                continue
            tree = ast.parse(token.content, filename=str(page))
            compile(tree, str(page), "exec")
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "loop":
                    assert node.module in packages, page
                    package = packages[node.module]
                    for alias in node.names:
                        assert alias.name in package.__all__ and hasattr(package, alias.name), page


def test_documented_permission_vocabulary_matches_durable_policy():
    """Keep the policy version and authority-bearing actions visible to policy authors."""
    page = _WIKI / "permissions.md"
    actions = _section(page, "inspect-a-decision").split("| Action | Applies to |")[1]
    storage = _section(page, "policy-storage-and-recovery")
    examples = _section(page, "policy-shape").split("```yaml\n")[1:]

    names = re.findall(r"`([a-z]+\.[a-z]+)`", actions)
    policy, rules = (load_yaml(block.split("```")[0]) for block in examples)

    assert sorted(names) == sorted(Action)
    assert f"integer schema version {PERMISSION_POLICY_VERSION}." in storage
    assert policy == PermissionConfiguration().model_dump(mode="json")
    assert PermissionConfiguration(rules=rules).rules[0].action == Action.FILESYSTEM_DELETE


def test_documented_tool_arguments_match_builtin_declarations():
    """The catalog preserves registration order, argument names and optional defaults."""
    section = _section(_WIKI / "tools.md", "built-in-interface")
    rows = re.findall(r"^\| `(\w+)` \| ([^|]+) \|", section, re.MULTILINE)
    expected = []
    for function in BUILTIN_TOOLS:
        arguments = []
        for parameter in inspect.signature(function).parameters.values():
            if parameter.name == "context":
                continue
            argument = parameter.name
            if parameter.default is None:
                argument += "?"
            elif parameter.default is not inspect.Parameter.empty:
                argument += "=" + json.dumps(parameter.default)
            arguments.append(argument)
        expected.append((function.__name__, " ".join(arguments)))

    assert [(name, fields.strip("`").replace("—", "")) for name, fields in rows] == expected


def test_documented_model_inputs_match_runtime_and_tool_definitions():
    """Reconstruct the stable runtime block and ordered, unfiltered tool definitions."""
    section = _section(_WIKI / "instructions.md", "runtime-block")
    block = section.split("```text\n")[1].split("\n```")[0]
    assert block == RuntimeEnvironment(Path("."), Path(".")).render()
    assert len(block.encode()) == 1_006

    services = ("account_lookup", "process_pools")
    permissions = Mock()
    permissions.host_tool_available.return_value = True
    permissions.requestable_sandbox_options.return_value = services
    execution = Mock(backend_options=services, backend_capabilities=frozenset(SandboxCapability))
    with closing(
        loop.ToolRegistry(
            BUILTIN_TOOLS,
            permission_manager=permissions,
            execution_service=execution,
        ),
    ) as registry:
        definitions = [tool.model_dump(mode="json") for tool in registry.definitions()]

    example = (_WIKI / "tool-definitions.json").read_text(encoding="utf-8")
    ordered = load_unique_json(example, duplicate_message="Duplicate tool definition field.")
    assert json.dumps(ordered) == json.dumps(definitions)


def test_documented_conversation_commands_match_manager_registrations():
    """Keep control names, argument order and availability aligned with the public registry."""
    catalog = _section(_WIKI / "commands.md", "interactive-registry")
    rows = re.findall(r"^\| `([\w ]+)` \| ([^|]+) \| `([\w ]+)` \|", catalog, re.MULTILINE)
    declared = {}
    for names, arguments, required in rows:
        for name in names.split():
            assert name not in declared
            capabilities = frozenset(CommandCapability(value) for value in required.split())
            declared[name] = (arguments.strip("`"), capabilities)
    manager = CommandManager(
        providers=(ConversationCommands(Mock()), ConversationRecoveryCommands(Mock())),
    )
    try:
        for command in manager.commands:
            fields = command.arguments_model.model_fields
            arguments = []
            for name, field in fields.items():
                if any(isinstance(item, CommandRemainder) for item in field.metadata):
                    arguments.append(name + "*")
                else:
                    arguments.append(name if field.is_required() else name + "?")
            assert declared[command.name] == (" ".join(arguments) or "—", command.capabilities)
    finally:
        manager.close()


def test_documented_defaults_match_application_settings():
    """The TOML table includes all defaults and marks absent optional settings explicitly."""
    section = _section(_WIKI / "configuration.md", "see-all-settings")
    example = section.split("```toml\n")[1].split("```")[0]
    settings = ApplicationSettings()
    defaults = settings.model_dump(mode="json")
    defaults["backend"]["api_key"] = settings.backend.api_key.get_secret_value()

    template = re.sub(r"^# (\w+) = <unset>$", r'\1 = "<unset>"', example, flags=re.MULTILINE)
    documented = tomllib.loads(template)
    for table in documented.values():
        if isinstance(table, dict):
            for key, value in table.items():
                if value == "<unset>":
                    table[key] = None

    assert documented == defaults


def test_documented_environment_overrides_match_settings():
    """Every named environment override points to exactly its supported setting."""
    section = _section(_WIKI / "configuration.md", "environment-variables")
    rows = re.findall(r"^\| `(\w+)` \| `(\w+)\.(\w+)` \|$", section, re.MULTILINE)
    source = _ROOT / "src/loop/configuration/manager.py"
    tree = ast.parse(source.read_bytes(), filename=str(source))
    mappings = [
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_ENVIRONMENT_FIELDS" for t in node.targets)
    ]
    (overrides,) = mappings
    declared = [(name, *path) for name, path in overrides.items()]

    assert sorted(rows) == sorted(declared)


def test_documented_generation_events_match_the_response_protocol():
    """Keep the response event vocabulary and optional fields aligned with the adapter API."""
    section = _section(_WIKI / "generation.md", "normalized-events")
    rows = re.findall(r"^\| `(\w+)` \| `([^`]+)` \|", section, re.MULTILINE)
    declared = []
    for event in get_args(ResponseEvent.__value__):
        fields = " ".join(
            name if field.is_required() else name + "?"
            for name, field in event.model_fields.items()
        )
        declared.append((event.__name__, fields))

    assert rows == declared


def test_documented_live_edits_match_declared_capabilities():
    """Fields editable while a run holds the session must remain explicit."""
    section = _section(_WIKI / "configuration.md", "active-run-fields")
    rows = re.findall(r"^\| `(\w+)` \| `([\w ]+)` \|", section, re.MULTILINE)
    declared = set()
    for group, field in ApplicationSettings.model_fields.items():
        if group != "config_version":
            for name, setting in field.annotation.model_fields.items():
                metadata = setting.json_schema_extra or {}
                if CommandCapability.CONTEXT_UPDATE in metadata.get("required_capabilities", ()):
                    declared.add(f"{group}.{name}")

    documented = [f"{group}.{name}" for group, keys in rows for name in keys.split()]

    assert sorted(documented) == sorted(declared)


def test_receiver_dictionary_and_receipt_match_the_wire_contract():
    """Keep capabilities, request fields and a completed receipt aligned with the receiver."""
    page = _WIKI / "isolation.md"
    capabilities = _section(page, "receiver-capabilities")
    policies = re.findall(r"`([a-z0-9-]+)`", capabilities.split("|")[0])
    features = re.findall(r"^\| `([a-z0-9-]+)` \|", capabilities, re.MULTILINE)
    dictionary = _section(page, "request-dictionary")
    rows = re.findall(r"^\| \w+ \| `([^`]+)` \|", dictionary, re.MULTILINE)
    fields = [key for row in rows for key in row.split()]
    example = _json_example(page, "delivery-and-receipt")
    attempt = str(UUID(int=0))
    envelope = {"schema": 1, "attempt_id": attempt, "result": json.loads(example)}

    result = CommandProcessResult.from_wire(json.dumps(envelope).encode(), attempt)

    assert sorted(policies) == sorted(NATIVE_POLICY_CAPABILITIES)
    assert sorted(features) == sorted(NATIVE_REQUEST_FEATURES)
    assert sorted(key.removesuffix("?") for key in fields) == sorted(NATIVE_REQUEST_FIELDS)
    assert sorted(key[:-1] for key in fields if key.endswith("?")) == sorted(
        NATIVE_REQUEST_OPTIONAL_FIELDS,
    )
    assert result.outcome is SandboxOutcome.COMPLETED
    assert result.exit_code == 1
    assert json.loads(result.to_wire(attempt)) == envelope


def test_snapshot_example_and_event_dictionary_match_session_contract():
    """The sample round trips and the event dictionary covers every current record shape."""
    page = _WIKI / "sessions.md"
    example = _json_example(page, "snapshot-example")
    dictionary = _section(page, "event-dictionary")
    rows = re.findall(r"^\| `(\w+)` \| `([^`]+)`", dictionary, re.MULTILINE)
    shapes = {}
    for model in get_args(get_args(SessionEvent)[0]):
        fields = model.model_fields
        shapes[fields["type"].default] = " ".join(
            key if field.is_required() else key + "?"
            for key, field in fields.items()
            if key not in {"id", "created_at", "type"}
        )

    session = Session.deserialize(example)
    recovery = session.recovery_state()

    assert json.loads(session.serialize()) == json.loads(example)
    assert recovery is not None
    assert recovery.action == "resolve_uncertain_tools"
    assert [call.status for call in recovery.pending_calls] == ["outcome_unknown", "not_started"]
    assert len(rows) == len(shapes)
    assert dict(rows) == shapes


def test_documented_pending_dispatch_replays_the_captured_revision():
    """Recompute the documented revision and replay it after the admitted messages."""
    example = _json_example(_WIKI / "sessions.md", "pending-dispatch-example")
    framing = json.loads(_json_example(_WIKI / "context.md", "baseline-rendering"))
    pairs = json.dumps(framing["sections"], ensure_ascii=False)
    body = f"\n<instruction_baseline>\n{pairs}\n</instruction_baseline>"
    preamble = framing["preamble"] + " "
    session = Session.deserialize(example)

    baseline, first, second, update = session.model_context()
    dispatch = session.dispatches[-1]
    revision = dispatch.revision

    assert json.loads(session.serialize()) == json.loads(example)
    assert session.pending_dispatch == dispatch.id
    assert session.recovery_state().action == "query_model"
    assert revision is not None
    assert revision == InstructionRevision.compare(session.window.baseline, revision.snapshot)
    assert baseline.content == preamble + body
    assert (
        session.window.baseline_item(rebuilt=True).content == preamble + framing["history"] + body
    )
    assert "Brief" in baseline.content
    assert [first, second] == session.messages
    assert update.content == revision.content
    assert "Verbose" in update.content


def test_documented_attachment_round_trips_with_original_authority():
    """The example binds the stored content and preview to a usable continuation."""
    page = _WIKI / "sessions.md"
    record = json.loads(_json_example(page, "snapshot-example"))
    attachment = json.loads(_json_example(page, "attachment-records"))
    record["messages"][0]["data"]["context"] = [attachment]

    session = Session.deserialize(json.dumps(record))
    (reference,) = session.messages[0].context

    assert json.loads(session.serialize()) == record
    assert reference.version == content_digest(b"A" * 5120)
    assert reference.file_sources == ("/w/A.txt",)
    assert (reference.size_bytes, reference.included_bytes, reference.tail_start_byte) == (
        5120,
        3072,
        4096,
    )


def test_documented_legacy_attachment_migrates_at_the_utf8_boundary():
    """The legacy preview resumes at its byte offset and retains the complete original."""
    example = _json_example(_WIKI / "sessions.md", "legacy-attachment-example")

    session = Session.deserialize(example)
    (reference,) = session.messages[0].context
    (artifact,) = session.persistence_snapshot().reference_artifacts
    (event,) = session.events

    assert event.created_at.timestamp() == 0
    assert session.recovery_state().action == "query_model"
    assert reference.file_sources is None
    assert parse_content_cursor(reference.next_cursor) == (artifact.handle, 2, False)
    assert artifact.content == "é!".encode()
    assert reference.version == artifact.digest == content_digest(artifact.content)


def test_documented_permission_event_round_trips_with_computed_resource():
    """The archive example includes the planned file fields and derived resource."""
    example = _json_example(_WIKI / "sessions.md", "permission-event")

    event = PermissionEvent.model_validate_json(example)

    assert event.model_dump(mode="json") == json.loads(example)
    assert event.result.operations[0].resource == "/w/a"


def test_documented_standalone_summary_matches_the_counted_input():
    """The portable prompt counts the documented instructions and exact evidence encoding."""
    page = _WIKI / "context.md"
    fragments = json.loads(_json_example(page, "portable-summary-rendering"))
    section = _section(page, "portable-summary-rendering")
    (evidence,) = re.findall(r'`(\{"items":\[.*?\]\})`', section)
    expected = "\n\n".join(
        (
            fragments["standalone"],
            f"```json\n{evidence}\n```",
            fragments["general"],
            f"{fragments['close']} {fragments['format']}",
        ),
    )
    message = loop.Message(role="user", content="Green")

    with (
        closing(loop.OpenAIBackend(api_key="fixture")) as backend,
        patch.object(backend, "native_compaction_support", return_value=False),
        patch.object(backend, "count_generation", return_value=None) as count,
    ):
        backend.compaction_headroom([message], capacity=4096, model="model")

    count.assert_called_once()
    assert count.call_args.args[0] == [loop.Message(role="user", content=expected)]
    assert count.call_args.kwargs["instructions"] == fragments["instructions"]
    assert count.call_args.kwargs["tools"] == ()
