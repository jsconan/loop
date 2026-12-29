"""Tests for the action-based skill management tool."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from loop import (
    BUILTIN_TOOLS,
    ApprovalChoice,
    InstructionsManager,
    Interaction,
    Skill,
    SkillManager,
    ToolRegistry,
)
from loop.tooling import Tool, ToolRegistration
from loop.tools import activate_skill, manage_skills, skill_activation_tools

tool_registry: ToolRegistry


def decoded(output: str):
    """Return the result or problem body from a tool result envelope."""
    payload = json.loads(output)
    return payload["result"] if payload["ok"] else payload["problem"]


def approving_interaction() -> Mock:
    """Return an interaction that approves one requested mutation."""
    interaction = Mock(spec=Interaction)
    interaction.prompt.return_value = ApprovalChoice.SESSION
    return interaction


@pytest.fixture(autouse=True)
def fresh_tool_registry():
    """Provide an isolated built-in registry for each skill-tool case."""
    global tool_registry  # pylint: disable=global-statement
    tool_registry = ToolRegistry(BUILTIN_TOOLS)


def test_skill_activation_names_use_registered_builtin_identity():
    """Find aliased activators while excluding unnamed declarations and custom namesakes."""

    def custom() -> str:
        """Return a placeholder result for a user-defined tool."""
        return "Ready."

    registry = ToolRegistry(
        [
            ToolRegistration(activate_skill, name="load_procedure"),
            ToolRegistration(manage_skills, name="manage_procedures"),
            ToolRegistration(custom, name="activate_skill"),
        ],
    )

    result = skill_activation_tools([*registry.tools, Tool(function=activate_skill)])

    assert {name: tool.function for name, tool in result.items()} == {
        "load_procedure": activate_skill,
        "manage_procedures": manage_skills,
    }


def test_activate_skill_loads_matching_instructions_with_a_single_argument(tmp_path):
    """Expose the skill name and describe how activation supplies its instructions."""
    location = tmp_path / "example" / "SKILL.md"
    location.parent.mkdir()
    location.write_text(
        "---\nname: example\ndescription: Example workflow.\n---\nDo the work.",
        encoding="utf-8",
    )
    manager = InstructionsManager(
        skill_manager=SkillManager([Skill("example", "Example workflow.", location)]),
    )

    interaction = approving_interaction()
    result = decoded(
        tool_registry.call(
            "activate_skill",
            '{"name":"example"}',
            interaction=interaction,
            instructions_manager=manager,
        ),
    )
    definition = next(tool for tool in tool_registry.definitions() if tool.name == "activate_skill")

    assert "complete skill body" in result.pop("guidance")
    assert result == {
        "name": "example",
        "status": "activated",
        "instructions_updated": True,
        "instructions_in_context": True,
    }
    assert (
        definition.description
        == "Load an applicable skill before task work. Send activation calls alone without a preamble."
    )
    assert set(definition.parameters["properties"]) == {"name"}
    assert definition.parameters["required"] == ["name"]
    assert "Do the work." in manager.instructions
    interaction.prompt.assert_called_once()


def test_activate_skill_reports_unavailable_manager():
    """The dedicated activation tool preserves the public manager-unavailable error."""
    result = decoded(
        tool_registry.call(
            "activate_skill",
            '{"name":"example"}',
            interaction=approving_interaction(),
        ),
    )

    assert result["code"] == "skill.manager_unavailable"
    assert result["title"] == "Skills unavailable"
    assert result["detail"] == "No InstructionsManager is active."
    assert result["operation"] == "activate_skill"


def test_activate_skill_sanitizes_loading_failures(tmp_path):
    """The dedicated activation tool withholds local failure details from the model."""
    location = tmp_path / "private" / "SKILL.md"
    manager = InstructionsManager(
        skill_manager=SkillManager([Skill("broken", "Broken skill.", location)]),
    )

    result = decoded(
        tool_registry.call(
            "activate_skill",
            '{"name":"broken"}',
            interaction=approving_interaction(),
            instructions_manager=manager,
        ),
    )

    assert result["code"] == "skill.operation_failed"
    assert result["detail"] == "The activate action failed for skill 'broken'."
    assert str(location) not in json.dumps(result)


def test_manage_skills_schema_describes_all_actions_and_nullable_fields():
    """Guide the model to reuse visible skill information and expose action-specific arguments."""
    definition = next(tool for tool in tool_registry.definitions() if tool.name == "manage_skills")
    fields = definition.parameters["properties"]
    action = fields["action"]["description"]

    assert "list_resources" in action
    assert "read_resource" in action
    assert "when the catalog reports omissions and no visible skill applies" in action
    assert "A successful activation confirms the skill is active" in action
    assert "list and deactivate_all" in fields["name"]["description"]
    assert "for other actions" in fields["path"]["description"]


def test_manage_skills_lists_activates_and_deactivates_through_one_tool(tmp_path):
    """The skill lifecycle returns public fields and resumable resource results."""
    location = tmp_path / "example" / "SKILL.md"
    location.parent.mkdir()
    location.write_text(
        "---\nname: example\ndescription: Example workflow.\n---\nDo the work.",
        encoding="utf-8",
    )
    reference = location.parent / "references" / "guide.md"
    reference.parent.mkdir()
    reference.write_text("Guide content.", encoding="utf-8")
    manager = SkillManager([Skill("example", "Example workflow.", location)])
    instructions_manager = InstructionsManager(skill_manager=manager)
    interaction = approving_interaction()

    listed = decoded(
        tool_registry.call(
            "manage_skills",
            '{"action":"list","name":null}',
            interaction=interaction,
            instructions_manager=instructions_manager,
        ),
    )
    activated = decoded(
        tool_registry.call(
            "manage_skills",
            '{"action":"activate","name":"example"}',
            interaction=interaction,
            instructions_manager=instructions_manager,
        ),
    )
    resources = decoded(
        tool_registry.call(
            "manage_skills",
            '{"action":"list_resources","name":"example","path":null}',
            interaction=interaction,
            instructions_manager=instructions_manager,
        ),
    )
    resource = decoded(
        tool_registry.call(
            "manage_skills",
            '{"action":"read_resource","name":"example","path":"references/guide.md"}',
            interaction=interaction,
            instructions_manager=instructions_manager,
        ),
    )
    reference.write_text("€z", encoding="utf-8")
    resource_arguments = {
        "action": "read_resource",
        "name": "example",
        "path": "references/guide.md",
    }
    first_page = decoded(
        tool_registry.call(
            "manage_skills",
            json.dumps({**resource_arguments, "max_bytes": 1}),
            interaction=interaction,
            instructions_manager=instructions_manager,
        ),
    )
    resumed = decoded(
        tool_registry.call(
            "manage_skills",
            json.dumps(
                {
                    **resource_arguments,
                    "start_byte": first_page["next_start_byte"],
                    "start_line": None,
                    "max_bytes": 1,
                },
            ),
            interaction=interaction,
            instructions_manager=instructions_manager,
        ),
    )
    deactivated = decoded(
        tool_registry.call(
            "manage_skills",
            '{"action":"deactivate","name":"example"}',
            interaction=interaction,
            instructions_manager=instructions_manager,
        ),
    )
    instructions_manager.activate_skill("example")
    deactivated_all = decoded(
        tool_registry.call(
            "manage_skills",
            '{"action":"deactivate_all","name":null}',
            interaction=interaction,
            instructions_manager=instructions_manager,
        ),
    )

    assert listed == {
        "skills": [{"name": "example", "description": "Example workflow.", "activated": False}],
    }
    assert "open only additional resources" in activated.pop("guidance")
    assert activated == {
        "name": "example",
        "status": "activated",
        "instructions_updated": True,
        "instructions_in_context": True,
    }
    assert resources == {
        "name": "example",
        "resources": [{"path": "references/guide.md", "size_bytes": 14}],
    }
    assert resource == {
        "name": "example",
        "path": "references/guide.md",
        "size_bytes": 14,
        "encoding": "utf-8",
        "content": "Guide content.",
        "start_byte": 0,
        "end_byte": 14,
        "included_bytes": 14,
        "truncated": False,
        "start_line": 1,
        "end_line": 1,
    }
    assert first_page["content"] == "€"
    assert first_page["requested_max_bytes"] == 1
    assert first_page["effective_max_bytes"] == len("€".encode())
    assert resumed["content"] == "z"
    assert deactivated == {
        "name": "example",
        "status": "deactivated",
        "instructions_updated": True,
    }
    assert deactivated_all == {
        "status": "deactivated_all",
        "deactivated": 1,
        "instructions_updated": True,
    }
    assert str(tmp_path) not in json.dumps(
        [listed, activated, resources, resource, deactivated, deactivated_all],
    )
    assert "skill_root" not in resource
    assert "Do the work." not in instructions_manager.instructions


def test_manage_skills_previews_text_and_replays_its_backward_page(tmp_path):
    """Skill resources use the same bounded range semantics through their own tool."""
    location = tmp_path / "example" / "SKILL.md"
    assets = location.parent / "assets"
    assets.mkdir(parents=True)
    location.write_text("---\nname: example\ndescription: Example.\n---\nWork.")
    data = "begin\n" + "x" * 25000 + "\nfinish\n"
    (assets / "report.txt").write_text(data)
    (assets / "binary.bin").write_bytes(b"\0" * 256)
    manager = InstructionsManager(
        skill_manager=SkillManager([Skill("example", "Example.", location)]),
    )
    manager.activate_skill("example")

    def read(arguments):
        return decoded(
            tool_registry.call(
                "manage_skills",
                json.dumps(arguments),
                instructions_manager=manager,
            ),
        )

    args = {"action": "read_resource", "name": "example", "path": "assets/report.txt"}
    preview = read(args)
    assert preview["content"].startswith("begin\n")
    tail = preview["tail"]
    earlier = read(tail["next_tool_call"]["arguments"])
    assert earlier["end_byte"] == tail["start_byte"]
    assert earlier["content"] + tail["content"] == data[earlier["start_byte"] :]
    binary = read({**args, "path": "assets/binary.bin", "max_bytes": 4})
    assert binary["encoding"] == "base64"
    assert binary["next_tool_call"]["arguments"]["start_byte"] == 4
    assert read({**args, "path": "assets/binary.bin", "end_byte": "end"})["code"] == (
        "skill.operation_failed"
    )


def test_manage_skills_preserves_literal_resource_names_with_optional_nulls(tmp_path):
    """Optional range sentinels do not rewrite a real resource path or skill name."""
    location = tmp_path / "example" / "SKILL.md"
    location.parent.mkdir()
    location.write_text("---\nname: example\ndescription: Example.\n---\nWork.", encoding="utf-8")
    (location.parent / "references").mkdir()
    (location.parent / "references" / "None").write_text("resource text", encoding="utf-8")
    manager = InstructionsManager(
        skill_manager=SkillManager([Skill("example", "Example.", location)]),
    )
    tool_registry.call(
        "activate_skill",
        '{"name":"example"}',
        interaction=approving_interaction(),
        instructions_manager=manager,
    )
    arguments = {
        "action": "read_resource",
        "name": "example",
        "path": "references/None",
        "start_byte": "None",
        "start_line": "None",
        "max_lines": "None",
    }
    result = decoded(
        tool_registry.call("manage_skills", json.dumps(arguments), instructions_manager=manager),
    )
    assert result["path"] == "references/None"
    assert result["content"] == "resource text"
    arguments["name"] = "None"
    missing = decoded(
        tool_registry.call("manage_skills", json.dumps(arguments), instructions_manager=manager),
    )
    assert missing["code"] != "skill.name_required"


@pytest.mark.parametrize("unset", [None, "", "None", "none", "null", "NuLl"])
def test_manage_skills_section_selects_from_a_literal_resource_path(tmp_path, unset):
    """Null-like arguments allow literal filenames while an explicit anchor selects a section."""
    location = tmp_path / "example" / "SKILL.md"
    references = location.parent / "references"
    references.mkdir(parents=True)
    location.write_text("---\nname: example\ndescription: Example.\n---\nWork.", encoding="utf-8")
    (references / "guide.md").write_text("# Setup\nSelected.\n# Next\nOutside.", encoding="utf-8")
    (references / "guide.md#setup").write_text("Literal.", encoding="utf-8")
    manager = InstructionsManager(
        skill_manager=SkillManager([Skill("example", "Example.", location)]),
    )
    manager.activate_skill("example")
    base = {
        "action": "read_resource",
        "name": "example",
        "start_byte": "",
        "start_line": "",
        "max_lines": "",
    }

    literal = decoded(
        tool_registry.call(
            "manage_skills",
            json.dumps({**base, "path": "references/guide.md#setup", "section": unset}),
            instructions_manager=manager,
        ),
    )
    section = decoded(
        tool_registry.call(
            "manage_skills",
            json.dumps({**base, "path": "references/guide.md", "section": "setup"}),
            instructions_manager=manager,
        ),
    )

    assert literal["content"] == "Literal."
    assert section["section"] == "setup"
    assert section["content"] == "# Setup\nSelected.\n"


def test_manage_skills_validates_mutations_and_runtime_manager():
    """Mutations need a name while every action needs an active instruction manager."""
    interaction = approving_interaction()
    unavailable = decoded(
        tool_registry.call(
            "manage_skills",
            '{"action":"list","name":null}',
            interaction=interaction,
        ),
    )
    missing_name = decoded(
        tool_registry.call(
            "manage_skills",
            '{"action":"activate","name":null}',
            interaction=interaction,
            instructions_manager=InstructionsManager(),
        ),
    )
    missing_deactivation_name = decoded(
        tool_registry.call(
            "manage_skills",
            '{"action":"deactivate","name":null}',
            interaction=interaction,
            instructions_manager=InstructionsManager(),
        ),
    )
    missing_resource_path = decoded(
        tool_registry.call(
            "manage_skills",
            '{"action":"read_resource","name":"example","path":null}',
            interaction=interaction,
            instructions_manager=InstructionsManager(
                skill_manager=SkillManager([Skill("example", "Example.", Path("SKILL.md"))]),
            ),
        ),
    )

    assert unavailable["code"] == "skill.manager_unavailable"
    assert missing_name["code"] == "skill.name_required"
    assert missing_deactivation_name["code"] == "skill.name_required"
    assert missing_deactivation_name["detail"] == "The deactivate action requires a skill name."
    assert missing_resource_path["code"] == "skill.resource_path_required"


def test_manage_skills_sanitizes_activation_failures(tmp_path):
    """Activation failures do not expose exception details or filesystem paths to the model."""
    location = tmp_path / "private" / "SKILL.md"
    manager = InstructionsManager(
        skill_manager=SkillManager([Skill("broken", "Broken skill.", location)]),
    )

    result = decoded(
        tool_registry.call(
            "manage_skills",
            '{"action":"activate","name":"broken"}',
            interaction=approving_interaction(),
            instructions_manager=manager,
        ),
    )

    assert result["code"] == "skill.operation_failed"
    assert result["detail"] == "The activate action failed for skill 'broken'."
    assert str(location) not in json.dumps(result)


def test_manage_skills_returns_only_public_error_details(tmp_path):
    """Manager errors retain useful public details while omitting internal metadata."""
    location = tmp_path / "large" / "SKILL.md"
    location.parent.mkdir()
    location.write_text(
        "---\nname: large\ndescription: Large resource.\n---\nInstructions.",
        encoding="utf-8",
    )
    asset = location.parent / "assets" / "large.bin"
    asset.parent.mkdir()
    asset.write_bytes(b"x" * (64 * 1024 + 1))
    manager = InstructionsManager(
        skill_manager=SkillManager([Skill("large", "Large resource.", location)]),
    )
    manager.activate_skill("large")
    interaction = approving_interaction()

    unknown = decoded(
        tool_registry.call(
            "manage_skills",
            '{"action":"activate","name":"missing"}',
            interaction=interaction,
            instructions_manager=manager,
        ),
    )
    oversized = decoded(
        tool_registry.call(
            "manage_skills",
            '{"action":"read_resource","name":"large","path":"assets/large.bin"}',
            interaction=interaction,
            instructions_manager=manager,
        ),
    )

    assert unknown["code"] == "skill.unknown"
    assert unknown["detail"] == "Skill 'missing' is not available."
    assert oversized["size_bytes"] == 64 * 1024 + 1
    assert oversized["included_bytes"] == 6 * 1024
    assert oversized["tail"]["content"] == "x" * (2 * 1024)
    assert oversized["next_start_byte"] == oversized["included_bytes"]
    assert oversized["truncated"] is True
