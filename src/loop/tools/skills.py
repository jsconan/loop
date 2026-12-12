"""Expose progressively loaded Agent Skills to the model."""

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import BeforeValidator, Field

from .. import constants
from ..instructions.models import (
    PublicSkillOperationResult,
    SkillOperationError,
    SkillOperationResult,
)
from ..models import ToolResultPresentation, ToolResultPresentationSpec
from ..permissions import Action, Operation, OperationPlan, SessionTarget
from ..tooling import ToolContext, normalize_optional_null, tool
from ..utils import VirtualPath

_FIELDS_BY_NAME = {
    "activate": ("name", "status", "instructions_updated", "skill_root"),
    "deactivate": ("name", "status", "instructions_updated"),
    "deactivate_all": ("status", "deactivated", "instructions_updated"),
    "list_resources": ("name", "resources"),
    "read_resource": (
        "name",
        "path",
        "size_bytes",
        "encoding",
        "content",
        "section",
        "start_byte",
        "end_byte",
        "included_bytes",
        "requested_max_bytes",
        "effective_max_bytes",
        "truncated",
        "truncation_reason",
        "start_line",
        "end_line",
        "next_start_byte",
        "next_start_line",
    ),
}


def _filter_fields(result: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    """Return only the specified fields from a result dictionary."""
    return {key: result[key] for key in fields if key in result}


def _public_result(action: str, result: SkillOperationResult) -> PublicSkillOperationResult:
    """Return only fields required by the model-facing skill protocol."""
    if isinstance(result, SkillOperationError):
        return result
    if action == "list":
        return {
            "skills": [
                _filter_fields(skill, ("name", "description", "activated"))
                for skill in result.get("skills", [])
            ],
        }
    public = _filter_fields(result, _FIELDS_BY_NAME[action])
    if action == "activate":
        public["skill_root"] = f"{VirtualPath.SKILLS}/{result['name']}"
    return public


def _skill_plan(arguments: dict[str, Any]) -> OperationPlan:
    """Plan read-only or state-mutating skill operations."""
    action = arguments["action"]
    operations = (
        (
            Operation(
                tool_id="",
                action=Action.SESSION_MUTATE,
                target=SessionTarget(identifier=str(arguments.get("name") or action)),
            ),
        )
        if action in {"activate", "deactivate", "deactivate_all"}
        else ()
    )
    return OperationPlan(arguments=arguments, operations=operations)


def _activate_skill_plan(arguments: dict[str, Any]) -> OperationPlan:
    """Plan the session mutation performed by dedicated skill activation."""
    return OperationPlan(
        arguments=arguments,
        operations=(
            Operation(
                tool_id="",
                action=Action.SESSION_MUTATE,
                target=SessionTarget(identifier=arguments["name"]),
            ),
        ),
    )


def _skill_result_presentation(
    arguments: Mapping[str, Any],
    result: Any,
) -> ToolResultPresentationSpec:
    """Select the presentation matching one completed skill action."""
    if isinstance(result, SkillOperationError):
        return ToolResultPresentationSpec()
    action = arguments["action"]
    if action == "list":
        return ToolResultPresentationSpec(
            kind=ToolResultPresentation.TABLE,
            value_path=("skills",),
            columns=("name", "description", "activated"),
        )
    if action == "list_resources":
        return ToolResultPresentationSpec(
            kind=ToolResultPresentation.TABLE,
            value_path=("resources",),
            columns=("path", "size_bytes"),
        )
    if action == "read_resource":
        return ToolResultPresentationSpec(kind=ToolResultPresentation.TEXT)
    return ToolResultPresentationSpec(kind=ToolResultPresentation.JSON)


@tool(
    actions={Action.SESSION_MUTATE},
    operation_planner=_activate_skill_plan,
)
def activate_skill(
    context: ToolContext,
    name: Annotated[
        str,
        Field(
            description=(
                "Exact name from available_skills. Load it before working when the user's task "
                "matches its description."
            ),
        ),
    ],
) -> PublicSkillOperationResult:
    """Load a skill; its /skills root is for file tools, not a shell pathname."""
    manager = context.instructions_manager
    if manager is None:
        return SkillOperationError(
            code="skill.manager_unavailable",
            title="Skills unavailable",
            detail="No InstructionsManager is active.",
            operation="activate_skill",
        )
    try:
        return _public_result("activate", manager.activate_skill(name))
    except (OSError, UnicodeError, ValueError) as error:
        return SkillOperationError.from_exception(
            error,
            code="skill.operation_failed",
            title="Skill operation failed",
            detail=f"The activate action failed for skill '{name}'.",
            operation="activate_skill",
        )


@tool(
    actions={Action.SESSION_MUTATE},
    operation_planner=_skill_plan,
    result_presentation=_skill_result_presentation,
)
def manage_skills(
    context: ToolContext,
    action: Annotated[
        Literal[
            "list",
            "activate",
            "deactivate",
            "deactivate_all",
            "list_resources",
            "read_resource",
        ],
        Field(
            description="Skill action: list, activate, deactivate, deactivate_all, "
            "list_resources, or read_resource. Use list for the full skill catalog.",
        ),
    ],
    name: Annotated[
        str | None,
        Field(
            description="Exact skill name for activation, deactivation, or resource access. "
            "Use JSON null (unquoted) for list and deactivate_all.",
        ),
    ] = None,
    path: Annotated[
        str | None,
        Field(
            description="Relative path under references/, scripts/, or assets/ for read_resource. "
            "Include the #heading fragment from a Markdown link and reuse it for continuation. "
            "Use JSON null (unquoted) for other actions.",
        ),
    ] = None,
    start_byte: Annotated[
        int | None,
        Field(
            description="Zero-based resource offset for byte access. "
            "Use JSON null (unquoted) for line-based reads; set start_line to JSON null "
            "for nonzero byte offsets.",
            ge=0,
        ),
        BeforeValidator(normalize_optional_null),
    ] = None,
    start_line: Annotated[
        int | None,
        Field(
            description="One-based resource line. Use JSON null (unquoted) for byte access.",
            ge=1,
        ),
        BeforeValidator(normalize_optional_null),
    ] = 1,
    max_lines: Annotated[
        int | None,
        Field(
            description="Line ceiling; the first reached line or byte limit wins. "
            "Use JSON null (unquoted) for no line ceiling.",
            ge=1,
        ),
        BeforeValidator(normalize_optional_null),
    ] = None,
    max_bytes: Annotated[
        int,
        Field(
            description="Requested raw resource byte limit; an initial character may adjust it.",
            ge=1,
            le=constants.MAX_TOOL_CONTENT_BYTES,
        ),
    ] = constants.MAX_TOOL_CONTENT_BYTES,
    section: Annotated[
        str | None,
        Field(
            description="Markdown heading fragment without the # for a literal read_resource "
            "path. Use JSON null (unquoted) or an empty string to accept a #heading suffix in path.",
        ),
        BeforeValidator(normalize_optional_null),
    ] = None,
) -> PublicSkillOperationResult:
    """Manage skills and resources; /skills roots are file-tool paths, not shell paths."""
    manager = context.instructions_manager
    if manager is None:
        return SkillOperationError(
            code="skill.manager_unavailable",
            title="Skills unavailable",
            detail="No InstructionsManager is active.",
            operation=action,
        )
    if action not in ("list", "deactivate_all") and not name:
        return SkillOperationError(
            code="skill.name_required",
            title="Skill name required",
            detail=f"The {action} action requires a skill name.",
            severity="warning",
            operation=action,
        )
    try:
        if action == "list":
            result = manager.list_skills()
        elif action == "deactivate_all":
            result = manager.deactivate_all_skills()
        elif action == "activate":
            result = manager.activate_skill(name)
        elif action == "list_resources":
            result = manager.list_skill_resources(name)
        elif action == "read_resource":
            if not path:
                return SkillOperationError(
                    code="skill.resource_path_required",
                    title="Skill resource path required",
                    detail="The read_resource action requires a relative path.",
                    severity="warning",
                    operation=action,
                )
            result = manager.read_skill_resource(
                name,
                path,
                start_byte=start_byte,
                start_line=start_line,
                max_lines=max_lines,
                max_bytes=max_bytes,
                section=section,
            )
        else:
            result = manager.deactivate_skill(name)
    except (OSError, UnicodeError, ValueError) as error:
        target = f" for skill '{name}'" if name else ""
        return SkillOperationError.from_exception(
            error,
            code="skill.operation_failed",
            title="Skill operation failed",
            detail=f"The {action} action failed{target}.",
            operation=action,
        )
    return _public_result(action, result)
