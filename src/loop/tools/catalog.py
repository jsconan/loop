"""Compose the built-in tool catalog without sharing runtime registry state."""

from ..execution import CommandExecutionService
from ..interaction import Interaction
from ..permissions import PermissionManager
from ..tooling import ToolRegistry, ToolRuntimeSettings
from .dates import get_current_datetime
from .files import (
    delete_path,
    edit_text_file,
    list_folder,
    read_text_file,
    search_text,
    write_text_file,
)
from .skills import activate_skill, manage_skills
from .system import (
    cancel_command_job,
    control_command_terminal,
    inspect_command_jobs,
    poll_command_job,
    read_command_output,
    request_host_command,
    resolve_executable,
    run_command,
)
from .web import fetch_content, fetch_file, read_cached_content, search_retained_output

BUILTIN_TOOLS = (
    get_current_datetime,
    search_retained_output,
    list_folder,
    read_text_file,
    search_text,
    write_text_file,
    edit_text_file,
    delete_path,
    activate_skill,
    manage_skills,
    resolve_executable,
    run_command,
    inspect_command_jobs,
    poll_command_job,
    read_command_output,
    cancel_command_job,
    control_command_terminal,
    request_host_command,
    fetch_content,
    fetch_file,
    read_cached_content,
)
"""Built-in tool declarations available for explicit registry composition."""


def create_default_tool_registry(
    *,
    interaction: Interaction | None = None,
    permission_manager: PermissionManager | None = None,
    settings: ToolRuntimeSettings | None = None,
    execution_service: CommandExecutionService | None = None,
) -> ToolRegistry:
    """Create an isolated registry containing every built-in tool.

    Args:
        interaction (Interaction | None): Default interaction for context-aware dispatch, or
            ``None`` to require an invocation-specific interaction.
        permission_manager (PermissionManager | None): Policy manager guarding calls, or ``None``
            to create the registry's default manager.
        settings (ToolRuntimeSettings | None): Scoped settings supplied to context-aware built-in
            tools, or ``None`` to use built-in tool defaults.
        execution_service (CommandExecutionService | None): Application-selected native execution
            service, or None to probe and select a qualified built-in backend.

    Returns:
        ToolRegistry: A new registry containing the complete built-in tool manifest.
    """
    return ToolRegistry(
        BUILTIN_TOOLS,
        interaction=interaction,
        permission_manager=permission_manager,
        settings=settings or ToolRuntimeSettings(),
        execution_service=execution_service or CommandExecutionService.for_host(),
    )
