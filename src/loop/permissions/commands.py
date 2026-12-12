"""Expose scoped operation-policy management as a user command."""

import logging
import shlex
from collections.abc import Iterable, Mapping
from typing import Annotated

from rich.markdown import Markdown
from rich.text import Text

from ..commands import CommandArgumentError, CommandContext, CommandRegistration, CommandRemainder
from ..completion import CommandCompletion, CompletionValue
from ..errors import Problem, log_problem
from ..interaction import prompt_recovery
from ..models import CommandCapability
from ..sandbox_catalog import installed_paths, sandbox_options, system_paths
from ..utils import render_terminal_text
from .manager import PermissionManager, PermissionPolicyStatus
from .models import (
    Action,
    ApprovalChoice,
    Decision,
    HostCommandRule,
    LimitClassification,
    NetworkOriginTarget,
    NetworkRequestFingerprint,
    PermissionConfiguration,
    PermissionConfigurationError,
    PermissionLoadResult,
    PermissionNamespaceError,
    PermissionRule,
    PolicyLimitClassifications,
    PolicyLimitOverrides,
    PolicyLimits,
    PolicyScope,
    PresetReplacementPreview,
    PresetRule,
    SandboxedCommandRule,
    SandboxPathAccess,
)

_ACTION_DESCRIPTIONS = {
    Action.FILESYSTEM_LIST: "List entries under a filesystem path.",
    Action.FILESYSTEM_READ: "Read the contents of a filesystem object.",
    Action.FILESYSTEM_EXECUTE: "Execute native code; readable interpreter source is separate.",
    Action.FILESYSTEM_CREATE: "Create a new filesystem object.",
    Action.FILESYSTEM_REPLACE: "Replace an existing filesystem object's contents.",
    Action.FILESYSTEM_DELETE: "Permanently delete a filesystem object.",
    Action.NETWORK_REQUEST: "Send an outbound HTTP request.",
    Action.NETWORK_INGRESS: "Publish one sandbox service on a host-loopback port.",
    Action.NETWORK_LOCAL: "Communicate with sandbox-attempt peers.",
    Action.NETWORK_BROAD: "Use unrestricted networking, including host and LAN services.",
    Action.PROCESS_EXECUTE: "Execute a process.",
    Action.SESSION_MUTATE: "Change process-local agent session state.",
}
_DECISION_DESCRIPTIONS = {
    Decision.ALLOW: "Permit matching operations without prompting.",
    Decision.ASK: "Require approval for every matching operation.",
    Decision.DENY: "Reject matching operations without prompting.",
}
_PATH_ACCESS_DESCRIPTIONS = {
    SandboxPathAccess.READ: "Make a directory readable and executable.",
    SandboxPathAccess.WRITE: "Allow reads and explicitly requested writes in this directory.",
    SandboxPathAccess.WRITE_FILE: "Allow explicitly requested writes to this exact file path.",
    SandboxPathAccess.READ_ONLY: "Allow reads and block writes intersecting this directory.",
    SandboxPathAccess.DENY: "Block reads and writes to this exact path and its descendants.",
}
_SCOPE_DESCRIPTIONS = {
    PolicyScope.WORKSPACE: "Persist the change in the workspace policy.",
    PolicyScope.SESSION: "Keep the change only for this process.",
}
_COLLECTION_LIMITS = {
    "read-root": "readable_roots",
    "write-root": "writable_roots",
    "network-origin": "network_origins",
}
_BOOLEAN_LIMITS = {
    "private-network": "deny_private_networks",
    "local-network": "deny_local_networks",
}
_BOOLEAN_LIMIT_POLARITY = {
    "private-network": "deny",
    "local-network": "deny",
}
_LIMIT_FIELDS = {**_COLLECTION_LIMITS, **_BOOLEAN_LIMITS}
_COMPLETE_LIMIT_FIELDS = {**_LIMIT_FIELDS, "hard-denied paths": "hard_denied_paths"}
_DISPATCH_MESSAGES = {
    PermissionLoadResult.LOADED: (
        "Reloaded the workspace policy; session overrides remain active."
    ),
    PermissionLoadResult.DEFAULTED: (
        "Reset the workspace policy to supervised defaults; session overrides remain active."
    ),
    PermissionLoadResult.RETAINED: (
        "Retained the workspace policy; session overrides remain active."
    ),
}
_LOGGER = logging.getLogger(__name__)
_APPROVAL_SCOPES = (ApprovalChoice.WORKSPACE, ApprovalChoice.USER, ApprovalChoice.SESSION)
_POLICY_SCOPES = (ApprovalChoice.WORKSPACE, ApprovalChoice.SESSION)
_LIST_SCOPES = {
    "default": _POLICY_SCOPES,
    "limit": _POLICY_SCOPES,
    "rule": _APPROVAL_SCOPES,
    "path": _APPROVAL_SCOPES,
    "sandbox": _APPROVAL_SCOPES,
    "host": (ApprovalChoice.SESSION,),
}
_DEFINED_VIEWS = {
    "default": "Built-in decisions, limits, and sandbox defaults.",
    "managed": "Protected administrator policy as defined.",
    "user": "User policy and remembered approvals.",
    "workspace": "Workspace policy and remembered approvals.",
    "session": "Session overrides and remembered approvals.",
}
_SHOW_VIEWS = {
    **_DEFINED_VIEWS,
    "effective": "Applied permissions after combining the policy layers.",
    "all": "Every defined layer in order from default through session.",
}
_DECISION_STYLES = {Decision.ALLOW: "green", Decision.ASK: "yellow", Decision.DENY: "red"}


def _enum_values(enum_type: type, descriptions: dict) -> tuple[CompletionValue, ...]:
    """Return described completion values for one string-valued enum."""
    return tuple(CompletionValue(item.value, descriptions[item]) for item in enum_type)


def _selected_scopes(
    arguments: tuple[str, ...],
    supported: tuple[ApprovalChoice, ...] = _APPROVAL_SCOPES,
) -> tuple[ApprovalChoice, ...]:
    """Resolve an optional positional scope against the lifetimes supported by a listing."""
    if not arguments:
        return supported
    if len(arguments) == 1 and arguments[0] in supported:
        return (ApprovalChoice(arguments[0]),)
    raise ValueError(f"Select one scope from {', '.join(supported)}.")


def _cell(value: object, style: str = "") -> Text:
    """Keep policy values literal and wrap long identifiers without losing text."""
    return Text(render_terminal_text(str(value)), style=style, overflow="fold")


def _decision_cell(decision: Decision) -> Text:
    """Display a readable decision label with a color cue."""
    return _cell(decision, _DECISION_STYLES[decision])


def _value_scope(value: object, builtin: object, *, overridden: bool) -> str:
    """Attribute a value in Loop's complete workspace policy or sparse session policy."""
    if overridden:
        return "session"
    return "default" if value == builtin else "workspace"


def _table(
    context: CommandContext,
    title: str,
    columns: tuple[str, ...],
    rows: Iterable[tuple[object, ...]],
    *,
    no_wrap_columns: tuple[str, ...] = (),
) -> None:
    """Render a named table or a readable empty state."""
    items = [
        {
            name: value if isinstance(value, Text) else _cell(value)
            for name, value in zip(columns, row, strict=True)
        }
        for row in rows
    ]
    heading = Text(f"\n{title}", style="bold cyan")
    if items:
        context.interaction.table(
            items,
            title=heading,
            columns=columns,
            prefix="",
            no_wrap_columns=no_wrap_columns,
        )
    else:
        context.interaction.info(heading.append("\n  None configured.", style="dim"))


def _facts(context: CommandContext, title: str, rows: Iterable[tuple[str, object]]) -> None:
    """Align named fields and emphasize their labels."""
    _table(
        context,
        title,
        ("Setting", "Value"),
        ((_cell(key, "bold"), value) for key, value in rows),
    )


class PermissionCommands:
    """Expose one permission manager through an interactive command.

    Args:
        permission_manager (PermissionManager): Policy manager controlled by the command.
    """

    _permission_manager: PermissionManager

    def __init__(self, permission_manager: PermissionManager) -> None:
        self._permission_manager = permission_manager

    def get_commands(self) -> tuple[CommandRegistration, ...]:
        """Return permission command registrations.

        Returns:
            tuple[CommandRegistration, ...]: Permission command registration.
        """
        return (
            CommandRegistration(
                self.permissions,
                name="permissions",
                description="Inspect and manage workspace, user and session operation policy.",
                completion=self._completion(),
                capabilities=frozenset(
                    {CommandCapability.CONTEXT_READ, CommandCapability.CONTEXT_UPDATE},
                ),
            ),
        )

    def permissions(
        self,
        context: CommandContext,
        arguments: Annotated[tuple[str, ...], CommandRemainder()] = (),
    ) -> None:
        """Show, explain, or change workspace, user and session operation policy.

        Args:
            context (CommandContext): Interaction and capability snapshot for this invocation.
            arguments (tuple[str, ...]): Permission operation and its positional arguments.

        Raises:
            CommandArgumentError: If an operation is invalid or unavailable during a run.
            PermissionConfigurationError: If policy loading fails under the strict load policy.
            OSError: If a permission policy cannot be archived or persisted.
            ShutdownRequested: If the user exits interactive policy recovery.
        """
        try:
            if self._inspect(context, arguments):
                return
            if CommandCapability.RUN_ACTIVE in (context.capabilities or frozenset()):
                self._ensure_run_safe(arguments)
            if arguments == ("reload",):
                self._reload(context)
                return
            with self._permission_manager.policy_update():
                self._dispatch(context, arguments)
        except CommandArgumentError:
            raise
        except (TypeError, ValueError) as exc:
            raise CommandArgumentError(f"{exc}\n{self._usage()}") from exc

    def _reload(self, context: CommandContext) -> None:
        """Reload policy and prompt outside the policy lock when admission remains blocked."""
        while True:
            try:
                result = self._permission_manager.reload(interaction=context.interaction)
                if result is PermissionLoadResult.BLOCKED:
                    return
                self._permission_manager.require_policy_ready()
            except PermissionConfigurationError as error:
                manager = self._permission_manager
                if error.path == str(manager.configuration_path):
                    manager.suspend_policy("workspace", error.message)
                elif error.path == str(manager.user_configuration_path):
                    manager.suspend_policy("user", error.message)
                else:
                    try:
                        manager.require_policy_ready()
                    except PermissionNamespaceError:
                        pass
                    else:
                        manager.suspend_policy("workspace", error.message)
                problem = Problem.from_exception(
                    error,
                    code="permission.policy_recovery_required",
                    title="Permission policy recovery required",
                    operation="permissions.reload",
                )
                log_problem(_LOGGER, problem, error)
                context.interaction.report(problem)
                context.interaction.warning(
                    "Repair the file and retry, or restart the application to choose temporary "
                    "defaults or an archived reset. Protected administrator policy requires repair "
                    "by its owner.",
                )
                choice = prompt_recovery(
                    context.interaction,
                    "Permission policy recovery:",
                    continue_label="Continue with permission operations blocked",
                )
                if choice == "retry":
                    continue
                context.interaction.warning(
                    "Permission operations remain blocked until the policy is repaired.",
                )
                return
            except (TypeError, ValueError) as error:
                raise CommandArgumentError(f"{error}\n{self._usage()}") from error
            context.interaction.info(_DISPATCH_MESSAGES[result])
            return

    @staticmethod
    def _ensure_run_safe(arguments: tuple[str, ...]) -> None:
        """Reject permission operations that prompt or replace broad policy state mid-run."""
        if arguments[0] in {"default", "limit", "path"}:
            return
        if arguments[0] == "rule":
            if arguments[:2] == ("rule", "remove"):
                return
            if len(arguments) >= 4 and arguments[1] == "add":
                matchers = arguments[4:]
                tool = matchers[0] if matchers else "*"
                action = matchers[1] if len(matchers) > 1 else "*"
                resource = matchers[2] if len(matchers) > 2 else "*"
                if tool != "*" and action != "*" and resource != "*":
                    return
                raise CommandArgumentError(
                    "Broad permission rules require a confirmation prompt and cannot be added "
                    "while the agent is working. Use an exact tool, action, and resource, or "
                    "change an action default or limit.",
                )
        if (
            arguments[0] == "sandbox"
            and len(arguments) > 1
            and (
                arguments[1] == "workspace-write"
                or arguments[1].replace("-", "_") in sandbox_options()
            )
        ):
            return
        if arguments[:2] in {("sandbox", "remove"), ("host", "remove")}:
            return
        action = arguments[0]
        raise CommandArgumentError(
            f"'/permissions {action}' cannot run while the agent is working because it may "
            "prompt or reload the active policy. Wait for the run to pause.",
        )

    def _inspect(self, context: CommandContext, arguments: tuple[str, ...]) -> bool:
        """Dispatch inspection without holding the mutation transaction during output."""
        command = arguments[0] if arguments else "show"
        options = arguments[1:]
        if command == "show":
            if len(options) > 1:
                raise ValueError("Invalid permission command arguments.")
            self._show(context, options[0] if options else None)
        elif arguments == ("help",):
            context.interaction.info(Markdown(self._help()))
        elif command == "explain":
            if len(options) != 3:
                raise ValueError("Use /permissions explain <tool> <action> <resource>.")
            self._explain(context, *options)
        elif command == "preset" and (not options or options[0] in {"list", "show", "diff"}):
            self._change_preset(context, options)
        elif command == "host" and options[:1] == ("trusted",):
            scopes = _selected_scopes(options[1:])
            rules = self._permission_manager.trusted_host_command_rules()
            self._show_trusted_host(context, rules, scopes)
        elif command in _LIST_SCOPES and (not options or options[0] == "list"):
            scopes = _selected_scopes(options[1:], _LIST_SCOPES[command])
            self._show_collection(context, command, scopes, unscoped=len(options) < 2)
        else:
            return False
        return True

    def _explain(self, context: CommandContext, tool: str, raw_action: str, resource: str) -> None:
        """Display the decision and sources for a concrete operation."""
        decision = self._permission_manager.explain(tool, Action(raw_action), resource)
        _facts(
            context,
            "Permission decision",
            (
                ("Tool", tool),
                ("Action", raw_action),
                ("Resource", resource),
                ("Effective decision", _decision_cell(decision.decision)),
                ("Reason", decision.reason),
                ("Determining sources", "\n".join(decision.sources)),
            ),
        )

    def _show_collection(
        self,
        context: CommandContext,
        command: str,
        scopes: tuple[ApprovalChoice, ...],
        *,
        unscoped: bool,
    ) -> None:
        """Render one policy collection for the validated scopes."""
        manager = self._permission_manager
        if command == "host":
            self._show_host_approvals(context, manager.host_command_rules())
            return
        status = manager.policy_status()
        if command == "default":
            for scope in scopes:
                self._show_policy_defaults(context, scope, status)
        elif command == "limit":
            for scope in scopes:
                self._show_policy_limits(context, scope, status, include_inherited=True)
        elif command == "rule":
            self._show_policy_rules(context, scopes, status)
        elif command == "path":
            self._show_paths(
                context,
                {scope: status.paths[scope] for scope in scopes},
                include_presets=unscoped,
            )
        else:
            self._show_sandbox_approvals(
                context,
                (rule for scope in scopes for rule in status.sandbox_approvals[scope]),
            )

    def _dispatch(self, context: CommandContext, arguments: tuple[str, ...]) -> None:
        manager = self._permission_manager
        if len(arguments) == 3 and arguments[0] == "initialize":
            _, scope, identity = arguments
            expected = manager.policy_namespace_identity(scope)
            if identity != expected:
                raise ValueError(
                    f"Namespace identity does not match; inspect /permissions show {scope}.",
                )
            context.interaction.info(
                f"Initializing the absent {scope} permission policy for identity {identity!r}. "
                "Existing policy and backup data will be preserved; conflicting state is refused.",
            )
            manager.initialize_policy_namespace(scope, identity, authorized=True)
            context.interaction.info(f"Initialized the {scope} permission policy.")
            return
        if arguments[:1] == ("reset",) and len(arguments) in {1, 2}:
            scope = arguments[1] if len(arguments) == 2 else "session"
            if scope == "session":
                if manager.reset_session():
                    context.interaction.info("Cleared every session permission override.")
                else:
                    context.interaction.warning("Session permission overrides were already empty.")
                return
            if scope in {"workspace", "user"}:
                archive = manager.reset_configuration(scope)
                context.interaction.info(
                    f"Reset the {scope} permission policy to built-in defaults; "
                    f"prior policy archive: {archive or 'none'}.",
                )
                return
        if arguments[:1] == ("default",):
            self._change_default(context, arguments[1:])
            return
        if arguments[:1] == ("rule",):
            self._change_rule(context, arguments[1:])
            return
        if arguments[:1] == ("path",):
            self._change_path(context, arguments[1:])
            return
        if arguments[:1] == ("sandbox",):
            self._sandbox_rules(context, arguments[1:])
            return
        if arguments[:1] == ("host",):
            self._host_rules(context, arguments[1:])
            return
        if arguments[:1] == ("limit",):
            self._change_limit(context, arguments[1:])
            return
        if arguments[:1] == ("preset",):
            self._change_preset(context, arguments[1:])
            return
        raise ValueError("Invalid permission command arguments.")

    @staticmethod
    def _managed_state(status: PermissionPolicyStatus) -> str:
        """Name the current administrator policy state for a summary."""
        if status.managed_error is not None:
            return f"Recovery required · {status.managed_error}"
        if status.managed is None:
            return "Unavailable · no protected installation"
        return f"Active · revision {status.managed.revision}"

    @staticmethod
    def _write_scope(includes_workspace: bool) -> str:
        """Name the directories included in the ordinary write request."""
        return (
            "Workspace and private session scratch"
            if includes_workspace
            else "Private session scratch"
        )

    def _show(self, context: CommandContext, view: str | None) -> None:
        """Display applied policy or the selected policy definitions."""
        if view is not None and view not in _SHOW_VIEWS:
            raise ValueError(f"Unknown permission policy view '{view}'.")
        if view == "default":
            self._show_builtin(context)
            return
        status = self._permission_manager.policy_status()
        if view is None or view == "effective":
            self._show_effective(context, status, provenance=view is None)
            return
        views = tuple(_DEFINED_VIEWS) if view == "all" else (view,)
        for selected in views:
            if selected == "default":
                self._show_builtin(context)
            elif selected == "managed":
                self._show_managed(context, status)
            else:
                self._show_scope(context, ApprovalChoice(selected), status)

    def _show_builtin(self, context: CommandContext) -> None:
        """Display the baseline used for a new workspace policy."""
        configuration = PermissionConfiguration()
        _facts(context, "Default policy", (("Source", "Built-in supervised policy"),))
        self._show_defaults(context, "Built-in defaults", configuration.defaults)
        self._show_limits(
            context,
            "Built-in permission limits",
            configuration.limits,
            configuration.limit_classifications,
        )
        self._show_sandbox_controls(context, configuration)
        self._show_paths(context, {}, include_presets=True, title="Built-in sandbox paths")

    def _show_scope(
        self,
        context: CommandContext,
        scope: ApprovalChoice,
        status: PermissionPolicyStatus,
    ) -> None:
        """Display values and approvals belonging to one lifetime scope."""
        manager = self._permission_manager
        facts = []
        if scope is ApprovalChoice.SESSION:
            facts.append(("Lifetime", "Current Loop process"))
        else:
            path = (
                manager.configuration_path
                if scope is ApprovalChoice.WORKSPACE
                else manager.user_configuration_path
            )
            absent = "In memory" if scope is ApprovalChoice.WORKSPACE else "Unavailable"
            facts.append(("Policy file", path or absent))
        if scope in status.namespace_identities:
            facts.append(("Namespace identity", status.namespace_identities[scope]))
        if scope in status.namespace_errors:
            facts.append(("Recovery required", status.namespace_errors[scope]))
        _facts(context, f"{scope.title()} policy", facts)
        if scope is ApprovalChoice.WORKSPACE:
            self._show_sandbox_controls(context, status.workspace)
        if scope in _POLICY_SCOPES:
            self._show_policy_defaults(context, scope, status)
            self._show_policy_limits(context, scope, status)
        self._show_policy_rules(context, (scope,), status)
        self._show_paths(context, {scope: status.paths[scope]})
        self._show_sandbox_approvals(context, status.sandbox_approvals[scope])
        if scope is ApprovalChoice.SESSION:
            self._show_host_approvals(context, status.session.host_command_rules)
        self._show_trusted_host(context, status.trusted_host_grants, (scope,))

    def _show_effective(
        self,
        context: CommandContext,
        status: PermissionPolicyStatus,
        *,
        provenance: bool,
    ) -> None:
        """Display the policy that applies to new requests and optionally attribute its values."""
        manager = self._permission_manager
        configuration = status.effective
        builtin = PermissionConfiguration() if provenance else None
        _facts(
            context,
            "Effective policy",
            (
                ("Policy admission", "Ready" if status.ready else "Blocked for recovery"),
                ("Approval mode", "YOLO" if status.yolo else "Supervised"),
                (
                    "Direct-host gate",
                    "Open for separate authorization" if status.host_eligible else "Closed",
                ),
                ("Managed enforcement", self._managed_state(status)),
                *(
                    (f"{scope.title()} recovery required", error)
                    for scope, error in status.namespace_errors.items()
                ),
            ),
        )
        if status.managed is not None:
            self._show_managed(context, status, include_rules=False)
        self._show_sandbox_controls(context, configuration, blocks=status.sandbox_option_blocks)
        defaults = {action: configuration.defaults.get(action, Decision.DENY) for action in Action}
        default_scopes = None
        if builtin is not None:
            _table(
                context,
                "Policy sources",
                ("Scope", "Source"),
                (
                    ("default", "Built-in supervised policy"),
                    ("user", manager.user_configuration_path or "Unavailable"),
                    ("workspace", manager.configuration_path or "In memory"),
                    ("session", "Current Loop process"),
                ),
            )
            default_scopes = {
                action: _value_scope(
                    value,
                    builtin.defaults[action],
                    overridden=action in status.session.defaults,
                )
                for action, value in defaults.items()
            }
        self._show_defaults(
            context,
            "Effective defaults",
            defaults,
            scopes=default_scopes,
        )
        self._show_effective_limits(
            context,
            status,
            builtin=builtin.limits if builtin is not None else None,
        )
        self._show_policy_rules(context, _APPROVAL_SCOPES, status, include_managed=True)
        self._show_paths(
            context,
            {scope: status.paths[scope] for scope in _APPROVAL_SCOPES},
            include_presets=True,
            title="Sandbox path rules",
        )
        self._show_sandbox_approvals(
            context,
            (rule for scope in _APPROVAL_SCOPES for rule in status.sandbox_approvals[scope]),
        )
        self._show_host_approvals(context, status.session.host_command_rules)
        self._show_trusted_host(context, status.trusted_host_grants, _APPROVAL_SCOPES)
        provenance_note = (
            "`default` marks values that match the built-in baseline. "
            "Explicit session overrides are attributed to the session.\n\n"
            if provenance
            else ""
        )
        context.interaction.info(
            Markdown(
                f"{provenance_note}"
                "**Precedence**  \n"
                "Protected and managed boundaries → deny rule → managed fresh human → "
                "exact allow rule → ask rule → allow rule → default.\n\n"
                "Managed rules that require fresh human approval deny matching requests "
                "in YOLO mode. "
                "Path rules and remembered approvals apply subject to the boundaries and "
                "matches for each request. "
                "Use `/permissions explain <tool> <action> <resource>` for a specific decision.",
            ),
        )

    @staticmethod
    def _show_managed(
        context: CommandContext,
        status: PermissionPolicyStatus,
        *,
        include_rules: bool = True,
    ) -> None:
        """Display protected policy availability and active restrictions."""
        managed = status.managed
        facts = [("Managed enforcement", PermissionCommands._managed_state(status))]
        if managed is not None:
            facts.extend(
                (
                    ("Policy source", status.managed_directory),
                    ("Identity", managed.identity),
                    ("Require sandbox", "Yes" if managed.require_sandbox else "No"),
                    ("Forbid host execution", "Yes" if managed.forbid_host else "No"),
                    ("Deny local networks", "Yes" if managed.deny_local_networks else "No"),
                    ("Forbid YOLO", "Yes" if managed.forbid_yolo else "No"),
                    (
                        "Forbidden backend options",
                        "\n".join(managed.forbidden_backend_options) or "None",
                    ),
                    ("Hard-denied paths", "\n".join(managed.hard_denied_paths) or "None"),
                ),
            )
        _facts(context, "Managed policy", facts)
        if include_rules and managed is not None:
            PermissionCommands._show_rules(
                context,
                "Managed rules",
                (("managed", rule) for rule in managed.rules),
            )

    def _show_sandbox_controls(
        self,
        context: CommandContext,
        configuration: PermissionConfiguration,
        *,
        blocks: Mapping[str, str] | None = None,
    ) -> None:
        """Display ordinary writes and backend opt-ins for the selected configuration."""
        facts = [
            ("Ordinary command writes", self._write_scope(configuration.workspace_command_writes)),
        ]
        for name, detail in sandbox_options().items():
            requests = "on" if name in configuration.backend_options else "off"
            remembered = sum(
                name in options for options in configuration.command_backend_options.values()
            )
            value = f"Workspace requests {requests} · {remembered} remembered command scopes"
            if blocks is not None and name in blocks:
                value = f"Unavailable · {blocks[name]}\n{value}"
            facts.append((detail["label"], value))
        _facts(context, "Sandbox settings", facts)

    def _change_path(self, context: CommandContext, arguments: tuple[str, ...]) -> None:
        """Update exact native path policy rules."""
        manager = self._permission_manager
        if len(arguments) == 4 and arguments[0] == "set":
            _, raw_scope, raw_access, path = arguments
            decision = SandboxPathAccess(raw_access)
        elif len(arguments) == 3 and arguments[0] == "remove":
            _, raw_scope, path = arguments
            decision = None
        else:
            raise ValueError("Use /permissions path list [scope], path set, or path remove.")
        scope = ApprovalChoice(raw_scope)
        if manager.update_sandbox_paths(scope, {path: decision}):
            context.interaction.info(f"Updated {scope.value} sandbox path {path!r}.")
        else:
            context.interaction.info(f"The {scope.value} sandbox path {path!r} is unchanged.")

    @staticmethod
    def _show_paths(
        context: CommandContext,
        paths: Mapping[ApprovalChoice, Mapping[str, SandboxPathAccess]],
        *,
        include_presets: bool = False,
        title: str = "Sandbox paths",
    ) -> None:
        """List path rules by source, optionally including the runtime presets."""
        rows = [
            (scope.value, access.value, path)
            for scope, rules in paths.items()
            for path, access in sorted(rules.items())
        ]
        if include_presets:
            rows[:0] = [("system", "read", path) for path in system_paths()] + [
                ("installed", "read", path) for path in installed_paths()
            ]
        _table(context, title, ("Scope", "Access", "Path"), rows)

    def _sandbox_rules(self, context: CommandContext, arguments: tuple[str, ...]) -> None:
        """Manage sandbox approvals, ordinary writes and backend workspace opt-ins."""
        manager = self._permission_manager
        if arguments and (name := arguments[0].replace("-", "_")) in sandbox_options():
            if arguments[1:] in {("on",), ("off",)}:
                manager.set_sandbox_option(name, arguments[1] == "on")
            elif len(arguments) != 1:
                raise ValueError(f"Use /permissions sandbox {arguments[0]} [on|off].")
            limit = manager.sandbox_option_limit(name)
            status = limit or "Enabled for explicitly requested, approved commands."
            context.interaction.info(
                f"{arguments[0]}: {status} {sandbox_options()[name]['notice']}",
            )
            return
        if arguments[:1] == ("workspace-write",):
            if arguments[1:] in {("on",), ("off",)}:
                manager.set_workspace_command_writes(arguments[1] == "on")
            elif len(arguments) != 1:
                raise ValueError("Use /permissions sandbox workspace-write [on|off].")
            scope = (
                "workspace and private session scratch"
                if manager.configuration.workspace_command_writes
                else "private session scratch"
            )
            context.interaction.info(f"Ordinary command write request includes {scope}.")
            return
        if len(arguments) == 3 and arguments[0] == "remove":
            _, raw_scope, rule_id = arguments
            removed = manager.remove_sandboxed_command_rule(ApprovalChoice(raw_scope), rule_id)
            context.interaction.info(
                "Removed sandboxed command approval."
                if removed
                else "No matching sandboxed command approval.",
            )
            return
        raise ValueError(
            "Use /permissions sandbox list [scope] or sandbox remove <session|workspace|user> <id>.",
        )

    @staticmethod
    def _show_sandbox_approvals(
        context: CommandContext,
        rules: Iterable[SandboxedCommandRule],
    ) -> None:
        """List remembered sandbox approvals in the selected scopes."""
        _table(
            context,
            "Sandboxed command approvals",
            ("Scope", "Approval ID", "Match", "Command"),
            (
                (rule.scope.value, rule.id, "Prefix" if rule.similar else "Exact", rule.source)
                for rule in rules
            ),
        )

    def _host_rules(self, context: CommandContext, arguments: tuple[str, ...]) -> None:
        """Manage exact retry approvals and human-installed no-prompt host grants."""
        manager = self._permission_manager
        if len(arguments) == 2 and arguments[0] == "remove":
            context.interaction.info(
                "Removed host command approval."
                if manager.remove_host_command_rule(arguments[1])
                else "No matching host command approval.",
            )
            return
        if arguments[0] == "untrust" and len(arguments) in {2, 3}:
            scope = ApprovalChoice(arguments[1]) if len(arguments) == 3 else ApprovalChoice.SESSION
            context.interaction.info(
                "Removed trusted host grant."
                if manager.remove_trusted_host_command_rule(arguments[-1], scope)
                else "No matching trusted host grant.",
            )
            return
        if arguments[0] == "trust" and len(arguments) in {2, 3}:
            if getattr(context.interaction, "supports_fresh_host_approval", False) is not True:
                raise ValueError("Trusted host grants require fresh human host input.")
            scope = ApprovalChoice(arguments[1]) if len(arguments) == 3 else ApprovalChoice.SESSION
            command = arguments[-1]
            context.interaction.info(
                f"Trust this exact workspace-root command for {scope.value}: {command!r}\n"
                "The sandbox restrictions will not apply. It will run with the host user's "
                "authority, subject to independent OS and outer-environment restrictions, "
                "without another prompt each time the agent explicitly requests it. "
                "Repeated requests can repeat effects. Host-process eligibility and policy "
                "denials still apply.",
            )
            choice = (
                "trust"
                if manager.confirmation_decision() is True
                else context.interaction.prompt(
                    "Install this exact no-prompt host grant?",
                    exit_commands=None,
                    choices={"deny": "Deny", "trust": f"Trust for {scope.value}"},
                )
            )
            if choice == "trust":
                rule = manager.trust_host_command(command, scope)
                context.interaction.info(f"Trusted {scope.value} host grant {rule.id} installed.")
            else:
                context.interaction.info("Trusted host grant was not installed.")
            return
        raise ValueError(
            "Use /permissions host list [session]|remove <id>|trusted [scope]|"
            "trust [session|workspace|user] '<command>'|"
            "untrust [session|workspace|user] <id>.",
        )

    def _show_host_approvals(
        self,
        context: CommandContext,
        rules: Iterable[HostCommandRule],
    ) -> None:
        """List revocable session approvals."""
        self._show_host_rules(context, "Session host command approvals", rules)

    def _show_trusted_host(
        self,
        context: CommandContext,
        rules: Iterable[HostCommandRule],
        scopes: tuple[ApprovalChoice, ...],
    ) -> None:
        """List trusted host grants in the selected scopes."""
        self._show_host_rules(
            context,
            "Trusted host grants",
            (r for r in rules if r.scope in scopes),
        )

    @staticmethod
    def _show_host_rules(
        context: CommandContext,
        title: str,
        rules: Iterable[HostCommandRule],
    ) -> None:
        """Display host record identifiers and version without exposing shell source."""
        _table(
            context,
            title,
            ("Scope", "Approval ID", "Context", "Command label", "Version"),
            (
                (
                    rule.scope.value,
                    rule.id,
                    rule.cwd,
                    rule.source,
                    "1 · inactive"
                    if rule.authorization_version == 1
                    else rule.authorization_version,
                )
                for rule in rules
            ),
        )

    def _change_preset(
        self,
        context: CommandContext,
        arguments: tuple[str, ...],
    ) -> None:
        """List, inspect, preview, or explicitly replace one scoped policy preset."""
        manager = self._permission_manager
        if not arguments or arguments == ("list",):
            _table(
                context,
                "Permission presets",
                ("Preset", "Title", "Description"),
                (
                    (
                        f"{preset.metadata.id}@{preset.metadata.revision}",
                        preset.metadata.title,
                        preset.metadata.description,
                    )
                    for preset in manager.presets
                ),
            )
            return
        if len(arguments) == 2 and arguments[0] == "show":
            preset = manager.preset(arguments[1])
            metadata = preset.metadata
            _facts(
                context,
                "Permission preset",
                (
                    ("Preset", f"{metadata.id}@{metadata.revision}"),
                    ("Title", metadata.title),
                    ("Description", metadata.description),
                ),
            )
            self._show_defaults(context, "Preset defaults", preset.defaults)
            self._show_rules(context, "Preset rules", (("preset", rule) for rule in preset.rules))
            return
        if len(arguments) == 3 and arguments[0] in {"diff", "replace"}:
            operation, raw_scope, preset_id = arguments
            preview = manager.preview_preset_replacement(
                preset_id,
                scope=PolicyScope(raw_scope),
            )
            if operation == "replace" and preview.preset.confirmation_warning:
                context.interaction.warning(preview.preset.confirmation_warning)
            self._show_replacement(context, preview)
            if operation == "diff":
                return
            if (
                context.interaction.confirm(
                    f"Replace {preview.scope.value} defaults and rules? "
                    "Non-overridable boundaries still apply.",
                    default=False,
                )
                is not True
            ):
                context.interaction.warning("Permission preset replacement was not approved.")
                return
            manager.replace_preset(preview)
            metadata = preview.preset.metadata
            context.interaction.info(
                f"Replaced {preview.scope.value} defaults and rules with "
                f"{metadata.id}@{metadata.revision}; enforcement limits were unchanged.",
            )
            return
        raise ValueError("Invalid permission preset arguments.")

    def _change_default(self, context: CommandContext, arguments: tuple[str, ...]) -> None:
        manager = self._permission_manager
        if len(arguments) == 4 and arguments[0] == "set":
            _, raw_scope, raw_action, raw_decision = arguments
            scope = PolicyScope(raw_scope)
            action = Action(raw_action)
            decision = Decision(raw_decision)
            manager.set_default(action, decision, scope=scope)
            context.interaction.info(
                f"{scope.value.title()} default for {action.value} set to {decision.value}.",
            )
            return
        if len(arguments) == 3 and arguments[0] == "reset":
            _, raw_scope, raw_action = arguments
            scope = PolicyScope(raw_scope)
            action = Action(raw_action)
            changed = manager.reset_default(action, scope=scope)
            self._report_reset(context, f"{scope.value} default {action.value}", changed)
            return
        raise ValueError("Invalid permission default arguments.")

    def _show_policy_defaults(
        self,
        context: CommandContext,
        scope: ApprovalChoice,
        status: PermissionPolicyStatus,
    ) -> None:
        """Show the fallback decisions stored in the selected scope."""
        policy = status.workspace if scope is ApprovalChoice.WORKSPACE else status.session
        self._show_defaults(context, f"{scope.title()} defaults", policy.defaults)

    @staticmethod
    def _show_defaults(
        context: CommandContext,
        title: str,
        defaults: Mapping[Action, Decision],
        *,
        scopes: Mapping[Action, str] | None = None,
    ) -> None:
        """Display fallback decisions and, for the effective view, their scopes."""
        columns = ("Action", "Decision")
        if scopes is not None:
            columns += ("Scope",)
        rows = []
        for action in Action:
            if action not in defaults:
                continue
            row = (action.value, _decision_cell(defaults[action]))
            if scopes is not None:
                row += (scopes[action],)
            rows.append(row)
        _table(context, title, columns, rows)

    def _change_rule(
        self,
        context: CommandContext,
        arguments: tuple[str, ...],
    ) -> None:
        """Create or remove the selected scoped rule."""
        manager = self._permission_manager
        if 3 <= len(arguments) <= 7 and arguments[0] == "add":
            _, raw_scope, raw_decision, *matchers = arguments
            tool = matchers[0] if matchers else "*"
            raw_action = matchers[1] if len(matchers) >= 2 else "*"
            resource = matchers[2] if len(matchers) >= 3 else "*"
            description = matchers[3:]
            scope = (
                ApprovalChoice.USER if raw_scope == ApprovalChoice.USER else PolicyScope(raw_scope)
            )
            action = None if raw_action == "*" else Action(raw_action)
            target = (
                NetworkOriginTarget(origin=resource.removeprefix("origin="))
                if action is Action.NETWORK_REQUEST and resource.startswith("origin=")
                else None
            )
            rule = PermissionRule(
                decision=Decision(raw_decision),
                tool=tool,
                action=action,
                resource=None if target is not None or resource == "*" else resource,
                description=description[0] if description else None,
                target=target,
            )
            if (
                self._is_broad_rule(rule)
                and context.interaction.confirm(
                    self._broad_rule_prompt(rule, scope),
                    default=False,
                )
                is not True
            ):
                context.interaction.warning("Permission rule creation was not approved.")
                return
            manager.add_rule(rule, scope=scope)
            context.interaction.info(f"Added {scope.value} {rule.decision.value} rule {rule.id}.")
            return
        if len(arguments) == 3 and arguments[0] == "remove":
            _, raw_scope, rule_id = arguments
            scope = (
                ApprovalChoice.USER if raw_scope == ApprovalChoice.USER else PolicyScope(raw_scope)
            )
            if manager.remove_rule(rule_id, scope=scope):
                context.interaction.info(f"Removed {scope.value} permission rule {rule_id}.")
            else:
                context.interaction.warning(
                    f"{scope.value.title()} permission rule {rule_id} was not found.",
                )
            return
        raise ValueError("Invalid permission rule arguments.")

    @staticmethod
    def _is_broad_rule(rule: PermissionRule) -> bool:
        """Return whether any rule matcher selects every possible value."""
        return (
            rule.tool == "*"
            or rule.action is None
            or (rule.resource is None and rule.target is None)
        )

    @staticmethod
    def _broad_rule_prompt(rule: PermissionRule, scope: PolicyScope | ApprovalChoice) -> str:
        """Describe a broad rule and its wildcard dimensions for confirmation."""
        wildcards = []
        if rule.tool == "*":
            wildcards.append("tool")
        if rule.action is None:
            wildcards.append("action")
        if rule.resource is None and rule.target is None:
            wildcards.append("resource")
        return (
            f"This {scope.value} {rule.decision.value} rule matches every "
            f"{', '.join(wildcards)}. Broad rules can affect more operations than intended. "
            "Create it?"
        )

    def _show_policy_rules(
        self,
        context: CommandContext,
        scopes: tuple[ApprovalChoice, ...],
        status: PermissionPolicyStatus,
        *,
        include_managed: bool = False,
    ) -> None:
        """Display operation rules grouped by their defining scope."""
        rules = {
            ApprovalChoice.WORKSPACE: status.workspace.rules,
            ApprovalChoice.USER: status.user_rules,
            ApprovalChoice.SESSION: status.session.rules,
        }
        by_scope = {scope.value: rules[scope] for scope in scopes}
        if include_managed:
            by_scope["managed"] = status.managed_rules
        title = f"{scopes[0].title()} permission rules" if len(scopes) == 1 else "Permission rules"
        self._show_rules(
            context,
            title,
            ((scope, rule) for scope, rules in by_scope.items() for rule in rules),
        )

    @staticmethod
    def _show_rules(
        context: CommandContext,
        title: str,
        rules: Iterable[tuple[str, PermissionRule | PresetRule]],
    ) -> None:
        """Display rule effects, match conditions, and provenance in a compact table."""
        rows = []
        for scope, rule in rules:
            target = rule.resource
            exact = ""
            details = rule.description or ""
            if isinstance(rule, PermissionRule):
                if isinstance(rule.target, NetworkOriginTarget):
                    target = "origin=" + rule.target.origin
                elif isinstance(rule.target, NetworkRequestFingerprint):
                    target = f"Exact request to {rule.target.origin} (SHA-256 {rule.target.digest})"
                elif rule.target is not None:
                    target = rule.target.model_dump_json(exclude_none=True)
                if rule.tool_exact:
                    exact = " (exact)"
                if rule.source is not None:
                    source = rule.source
                    details = "\n".join(
                        filter(
                            None,
                            (
                                details,
                                f"Preset {source.preset_id}@{source.revision}",
                                source.content_hash,
                            ),
                        ),
                    )
            match = _cell(
                f"Tool       {rule.tool}{exact}\n"
                f"Action     {rule.action or '*'}\n"
                f"Resource   {target or '*'}",
            )
            if details:
                match.append(f"\n{render_terminal_text(details)}", style="dim")
            rows.append((scope, rule.id, _decision_cell(rule.decision), match))
        _table(context, title, ("Scope", "Rule ID", "Decision", "Match"), rows)

    def _change_limit(self, context: CommandContext, arguments: tuple[str, ...]) -> None:
        manager = self._permission_manager
        if len(arguments) == 4 and arguments[0] in {"add", "remove"}:
            operation, raw_scope, label, value = arguments
            if label not in _COLLECTION_LIMITS:
                raise ValueError("Add and remove require a collection permission limit.")
            scope = PolicyScope(raw_scope)
            changed = manager.update_limit_values(
                _COLLECTION_LIMITS[label],
                value,
                add=operation == "add",
                scope=scope,
            )
            message = f"{scope.value.title()} permission limit {label} {value!r}"
            if changed:
                verb = "added" if operation == "add" else "removed"
                context.interaction.info(f"{message} {verb}.")
            else:
                context.interaction.warning(f"{message} was already unchanged.")
            return
        if len(arguments) == 4 and arguments[0] == "set":
            _, raw_scope, label, decision = arguments
            if label not in _BOOLEAN_LIMITS:
                raise ValueError("Set requires a boolean permission limit.")
            if decision not in {"allow", "deny"}:
                raise ValueError("Boolean limit decision must be 'allow' or 'deny'.")
            scope = PolicyScope(raw_scope)
            name = _BOOLEAN_LIMITS[label]
            manager.set_limit(name, decision == _BOOLEAN_LIMIT_POLARITY[label], scope=scope)
            context.interaction.info(
                f"{scope.value.title()} permission limit {label} set to {decision}.",
            )
            return
        if len(arguments) == 4 and arguments[0] == "classify":
            _, raw_scope, label, raw_classification = arguments
            if label not in _COLLECTION_LIMITS:
                raise ValueError("Classify requires a collection permission limit.")
            scope = PolicyScope(raw_scope)
            classification = LimitClassification(raw_classification)
            manager.classify_limit(_COLLECTION_LIMITS[label], classification, scope=scope)
            context.interaction.info(
                f"{scope.value.title()} permission limit {label} is {classification.value}; "
                "the saved limit value was unchanged.",
            )
            return
        if len(arguments) == 3 and arguments[0] == "reset":
            _, raw_scope, label = arguments
            if label not in _LIMIT_FIELDS:
                raise ValueError(f"Unknown permission limit '{label}'.")
            scope = PolicyScope(raw_scope)
            changed = manager.reset_limit(_LIMIT_FIELDS[label], scope=scope)
            self._report_reset(context, f"{scope.value} limit {label}", changed)
            return
        raise ValueError("Invalid permission limit arguments.")

    def _show_policy_limits(
        self,
        context: CommandContext,
        scope: ApprovalChoice,
        status: PermissionPolicyStatus,
        *,
        include_inherited: bool = False,
    ) -> None:
        """Display configured workspace or session limits."""
        if scope is ApprovalChoice.WORKSPACE:
            self._show_limits(
                context,
                "Workspace permission limits",
                status.workspace.limits,
                status.workspace.limit_classifications,
            )
            return
        overrides = status.session
        fields = _LIMIT_FIELDS
        if not include_inherited:
            fields = {
                label: field
                for label, field in fields.items()
                if getattr(overrides.limits, field) is not None
                or field in overrides.limit_classifications
            }
        self._show_limits(
            context,
            "Session permission limits",
            overrides.limits,
            status.effective.limit_classifications,
            fields=fields,
        )

    def _show_effective_limits(
        self,
        context: CommandContext,
        status: PermissionPolicyStatus,
        *,
        builtin: PolicyLimits | None,
    ) -> None:
        """Display the limits that apply, including administrator path and local network denials."""
        configuration = status.effective
        limits = configuration.limits
        scopes = None
        if builtin is not None:
            scopes = {
                field: _value_scope(
                    getattr(limits, field),
                    getattr(builtin, field),
                    overridden=getattr(status.session.limits, field, None) is not None,
                )
                for field in _COMPLETE_LIMIT_FIELDS.values()
            }
            managed = status.managed
            if managed is not None and managed.deny_local_networks:
                scopes["deny_local_networks"] = "managed"
            if managed is not None and managed.hard_denied_paths:
                scopes["hard_denied_paths"] = (
                    "workspace, managed" if status.workspace.limits.hard_denied_paths else "managed"
                )
        self._show_limits(
            context,
            "Effective permission limits",
            limits,
            configuration.limit_classifications,
            scopes=scopes,
        )

    @staticmethod
    def _show_limits(
        context: CommandContext,
        title: str,
        limits: PolicyLimits | PolicyLimitOverrides,
        classifications: PolicyLimitClassifications,
        *,
        fields: Mapping[str, str] = _COMPLETE_LIMIT_FIELDS,
        scopes: Mapping[str, str] | None = None,
    ) -> None:
        """Display values and boundary classifications, with optional value provenance."""
        columns = ("Limit", "Value", "Boundary")
        if scopes is not None:
            columns += ("Scope",)
        rows = []
        for label, field in fields.items():
            value = getattr(limits, field)
            if value is None:
                rendered = "Inherited"
            elif isinstance(value, tuple):
                rendered = "\n".join(value) or "None"
            else:
                rendered = _decision_cell(Decision.DENY if value else Decision.ALLOW)
            boundary = "hard"
            if label in _COLLECTION_LIMITS:
                classification = getattr(classifications, field).value
                source = classifications.sources[field]
                boundary = f"{classification} ({source})"
            row = (label, rendered, boundary)
            if scopes is not None:
                row += (scopes[field],)
            rows.append(row)
        _table(
            context,
            title,
            columns,
            rows,
            no_wrap_columns=("Limit",),
        )

    @staticmethod
    def _report_reset(context: CommandContext, label: str, changed: bool) -> None:
        """Report whether one scoped reset changed policy state."""
        if changed:
            context.interaction.info(f"Reset {label}.")
        else:
            context.interaction.warning(f"{label.title()} was already inherited.")

    def _completion(self) -> CommandCompletion:
        decisions = _enum_values(Decision, _DECISION_DESCRIPTIONS)
        actions = _enum_values(Action, _ACTION_DESCRIPTIONS)
        scopes = _enum_values(PolicyScope, _SCOPE_DESCRIPTIONS)
        approval_scopes = tuple(
            CompletionValue(scope.value, f"Select the {scope.value} scope.")
            for scope in _APPROVAL_SCOPES
        )
        resource = CommandCompletion(
            values=(
                CompletionValue(
                    "*",
                    "Match every canonical resource.",
                    required_capabilities=frozenset({CommandCapability.SESSION_IDLE}),
                ),
            ),
        )
        action = CommandCompletion(
            values=(
                CompletionValue(
                    "*",
                    "Match every action.",
                    required_capabilities=frozenset({CommandCapability.SESSION_IDLE}),
                ),
                *actions,
            ),
            next=resource,
        )
        tool = CommandCompletion(
            values=(
                CompletionValue(
                    "*",
                    "Match every registered tool.",
                    required_capabilities=frozenset({CommandCapability.SESSION_IDLE}),
                ),
            ),
            provider="tools",
            next=action,
        )
        decision = CommandCompletion(
            values=decisions,
            children={item.value: tool for item in decisions},
        )
        scoped_decision = CommandCompletion(
            values=approval_scopes,
            children={scope.value: decision for scope in _APPROVAL_SCOPES},
        )
        rule = CommandCompletion(
            values=(
                CompletionValue("list", "List rules in all scopes or one selected scope."),
                CompletionValue(
                    "add",
                    "Create a scoped policy rule. User rules need exact origins.",
                ),
                CompletionValue("remove", "Remove an existing scoped rule by identifier."),
            ),
            children={
                "list": CommandCompletion(values=approval_scopes),
                "add": scoped_decision,
                "remove": CommandCompletion(
                    values=approval_scopes,
                    children={
                        PolicyScope.WORKSPACE.value: CommandCompletion(
                            provider=self._workspace_rule_values,
                        ),
                        PolicyScope.SESSION.value: CommandCompletion(
                            provider=self._session_rule_values,
                        ),
                        ApprovalChoice.USER.value: CommandCompletion(
                            provider=self._user_rule_values,
                        ),
                    },
                ),
            },
        )
        default = self._default_completion(actions, decisions, scopes)
        limit = self._limit_completion(scopes)
        presets = CommandCompletion(provider=self._preset_values)
        preset = CommandCompletion(
            values=(
                CompletionValue("list", "List complete policy presets."),
                CompletionValue("show", "Show one preset without changing policy."),
                CompletionValue("diff", "Preview scoped defaults and rule replacement."),
                CompletionValue(
                    "replace",
                    "Replace only selected scoped rules after explicit confirmation.",
                    required_capabilities=frozenset({CommandCapability.SESSION_IDLE}),
                ),
            ),
            children={
                "show": presets,
                "diff": CommandCompletion(
                    values=scopes,
                    children={scope.value: presets for scope in PolicyScope},
                ),
                "replace": CommandCompletion(
                    values=scopes,
                    children={scope.value: presets for scope in PolicyScope},
                ),
            },
        )
        explain_resources = {
            action.value: CommandCompletion(values=(self._example_resource(action),))
            for action in Action
        }
        explain = CommandCompletion(
            provider="tools",
            next=CommandCompletion(values=actions, children=explain_resources),
        )
        paths = CommandCompletion(
            values=(
                CompletionValue("list", "Show shipped runtime paths and scoped path rules."),
                CompletionValue("set", "Set read, write, read-only, or deny access for a path."),
                CompletionValue("remove", "Remove a scoped path rule."),
            ),
            children={
                "list": CommandCompletion(values=approval_scopes),
                "set": CommandCompletion(
                    values=approval_scopes,
                    next=CommandCompletion(
                        values=tuple(
                            CompletionValue(access.value, _PATH_ACCESS_DESCRIPTIONS[access])
                            for access in SandboxPathAccess
                        ),
                    ),
                ),
                "remove": CommandCompletion(
                    values=approval_scopes,
                    children={
                        scope.value: CommandCompletion(
                            provider=lambda selected=scope: tuple(
                                CompletionValue(path, decision.value)
                                for path, decision in self._permission_manager.sandbox_path_rules(
                                    selected,
                                ).items()
                            ),
                        )
                        for scope in _APPROVAL_SCOPES
                    },
                ),
            },
        )
        sandbox = CommandCompletion(
            values=(
                CompletionValue("list", "Show sandbox-only command approvals."),
                CompletionValue("remove", "Revoke a sandbox-only command approval."),
                CompletionValue("workspace-write", "Choose ordinary command write scope."),
                *(
                    CompletionValue(name.replace("_", "-"), detail["label"])
                    for name, detail in sandbox_options().items()
                ),
            ),
            children={
                "list": CommandCompletion(values=approval_scopes),
                **{
                    name.replace("_", "-"): CommandCompletion(
                        values=(
                            CompletionValue("on", "Allow explicitly approved requests."),
                            CompletionValue("off", "Disable new requests."),
                        ),
                    )
                    for name in sandbox_options()
                },
                "workspace-write": CommandCompletion(
                    values=(
                        CompletionValue("on", "Include the workspace in ordinary write requests."),
                        CompletionValue("off", "Default ordinary commands to scratch-only writes."),
                    ),
                ),
                "remove": CommandCompletion(
                    values=approval_scopes,
                    children={
                        scope.value: CommandCompletion(
                            provider=lambda selected=scope: tuple(
                                CompletionValue(rule.id, rule.source)
                                for rule in self._permission_manager.sandboxed_command_rules(
                                    selected,
                                )
                            ),
                        )
                        for scope in _APPROVAL_SCOPES
                    },
                ),
            },
        )
        host = CommandCompletion(
            values=(
                CompletionValue("list", "Show recorded session host approvals."),
                CompletionValue("remove", "Revoke a recorded session host approval."),
                CompletionValue("trusted", "Show exact no-prompt host grants."),
                CompletionValue("trust", "Trust one exact workspace-root host command."),
                CompletionValue("untrust", "Revoke a no-prompt host grant."),
            ),
            children={
                "list": CommandCompletion(
                    values=(CompletionValue("session", "Show session retry approvals."),),
                ),
                "trusted": CommandCompletion(values=approval_scopes),
                "remove": CommandCompletion(
                    provider=lambda: tuple(
                        CompletionValue(rule.id, rule.source)
                        for rule in self._permission_manager.host_command_rules()
                    ),
                ),
                "untrust": CommandCompletion(
                    values=tuple(
                        CompletionValue(scope.value, f"Revoke a {scope.value} grant.")
                        for scope in _APPROVAL_SCOPES
                    ),
                    provider=lambda: tuple(
                        CompletionValue(rule.id, rule.source)
                        for rule in self._permission_manager.trusted_host_command_rules()
                        if rule.scope is ApprovalChoice.SESSION
                    ),
                    children={
                        scope.value: CommandCompletion(
                            provider=lambda selected=scope: tuple(
                                CompletionValue(rule.id, rule.source)
                                for rule in self._permission_manager.trusted_host_command_rules()
                                if rule.scope is selected
                            ),
                        )
                        for scope in _APPROVAL_SCOPES
                    },
                ),
                "trust": CommandCompletion(
                    values=(
                        CompletionValue("'command here'", "Exact quoted shell source."),
                        *(
                            CompletionValue(scope.value, f"Trust for {scope.value}.")
                            for scope in _APPROVAL_SCOPES
                        ),
                    ),
                    children={
                        scope.value: CommandCompletion(
                            values=(
                                CompletionValue("'command here'", "Exact quoted shell source."),
                            ),
                        )
                        for scope in _APPROVAL_SCOPES
                    },
                ),
            },
        )
        initialize = CommandCompletion(
            values=(
                CompletionValue(
                    "workspace",
                    "Initialize the workspace policy namespace.",
                    required_capabilities=frozenset({CommandCapability.SESSION_IDLE}),
                ),
                CompletionValue(
                    "user",
                    "Initialize the user-wide policy namespace.",
                    required_capabilities=frozenset({CommandCapability.SESSION_IDLE}),
                ),
            ),
            children={
                scope: CommandCompletion(
                    provider=lambda selected=scope: self._namespace_identity_values(selected),
                )
                for scope in ("workspace", "user")
            },
        )
        return CommandCompletion(
            values=(
                CompletionValue(
                    "show",
                    "Show the full applied policy with sources or select a view.",
                    required_capabilities=frozenset({CommandCapability.CONTEXT_READ}),
                ),
                CompletionValue(
                    "reload",
                    "Reload workspace, user, and protected administrator policy.",
                    required_capabilities=frozenset({CommandCapability.SESSION_IDLE}),
                ),
                CompletionValue(
                    "initialize",
                    "Initialize an absent durable policy namespace with its exact identity.",
                    required_capabilities=frozenset(
                        {CommandCapability.CONTEXT_UPDATE, CommandCapability.SESSION_IDLE},
                    ),
                ),
                CompletionValue(
                    "reset",
                    "Clear session overrides or reset a selected complete policy.",
                    required_capabilities=frozenset({CommandCapability.SESSION_IDLE}),
                ),
                CompletionValue(
                    "explain",
                    "Explain one concrete effective decision.",
                    required_capabilities=frozenset({CommandCapability.CONTEXT_READ}),
                ),
                CompletionValue(
                    "default",
                    "Manage scoped fallback decisions by action.",
                    required_capabilities=frozenset({CommandCapability.CONTEXT_UPDATE}),
                ),
                CompletionValue(
                    "rule",
                    "Inspect policy rules and manage workspace and session rules.",
                    required_capabilities=frozenset({CommandCapability.CONTEXT_UPDATE}),
                ),
                CompletionValue(
                    "sandbox",
                    "Manage sandbox-only approvals and ordinary command writes.",
                    required_capabilities=frozenset({CommandCapability.CONTEXT_UPDATE}),
                ),
                CompletionValue(
                    "path",
                    "Manage sandbox filesystem path grants and denials.",
                    required_capabilities=frozenset({CommandCapability.CONTEXT_UPDATE}),
                ),
                CompletionValue(
                    "host",
                    "Inspect and manage host approvals and trusted grants.",
                    required_capabilities=frozenset({CommandCapability.CONTEXT_UPDATE}),
                ),
                CompletionValue(
                    "limit",
                    "Manage scoped roots, network, and process limits.",
                    required_capabilities=frozenset({CommandCapability.CONTEXT_UPDATE}),
                ),
                CompletionValue(
                    "preset",
                    "Inspect or explicitly replace scoped policy defaults and rules.",
                    required_capabilities=frozenset({CommandCapability.CONTEXT_READ}),
                ),
                CompletionValue(
                    "help",
                    "Explain policy concepts and common commands.",
                    required_capabilities=frozenset({CommandCapability.CONTEXT_READ}),
                ),
            ),
            children={
                "show": CommandCompletion(
                    values=tuple(
                        CompletionValue(view, detail) for view, detail in _SHOW_VIEWS.items()
                    ),
                ),
                "reset": CommandCompletion(
                    values=(
                        CompletionValue("workspace", "Archive and reset the workspace policy."),
                        CompletionValue("user", "Archive and reset the user-wide policy."),
                        CompletionValue("session", "Clear every session override."),
                    ),
                ),
                "explain": explain,
                "default": default,
                "rule": rule,
                "sandbox": sandbox,
                "path": paths,
                "host": host,
                "limit": limit,
                "initialize": initialize,
                "preset": preset,
            },
        )

    @staticmethod
    def _default_completion(
        actions: tuple[CompletionValue, ...],
        decisions: tuple[CompletionValue, ...],
        scopes: tuple[CompletionValue, ...],
    ) -> CommandCompletion:
        """Return the scoped default command grammar."""
        action_decisions = CommandCompletion(
            values=actions,
            children={action.value: CommandCompletion(values=decisions) for action in Action},
        )
        action_reset = CommandCompletion(values=actions)
        return CommandCompletion(
            values=(
                CompletionValue("list", "List defaults in both scopes or one selected scope."),
                CompletionValue("set", "Set a scoped action fallback."),
                CompletionValue("reset", "Restore a bootstrap or inherited fallback."),
            ),
            children={
                "list": CommandCompletion(values=scopes),
                "set": CommandCompletion(
                    values=scopes,
                    children={scope.value: action_decisions for scope in PolicyScope},
                ),
                "reset": CommandCompletion(
                    values=scopes,
                    children={scope.value: action_reset for scope in PolicyScope},
                ),
            },
        )

    def _limit_completion(self, scopes: tuple[CompletionValue, ...]) -> CommandCompletion:
        """Return the scoped limit command grammar."""
        collection_values = (
            CompletionValue("read-root", "Roots from which files may be read."),
            CompletionValue("write-root", "Roots in which files may be changed."),
            CompletionValue("network-origin", "Origins to which requests may be sent."),
        )
        boolean_values = (
            CompletionValue("private-network", "Access to private network targets."),
            CompletionValue("local-network", "Communication within one sandbox attempt."),
        )

        def scoped_collection(operation: str) -> CommandCompletion:
            children = {
                scope.value: CommandCompletion(
                    values=collection_values,
                    children={
                        label: CommandCompletion(
                            values=(
                                self._root_values()
                                if operation == "add" and label in {"read-root", "write-root"}
                                else (self._limit_example(label),)
                            ),
                            provider=(
                                lambda scope=scope, field=field: self._limit_values(scope, field)
                            )
                            if operation == "remove"
                            else None,
                        )
                        for label, field in _COLLECTION_LIMITS.items()
                    },
                )
                for scope in PolicyScope
            }
            return CommandCompletion(values=scopes, children=children)

        set_decision = CommandCompletion(
            values=(
                CompletionValue("allow", "Open this user policy limit."),
                CompletionValue("deny", "Close this user policy limit."),
            ),
        )
        scoped_boolean = CommandCompletion(
            values=scopes,
            children={
                scope.value: CommandCompletion(
                    values=boolean_values,
                    children={label: set_decision for label in _BOOLEAN_LIMITS},
                )
                for scope in PolicyScope
            },
        )
        reset_values = tuple(
            CompletionValue(label, "Reset this limit to its inherited or bootstrap value.")
            for label in _LIMIT_FIELDS
        )
        scoped_reset = CommandCompletion(
            values=scopes,
            children={
                PolicyScope.WORKSPACE.value: CommandCompletion(values=reset_values),
                PolicyScope.SESSION.value: CommandCompletion(
                    provider=self._session_limit_override_values,
                ),
            },
        )
        scoped_classify = CommandCompletion(
            values=scopes,
            children={
                scope.value: CommandCompletion(
                    values=collection_values,
                    children={
                        label: CommandCompletion(
                            values=tuple(
                                CompletionValue(item.value, f"Select {item.value} behavior.")
                                for item in LimitClassification
                            ),
                        )
                        for label in _COLLECTION_LIMITS
                    },
                )
                for scope in PolicyScope
            },
        )
        return CommandCompletion(
            values=(
                CompletionValue("list", "List limits in both scopes or one selected scope."),
                CompletionValue("set", "Set a scoped boolean limit."),
                CompletionValue("add", "Add a root or origin to a scoped limit."),
                CompletionValue("remove", "Remove a root or origin from a scoped limit."),
                CompletionValue("classify", "Choose whether a collection is a hard ceiling."),
                CompletionValue("reset", "Restore a bootstrap or inherited limit."),
            ),
            children={
                "list": CommandCompletion(values=scopes),
                "set": scoped_boolean,
                "add": scoped_collection("add"),
                "remove": scoped_collection("remove"),
                "classify": scoped_classify,
                "reset": scoped_reset,
            },
        )

    def _workspace_rule_values(self) -> tuple[CompletionValue, ...]:
        return tuple(self._rule_value(rule) for rule in self._permission_manager.persistent_rules)

    def _session_rule_values(self) -> tuple[CompletionValue, ...]:
        return tuple(self._rule_value(rule) for rule in self._permission_manager.session_rules)

    def _user_rule_values(self) -> tuple[CompletionValue, ...]:
        """List identifiers of rules that can be removed from user policy."""
        return tuple(self._rule_value(rule) for rule in self._permission_manager.user_rules)

    def _preset_values(self) -> tuple[CompletionValue, ...]:
        """Return completion values for the immutable preset catalog."""
        return tuple(
            CompletionValue(
                preset.metadata.id,
                f"{preset.metadata.title} (revision {preset.metadata.revision})",
            )
            for preset in self._permission_manager.presets
        )

    def _namespace_identity_values(self, scope: str) -> tuple[CompletionValue, ...]:
        """Return the exact quoted identity only for a configured durable namespace."""
        try:
            identity = self._permission_manager.policy_namespace_identity(scope)
        except ValueError:
            return ()
        return (
            CompletionValue(
                shlex.quote(identity),
                f"Exact identity shown by /permissions show {scope}.",
                display=identity,
                required_capabilities=frozenset({CommandCapability.SESSION_IDLE}),
            ),
        )

    def _limit_values(self, scope: PolicyScope, name: str) -> tuple[CompletionValue, ...]:
        configuration = (
            self._permission_manager.configuration
            if scope is PolicyScope.WORKSPACE
            else self._permission_manager.effective_configuration
        )
        values = getattr(configuration.limits, name)
        return tuple(CompletionValue(value, "Currently effective value.") for value in values)

    def _session_limit_override_values(self) -> tuple[CompletionValue, ...]:
        overrides = self._permission_manager.session_overrides.limits
        return tuple(
            CompletionValue(label, "Reset this session limit to workspace inheritance.")
            for label, field in _LIMIT_FIELDS.items()
            if getattr(overrides, field) is not None
        )

    @staticmethod
    def _limit_example(label: str) -> CompletionValue:
        if label in {"read-root", "write-root"}:
            return CompletionValue("workspace", "Use the workspace root.")
        return CompletionValue("https://my-host.local", "Example exact HTTP origin.")

    @staticmethod
    def _root_values() -> tuple[CompletionValue, ...]:
        """Return root tokens suitable for adding a filesystem limit."""
        return (
            CompletionValue("workspace", "The active project workspace."),
            CompletionValue(
                "app-temp",
                "Application-owned temporary files; allowed by default.",
            ),
            CompletionValue(
                "system-temp",
                "All OS temporary files; "
                "add only when cross-application temporary access is needed.",
            ),
        )

    @staticmethod
    def _example_resource(action: Action) -> CompletionValue:
        if action.value.startswith("filesystem."):
            return CompletionValue("workspace", "Example workspace-relative path.")
        if action is Action.NETWORK_INGRESS:
            return CompletionValue("tcp://127.0.0.1:8080", "Exact host-loopback publication.")
        if action is Action.NETWORK_REQUEST:
            return CompletionValue("https://my-host.local", "Example HTTP request URL.")
        if action in {Action.NETWORK_LOCAL, Action.NETWORK_BROAD}:
            return CompletionValue(
                "network:" + action.value.removeprefix("network."),
                "Native network scope.",
            )
        if action is Action.PROCESS_EXECUTE:
            return CompletionValue("git", "Example shell-free process command line.")
        return CompletionValue("state", "Example session-state identifier.")

    @staticmethod
    def _rule_value(rule: PermissionRule) -> CompletionValue:
        action = rule.action.value if rule.action else "*"
        return CompletionValue(
            rule.id,
            rule.description
            or f"{rule.decision.value} {rule.tool} {action} {rule.resource or '*'}",
        )

    def _show_replacement(self, context: CommandContext, preview: PresetReplacementPreview) -> None:
        """Display the exact changes proposed for the selected layer."""
        metadata = preview.preset.metadata
        scope = preview.scope.value
        _facts(
            context,
            "Permission preset replacement",
            (("Scope", scope), ("Preset", f"{metadata.id}@{metadata.revision}")),
        )
        _table(
            context,
            "Defaults",
            ("Action", "Current", "Proposed"),
            (
                (
                    action.value,
                    _decision_cell(current)
                    if (current := preview.removed_defaults.get(action))
                    else "Inherited",
                    _decision_cell(decision),
                )
                for action, decision in preview.installed_defaults.items()
            ),
        )
        self._show_rules(
            context,
            "Removed rules",
            ((scope, rule) for rule in preview.removed_rules),
        )
        self._show_rules(
            context,
            "Installed rules",
            ((scope, rule) for rule in preview.installed_rules),
        )
        context.interaction.info("\nExisting enforcement limits still apply.")

    @staticmethod
    def _usage() -> str:
        return (
            f"Usage: /permissions [show [{'|'.join(_SHOW_VIEWS)}] | "
            "help | reload | initialize <workspace|user> <identity> | "
            "reset [workspace|user|session] | "
            "preset <list|show|diff|replace> ... | "
            "explain <tool> <action> <resource> | default set <workspace|session> <action> "
            "<decision> | default reset <workspace|session> <action> | "
            "default list [workspace|session] | rule add "
            "<workspace|user|session> <decision> [tool|*] [action|*] [resource|*] [description] | "
            "rule [list [workspace|user|session]] | "
            "rule remove <workspace|user|session> <rule-id> | "
            "sandbox list [workspace|user|session] | "
            "sandbox remove <session|workspace|user> <rule-id> | "
            "sandbox workspace-write [on|off] | "
            "sandbox <backend-option> [on|off] | "
            "path list [workspace|user|session] | "
            "path set <session|workspace|user> <read|write|write-file|read-only|deny> <path> | "
            "path remove <session|workspace|user> <path> | "
            "host list [session] | host trusted [workspace|user|session] | host remove <rule-id> | "
            "host trust [session|workspace|user] '<command>' | "
            "host untrust [session|workspace|user] <rule-id> | "
            "limit [list [workspace|session]] | limit <set|add|remove|reset|classify> "
            "<workspace|session> <name> [value]]"
        )

    @staticmethod
    def _help() -> str:
        """Return a concise guide to policy defaults, rules, and boundaries."""
        return (
            "## Inspect permissions\n\n"
            "| View | Contents |\n"
            "| --- | --- |\n"
            "| `/permissions show` | Full applied policy with provenance. |\n"
            "| `/permissions show effective` | Applied rules, limits, and approval settings. |\n"
            "| `/permissions show default` | Built-in policy before overrides. |\n"
            "| `/permissions show managed` | Defined administrator policy. |\n"
            "| `/permissions show user` | Defined user policy. |\n"
            "| `/permissions show workspace` | Defined workspace policy. |\n"
            "| `/permissions show session` | Defined session overrides. |\n"
            "| `/permissions show all` | Default, managed, user, workspace, then session. |\n\n"
            "- `/permissions explain run_command process.execute 'git status'` traces a "
            "specific decision to its sources.\n\n"
            "## Inspect a policy collection\n\n"
            "| Read command | Available scopes |\n"
            "| --- | --- |\n"
            "| `default list`, `limit list` | workspace, session |\n"
            "| `rule list`, `path list`, `sandbox list`, `host trusted` | "
            "workspace, user, session |\n"
            "| `host list` | session |\n\n"
            "Place the scope last, as in `/permissions path list user`.\n\n"
            "## Change policy\n\n"
            "- Defaults choose allow, ask, or deny by action. Rules match tools, actions, "
            "and resources. Boundaries restrict reachable roots, origins, and host processes.\n"
            "- `/permissions rule add user allow run_command network.request "
            "origin=https://packages.example.org` saves one exact command destination. "
            "Use `workspace` or `session` for narrower rules.\n"
            "- `/permissions preset diff workspace supervised` previews a preset replacement. "
            "Replacing defaults and rules requires confirmation.\n"
            "- `/permissions initialize user <identity>` requires an absent policy and backup "
            "and the identity shown by `/permissions show user`.\n"
            "- `/permissions reset` clears session overrides. `/permissions reset user` "
            "archives and resets the user policy. `/permissions reload` rereads saved policy "
            "and binds an updated administrator revision.\n\n"
            "Sandboxed approvals cover sandbox commands. Path denials apply inside broader "
            "grants. Direct host execution requires the trusted application gate and exact "
            "consent. A human can grant an exact workspace-root command using "
            "`/permissions host trust <scope> '<command>'`."
        )
