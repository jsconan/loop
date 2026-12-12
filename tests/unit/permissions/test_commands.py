"""Tests for complete operation-policy user commands."""

import asyncio
import shlex
import time
from io import StringIO
from unittest.mock import Mock

import pytest
from prompt_toolkit.document import Document
from rich.console import Console

from loop import (
    Action,
    ApprovalChoice,
    CommandCapability,
    CommandCompletionAdapter,
    CommandContext,
    CommandManager,
    CompletionManager,
    CompletionProviderRegistration,
    CompletionValue,
    Decision,
    FileTarget,
    Interaction,
    NetworkTarget,
    Operation,
    PermissionConfiguration,
    PermissionManager,
    PermissionPreset,
    PermissionRule,
    PolicyScope,
    ProcessBoundary,
    ProcessTarget,
    SessionTarget,
    constants,
)
from loop.execution.sandbox import SandboxRequest
from loop.interaction import ConsoleInteraction
from loop.permissions import PermissionCommands, SandboxPathAccess
from loop.permissions.managed import (
    ManagedPolicy,
    ManagedPolicyError,
    ManagedPolicySnapshot,
    ManagedPolicyStore,
)
from loop.sandbox_catalog import SANDBOX_OPTIONS, sandbox_options
from loop.utils import ShutdownRequested, dump_yaml, load_yaml
from loop.workspace import Workspace, WorkspaceRepository


def test_permissions_manages_paths_in_each_scope(tmp_path, monkeypatch):
    """The trusted command lists presets and persists exact path decisions."""
    from loop.permissions import commands

    monkeypatch.setattr(commands, "system_paths", lambda: (tmp_path / "system",))
    monkeypatch.setattr(commands, "installed_paths", lambda: (tmp_path / "runtime",))
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path, user_configuration_path=tmp_path / "user.yaml")
    command = command_manager(permissions, interaction)
    runtime = tmp_path / "my runtime"
    runtime.mkdir()
    path = shlex.quote(str(runtime))

    command.call("permissions", f"path set workspace allow {path}")
    command.call("permissions", f"path set user deny {path}")
    command.call("permissions", f"path set session deny {path}")
    command.call("permissions", "path list")
    output = table_rows(interaction, "Sandbox paths")
    assert output == [
        {"Scope": "system", "Access": "read", "Path": str(tmp_path / "system")},
        {"Scope": "installed", "Access": "read", "Path": str(tmp_path / "runtime")},
        {"Scope": "workspace", "Access": "read", "Path": str(runtime)},
        {"Scope": "user", "Access": "deny", "Path": str(runtime)},
        {"Scope": "session", "Access": "deny", "Path": str(runtime)},
    ]
    command.call("permissions", f"path set workspace write {path}")
    command.call("permissions", f"path set user read-only {path}")
    command.call("permissions", "path list")
    assert {"Scope": "workspace", "Access": "write", "Path": str(runtime)} in table_rows(
        interaction,
        "Sandbox paths",
    )
    assert {"Scope": "user", "Access": "read-only", "Path": str(runtime)} in table_rows(
        interaction,
        "Sandbox paths",
    )
    command.call("permissions", f"path remove user {path}")
    command.call("permissions", f"path remove user {path}")
    assert "unchanged" in interaction.info.call_args.args[0]
    command.call("permissions", "path remove user")
    interaction.report.assert_called()


@pytest.mark.parametrize("scope", ["workspace", "user", "session"])
def test_permissions_show_and_list_isolate_selected_path_rules(tmp_path, scope):
    """A scoped policy view and path listing show only that scope's saved paths."""
    output = StringIO()
    interaction = ConsoleInteraction(console=Console(file=output, width=110))
    permissions = PermissionManager(tmp_path, user_configuration_path=tmp_path / "user.yaml")
    manager = command_manager(permissions, interaction)
    paths = {name: f"/{name}-only-_literal_-`|`" for name in ("workspace", "user", "session")}
    for name, path in paths.items():
        manager.call("permissions", f"path set {name} deny {shlex.quote(path)}")
    assert "Invalid command" not in output.getvalue()

    for arguments in (f"show {scope}", f"path list {scope}"):
        output.seek(0)
        output.truncate()
        manager.call("permissions", arguments)
        rendered = output.getvalue()
        assert paths[scope] in rendered
        assert "Access" in rendered and "Path" in rendered
        assert all(path not in rendered for name, path in paths.items() if name != scope)


def test_permissions_sandbox_rules_can_be_listed_and_removed(tmp_path):
    """The permission command exposes a revocation path for native approvals."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt.return_value = "session"
    permissions = PermissionManager(tmp_path, interaction=interaction)
    permissions.set_default(Action.PROCESS_EXECUTE, Decision.ALLOW)
    command = command_manager(permissions, interaction)
    approved = SandboxRequest.create(
        source="git status",
        cwd=tmp_path,
        workspace=tmp_path,
        read_roots=(tmp_path.parent,),
        write_roots=(tmp_path,),
        network=False,
        environment={"PATH": "/usr/bin:/bin"},
        policy_version="macos-seatbelt-v1",
        deadline=time.monotonic() + 60,
        workspace_id="test",
    )
    assert permissions.authorize_sandboxed_command(approved, tool_id="run_command")
    rule = permissions.sandboxed_command_rules(ApprovalChoice.SESSION)[0]
    command.call("permissions", "sandbox")
    assert table_rows(interaction, "Sandboxed command approvals") == [
        {"Scope": "session", "Approval ID": rule.id, "Match": "Exact", "Command": "git status"},
    ]
    command.call("permissions", f"sandbox remove session {rule.id}")
    assert not permissions.sandboxed_command_rules(ApprovalChoice.SESSION)
    command.call("permissions", f"sandbox remove session {rule.id}")
    assert "No matching" in interaction.info.call_args.args[0]
    command.call("permissions", "sandbox unknown")
    interaction.report.assert_called()


def test_permissions_controls_ordinary_workspace_write_requests(tmp_path):
    """The trusted permission command displays, enables and revokes the ordinary write scope."""
    interaction = Mock(spec=ConsoleInteraction)
    manager = PermissionManager(tmp_path)
    command = command_manager(manager, interaction)

    command.call("permissions", "sandbox workspace-write")
    assert "includes private session scratch" in interaction.info.call_args.args[0]
    command.call("permissions", "sandbox workspace-write on")
    assert "includes workspace and private session scratch" in interaction.info.call_args.args[0]
    command.call("permissions", "show workspace")
    assert facts(interaction, "Sandbox settings")["Ordinary command writes"] == (
        "Workspace and private session scratch"
    )
    command.call("permissions", "sandbox workspace-write off")
    assert "includes private session scratch" in interaction.info.call_args.args[0]
    command.call("permissions", "sandbox workspace-write narrow")
    assert "sandbox workspace-write" in interaction.report.call_args.args[0].detail


@pytest.mark.parametrize(
    ("command_name", "notice"),
    [
        ("account-lookup", "directory password fields"),
        ("process-pools", "access or unlink leftover semaphores"),
    ],
)
def test_permissions_shows_and_changes_macos_host_capability(
    tmp_path,
    command_name,
    notice,
    monkeypatch,
):
    """The owner sees the exposure and can explicitly enable and disable one workspace capability."""
    monkeypatch.setattr("loop.permissions.commands.sandbox_options", lambda: SANDBOX_OPTIONS)
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    catalog = tmp_path / "application" / "workspaces.sqlite"
    identity = WorkspaceRepository(catalog).initialize(Workspace.discover(workspace)).id
    manager = PermissionManager(
        workspace,
        workspace_id=identity,
        namespace_catalog_path=catalog,
        user_namespace_identity=str(catalog.parent),
        configuration_path=catalog.parent / identity / "permissions.yaml",
        user_configuration_path=catalog.parent / "permissions.yaml",
        bootstrap_pristine_policy=True,
    )
    interaction = Mock(spec=ConsoleInteraction)
    commands = command_manager(manager, interaction)
    for argument, expected in (
        ("", "opt-in is off"),
        (" on", "Enabled"),
        (" off", "opt-in is off"),
    ):
        commands.call("permissions", f"sandbox {command_name}{argument}")
        assert expected in interaction.info.call_args.args[0]
        assert notice in interaction.info.call_args.args[0]
    commands.call("permissions", f"sandbox {command_name} invalid")
    assert command_name in interaction.report.call_args.args[0].detail


def test_permissions_managed_view_reports_restrictions_and_recovery(tmp_path, monkeypatch):
    """The effective and managed reports expose active restrictions and fail-closed status."""
    monkeypatch.setattr("loop.permissions.commands.sandbox_options", lambda: SANDBOX_OPTIONS)
    monkeypatch.setattr("loop.permissions.manager.sandbox_options", lambda: SANDBOX_OPTIONS)
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    catalog = tmp_path / "data" / "workspaces.sqlite"
    identity = WorkspaceRepository(catalog).initialize(Workspace.discover(workspace)).id
    store = Mock(spec=ManagedPolicyStore)
    store.directory = tmp_path / "managed"
    store.expectation_path = None
    store.load.return_value = None
    store.may_be_installed.return_value = True
    policy = PermissionManager(
        workspace,
        workspace_id=identity,
        namespace_catalog_path=catalog,
        user_namespace_identity=str(catalog.parent),
        configuration_path=catalog.parent / identity / "permissions.yaml",
        user_configuration_path=catalog.parent / "permissions.yaml",
        bootstrap_pristine_policy=True,
        managed_policy_store=store,
    )
    policy.set_sandbox_option("account_lookup", True)
    managed = ManagedPolicy(
        version=1,
        revision=3,
        identity="a" * 32,
        require_sandbox=True,
        deny_local_networks=True,
        forbidden_backend_options=("account_lookup",),
        hard_denied_paths=("/administrator-only",),
        rules=(PermissionRule(id="managed-deny", decision=Decision.DENY),),
    )
    store.load.return_value = ManagedPolicySnapshot(managed, ())
    policy.reload()
    interaction = Mock(spec=ConsoleInteraction)
    manager = command_manager(policy, interaction)

    manager.call("permissions", "show managed")
    shown = facts(interaction, "Managed policy")
    assert shown["Managed enforcement"] == "Active · revision 3"
    assert shown["Identity"] == managed.identity
    assert shown["Require sandbox"] == "Yes"
    assert shown["Deny local networks"] == "Yes"
    assert shown["Hard-denied paths"] == "/administrator-only"
    assert [row["Rule ID"] for row in table_rows(interaction, "Managed rules")] == ["managed-deny"]

    interaction.reset_mock()
    manager.call("permissions", "show workspace")
    capability = SANDBOX_OPTIONS["account_lookup"]["label"]
    assert facts(interaction, "Sandbox settings")[capability].startswith("Workspace requests on")
    assert not any(
        str(call.kwargs["title"]).strip() == "Managed policy"
        for call in interaction.table.call_args_list
    )

    manager.call("permissions", "show effective")
    assert "Administrator policy prohibits" in facts(interaction, "Sandbox settings")[capability]
    assert facts(interaction, "Effective policy")["Direct-host gate"] == "Closed"
    limits = {row["Limit"]: row for row in table_rows(interaction, "Effective permission limits")}
    assert limits["local-network"] == {
        "Limit": "local-network",
        "Value": "deny",
        "Boundary": "hard",
    }
    assert limits["hard-denied paths"]["Value"] == "/administrator-only"
    [rule] = table_rows(interaction, "Permission rules")
    assert (rule["Scope"], rule["Rule ID"]) == ("managed", "managed-deny")

    manager.call("permissions", "show")
    limits = {row["Limit"]: row for row in table_rows(interaction, "Effective permission limits")}
    assert limits["local-network"]["Scope"] == "managed"
    assert limits["hard-denied paths"]["Scope"] == "managed"

    document = load_yaml(policy.configuration_path.read_text())
    document["limits"]["hard_denied_paths"] = ["/workspace-only"]
    policy.configuration_path.write_text(dump_yaml(document))
    policy.reload()
    manager.call("permissions", "show")
    [hard_paths] = [
        row
        for row in table_rows(interaction, "Effective permission limits")
        if row["Limit"] == "hard-denied paths"
    ]
    assert hard_paths["Value"] == "/workspace-only\n/administrator-only"
    assert hard_paths["Scope"] == "workspace, managed"

    store.load.side_effect = ManagedPolicyError("Protected policy is unavailable.")
    manager.call("permissions", "show managed")
    assert facts(interaction, "Managed policy") == {
        "Managed enforcement": "Recovery required · Protected policy is unavailable.",
    }
    manager.call("permissions", "show effective")
    assert facts(interaction, "Effective policy")["Policy admission"] == "Blocked for recovery"


def test_permissions_applied_report_resolves_managed_review_in_yolo(tmp_path):
    """An applied report shows the live gates and the actual effect of managed review rules."""
    store = Mock(spec=ManagedPolicyStore)
    store.directory = tmp_path / "managed"
    store.expectation_path = None
    store.load.return_value = ManagedPolicySnapshot(
        ManagedPolicy(
            version=1,
            revision=1,
            identity="b" * 32,
            rules=(
                PermissionRule(
                    id="fresh-review",
                    decision=Decision.ASK,
                    action=Action.SESSION_MUTATE,
                ),
                PermissionRule(id="blocked", decision=Decision.DENY, action=Action.NETWORK_REQUEST),
            ),
        ),
        (),
    )
    permissions = PermissionManager(
        tmp_path,
        managed_policy_store=store,
        yolo=True,
        allow_direct_host_execution=True,
    )
    interaction = Mock(spec=ConsoleInteraction)
    manager = command_manager(permissions, interaction)

    manager.call("permissions", "show")
    applied = facts(interaction, "Effective policy")
    assert applied["Approval mode"] == "YOLO"
    assert applied["Direct-host gate"] == "Open for separate authorization"
    assert {
        row["Rule ID"]: row["Decision"] for row in table_rows(interaction, "Permission rules")
    } == {
        "fresh-review": "deny",
        "blocked": "deny",
    }
    [local] = [
        row
        for row in table_rows(interaction, "Effective permission limits")
        if row["Limit"] == "local-network"
    ]
    assert (local["Value"], local["Scope"]) == ("allow", "default")
    decision = permissions.explain("test", Action.SESSION_MUTATE, "state")
    assert decision.decision is Decision.DENY
    assert decision.sources == ("managed:human:fresh-review",)

    manager.call("permissions", "show managed")
    assert {
        row["Rule ID"]: row["Decision"] for row in table_rows(interaction, "Managed rules")
    } == {
        "fresh-review": "ask",
        "blocked": "deny",
    }


def test_permissions_host_rules_can_be_listed_and_revoked(tmp_path):
    """A recorded host choice has a user-visible session revocation command."""
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path, interaction=interaction)
    command = command_manager(permissions, interaction)
    command.call("permissions", "host list")
    assert "None configured." in str(interaction.info.call_args.args[0])
    approved = SandboxRequest.create(
        source="printf host",
        cwd=tmp_path,
        workspace=tmp_path,
        read_roots=(),
        write_roots=(tmp_path,),
        network=False,
        environment={"PATH": "/usr/bin:/bin"},
        policy_version="macos-seatbelt-v1",
        deadline=time.monotonic() + 60,
        workspace_id="test",
    )
    rule = permissions.remember_host_command_rule(approved)
    command.call("permissions", "host list session")
    [listed] = table_rows(interaction, "Session host command approvals")
    assert listed["Approval ID"] == rule.id
    assert listed["Version"] == "2"
    command.call("permissions", f"host remove {rule.id}")
    assert not permissions.host_command_rules()
    command.call("permissions", f"host remove {rule.id}")
    assert "No matching" in interaction.info.call_args.args[0]
    command.call("permissions", "host unknown")
    interaction.report.assert_called()


def test_permissions_trusted_host_grant_is_confirmed_listed_and_revoked(tmp_path):
    """Only the trusted human command installs an exact session no-prompt host grant."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.supports_fresh_host_approval = True
    interaction.prompt.return_value = "deny"
    permissions = PermissionManager(tmp_path)
    command = command_manager(permissions, interaction)

    command.call("permissions", "host trust 'printf host'")
    assert not permissions.trusted_host_command_rules()
    interaction.prompt.return_value = "trust"
    command.call("permissions", "host trust 'printf host'")
    rule = permissions.trusted_host_command_rules()[0]
    assert "host user's authority" in interaction.info.call_args_list[-2].args[0]
    command.call("permissions", "host trusted")
    assert [row["Approval ID"] for row in table_rows(interaction, "Trusted host grants")] == [
        rule.id,
    ]
    command.call("permissions", f"host untrust {rule.id}")
    assert not permissions.trusted_host_command_rules()
    command.call("permissions", f"host untrust {rule.id}")
    assert "No matching" in interaction.info.call_args.args[0]
    permissions.close()


def test_yolo_human_host_trust_command_needs_no_second_confirmation(tmp_path):
    """An explicit trusted human grant command remains usable without a second Loop prompt."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.supports_fresh_host_approval = True
    permissions = PermissionManager(tmp_path, yolo=True)
    command = command_manager(permissions, interaction)

    command.call("permissions", "host trust 'printf host'")

    assert len(permissions.trusted_host_command_rules()) == 1
    interaction.prompt.assert_not_called()
    permissions.close()


@pytest.mark.parametrize("scope", ["workspace", "user"])
def test_explicit_policy_reset_command_uses_no_confirmation(tmp_path, scope):
    """A human policy reset archives the selected scope without a second prompt."""
    interaction = Mock(spec=ConsoleInteraction)
    user_path = tmp_path / "user-policy.yaml"
    permissions = PermissionManager(tmp_path, user_configuration_path=user_path, yolo=True)
    command = command_manager(permissions, interaction)
    if scope == "workspace":
        permissions.set_default(Action.FILESYSTEM_READ, Decision.DENY)

    command.call("permissions", f"reset {scope}")

    assert "prior policy archive:" in interaction.info.call_args.args[0]
    assert (permissions.configuration_path if scope == "workspace" else user_path).exists()
    interaction.prompt.assert_not_called()
    permissions.close()


def test_user_reset_command_recovers_invalid_policy_with_an_archive(tmp_path):
    """After acknowledging the failure, reset archives the invalid user policy."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt.return_value = "continue"
    user_path = tmp_path / "user-policy.yaml"
    user_path.write_text("version: invalid\n", encoding="utf-8")
    permissions = PermissionManager(
        tmp_path,
        user_configuration_path=user_path,
        interaction=interaction,
    )
    command = command_manager(permissions, interaction)

    command.call("permissions", "reset user")

    assert "prior policy archive:" in interaction.info.call_args.args[0]
    assert next(tmp_path.glob("user-policy.yaml.*.bak")).read_text(encoding="utf-8") == (
        "version: invalid\n"
    )
    interaction.prompt.assert_called_once()
    permissions.close()


def test_bare_reset_clears_only_session_policy(tmp_path):
    """Bare reset clears session overrides without changing the persisted workspace policy."""
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path)
    command = command_manager(permissions, interaction)
    permissions.set_default(Action.FILESYSTEM_DELETE, Decision.DENY)
    permissions.set_default(Action.FILESYSTEM_READ, Decision.DENY, scope=PolicyScope.SESSION)
    workspace_bytes = permissions.configuration_path.read_bytes()

    command.call("permissions", "reset")

    assert not permissions.session_overrides.defaults
    assert permissions.configuration_path.read_bytes() == workspace_bytes
    interaction.info.assert_called_with("Cleared every session permission override.")
    permissions.close()


def test_permissions_trusted_host_grant_refuses_automatic_input(tmp_path):
    """Automatic command input cannot create future no-prompt host authority."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.supports_fresh_host_approval = False
    permissions = PermissionManager(tmp_path)
    command = command_manager(permissions, interaction)

    command.call("permissions", "host trust 'printf host'")

    assert not permissions.trusted_host_command_rules()
    interaction.prompt.assert_not_called()
    interaction.report.assert_called_once()
    assert "fresh human host input" in interaction.report.call_args.args[0].detail
    permissions.close()


@pytest.mark.parametrize("scope", (ApprovalChoice.WORKSPACE, ApprovalChoice.USER))
def test_permissions_host_trust_command_manages_durable_scopes(tmp_path, scope):
    """The trusted command exposes and revokes each durable host grant scope."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.supports_fresh_host_approval = True
    interaction.prompt.return_value = "trust"
    catalog = tmp_path.parent / f"{tmp_path.name}-policy-data" / "workspaces.sqlite"
    workspace = WorkspaceRepository(catalog).initialize(Workspace.discover(tmp_path))
    permissions = PermissionManager(
        tmp_path,
        configuration_path=catalog.parent / "workspaces" / workspace.id / "permissions.yaml",
        user_configuration_path=catalog.parent / "user-permissions.yaml",
        workspace_id=workspace.id,
        namespace_catalog_path=catalog,
        user_namespace_identity=str(catalog.parent),
    )
    permissions.initialize_policy_namespace("workspace", workspace.id, authorized=True)
    permissions.initialize_policy_namespace("user", str(catalog.parent), authorized=True)
    command = command_manager(permissions, interaction)

    command.call("permissions", f"host trust {scope.value} 'printf host'")
    rule = permissions.trusted_host_command_rules()[0]
    assert rule.scope is scope
    permissions.trust_host_command("printf session")
    command.call("permissions", f"host trusted {scope.value}")
    [listed] = table_rows(interaction, "Trusted host grants")
    assert (listed["Scope"], listed["Approval ID"], listed["Version"]) == (
        scope.value,
        rule.id,
        "2",
    )
    command.call("permissions", f"host untrust {scope.value} {rule.id}")
    assert [rule.scope for rule in permissions.trusted_host_command_rules()] == [
        ApprovalChoice.SESSION,
    ]
    permissions.close()


def test_permissions_sandbox_cli_preserves_other_persisted_scope(tmp_path):
    """CLI revocation of a workspace approval leaves a user approval visible."""
    interaction = Mock(spec=ConsoleInteraction)
    user_path = tmp_path / "user.yaml"
    permissions = PermissionManager(
        tmp_path,
        user_configuration_path=user_path,
        interaction=interaction,
    )
    permissions.set_default(Action.PROCESS_EXECUTE, Decision.ALLOW)
    command = command_manager(permissions, interaction)
    request = SandboxRequest.create(
        source="printf workspace",
        cwd=tmp_path,
        workspace=tmp_path,
        read_roots=(tmp_path.parent,),
        write_roots=(tmp_path,),
        network=False,
        environment={"PATH": "/usr/bin:/bin"},
        policy_version="macos-seatbelt-v1",
        deadline=time.monotonic() + 60,
        workspace_id="test",
    )
    interaction.prompt.return_value = "workspace"
    assert permissions.authorize_sandboxed_command(request, tool_id="run_command")
    interaction.prompt.return_value = "user"
    assert permissions.authorize_sandboxed_command(
        SandboxRequest.create(
            source="printf user",
            cwd=tmp_path,
            workspace=tmp_path,
            read_roots=(tmp_path.parent,),
            write_roots=(tmp_path,),
            network=False,
            environment={"PATH": "/usr/bin:/bin"},
            policy_version="macos-seatbelt-v1",
            deadline=time.monotonic() + 60,
            workspace_id="test",
        ),
        tool_id="run_command",
    )
    workspace_rule = permissions.sandboxed_command_rules(ApprovalChoice.WORKSPACE)[0]
    user_rule = permissions.sandboxed_command_rules(ApprovalChoice.USER)[0]
    command.call("permissions", "sandbox list workspace")
    [row] = table_rows(interaction, "Sandboxed command approvals")
    assert row["Approval ID"] == workspace_rule.id
    command.call("permissions", "show user")
    [row] = table_rows(interaction, "Sandboxed command approvals")
    assert row["Approval ID"] == user_rule.id
    command.call("permissions", f"sandbox remove workspace {workspace_rule.id}")
    command.call("permissions", "sandbox list")
    assert [
        row["Approval ID"] for row in table_rows(interaction, "Sandboxed command approvals")
    ] == [user_rule.id]


def table_rows(interaction, title):
    """Return the most recent rows presented under the given heading."""
    call = next(
        call
        for call in reversed(interaction.table.call_args_list)
        if str(call.kwargs["title"]).strip() == title
    )
    return [{name: str(value) for name, value in row.items()} for row in call.args[0]]


def facts(interaction, title):
    """Return labeled values from a presented settings table."""
    return {row["Setting"]: row["Value"] for row in table_rows(interaction, title)}


def command_manager(permissions, interaction):
    """Return a command manager exposing the supplied permission policy."""
    manager = CommandManager(interaction=interaction)
    manager.register_provider(PermissionCommands(permissions))
    return manager


def test_permission_policy_changes_apply_immediately_during_runs(tmp_path):
    """Safe policy edits serialize with checks and affect the next authorization decision."""
    defaults = PermissionConfiguration().defaults
    policy = PermissionConfiguration(defaults={**defaults, Action.FILESYSTEM_READ: Decision.ALLOW})
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path, configuration=policy)
    provider = PermissionCommands(permissions)
    manager = command_manager(permissions, interaction)
    manager.set_capability_provider(
        lambda: frozenset(
            {
                CommandCapability.CONTEXT_READ,
                CommandCapability.CONTEXT_UPDATE,
                CommandCapability.CONVERSATION_ACTIVE,
                CommandCapability.RUN_ACTIVE,
            },
        ),
    )
    requested = Operation(
        tool_id="read_text_file",
        action=Action.FILESYSTEM_READ,
        target=FileTarget(path=str(tmp_path / "doc.txt")),
    )
    assert permissions.evaluate((requested,)).decision is Decision.ALLOW

    assert manager.handle_user_command("/permissions default set session filesystem.read deny")
    assert permissions.evaluate((requested,)).decision is Decision.DENY
    interaction.prompt.assert_not_called()

    tool_completions = Mock()
    tool_completions.get_completion_providers.return_value = (
        CompletionProviderRegistration(
            "tools",
            lambda: (CompletionValue("read_text_file", "tool"),),
        ),
    )
    completer = CompletionManager(
        (
            CommandCompletionAdapter(
                lambda: manager.active_commands,
                providers=(provider, tool_completions),
                capabilities=lambda: manager.capabilities,
            ),
        ),
    )
    actions = {item.text for item in complete(completer, "/permissions ")}
    assert "reload" not in actions
    assert "reset" not in actions
    assert {"default", "limit", "rule", "show"} <= actions
    preset_actions = {item.text for item in complete(completer, "/permissions preset ")}
    assert preset_actions == {"list", "show", "diff"}
    rule_actions = {
        item.text for item in complete(completer, "/permissions rule add session allow ")
    }
    assert rule_actions == {"read_text_file"}


def test_permission_commands_reject_prompting_changes_during_runs(tmp_path):
    """Broad rules and policy reload or replacement cannot enter synchronous prompts mid-run."""
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path, interaction=interaction)
    manager = command_manager(permissions, interaction)
    manager.set_capability_provider(
        lambda: frozenset(
            {
                CommandCapability.CONTEXT_READ,
                CommandCapability.CONTEXT_UPDATE,
                CommandCapability.RUN_ACTIVE,
            },
        ),
    )

    for command in (
        "/permissions rule add session allow",
        "/permissions rule add",
        "/permissions reload",
        "/permissions reset",
        "/permissions reset workspace",
        "/permissions preset replace session basic",
    ):
        assert manager.handle_user_command(command)
        assert "cannot" in interaction.report.call_args.args[0].detail
    interaction.confirm.assert_not_called()

    assert manager.handle_user_command(
        "/permissions rule add session allow read_text_file filesystem.read /docs",
    )
    rule = permissions.session_rules[-1]
    assert rule.resource == "/docs"

    interaction.report.reset_mock()
    for command in (
        "/permissions rule",
        "/permissions rule list",
        "/permissions sandbox list",
        "/permissions sandbox workspace-write off",
        "/permissions host list",
        "/permissions preset",
        "/permissions preset list",
        f"/permissions rule remove session {rule.id}",
        "/permissions sandbox remove session missing-id",
        "/permissions host remove missing-id",
    ):
        assert manager.handle_user_command(command)
    assert not permissions.session_rules
    interaction.report.assert_not_called()
    interaction.prompt.assert_not_called()


@pytest.mark.parametrize(
    ("command", "heading"),
    [
        ("/permissions sandbox", "Sandboxed command approvals"),
        ("/permissions host", "Session host command approvals"),
        ("/permissions host trusted user", "Trusted host grants"),
    ],
)
def test_bare_approval_listings_are_available_during_runs(tmp_path, command, heading):
    """Bare sandbox and host commands list approvals without prompting during a run."""
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path, interaction=interaction)
    manager = command_manager(permissions, interaction)
    manager.set_capability_provider(
        lambda: frozenset(
            {
                CommandCapability.CONTEXT_READ,
                CommandCapability.CONTEXT_UPDATE,
                CommandCapability.RUN_ACTIVE,
            },
        ),
    )

    assert manager.handle_user_command(command)

    interaction.info.assert_called_once()
    assert str(interaction.info.call_args.args[0]).strip() == f"{heading}\n  None configured."
    interaction.report.assert_not_called()
    interaction.prompt.assert_not_called()


def test_permission_change_during_approval_prompt_overrides_stale_approval(tmp_path):
    """A policy tightened while approval waits is rechecked before the operation is authorized."""
    defaults = PermissionConfiguration().defaults
    policy = PermissionConfiguration(defaults={**defaults, Action.FILESYSTEM_READ: Decision.ASK})
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path, interaction=interaction, configuration=policy)
    manager = command_manager(permissions, interaction)
    manager.set_capability_provider(
        lambda: frozenset(
            {
                CommandCapability.CONTEXT_READ,
                CommandCapability.CONTEXT_UPDATE,
                CommandCapability.RUN_ACTIVE,
            },
        ),
    )
    interaction.prompt.side_effect = lambda *_args, **_kwargs: (
        manager.handle_user_command("/permissions default set session filesystem.read deny")
        and ApprovalChoice.SESSION
    )
    requested = Operation(
        tool_id="read_text_file",
        action=Action.FILESYSTEM_READ,
        target=FileTarget(path=str(tmp_path / "doc.txt")),
    )

    result = permissions.authorize((requested,))

    assert result.decision is Decision.DENY
    assert result.policy.decision is Decision.DENY
    assert result.source == "policy"
    assert "changed to deny" in result.reason
    assert not permissions.session_rules


def test_permissions_command_manages_defaults_limits_and_complete_rule_lifetimes(tmp_path):
    """Commands persist every policy dimension and manage process-local rules separately."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.confirm.return_value = True
    permissions = PermissionManager(tmp_path)
    manager = command_manager(permissions, interaction)

    manager.call("permissions", "default set workspace network.request deny")
    manager.call("permissions", "limit set workspace local-network deny")
    manager.call("permissions", "limit set workspace private-network allow")
    manager.call("permissions", "limit add workspace write-root shared")
    manager.call("permissions", "limit add workspace network-origin https://my-host.local")
    manager.call(
        "permissions",
        "rule add workspace allow read_text_file filesystem.read '/project/*' 'Read docs'",
    )
    persistent_id = permissions.persistent_rules[0].id
    manager.call("permissions", "rule add session deny run_command process.execute")
    session_id = permissions.session_rules[0].id

    loaded = PermissionManager(tmp_path)
    assert loaded.configuration.defaults[Action.NETWORK_REQUEST] is Decision.DENY
    assert loaded.configuration.limits.deny_local_networks is True
    assert loaded.configuration.limits.deny_private_networks is False
    assert loaded.configuration.limits.network_origins == ("https://my-host.local",)
    assert loaded.configuration.rules[0].description == "Read docs"
    assert permissions.session_rules[0].resource is None

    manager.call("permissions", f"rule remove workspace {persistent_id}")
    manager.call("permissions", f"rule remove session {session_id}")
    assert not permissions.persistent_rules
    assert not permissions.session_rules


def test_permissions_rule_add_defaults_omitted_matchers_to_wildcards(tmp_path):
    """Omitted trailing tool, action, and resource matchers each mean wildcard."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.confirm.return_value = True
    permissions = PermissionManager(tmp_path)
    manager = command_manager(permissions, interaction)

    variants = (
        ("rule add session allow", "*", None, None),
        ("rule add session allow run_command", "run_command", None, None),
        (
            "rule add session allow run_command process.execute",
            "run_command",
            Action.PROCESS_EXECUTE,
            None,
        ),
        (
            "rule add session allow run_command process.execute 'git *'",
            "run_command",
            Action.PROCESS_EXECUTE,
            "git *",
        ),
    )
    for command, tool, action, resource in variants:
        manager.call("permissions", command)
        rule = permissions.session_rules[-1]
        assert (rule.tool, rule.action, rule.resource) == (tool, action, resource)

    interaction.report.assert_not_called()


@pytest.mark.parametrize("declined", [False, object()])
def test_permissions_rule_add_confirms_broad_matchers_before_mutation(tmp_path, declined):
    """Broad rules require explicit approval and declined creation leaves policy unchanged."""
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path)
    manager = command_manager(permissions, interaction)

    interaction.confirm.return_value = declined
    manager.call("permissions", "rule add session allow run_command process.execute")

    assert not permissions.session_rules
    prompt = interaction.confirm.call_args.args[0]
    assert "session allow rule" in prompt
    assert "every resource" in prompt
    assert interaction.confirm.call_args.kwargs == {"default": False}
    interaction.warning.assert_called_once_with("Permission rule creation was not approved.")

    interaction.confirm.return_value = True
    manager.call("permissions", "rule add session allow run_command process.execute")

    assert len(permissions.session_rules) == 1
    assert permissions.session_rules[0].resource is None

    interaction.confirm.return_value = False
    manager.call("permissions", "rule add session deny * process.execute git")
    prompt = interaction.confirm.call_args.args[0]
    assert "every tool" in prompt
    assert "resource" not in prompt
    assert len(permissions.session_rules) == 1


def test_permissions_rule_without_mutation_lists_scoped_rules(tmp_path):
    """Bare and explicitly scoped rule inspection list rules without changing policy."""
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path)
    permissions.add_rule(PermissionRule(id="workspace-rule", decision=Decision.ASK))
    permissions.add_rule(
        PermissionRule(id="session-rule", decision=Decision.ALLOW, tool="run_command"),
        scope=PolicyScope.SESSION,
    )
    manager = command_manager(permissions, interaction)

    manager.call("permissions", "rule")
    listed = table_rows(interaction, "Permission rules")
    assert [(row["Scope"], row["Rule ID"]) for row in listed] == [
        ("workspace", "workspace-rule"),
        ("session", "session-rule"),
    ]

    manager.call("permissions", "rule list session")
    [scoped] = table_rows(interaction, "Session permission rules")
    assert (scoped["Scope"], scoped["Rule ID"]) == ("session", "session-rule")
    interaction.report.assert_not_called()


@pytest.mark.parametrize("redirected", [False, True])
def test_permissions_user_rule_view_preserves_exact_target_and_provenance(tmp_path, redirected):
    """User rule listings show remembered typed targets and exclude workspace rules."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt.return_value = ApprovalChoice.USER
    permissions = PermissionManager(
        tmp_path,
        user_configuration_path=tmp_path / "user.yaml",
        interaction=interaction,
    )
    permissions.add_rule(
        PermissionRule(id="workspace-rule", decision=Decision.DENY, action=Action.SESSION_MUTATE),
    )
    requested = Operation(
        tool_id="fetch_url",
        action=Action.NETWORK_REQUEST,
        target=NetworkTarget(
            url="https://example.com/api",
            origin="https://example.com",
            display_origin_only=redirected,
        ),
    )
    result = permissions.authorize((requested,))
    [rule_id] = result.installed_rule_ids
    manager = command_manager(permissions, interaction)

    for arguments in ("rule list user", "show user"):
        interaction.reset_mock()
        manager.call("permissions", arguments)
        [row] = table_rows(interaction, "User permission rules")
        assert (row["Scope"], row["Rule ID"], row["Decision"]) == ("user", rule_id, "allow")
        assert "fetch_url (exact)" in row["Match"]
        if redirected:
            assert "Exact request to https://example.com" in row["Match"]
            assert "/api" not in row["Match"]
        else:
            assert '"kind":"network"' in row["Match"] and "https://example.com/api" in row["Match"]
        interaction.report.assert_not_called()


def test_permissions_manage_exact_user_origins(tmp_path):
    """An owner can preapprove, inspect, complete, and revoke an exact command origin."""
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path, user_configuration_path=tmp_path / "user.yaml")
    manager = command_manager(permissions, interaction)
    origin = "origin=https://packages.example.org"
    manager.call("permissions", f"rule add user allow run_command network.request {origin}")
    [saved] = permissions.user_rules
    manager.call("permissions", "rule list user")
    [row] = table_rows(interaction, "User permission rules")
    assert (row["Rule ID"], row["Decision"]) == (saved.id, "allow")
    assert origin in row["Match"]
    manager.call("permissions", f"explain run_command network.request {origin}")
    assert facts(interaction, "Permission decision")["Effective decision"] == "allow"
    completer = CompletionManager((CommandCompletionAdapter(lambda: manager.commands),))
    assert [item.text for item in complete(completer, "/permissions rule remove user ")] == [
        saved.id,
    ]
    manager.call("permissions", f"rule remove user {saved.id}")
    assert not permissions.user_rules
    interaction.confirm.assert_not_called()
    interaction.report.assert_not_called()


def test_permissions_show_and_explain_report_the_complete_effective_policy(tmp_path):
    """Policy output distinguishes defaults, limits, persistent rules, and session rules."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.confirm.return_value = True
    permissions = PermissionManager(tmp_path)
    manager = command_manager(permissions, interaction)
    manager.call("permissions", "rule add workspace allow read_text_file filesystem.read '*'")
    manager.call("permissions", "rule add session deny read_text_file filesystem.read '*'")

    manager.call("permissions", "show")
    [private_network] = [
        row
        for row in table_rows(interaction, "Effective permission limits")
        if row["Limit"] == "private-network"
    ]
    assert private_network["Value"] == "deny"
    assert private_network["Scope"] == "default"
    sources = {row["Scope"]: row["Source"] for row in table_rows(interaction, "Policy sources")}
    assert sources["workspace"] == str(permissions.configuration_path)
    assert sources["session"] == "Current Loop process"
    assert {row["Scope"] for row in table_rows(interaction, "Permission rules")} == {
        "workspace",
        "session",
    }
    assert any(
        "Precedence" in getattr(call.args[0], "markup", "")
        for call in interaction.info.call_args_list
    )

    manager.call("permissions", "help")
    help_text = interaction.info.call_args.args[0].markup
    assert "`limit list`" in help_text
    assert "`/permissions reset`" in help_text
    assert "`/permissions reset user`" in help_text

    manager.call("permissions", "explain read_text_file filesystem.read file.txt")
    explained = facts(interaction, "Permission decision")
    assert explained["Effective decision"] == "deny"
    assert explained["Determining sources"].startswith("rule:session:")


def test_effective_limits_fit_a_narrow_terminal(tmp_path):
    """A narrow terminal preserves limit names and full column labels."""
    output = StringIO()
    interaction = ConsoleInteraction(console=Console(file=output, width=62))
    manager = command_manager(PermissionManager(tmp_path), interaction)

    manager.call("permissions", "show")

    limits = output.getvalue().split("Effective permission limits\n", 1)[1].split("\n\n", 1)[0]
    assert "network-origin" in limits and "private-network" in limits
    assert "Boundary" in limits and "Scope" in limits
    assert "…" not in limits


def test_permissions_show_reports_applied_policy_with_provenance(tmp_path):
    """An unscoped report presents every applied policy family with its sources."""
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path, user_configuration_path=tmp_path / "user.yaml")
    manager = command_manager(permissions, interaction)
    permissions.set_default(Action.FILESYSTEM_DELETE, Decision.DENY)
    permissions.set_default(Action.PROCESS_EXECUTE, Decision.ASK, scope=PolicyScope.SESSION)
    permissions.update_sandbox_paths(ApprovalChoice.USER, {"/user-only": SandboxPathAccess.DENY})

    for arguments in ("", "show"):
        interaction.reset_mock()
        manager.call("permissions", arguments)
        defaults = {row["Action"]: row for row in table_rows(interaction, "Effective defaults")}
        assert defaults["filesystem.read"]["Scope"] == "default"
        assert (
            defaults["filesystem.delete"]["Scope"],
            defaults["filesystem.delete"]["Decision"],
        ) == ("workspace", "deny")
        assert defaults["process.execute"]["Scope"] == "session"
        assert {
            "Scope": "user",
            "Access": "deny",
            "Path": "/user-only",
        } in table_rows(interaction, "Sandbox path rules")
        assert {"Effective permission limits", "Sandbox settings"} <= {
            str(call.kwargs["title"]).strip() for call in interaction.table.call_args_list
        }


@pytest.mark.parametrize(
    "selector",
    ["show effective", "limit list session", "preset diff session supervised"],
)
def test_permission_inspection_releases_egress_before_rendering(tmp_path, selector):
    """An inspection resumes unchanged egress authority before delivering output."""
    permissions = PermissionManager(tmp_path)
    lease = Mock()
    permissions.bind_egress(permissions.egress_policy_revision(), lease)
    interaction = Mock(spec=ConsoleInteraction)
    resume_counts = []
    interaction.table.side_effect = lambda *args, **kwargs: resume_counts.append(
        lease.resume.call_count,
    )
    manager = command_manager(permissions, interaction)

    try:
        manager.call("permissions", selector)

        assert resume_counts and set(resume_counts) == {1}
        lease.revoke_revision.assert_not_called()
    finally:
        permissions.unbind_egress(lease)


def test_permissions_show_uses_one_snapshot_during_rendering(tmp_path):
    """Changes during output only appear in the next inspection."""
    permissions = PermissionManager(tmp_path)
    interaction = Mock(spec=ConsoleInteraction)
    manager = command_manager(permissions, interaction)
    permissions.update_sandbox_paths(ApprovalChoice.SESSION, {"/original": SandboxPathAccess.DENY})

    def change_policy(_items, *, title, **_options):
        """Change the live policy after the snapshot reaches the interaction."""
        if str(title).strip() == "Effective policy":
            permissions.update_sandbox_paths(
                ApprovalChoice.SESSION,
                {"/new": SandboxPathAccess.DENY},
            )

    interaction.table.side_effect = change_policy
    manager.call("permissions", "show")

    paths = {row["Path"] for row in table_rows(interaction, "Sandbox path rules")}
    assert "/original" in paths
    assert "/new" not in paths
    assert "/new" in permissions.sandbox_path_rules(ApprovalChoice.SESSION)


@pytest.mark.parametrize(
    "selector",
    [
        "show unknown",
        "show session extra",
        "path list invalid",
        "default list invalid",
        "limit list user",
        "host trusted invalid",
        "preset diff user supervised",
        "explain run_command",
        "explain run_command process.execute ''",
    ],
)
def test_invalid_permission_inspection_does_not_revoke_egress(tmp_path, selector):
    """Malformed inspection never changes a live policy lease."""
    permissions = PermissionManager(tmp_path)
    lease = Mock()
    permissions.bind_egress(permissions.egress_policy_revision(), lease)
    interaction = Mock(spec=ConsoleInteraction)
    manager = command_manager(permissions, interaction)

    try:
        manager.call("permissions", selector)

        interaction.report.assert_called_once()
        assert lease.mock_calls == []
    finally:
        permissions.unbind_egress(lease)


def test_permissions_explains_processes_at_their_actual_shell_boundary(tmp_path):
    """Process explanations use the sandbox command plan or the explicit host gate."""
    permissions = PermissionManager(tmp_path)
    interaction = Mock(spec=ConsoleInteraction)
    manager = command_manager(permissions, interaction)
    source = 'printf "%s" "a b"'
    selector = f"explain run_command process.execute {shlex.quote(source)}"

    manager.call("permissions", selector)
    assert facts(interaction, "Permission decision")["Effective decision"] == "ask"

    permissions.add_rule(
        PermissionRule(
            id="exact-shell",
            decision=Decision.DENY,
            action=Action.PROCESS_EXECUTE,
            target=ProcessTarget(
                argv=(constants.SHELL_COMMAND_PATH, constants.SHELL_COMMAND_OPTION, source),
                cwd=str(tmp_path),
                boundary=ProcessBoundary.SANDBOXED,
            ),
        ),
    )
    manager.call("permissions", selector)
    assert facts(interaction, "Permission decision")["Determining sources"] == (
        "rule:workspace:exact-shell"
    )

    manager.call(
        "permissions",
        f"explain request_host_command process.execute {shlex.quote(source)}",
    )
    assert facts(interaction, "Permission decision")["Determining sources"] == (
        "boundary:host_execution_disabled"
    )


def test_permissions_show_all_prints_only_definitions_in_order(tmp_path):
    """All prints the five defined layers from the built-in policy through session overrides."""
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path)
    manager = command_manager(permissions, interaction)
    permissions.set_default(Action.PROCESS_EXECUTE, Decision.ALLOW)
    permissions.set_default(Action.PROCESS_EXECUTE, Decision.DENY, scope=PolicyScope.SESSION)

    manager.call("permissions", "show all")
    layers = [
        str(call.kwargs["title"]).strip()
        for call in interaction.table.call_args_list
        if str(call.kwargs["title"]).strip().endswith(" policy")
    ]
    assert layers == [
        "Default policy",
        "Managed policy",
        "User policy",
        "Workspace policy",
        "Session policy",
    ]
    assert {"Action": "process.execute", "Decision": "ask"} in table_rows(
        interaction,
        "Built-in defaults",
    )
    assert {"Action": "process.execute", "Decision": "allow"} in table_rows(
        interaction,
        "Workspace defaults",
    )
    assert table_rows(interaction, "Session defaults") == [
        {"Action": "process.execute", "Decision": "deny"},
    ]


def test_permissions_default_view_displays_the_built_in_baseline(tmp_path):
    """The default view reads the shipped policy beyond workspace and session changes."""
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path)
    permissions.set_default(Action.PROCESS_EXECUTE, Decision.DENY)
    permissions.set_limit("deny_private_networks", False)
    permissions.set_limit("deny_local_networks", True, scope=PolicyScope.SESSION)
    manager = command_manager(permissions, interaction)

    manager.call("permissions", "show default")

    assert facts(interaction, "Default policy")["Source"] == "Built-in supervised policy"
    defaults = {
        row["Action"]: row["Decision"] for row in table_rows(interaction, "Built-in defaults")
    }
    assert defaults["process.execute"] == "ask"
    limits = {
        row["Limit"]: row["Value"] for row in table_rows(interaction, "Built-in permission limits")
    }
    assert limits["local-network"] == "allow"
    assert limits["private-network"] == "deny"
    assert "Workspace policy" not in {
        str(call.kwargs["title"]).strip() for call in interaction.table.call_args_list
    }


def test_permissions_workspace_view_displays_only_defined_defaults(tmp_path):
    """A sparse workspace policy displays its entries and resolves missing actions to deny."""
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(
        tmp_path,
        configuration=PermissionConfiguration(defaults={Action.PROCESS_EXECUTE: "allow"}),
    )
    manager = command_manager(permissions, interaction)

    manager.call("permissions", "show workspace")
    assert table_rows(interaction, "Workspace defaults") == [
        {"Action": "process.execute", "Decision": "allow"},
    ]
    manager.call("permissions", "show effective")
    assert {"Action": "filesystem.read", "Decision": "deny"} in table_rows(
        interaction,
        "Effective defaults",
    )


def test_permissions_effective_view_checks_current_recovery_gate(tmp_path):
    """A reset marker appearing after startup blocks policy admission in the report."""
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path)
    permissions.set_default(Action.PROCESS_EXECUTE, Decision.DENY)
    permissions.configuration_path.with_name("permissions.yaml.reset-pending").touch()
    manager = command_manager(permissions, interaction)

    manager.call("permissions", "show effective")

    applied = facts(interaction, "Effective policy")
    assert applied["Policy admission"] == "Blocked for recovery"
    assert "reset is pending" in applied["Workspace recovery required"]


def test_permissions_reload_can_continue_with_policy_operations_blocked(tmp_path):
    """A pending reset requires a choice and keeps synchronous and async operations denied."""
    interaction = Mock(spec=Interaction)
    permissions = PermissionManager(tmp_path, interaction=interaction)
    permissions.set_default(Action.SESSION_MUTATE, Decision.ALLOW)
    marker = permissions.configuration_path.with_name("permissions.yaml.reset-pending")
    marker.touch()

    def continue_after_marker_disappears(*_args, **_kwargs):
        """Simulate an external repair while the recovery prompt is open."""
        marker.unlink()
        return "continue"

    interaction.prompt.side_effect = continue_after_marker_disappears
    context = CommandContext(name="permissions", interaction=interaction)

    PermissionCommands(permissions).permissions(context, ("reload",))

    operation = Operation(
        tool_id="example",
        action=Action.SESSION_MUTATE,
        target=SessionTarget(identifier="test"),
    )
    assert permissions.evaluate((operation,)).decision is Decision.DENY
    assert asyncio.run(permissions.evaluate_async((operation,))).decision is Decision.DENY
    assert "remain blocked" in interaction.warning.call_args.args[0]
    assert any(
        "restart the application to choose temporary defaults" in call.args[0]
        for call in interaction.warning.call_args_list
    )
    interaction.prompt.assert_called_once()


@pytest.mark.parametrize("choice", ["retry", "exit", None])
def test_permissions_reload_retries_or_halts_after_policy_failure(tmp_path, choice):
    """Only explicit retry reloads a repaired policy; other non-continue choices halt."""
    interaction = Mock(spec=Interaction)
    permissions = PermissionManager(tmp_path, interaction=interaction)
    permissions.set_default(Action.SESSION_MUTATE, Decision.DENY)
    marker = permissions.configuration_path.with_name("permissions.yaml.reset-pending")
    marker.touch()

    def answer(*_args, **_kwargs):
        """Remove the marker only when the user selects retry."""
        if choice == "retry":
            marker.unlink()
        return choice

    interaction.prompt.side_effect = answer
    context = CommandContext(name="permissions", interaction=interaction)
    if choice == "retry":
        PermissionCommands(permissions).permissions(context, ("reload",))
        assert "Reloaded" in interaction.info.call_args.args[0]
    else:
        with pytest.raises(ShutdownRequested):
            PermissionCommands(permissions).permissions(context, ("reload",))


def test_permissions_reload_and_limit_removal_report_outcomes(tmp_path):
    """Reload validates disk policy and unchanged collection operations produce warnings."""
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path)
    manager = command_manager(permissions, interaction)

    manager.call("permissions", "default set workspace filesystem.delete deny")
    permissions.set_default(Action.FILESYSTEM_DELETE, Decision.ALLOW, scope=PolicyScope.SESSION)
    manager.call("permissions", "reload")
    assert permissions.configuration.defaults[Action.FILESYSTEM_DELETE] is Decision.DENY

    manager.call("permissions", "limit remove workspace read-root workspace")
    manager.call("permissions", "limit remove workspace read-root workspace")
    assert "already unchanged" in interaction.warning.call_args.args[0]
    manager.call("permissions", "rule remove workspace missing")
    assert "was not found" in interaction.warning.call_args.args[0]


def test_permissions_reload_reports_invalid_policy_without_replacing_active_policy(tmp_path):
    """Reload shows recovery diagnostics while preserving the last valid workspace policy."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt.return_value = "continue"
    permissions = PermissionManager(tmp_path, interaction=interaction)
    permissions.set_default(Action.FILESYSTEM_DELETE, Decision.DENY)
    (tmp_path / ".loop" / "permissions.yaml").write_text("version: 999\n", "utf-8")
    manager = command_manager(permissions, interaction)

    manager.call("permissions", "reload")

    assert permissions.configuration.defaults[Action.FILESYSTEM_DELETE] is Decision.DENY
    interaction.report.assert_called_once()
    assert "blocked" in interaction.warning.call_args.args[0]

    interaction.prompt.return_value = "reset"
    manager.call("permissions", "reload")
    assert "supervised defaults" in interaction.info.call_args.args[0]


def test_sync_permissions_command_bridges_recovery_to_legacy_input(tmp_path):
    """A synchronous command host keeps permission recovery on its caller interaction."""
    interaction = Mock(spec=Interaction)
    interaction.prompt.return_value = "continue"
    permissions = PermissionManager(tmp_path, interaction=interaction)
    permissions.set_default(Action.FILESYSTEM_DELETE, Decision.DENY)
    permissions.configuration_path.write_text("version: 999\n", "utf-8")
    manager = command_manager(permissions, interaction)

    manager.call("permissions", "reload")

    assert permissions.configuration.defaults[Action.FILESYSTEM_DELETE] is Decision.DENY
    interaction.prompt.assert_called_once()
    assert "blocked" in interaction.warning.call_args.args[0]
    manager.close()


def test_permissions_commands_manage_and_display_session_boundaries(tmp_path):
    """Session boundaries affect effective output without changing workspace YAML."""
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path)
    manager = command_manager(permissions, interaction)

    manager.call("permissions", "limit set session local-network deny")
    manager.call("permissions", "limit add session network-origin https://my-host.local")
    manager.call("permissions", "default set session process.execute allow")
    manager.call("permissions", "show session")
    shown = {
        row["Limit"]: row["Value"] for row in table_rows(interaction, "Session permission limits")
    }
    assert shown == {"local-network": "deny", "network-origin": "https://my-host.local"}
    manager.call("permissions", "default list session")
    assert table_rows(interaction, "Session defaults") == [
        {"Action": "process.execute", "Decision": "allow"},
    ]
    manager.call("permissions", "show effective")
    [process] = [
        row
        for row in table_rows(interaction, "Effective defaults")
        if row["Action"] == "process.execute"
    ]
    assert process == {"Action": "process.execute", "Decision": "allow"}
    [local_network] = [
        row
        for row in table_rows(interaction, "Effective permission limits")
        if row["Limit"] == "local-network"
    ]
    assert local_network == {"Limit": "local-network", "Value": "deny", "Boundary": "hard"}
    assert PermissionManager(tmp_path).configuration.limits == permissions.configuration.limits
    manager.call("permissions", "show managed")
    assert facts(interaction, "Managed policy")["Managed enforcement"].startswith("Unavailable")

    manager.call("permissions", "limit reset session local-network")
    manager.call("permissions", "default reset session process.execute")
    manager.call("permissions", "default reset session process.execute")
    assert "already inherited" in interaction.warning.call_args.args[0]
    manager.call("permissions", "reset")
    manager.call("permissions", "reset session")
    assert "already empty" in interaction.warning.call_args.args[0]
    assert not permissions.session_overrides.defaults
    assert not permissions.session_rules
    assert permissions.effective_configuration == permissions.configuration


def test_permissions_limit_without_mutation_lists_scoped_values(tmp_path):
    """Bare and explicitly scoped limit inspection distinguish values from inheritance."""
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path)
    permissions.set_limit("deny_local_networks", True, scope=PolicyScope.SESSION)
    manager = command_manager(permissions, interaction)

    manager.call("permissions", "limit")
    workspace = {
        row["Limit"]: row["Value"] for row in table_rows(interaction, "Workspace permission limits")
    }
    session = {
        row["Limit"]: row["Value"] for row in table_rows(interaction, "Session permission limits")
    }
    assert workspace["local-network"] == "allow"
    assert session["local-network"] == "deny"
    assert session["private-network"] == "Inherited"

    interaction.reset_mock()
    manager.call("permissions", "limit list workspace")
    interaction.table.assert_called_once()
    assert str(interaction.table.call_args.kwargs["title"]).strip() == "Workspace permission limits"
    interaction.report.assert_not_called()


def test_permissions_local_network_limit_is_a_trusted_boolean_command(tmp_path):
    """A trusted session command can revoke and restore attempt-local networking."""
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path)
    manager = command_manager(permissions, interaction)
    manager.call("permissions", "limit set session local-network deny")
    assert permissions.effective_configuration.limits.deny_local_networks is True
    manager.call("permissions", "limit reset session local-network")
    assert permissions.effective_configuration.limits.deny_local_networks is False


def test_permissions_classifies_collection_limits_through_trusted_command(tmp_path):
    """A human command changes classification and shows the value, scope, and source."""
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path)
    manager = command_manager(permissions, interaction)

    manager.call("permissions", "limit classify workspace read-root hard")
    manager.call("permissions", "limit classify session write-root approval")
    manager.call("permissions", "limit list")

    [read_root] = [
        row
        for row in table_rows(interaction, "Workspace permission limits")
        if row["Limit"] == "read-root"
    ]
    [write_root] = [
        row
        for row in table_rows(interaction, "Session permission limits")
        if row["Limit"] == "write-root"
    ]
    assert (read_root["Value"], read_root["Boundary"]) == ("workspace\napp-temp", "hard (user)")
    assert (write_root["Value"], write_root["Boundary"]) == (
        "Inherited",
        "approval (session)",
    )
    manager.call("permissions", "show session")
    assert table_rows(interaction, "Session permission limits") == [write_root]
    assert permissions.configuration.limit_classifications.readable_roots.value == "hard"
    assert (
        permissions.effective_configuration.limit_classifications.writable_roots.value == "approval"
    )

    manager.call("permissions", "limit classify workspace private-network approval")
    interaction.report.assert_called()


def test_permissions_initialize_binds_exact_workspace_and_user_identity(tmp_path):
    """The human policy command provisions only the explicit empty namespace identity."""
    catalog = tmp_path.parent / f"{tmp_path.name}-policy-data" / "workspaces.sqlite"
    workspace = WorkspaceRepository(catalog).initialize(Workspace.discover(tmp_path))
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(
        tmp_path,
        configuration_path=catalog.parent / "workspaces" / workspace.id / "permissions.yaml",
        user_configuration_path=tmp_path.parent / f"{tmp_path.name}-user-permissions.yaml",
        workspace_id=workspace.id,
        namespace_catalog_path=catalog,
        user_namespace_identity=str(catalog.parent),
    )
    manager = command_manager(permissions, interaction)

    manager.call("permissions", "initialize workspace wrong")
    interaction.report.assert_called()
    manager.call("permissions", "show workspace")
    shown = facts(interaction, "Workspace policy")
    assert "Recovery required" in shown
    assert shown["Namespace identity"] == workspace.id

    manager.call("permissions", f"initialize workspace {workspace.id}")
    manager.call("permissions", f"initialize user {shlex.quote(str(catalog.parent))}")

    assert permissions.configuration.namespace_generation is not None
    assert "Initialized the user permission policy." in interaction.info.call_args.args[0]
    manager.call("permissions", "show user")
    shown = facts(interaction, "User policy")
    assert shown["Namespace identity"] == str(catalog.parent)
    assert "Recovery required" not in shown


@pytest.mark.parametrize("declined", [False, object()])
def test_permissions_preset_commands_preview_and_confirm_scoped_policy_replacement(
    tmp_path,
    declined,
):
    """Preset commands replace confirmed selected-scope defaults and rules only."""
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path)
    permissions.add_rule(PermissionRule(id="workspace-rule", decision=Decision.DENY))
    permissions.add_rule(
        PermissionRule(id="session-rule", decision=Decision.DENY),
        scope=PolicyScope.SESSION,
    )
    manager = command_manager(permissions, interaction)

    manager.call("permissions", "preset list")
    assert "workspace@2" in {row["Preset"] for row in table_rows(interaction, "Permission presets")}
    manager.call("permissions", "preset show workspace")
    assert facts(interaction, "Permission preset")["Preset"] == "workspace@2"
    assert {"Action": "filesystem.create", "Decision": "allow"} in table_rows(
        interaction,
        "Preset defaults",
    )
    manager.call("permissions", "preset diff workspace workspace")
    assert facts(interaction, "Permission preset replacement")["Scope"] == "workspace"
    assert "Existing enforcement limits still apply." in interaction.info.call_args.args[0]

    interaction.confirm.return_value = declined
    manager.call("permissions", "preset replace workspace workspace")
    assert [rule.id for rule in permissions.persistent_rules] == ["workspace-rule"]
    assert "not approved" in interaction.warning.call_args.args[0]

    interaction.confirm.return_value = True
    manager.call("permissions", "preset replace workspace workspace")
    assert permissions.persistent_rules == ()
    assert permissions.configuration.defaults[Action.FILESYSTEM_CREATE] is Decision.ALLOW
    assert [rule.id for rule in permissions.session_rules] == ["session-rule"]
    prompt = interaction.confirm.call_args.args[0]
    assert "defaults and rules" in prompt
    assert "Non-overridable boundaries" in prompt


def test_permissions_preset_list_reports_an_empty_catalog(monkeypatch, tmp_path):
    """The preset list command explains when no selectable artifacts are available."""
    monkeypatch.setattr(
        PermissionPreset,
        "load_builtin_presets",
        classmethod(lambda cls: ((), ())),
    )
    interaction = Mock(spec=ConsoleInteraction)
    manager = command_manager(PermissionManager(tmp_path), interaction)

    manager.call("permissions", "preset")

    interaction.info.assert_called_once()
    assert (
        str(interaction.info.call_args.args[0]).strip() == "Permission presets\n  None configured."
    )


def test_permissions_preset_diff_describes_empty_replacements_and_replace_reports_success(tmp_path):
    """Preset diff labels empty layers and confirmed replacement reports completion."""
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path)
    manager = command_manager(permissions, interaction)

    manager.call("permissions", "preset diff session locked")
    assert {row["Current"] for row in table_rows(interaction, "Defaults")} == {"Inherited"}
    messages = [str(call.args[0]).strip() for call in interaction.info.call_args_list]
    assert "Removed rules\n  None configured." in messages
    assert "Installed rules\n  None configured." in messages

    interaction.confirm.return_value = True
    manager.call("permissions", "preset replace session locked")
    assert "Replaced session defaults and rules" in interaction.info.call_args.args[0]


def test_permissions_unsupervised_preset_warns_and_requires_confirmation(tmp_path):
    """Unsupervised activation warns and a declined confirmation preserves the policy."""
    interaction = Mock(spec=ConsoleInteraction)
    interaction.confirm.return_value = False
    permissions = PermissionManager(tmp_path)
    manager = command_manager(permissions, interaction)

    manager.call("permissions", "preset replace workspace unsupervised")

    expected_warning = (
        "Unsupervised mode allows every authority-requiring operation without approval. "
        "Enforcement limits remain active."
    )
    assert interaction.warning.call_args_list[0].args == (expected_warning,)
    interaction.confirm.assert_called_once()
    assert interaction.confirm.call_args.kwargs == {"default": False}
    assert permissions.configuration.defaults[Action.FILESYSTEM_DELETE] is Decision.ASK

    interaction.confirm.return_value = True
    manager.call("permissions", "preset replace workspace unsupervised")

    assert all(
        decision is Decision.ALLOW for decision in permissions.configuration.defaults.values()
    )


def test_permissions_preset_diff_renders_installed_rules(tmp_path):
    """Preset diffs include the rendered rule list when an artifact installs rules."""
    preset = PermissionPreset.model_validate(
        {
            "metadata": {
                "id": "rules",
                "revision": "1",
                "title": "Rules",
                "description": "Rule-bearing preset.",
            },
            "defaults": {action.value: "deny" for action in Action},
            "rules": [{"id": "allow-read", "decision": "allow"}],
        },
    )
    interaction = Mock(spec=ConsoleInteraction)
    manager = command_manager(PermissionManager(tmp_path, presets=(preset,)), interaction)

    manager.call("permissions", "preset diff workspace rules")

    [installed] = table_rows(interaction, "Installed rules")
    assert installed["Rule ID"] == "preset:workspace:rules:1:allow-read"
    assert installed["Decision"] == "allow"
    assert "Preset rules@1" in installed["Match"]
    manager.call("permissions", "preset show rules")
    assert [row["Rule ID"] for row in table_rows(interaction, "Preset rules")] == ["allow-read"]


def test_permissions_command_rejects_every_malformed_branch(tmp_path):
    """Malformed subcommands fail with one consistent usage message."""
    interaction = Mock(spec=ConsoleInteraction)
    manager = command_manager(PermissionManager(tmp_path), interaction)

    invalid = (
        "unknown",
        "show extra",
        "path list once",
        "sandbox list user workspace",
        "host list workspace",
        "host trusted deny",
        "limit list user",
        "default list user",
        "explain tool invalid resource",
        "default set workspace filesystem.read invalid",
        "default invalid workspace filesystem.read",
        "rule add invalid allow tool '*' '*'",
        "rule add workspace invalid tool '*' '*'",
        "rule invalid workspace id",
        "rule remove invalid id",
        "limit add workspace local-network value",
        "limit invalid workspace read-root workspace",
        "limit set workspace private-network invalid",
        "limit set workspace read-root allow",
        "limit reset workspace invalid",
        "limit set invalid local-network deny",
        "preset unknown",
        "preset show missing extra",
        "preset diff invalid workspace",
        "reset invalid",
        "reset session extra",
        "session reset",
        "workspace reset",
        "user reset",
    )
    for arguments in invalid:
        interaction.report.reset_mock()
        manager.call("permissions", arguments)
        interaction.report.assert_called_once()
        assert "Usage: /permissions" in interaction.report.call_args.args[0].detail


def complete(completer: CompletionManager, text: str):
    """Return all completions produced for text with its cursor at the end."""
    return list(completer.get_completions(Document(text), Mock()))


def test_registered_permissions_grammar_completes_described_policy_domains_and_rules(tmp_path):
    """Permission completion covers commands, limits, selectors, and dynamic rule IDs."""
    permissions = PermissionManager(tmp_path)
    permissions.add_rule(
        PermissionRule(
            id="saved-rule",
            decision=Decision.ALLOW,
            tool="read_text_file",
            action=Action.FILESYSTEM_READ,
            description="Read documentation",
        ),
        scope=PolicyScope.SESSION,
    )
    manager = CommandManager()
    manager.register_provider(PermissionCommands(permissions))
    tool_completions = Mock()
    tool_completions.get_completion_providers.return_value = (
        CompletionProviderRegistration(
            "tools",
            lambda: (CompletionValue("read_text_file", "tool"),),
        ),
    )
    completer = CompletionManager(
        (
            CommandCompletionAdapter(
                lambda: manager.commands,
                providers=(tool_completions,),
            ),
        ),
    )
    assert {item.text for item in complete(completer, "/permissions show ")} == {
        "all",
        "default",
        "effective",
        "managed",
        "session",
        "user",
        "workspace",
    }
    for collection in ("path list", "sandbox list", "host trusted", "rule list"):
        assert {item.text for item in complete(completer, f"/permissions {collection} ")} == {
            "session",
            "user",
            "workspace",
        }
    for collection in ("default list", "limit list"):
        assert {item.text for item in complete(completer, f"/permissions {collection} ")} == {
            "session",
            "workspace",
        }
    assert {item.text for item in complete(completer, "/permissions host list ")} == {"session"}

    commands = complete(completer, "/permissions ")
    assert {item.text for item in commands} == {
        "show",
        "reload",
        "initialize",
        "explain",
        "default",
        "rule",
        "sandbox",
        "path",
        "host",
        "limit",
        "preset",
        "reset",
        "help",
    }
    assert all(item.display_meta_text for item in commands)
    assert {item.text for item in complete(completer, "/permissions reset ")} == {
        "workspace",
        "user",
        "session",
    }
    assert complete(completer, "/permissions initialize workspace ") == []
    assert [item.text for item in complete(completer, "/permissions sandbox ")] == sorted(
        (
            "list",
            "remove",
            "workspace-write",
            *(name.replace("_", "-") for name in sandbox_options()),
        ),
    )
    assert {item.text for item in complete(completer, "/permissions sandbox workspace-write ")} == {
        "on",
        "off",
    }
    assert {item.text for item in complete(completer, "/permissions path ")} == {
        "list",
        "set",
        "remove",
    }
    assert {item.text for item in complete(completer, "/permissions path set workspace ")} == {
        "read",
        "write",
        "write-file",
        "read-only",
        "deny",
    }
    assert {item.text for item in complete(completer, "/permissions host ")} == {
        "list",
        "remove",
        "trusted",
        "trust",
        "untrust",
    }
    assert {item.text for item in complete(completer, "/permissions host trust ")} == {
        "'command here'",
        "session",
        "workspace",
        "user",
    }
    assert [item.text for item in complete(completer, "/permissions host trust user ")] == [
        "'command here'",
    ]
    trusted = permissions.trust_host_command("printf completion")
    assert {item.text for item in complete(completer, "/permissions host untrust ")} == {
        trusted.id,
        "session",
        "workspace",
        "user",
    }
    assert [item.text for item in complete(completer, "/permissions host untrust session ")] == [
        trusted.id,
    ]
    assert [item.text for item in complete(completer, "/permissions rule add session al")] == [
        "allow",
    ]
    assert [
        item.text for item in complete(completer, "/permissions rule add session allow read")
    ] == ["read_text_file"]
    actions = complete(
        completer,
        "/permissions rule add session allow read_text_file filesystem.rep",
    )
    assert [item.text for item in actions] == ["filesystem.replace"]
    assert actions[0].display_meta_text
    process_actions = complete(
        completer,
        "/permissions rule add session allow read_text_file process.exe",
    )
    assert [item.text for item in process_actions] == ["process.execute"]
    assert process_actions[0].display_meta_text == "Execute a process."
    removable = complete(completer, "/permissions rule remove session saved")
    assert [item.text for item in removable] == ["saved-rule"]
    assert removable[0].display_meta_text == "Read documentation"
    permissions.add_rule(PermissionRule(id="persistent-rule", decision=Decision.ASK))
    persistent = complete(completer, "/permissions rule remove workspace persistent")
    assert [item.text for item in persistent] == ["persistent-rule"]
    limits = complete(completer, "/permissions limit set session local-network ")
    assert [item.text for item in limits] == ["allow", "deny"]
    assert all(item.display_meta_text for item in limits)
    classifications = complete(completer, "/permissions limit classify workspace ")
    assert {item.text for item in classifications} == {
        "read-root",
        "write-root",
        "network-origin",
    }
    assert {
        item.text for item in complete(completer, "/permissions limit classify session read-root ")
    } == {
        "hard",
        "approval",
    }
    presets = complete(completer, "/permissions preset ")
    assert {item.text for item in presets} == {"list", "show", "diff", "replace"}
    presets = complete(completer, "/permissions preset replace session w")
    assert [item.text for item in presets] == ["workspace"]
    roots = complete(completer, "/permissions limit remove workspace read-root ")
    assert [item.text for item in roots] == ["app-temp", "workspace"]
    root_tokens = complete(completer, "/permissions limit add workspace read-root ")
    assert [item.text for item in root_tokens] == [
        "app-temp",
        "system-temp",
        "workspace",
    ]
    assert all(item.display_meta_text for item in root_tokens)
    permissions.set_limit("deny_local_networks", True, scope=PolicyScope.SESSION)
    reset_limits = complete(completer, "/permissions limit reset session local")
    assert [item.text for item in reset_limits] == ["local-network"]


def test_permission_initialize_completion_offers_exact_quoted_identity_only_when_idle(tmp_path):
    """Durable initialization completes its exact identity without exposing an active-run action."""
    catalog = tmp_path.parent / f"{tmp_path.name} policy data" / "workspaces.sqlite"
    workspace = WorkspaceRepository(catalog).initialize(Workspace.discover(tmp_path))
    permissions = PermissionManager(
        tmp_path,
        configuration_path=catalog.parent / "workspaces" / workspace.id / "permissions.yaml",
        user_configuration_path=tmp_path.parent / "user permissions.yaml",
        workspace_id=workspace.id,
        namespace_catalog_path=catalog,
        user_namespace_identity=str(catalog.parent),
    )
    manager = CommandManager()
    manager.register_provider(PermissionCommands(permissions))
    completer = CompletionManager((manager.completion_adapter,))

    assert {item.text for item in complete(completer, "/permissions initialize ")} == {
        "workspace",
        "user",
    }
    workspace_identity = complete(completer, "/permissions initialize workspace ")
    assert [item.text for item in workspace_identity] == [workspace.id]
    user_identity = complete(completer, "/permissions initialize user ")
    assert len(user_identity) == 1
    assert shlex.split(user_identity[0].text) == [str(catalog.parent)]
    assert user_identity[0].display_meta_text

    manager.set_capability_provider(
        lambda: frozenset(
            {
                CommandCapability.CONTEXT_READ,
                CommandCapability.CONTEXT_UPDATE,
                CommandCapability.RUN_ACTIVE,
            },
        ),
    )
    assert "initialize" not in {item.text for item in complete(completer, "/permissions ")}
    assert complete(completer, "/permissions initialize user ") == []


@pytest.mark.parametrize("location", ["user", "unknown", "already_blocked"])
def test_reload_latches_unexpected_policy_failures(tmp_path, location):
    """Reload keeps authorization blocked even when the failing artifact is not workspace YAML."""
    from loop.permissions import PermissionConfigurationError

    interaction = Mock(spec=ConsoleInteraction)
    interaction.prompt.return_value = "continue"
    user_path = tmp_path / "user.yaml"
    permissions = PermissionManager(tmp_path, user_configuration_path=user_path)
    if location == "already_blocked":
        permissions.suspend_policy("user", "untrusted policy")
    path = user_path if location == "user" else tmp_path / "unknown-policy"
    permissions.reload = Mock(side_effect=PermissionConfigurationError(path, "invalid"))
    manager = command_manager(permissions, interaction)
    manager.call("permissions", "reload")
    assert "blocked" in interaction.warning.call_args.args[0]
    assert permissions._namespace_recovery_decision().decision is Decision.DENY


def test_reload_reports_invalid_command_failure(tmp_path):
    """Unexpected input errors from reload use the standard command diagnostic."""
    interaction = Mock(spec=ConsoleInteraction)
    permissions = PermissionManager(tmp_path)
    permissions.reload = Mock(side_effect=ValueError("invalid reload"))
    command_manager(permissions, interaction).call("permissions", "reload")
    assert "invalid reload" in interaction.report.call_args.args[0].detail
