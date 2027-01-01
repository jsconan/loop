# Authorization and policy

[Wiki](README.md) · [Scope](scope.md) · [Files](files.md) · [Network](network.md) · [Privacy](privacy.md)

## Contract

Authorize typed effects at the boundary that performs them. The decision sequence below covers agent calls. [Direct user calls](commands.md#direct-tools) have separate authority. A plan includes prerequisite reads and newly discovered targets. A remembered decision cannot override a current hard limit. Inspect the reason and source independently of the final result.

1. Refuse an unavailable mandatory policy, stale durable namespace or interrupted reset. Evaluate fixed boundaries for each operation. A managed denial wins. A managed fresh-human requirement becomes a denial under YOLO and otherwise still cannot overcome a user denial.
2. Collect matching user, workspace and session rules together. Prefer deny, exact typed allow, ask, then non-exact allow. A rule cannot combine a target and resource glob. For HTTP, a generic actionless allow with absent or universal resource and no target becomes ask. Without a rule use the session action default, then the workspace default, then deny.
3. For the batch choose deny over ask over allow. An empty plan in a ready namespace needs no authority. Retain the determining sources. Additional mandatory review at the operation boundary still applies.
4. Bind review to the actual request. Recheck policy before granting access. Refuse an expired or superseded prompt response. A changed target needs its own review. A decision to remember access, its successful publication and the outcome of the current operation are separate facts. Log the outcome without granting future authority from the transcript.

## Acceptance

| Scenario | Required observation | Enforcement | Checks |
| --- | --- | --- | --- |
| `permissions.precedence` | Combine a wildcard allow, exact allow, explicit ask and denial. Denial wins. A remaining exact allow cannot bypass a fixed boundary. | [permissions manager](../../src/loop/permissions/manager.py), [permissions models](../../src/loop/permissions/models.py) | [unit · permissions manager](../../tests/unit/permissions/test_manager.py "test_workspace_deny_overrides_a_matching_user_approval"), [unit · permissions models](../../tests/unit/permissions/test_models.py) |
| `permissions.mandatory` | Require managed human review with YOLO active. Deny. If the protected expectation cannot be verified, block admission. | [managed](../../src/loop/permissions/managed.py), [permissions manager](../../src/loop/permissions/manager.py) | [unit · permissions manager](../../tests/unit/permissions/test_manager.py "test_managed_fresh_human_rule_never_uses_yolo_or_remembered_approval"), [unit · managed](../../tests/unit/permissions/test_managed.py), [integration · managed policy](../../tests/integration/permissions/test_managed_policy.py) |
| `permissions.stale` | Race two saves and a pending approval. Refuse a stale write from a different manager. Preserve the newer policy. | [permissions manager](../../src/loop/permissions/manager.py) | [unit · permissions manager](../../tests/unit/permissions/test_manager.py "test_stale_async_user_approval_cannot_overwrite_another_manager"), [integration · policy concurrency](../../tests/integration/permissions/test_policy_concurrency.py) |
| `permissions.settlement` | Cancel a final authorization check after publishing the approval. Deny this call, preserve the saved rule and report its ID. | [permissions manager](../../src/loop/permissions/manager.py) | [unit · permissions manager](../../tests/unit/permissions/test_manager.py "test_async_remembered_approval_cancels_after_publication_while_policy_is_locked") |
| `permissions.preset` | Preview unsupervised, decline, then replace in one scope. Preserve limits and unrelated scopes. | [permissions commands](../../src/loop/permissions/commands.py), [permissions manager](../../src/loop/permissions/manager.py), [sandbox catalog](../../src/loop/sandbox_catalog.py), [locked.yaml](../../src/loop/permissions/presets/locked.yaml), [observe.yaml](../../src/loop/permissions/presets/observe.yaml), [supervised.yaml](../../src/loop/permissions/presets/supervised.yaml), [unsupervised.yaml](../../src/loop/permissions/presets/unsupervised.yaml), [workspace.yaml](../../src/loop/permissions/presets/workspace.yaml) | [unit · permissions commands](../../tests/unit/permissions/test_commands.py "test_permissions_preset_commands_preview_and_confirm_scoped_policy_replacement"), [unit · sandbox catalog](../../tests/unit/test_sandbox_catalog.py) |
| `permissions.creation` | With a broad allow, create an ordinary file without asking. Deny creation of `.agentignore` at the workspace root. At `src/.agentignore` require one-time authorization and refuse a remembered grant instead. | [file checks](../../src/loop/permissions/manager.py), [ignore names](../../src/loop/constants.py) | [unit · one-time consent](../../tests/unit/permissions/test_manager.py "test_user_data_and_instruction_changes_require_fresh_one_time_approval") |
| `permissions.observe` | Review an agent’s file replacement under an allow rule and refuse protected reads across direct and native paths. | [protection](../../src/loop/permissions/protection.py), [permissions manager](../../src/loop/permissions/manager.py), [file tools](../../src/loop/tools/files.py) | [unit · file tools](../../tests/unit/tools/test_files.py "test_direct_tools_refuse_incomplete_or_protected_hardlinks"), [unit · permissions manager](../../tests/unit/permissions/test_manager.py), [integration · direct file boundaries](../../tests/integration/permissions/test_direct_file_boundaries.py) |
| `permissions.bootstrap` | Restore a marked earlier policy before public dispatch. Require exact identity for provisioning without a prompt. Reject excessive YAML nesting. | [permissions manager](../../src/loop/permissions/manager.py), [permissions models](../../src/loop/permissions/models.py), [yaml](../../src/loop/utils/yaml.py), [repository](../../src/loop/workspace/repository.py) | [integration · policy provisioning](../../tests/integration/permissions/test_policy_provisioning.py "test_headless_policy_provisioning_requires_exact_identity"), [integration · policy bootstrap](../../tests/integration/permissions/test_policy_bootstrap.py), [unit · yaml](../../tests/unit/utils/test_yaml.py) |
| `permissions.audit` | Append a private decision, export only the requested time window and reject a destination aliasing the audit database. Reimport a legacy record once. | [audit](../../src/loop/permissions/audit.py) | [unit · audit](../../tests/unit/permissions/test_audit.py "test_audit_appends_private_records_and_exports_filtered_jsonl") |

## Implementation and limits

Policy files and advisory locks assume a trusted containing directory. They protect cooperating writers. Host processes with the same account can bypass advisory locking. A direct host run is outside native confinement. The administrator layer is separately protected. [Model disclosure](privacy.md) has a different boundary from file permissions.

Loop checks agent tool requests against the applicable policies before they run. It validates the tool's arguments, plans the effects it can identify, then applies one decision to the complete plan. If a tool discovers another effect while it runs, Loop checks that effect before allowing it.

The default **supervised** policy allows scoped file reads and asks before most changes, network requests, and session changes. Shell commands run inside a restricted workspace sandbox and default to `process.execute: ask`. Users can approve the reviewed command once or remember it for the session, workspace or user when policy permits. Resource permissions and hard denials still apply. When no interactive user is available, a request that needs approval is denied unless a trusted user enabled YOLO mode and the operation is eligible for automatic approval. [Prepared command access](scope.md#approval-identity), [explicit host asks](scope.md#direct-host-authorization) and [live destination asks](network.md#http-mediation) have stricter conditions.

## Inspect a decision

Inspect the effective result alongside its policy sources.

```text
/permissions show
/permissions help
/permissions show effective
/permissions show default
/permissions show all
/permissions explain run_command process.execute "git status"
```

| View | Displays |
| --- | --- |
| `/permissions` or `/permissions show` | Full applied policy with the source of each layer and the scope of its values. |
| `/permissions show effective` | Applied policy, including active boundaries, rule matches, and approval settings. |
| `/permissions show default` | Built-in decisions, limits, and sandbox defaults before overrides. |
| `/permissions show managed` | Protected administrator policy as defined and its current availability. |
| `/permissions show user` | Defined user rules, sandbox paths, and remembered approvals. |
| `/permissions show workspace` | Defined workspace decisions, limits, sandbox settings, rules, and approvals. |
| `/permissions show session` | Defined overrides and approvals in this workspace runtime. |
| `/permissions show all` | Show default, managed, user, workspace and session definitions in that order. |

Workspace files store complete values. Provenance labels workspace values that match the built-in baseline as `default` and attributes explicit session overrides to `session`, including equal values. Rule and approval rows list the scope of the record. Durable views include the policy file and its namespace identity when enrolled.

The effective view includes managed network and path denials. In YOLO mode, it shows managed fresh-human rules as `deny`. Loop applies path rules and remembered approvals when the request matches and clears the applicable boundaries. Use `explain` to see the decision and determining source for a particular operation. A decision can be `allow`, `ask`, or `deny`. A process explanation evaluates the shell command at the workspace root using the named tool's execution boundary.

| Read command | Available scopes |
| --- | --- |
| `/permissions default list`, `/permissions limit list` | Workspace, session |
| `/permissions rule list`, `/permissions path list`, `/permissions sandbox list`, `/permissions host trusted` | Workspace, user, session |
| `/permissions host list` | Session |

During a run, `/permissions sandbox` and `/permissions host` remain available. Each defaults to `list`. The first shows sandbox approvals across supported scopes. The second shows session host approvals. Use `/permissions host trusted` for trusted host grants.

Append the scope as the final argument, such as `/permissions path list user`. An unscoped listing includes every scope it supports. The unscoped path listing also includes system and installed runtime paths.

| Action | Applies to |
| --- | --- |
| `filesystem.list`, `filesystem.read` | Listing and reading files. |
| `filesystem.create`, `filesystem.replace`, `filesystem.delete` | Creating, changing, and deleting files. |
| `network.request` | Outbound HTTP requests and exact mediated HTTP(S) origins. Default `ask`. |
| `network.local` | Attempt-local communication. Default `allow`. macOS additionally requires `local_ipc: true` or ingress. |
| `network.broad` | General networking, including host and LAN reach. Default `ask`, subject to hard destination ceilings. |
| `network.ingress` | Publishing one attempt service at an exact `tcp://127.0.0.1:<port>`. Default `ask`. |
| `filesystem.execute` | Native executable access. Readable interpreter source is not a code-trust boundary. |
| `process.execute` | Running a process. Sandbox file capabilities and direct-host consent are separate. |
| `session.mutate` | Changing agent session state. |

## Change defaults and rules

Defaults apply when no rule matches. Match tool and resource patterns case-sensitively over the entire string. `*` spans any characters including `/`, `?` matches one character and bracket classes match one member. `tool_exact` selects literal tool matching. A specified action must match exactly. For example, restrict deletion in a workspace as follows.

```text
/permissions default set workspace filesystem.delete deny
/permissions rule add workspace deny delete_path filesystem.delete "/project/build/*"
/permissions rule list workspace
/permissions rule remove workspace <rule-id>
```

Use `ask` to require approval, `deny` to reject without prompting, and `allow` to run matching operations without a prompt. Deny rules take priority. An exact-target allow can take priority over an `ask` rule. Among glob rules, `ask` takes priority over `allow`. Creating a rule with a wildcard tool, action, or resource prompts for confirmation because it may match more operations than you intend.

Defaults and general rules use the workspace or session scope. Exact command-origin rules also support the user scope.

| Scope | Where it applies |
| --- | --- |
| `workspace` | Saved for this workspace. |
| `session` | In memory until removed, reset or lost on [workspace teardown](workspace.md#location-controls). |
| `user` | Applies across workspaces for supported user rules, sandbox paths and command approvals. |

To preapprove a trusted command destination, run `/permissions rule add workspace allow run_command network.request origin=https://packages.example.org`. Use `user` to apply the rule across that user's Loop workspaces, or `session` for the current workspace runtime. The exact origin uses a scheme, hostname and optional non-default port. Check the effective decision with `/permissions explain run_command network.request origin=https://packages.example.org`.

Find remembered rules with `/permissions rule list` and revoke them with `/permissions rule remove <scope> <rule-id>`. Choose each host you trust to receive command traffic, including any separate artifact host for your registry. These rules authorize mediated command destinations within the selected scope and remain subject to hard and managed policy.

## Policy storage and recovery

When a user or workspace permission policy cannot be validated at startup, Loop reports the affected artifact and reason and offers reload after repair, temporary built-in defaults, an archived reset to defaults, or exit. Temporary defaults leave the selected file intact. A later explicit permission edit/save archives its original bytes and replaces it with the current policy. Changed files require another reload before replacement. Other valid policy layers, administrator restrictions and built-in hard denials remain enforced.

If a live reload fails, repair and retry it or restart Loop to open startup recovery. Administrator policy requires repair by its owner and cannot be bypassed with user defaults. Invalid built-in presets can be excluded for the current startup only after explicit confirmation.

Use `/permissions default reset <scope> <action>` to reset a decision. A workspace reset restores the supervised default. A session reset removes the temporary override so the workspace value applies. Use `/permissions reset` or `/permissions reset session` to clear every session override. The explicit `/permissions reset workspace` and `/permissions reset user` commands archive and replace the complete selected policy with built-in defaults. The user reset removes user-wide remembered approvals and trusted host grants.

To edit the workspace YAML file directly, run `/permissions reload`. Loop validates it and keeps session overrides active. Existing permission files must contain a non-empty YAML mapping. An empty document, an empty mapping, or a scalar is rejected because it may be a truncated policy. The main application recreates a missing workspace policy on reload with defaults and notice. A standalone library manager without automatic initialization retains its active policy.

A complete reset leaves a `<policy-file>.reset-pending` marker until publication completes. If that marker remains, normal file-based loading requires recovery. Inspect the policy and its archives, then repair/reload or explicitly select temporary defaults or an archived reset. Saving selected recovery defaults archives the marker as well and clears it only after policy publication. Policy saves and resets do not explicitly synchronize file contents or directory entries to durable storage, so recovery after a power loss is not guaranteed.

For standalone managers without automatic initialization, an unavailable user-wide policy retains active deny and ask rules and discards remembered user-wide approvals until recovery.

### Versions and migration

Permission YAML uses version 1.2 by default. An explicit YAML version directive determines the interpretation of that document. Without a directive, numeric values use YAML 1.2 semantics, including decimal numbers with leading zeros. Reject duplicate keys, including duplicates inside a merged mapping. Excessive nesting is a parse failure when recursive processing exhausts the runtime limit. There is no fixed policy depth threshold.

Workspace and user permission policies use integer schema version 10. Loop backs up and migrates valid versions 1 through 9 before use. Durable policy files carry a generation linked to the independent workspace registry. Loop creates missing workspace and user policies with built-in defaults, including when a previously initialized file has been deleted, and reports the creation. Existing backups remain available for restoration. A newly discovered workspace needs no permission setup.

A valid older policy without a generation migrates conservatively, retains its explicit limits and rules, and archives its original bytes before publication. A missing local-network limit becomes a hard deny. A complete, registry-marked version 1 policy is likewise archived and published with the current version before admission. If its workspace policy lacks `deny_local_networks`, migration sets it to `true` because the missing key could also be a truncated hard deny, so a trusted user must run `/permissions limit set workspace local-network allow` to enable it afterward.

An older user policy gains an empty host-grant collection. Migration removes the obsolete `allow_host_processes` field without transferring either value to the trusted application setting. Older host grants retain their inactive version-one approval semantics until the user renews them. Existing values, rules, and generation are preserved. The newly explicit `filesystem.execute` capability defaults to allow, retaining existing native execution behavior.

Saved process asks and denies remain unchanged. Ambiguous older defaults retain ask. `process.execute` defaults to `ask`. Existing explicit `allow` choices remain saved. `/permissions default set workspace process.execute ask` restores command approval for those policies. Versions 1 and 2 gain the previously absent empty `hard_denied_paths` collection while retaining their other limits. Conflicting migration backups, incomplete or malformed policy content, and copied or mismatched generations open startup recovery before model work.

Select temporary defaults to continue without modifying the file, an archived reset to replace it, or repair and reload it. A damaged independent registry requires repair of the workspace identity before policy admission. The trusted `/permissions initialize <workspace|user> <identity>` command and headless `loop --initialize-policy <workspace|user> <identity>` remain available for explicit recovery when no policy or backup data exists. They refuse conflicting state and must run outside a sandbox.

If the entire same-user policy store and its independent registry are lost, Loop cannot distinguish that loss from a new installation and starts from built-in defaults. Restore a trusted backup to retain previous rules. In-memory library policies have only the lifetime of their manager and do not provide durable migration protection.

The recovery initialization commands are `/permissions initialize workspace <workspace-identity>` and `/permissions initialize user <user-identity>`. Copy the exact identity from `/permissions show workspace` or `/permissions show user`. Quote an identity containing spaces. Completion offers the configured identity while Loop is idle. Initialization refuses an existing policy, backup, or incomplete reset. Ordinary first use does not require these commands.

### Policy shape

This YAML is the supervised workspace value before binding to a durable namespace. A saved file also has an independent registry generation and a revision comment. Never copy a generation between workspaces.

```yaml
version: 10
defaults:
  filesystem.list: allow
  filesystem.read: allow
  filesystem.execute: allow
  filesystem.create: ask
  filesystem.replace: ask
  filesystem.delete: ask
  network.request: ask
  network.local: allow
  network.broad: ask
  network.ingress: ask
  process.execute: ask
  session.mutate: ask
limits:
  hard_denied_paths: []
  readable_roots: [workspace, app-temp]
  writable_roots: [workspace, app-temp]
  network_origins: ["*"]
  deny_private_networks: true
  deny_local_networks: false
limit_classifications:
  readable_roots: approval
  writable_roots: approval
  network_origins: approval
  sources: {readable_roots: builtin, writable_roots: builtin, network_origins: builtin}
namespace_generation: null
rules: []
sandboxed_command_rules: []
sandbox_paths: {}
workspace_command_writes: false
backend_options: []
command_backend_options: {}
backend_option_revisions: {}
```

The user policy keeps only `version`, `namespace_generation`, `rules`, `sandboxed_command_rules` and `sandbox_paths` from this shape, adding `trusted_host_command_rules` (initially empty). Scope defaults and limits belong to the workspace. Each general rule has a unique `id`, `decision`, optional `description`, `tool` pattern (default `*`), `tool_exact` flag (default false), optional `action` and at most one of `resource` or typed `target`. An installed preset can add `source` provenance. Example of one element of `rules` for an exact tool name follows.

```yaml
- id: forbid-deletion
  decision: deny
  tool: delete_path
  tool_exact: true
  action: filesystem.delete
```

### Matching targets

A resource pattern and an exact target compare different values. Only the typed target can make an allow rule an exact allow. Every target has a `kind` discriminator. Use the following identities when matching policy or remembering an ordinary approval.

| Kind | Resource string | Exact match |
| --- | --- | --- |
| `file` | Canonical path | `path` alone. Recheck the [planned file state](files.md) independently at the operation. |
| `process` | Arguments joined with single spaces | The complete `argv` array, canonical `cwd` and `boundary` (`host` or `sandboxed`). For shell policy use `["/bin/sh", "-c", source]`. A joined string loses argument boundaries. |
| `session` | State identifier | `identifier` |
| `network` | [Full normalized URL](network.md#web-text-and-downloads) | `url`, `origin`, `method` and `sends_body`. Resolved addresses belong to the connection. |
| `network_origin` | Normalized command origin | `origin` |
| `network_access` | `network:local` or `network:broad` | `scope` matching the action suffix |
| `network_ingress` | `tcp://127.0.0.1:<port>` | Integer `port` from 1 to 65,535 |

For example, add this element to the workspace `rules` list for an ordinary accessible file. With a matching session `ask` rule and no stronger restriction, the exact allow wins. Changing `target` to `resource: /w/a` leaves the ask in force. An explicit denial wins in either case.

```yaml
- id: read-one
  decision: allow
  tool: read_text_file
  tool_exact: true
  action: filesystem.read
  target: {kind: file, path: /w/a}
```

Report all determining rules in the winning tier in user, workspace and session order, retaining list order within each scope. Use `rule:<scope>:<id>` or, for a default, `default:<scope>:<action>`. Evaluate each operation separately. A rule for `read_text_file` does not cover the inspection performed by `edit_text_file`.

For a single ordinary policy decision the current default reason is `The <action> default is <decision>.` and an explicit rule gives `Matched explicit <decision> policy rule(s).` For example, an unmodified workspace default gives `The network.request default is ask.` Boundary decisions have their own reasons. An empty plan allows with source `no_authority` and reason `The tool plan requires no authority.` For multiple operations select deny before ask before allow. Concatenate only the winning operations’ sources in plan order, retaining duplicates. Report `<winning count> of <total> planned operation(s) require <decision>.` Keep this [policy explanation](sessions.md#permission-event) separate from the effective outcome after review.

Remember an ordinary batch as one exact allow per distinct tool, action and target in the chosen scope. Avoid duplicate allows. A redirected request displayed by origin uses the rule-only kind `network_request_fingerprint`. Store the origin and a lowercase SHA-256 `digest` of the UTF-8 bytes of Python’s default JSON encoding of `[url, origin, method, sends_body]`. A rule for an origin cannot replace an exact web request.

For the separate command records, match the [reviewed sandbox authority](scope.md#approval-identity) or the [host grant](scope.md#direct-host-authorization). A generic rule for a process cannot replace a required host grant.

### Concurrent policy edits

Policy saves refuse pre-existing staging entries that are links or special files. Cooperating Loop managers use an advisory lock and reject writes and resets when the policy bytes have changed since that manager loaded them. Reload before retrying. A busy lock also refuses the update, and a reset refuses an existing archive name rather than overwriting it. Each Loop save prefixes the YAML with `# app-revision: `, a fresh UUIDv4 as 32 lowercase hexadecimal characters without separators, and LF. Compare the entire file byte sequence, including the comment. Two saves restoring earlier values still change the bytes. A manual edit restoring identical bytes can escape that comparison.

Direct editors do not take the lock, so finish editing before saving through Loop and reload afterward. A running manager with a durable namespace rechecks the registry identity, generation, and both policy files before each admission. A changed namespace denies further requests until reload or recovery. A manager without a durable namespace continues using its loaded policy until reload, except that a pending reset marker denies admission until trusted recovery and reload.

When a prompt returns, ordinary authorization re-evaluates the requested operations for a new denial. An asynchronous save can rebuild a stale candidate against a newer revision in the same manager. A cancelled stale candidate stops without retry. A write already in progress settles before cancellation propagates and can persist an allow. A subsequent denial or cancellation of the final check can prevent this call while leaving that grant installed. Inspect the recorded rule IDs before assuming a grant was withdrawn. [Sandbox approvals](scope.md#approval-identity) require the reviewed revision to remain current.

Distinguish a cancelled prompt from a decision already made. Cancellation can escape a pending prompt before there is an outcome to record. Once asynchronous ordinary authorization produces an outcome, attempt the independent workspace audit first, then deliver the [recordable result](sessions.md#event-dictionary) to the supplied or default recorder, even with cancellation pending from settlement. A session recorder can lose cancellation races before persistence admission. Caller cancellation alone waits for an admitted write, while independent worker cancellation at shutdown can leave persistence uncertain. Propagate pending cancellation after these attempts. The policy save, audit, session event and [callable entry](tools.md#before-callable-entry) are distinct steps.

The policy and lock directory must be trusted because these locks do not prevent host processes with the same user identity from replacing files or ignoring the lock. On systems without no-follow file opening, any existing staging entry prevents a save.

## Optional administrator policy

An administrator can install an additional restrictive policy in a fixed system directory at `/etc/loop` on Linux or `/Library/Loop` on macOS. The independent protected expectation is `/etc/loop.managed.expect.json` on Linux or `/Library/loop.managed.expect.json` on macOS. The policy file is `managed-policy.json` inside the respective Loop directory. Loop never selects these locations from workspace, user, or environment configuration. Only simultaneous absence of the expectation and policy directory under verified protected ancestry means managed enforcement is unavailable.

Once either exists, a missing or invalid counterpart denies policy admission until repaired and reloaded. Removing the policy directory cannot turn an expected installation into an unmanaged one. The directory, its ancestors, and both files must be real paths owned by root, without group or other write access, extended ACLs, or unsafe links. Policy files must have one hard link and be at most 64 KiB. A sandboxed command cannot request access to either protected path or a write scope containing it.

On Linux, search-only traversal needs access to the held descriptor through `/proc/self/fd` for ACL inspection. If that check is unavailable, admission requires recovery rather than assuming the installation is absent.

The protected expectation records the administrator-selected identity and minimum acceptable revision. For example, `loop.managed.expect.json` can contain `{"version":1,"identity":"0123456789abcdef0123456789abcdef","minimum_revision":1}`. The following `managed-policy.json` satisfies that expectation.

```json
{
  "version": 1,
  "identity": "0123456789abcdef0123456789abcdef",
  "revision": 1,
  "require_sandbox": true,
  "forbid_host": true,
  "deny_local_networks": true,
  "forbidden_backend_options": ["account_lookup", "process_pools"],
  "forbid_yolo": true,
  "rules": [
    {"id": "no-network", "decision": "deny", "action": "network.request"},
    {"id": "review-deletion", "decision": "ask", "action": "filesystem.delete"}
  ]
}
```

Managed rules use the same typed tool, action, resource, and exact-target match fields as user rules, but accept only `deny` and `ask`. Every rule needs a distinct stable ID of 1–64 ASCII letters, digits, dots, underscores, or hyphens. A managed `ask` requires a fresh one-time human decision for each matching request. For the special case of a human initiating an exact file read directly, see [direct tools](commands.md#direct-tools). Saved approvals, automatic approval, and YOLO cannot satisfy it. Under YOLO, that request is denied without a prompt. `require_sandbox` and `forbid_host` each prohibit host process execution.

For each operation keep every matching managed deny in file order as `managed:deny:<id>`. Only if none match, collect all matching managed asks as `managed:human:<id>`. The latter label survives conversion to denial under YOLO. A managed denial takes priority over ordinary sources. With YOLO off, an ordinary denial takes priority over a managed ask.

`deny_local_networks` disables sandbox-attempt IP loopback on qualified Linux and attempt-local Unix sockets on qualified macOS. `forbid_yolo` blocks no-prompt activation and overrides saved and session settings. A changed or invalid managed source also suspends automatic approval until trusted reload. A later policy relaxation requires an explicit activation in the running process. A previously saved user setting remains saved and may activate on restart if policy permits it.

Sandbox commands still need their normal native enforcement. User rules, limits, grants, and YOLO cannot override managed denies or host restrictions. A matching user deny remains a deny.

An administrator should publish files with root ownership and restrictive modes using protected staging and atomic replacement, update the expectation revision floor when advancing policy, and increase the policy revision whenever the policy bytes change. Loop binds the loaded file identities and content digests. A replacement, disappearance, unsafe path, malformed content, or stale identity or revision blocks subsequent admissions. `/permissions show managed` reports unavailable, active identity and revision, or recovery required.

After a trusted repair or update, run `/permissions reload` to bind the new revision. A changed policy for the same identity must have a higher revision. Removing an installed managed source during the same Loop process remains a recovery error. A root administrator can remove both protected entries and restart Loop to return to unmanaged operation.

The protected files resist modification by an ordinary same-user host process, but a root-owned file alone does not protect Loop's same-user process or force that process to be used. Managed decisions are authoritative only in a trusted, correctly installed Loop enforcement path. This feature does not claim resistance to an administrator, a compromised OS, or unrestricted same-user code that modifies or replaces the enforcing Loop process. The system policy contains restrictions only. It is not a substitute for native sandbox enforcement.

## Boundaries

In a file approval prompt, Loop identifies the workspace root explicitly and shows paths beneath it relative to that root. An external target keeps its full path.

Limits restrict what a policy can reach. Rules cannot bypass them. By default, direct file tools can read and request writes inside the workspace and the active conversation's private working directory (`app-temp`), addressed as `$TMPDIR/...` by file tools and through the inherited `TMPDIR` environment variable by commands. `$WORKSPACE_ROOT/...` addresses the workspace in file tools, and commands inherit `WORKSPACE_ROOT` for the same directory. Fresh scratch generations allow ordinary data names.

Existing restricted generations preserve private-name restrictions until explicitly discarded. Workspace controls, host-private data, and other sessions remain outside this exception. Native application-state protection excludes only the bound agent-data scratch subtree, including when it lives beneath the platform application-data directory. Explicit hard-denied paths still apply inside scratch. The installed Linux receiver must support this separation or commands require `/sandbox refresh`.

Saved-session files persist across restarts. When available, Linux `/tmp` refers to a separate subtree of session scratch, not the whole working directory. Namespace parents and ownership locks remain outside command authority. Native metadata traversal does not permit private ancestor listings. Direct-host execution is disabled by default and has a separate trusted gate and authorization boundary. Private or local network addresses remain blocked for restricted operations.

Apply hard boundaries before asking for approval. File tools cannot mutate the workspace root’s `.gitignore` or `.agentignore`, even with an allow rule. The root’s `.git` and `.loop` trees are protected for reads as well. Check the [separate native write rules](scope.md#ordinary-command-writes) for commands.

An allow rule can cover ordinary file creation. Agent calls to file tools require a fresh one-time decision for **every otherwise permitted replacement and deletion**, including ordinary files. Creating an instruction file, skill or nested ignore file such as `src/.gitignore` also requires a fresh decision. YOLO can supply an eligible one-time decision. Denials still apply, and a managed rule requiring fresh human approval blocks the request under YOLO. [Direct user calls](commands.md#direct-tools) skip the agent dialogue and retain file boundary checks.

File tools cannot delete the active working-root directory or a containing tree, even with an allow rule or prior approval. They can delete ordinary descendants and remove symbolic links without deleting their targets. Replacing the working root requires the session manager's explicit retirement operation.

### Private names and aliases

Native commands and direct file tools deny reads and mutations of private host data and environment-value names such as `.env`, `.env.local`, and `.env.production`. A final `.example`, `.sample`, or `.template` suffix makes an `.env.*` component an ordinary template, including a directory with ordinary descendants. A protected child such as `.env.local` remains private. Trusted policy can still designate the template itself private. Ignoring a file with `.gitignore` or `.agentignore` affects discovery, not its secrecy classification. Ordinary data in private session scratch remains accessible. Workspace control files retain their mutation guards, and direct tools also deny reading workspace `.git` data.

An agent that knows the name of an ordinary ignored file can still read it explicitly when policy permits. Its contents can enter the next request to a remote model even with command networking disabled. Use a hard private designation for data that must stay inaccessible to the agent. [Credential filtering and provider retention](privacy.md#provider-privacy-and-retention) do not guarantee that ignored content stays local.

On macOS, the built-in private-name rules return `ENOENT` for metadata lookups, so file walks can skip protected entries. Directory enumeration may still show their names. Content, execution and mutation denials still apply, and a trusted hard path designation takes precedence.

Trusted workspace policy may set `limits.hard_denied_paths` to a list of exact, normalized absolute file or directory paths. Administrator policy has a top-level `hard_denied_paths` list. Each list accepts at most 256 entries, including names that do not yet exist. Relative paths, parent traversal, glob syntax, backslashes, NULs and line breaks are rejected. Directory designations cover descendants. Edit the trusted policy source and reload it through `/permissions reload`.

Ordinary allow rules, remembered approval and YOLO cannot remove a hard designation. Removing one trusted template designation changes only that designation and does not disable built-in environment-value denials. Cached file continuations retain private source provenance and recheck current policy, including after session restoration. Older nonreloadable artifacts without provenance require a new source read. Policy changes cannot retract bytes already returned.

Directory search and listing apply child restrictions before traversal or reading discovery metadata. A child that requires separate review is skipped during enumeration and can be requested directly.

Direct tools open selected files through no-follow descriptors and bind device, inode, change timestamp and link count before returning content. Mutations bind parent descriptors and approved entry identities. Multiply linked host files require complete, stable alias accounting within the effective directory roots, with every alias outside hard protection. Missing, protected or changing aliases are refused even after ordinary approval. Mutation previews bind that verdict to the selected inode, change timestamp and link count. Atomic replacement changes only the selected name, preserving the other links. Native commands separately enforce the shared hard classification through their operating-system boundary.

## Native hard paths

Native admission binds the trusted hard-path snapshot and approving policy revision. A bounded no-follow census covers all admitted data roots, deduplicates overlapping roots, and compares every regular inode's link count with its observed names. Directory checkpoints and scoped repairs stay in memory up to the in-memory limit. Larger views use an attempt-private temporary index. A repair rereads affected directories, retains child subtrees with matching authority, and traverses new or replaced children.

For an unambiguous rename within one parent, it can reuse an ordinary subtree after checking the new spelling against path policy and rechecking descendants through an open directory handle. It rechecks the known names and affected parents of shared inodes in the current view. Changes that invalidate the native policy classification, bound scratch, or metadata-only peer evidence still require a fresh census under the original preparation deadline.

An alias to protected data, a protected symlink, changed bound authority or a view that cannot be verified before the deadline refuses the grant before command effects. On Linux, an incomplete alias set can be admitted only when every observed name is inside an exact trusted denied-directory mask. A request that requires a working directory, scratch, executable, read alias or read or write root inside a masked directory is refused. Any visible name in an incomplete alias set also refuses admission.

Linux keeps hardlinks writable inside private session data once it verifies that every name is inside that same bound scratch root and outside hard-denied paths. A scratch link with missing peers or a peer outside that root refuses admission. This private scratch grant requires the checkout and separately approved data roots to be disjoint from scratch. A hard designation inside an authenticated system-runtime baseline refuses the encompassing baseline when its aliases cannot be accounted for.

On macOS, Loop verifies the admitted roots together in one in-process census. The closing check can batch Darwin metadata while preserving path identity and hardlink verification. Ordinary topology changes can be repaired within the same census, followed by a membership check of the repaired view and its retained subtrees. Changes that introduce aliases or affect path policy require fresh classification. On Linux, permission discovery can reuse a previous need for external peer metadata only while the data directory identities and change times still match. If approved account and private temporary sources do not account for every name, a compatible receiver can search approved directories on the same filesystem for matching inode metadata. The receiver uses its existing preparation deadline, skips private and denied paths, and revalidates the full group. Only the original data roots and verified visible names enter the payload namespace.

The receiving sandbox still verifies the full alias set. On macOS, existing aliases that span writable and read-only scopes refuse admission, and new links require source write authority. Native rules keep future protected names and protected ancestor relocation denied. Updating the installed Linux receiver requires `/sandbox refresh`.

The live checkout is shared with ordinary editors and separately authorized writers. Approved paths are not a transactional or immutable inode view because another writer can publish bytes or aliases after admission. Loop does not promise independent inode isolation between overlapping grants. Existing hard-resource rules and admission checks still apply. This limit does not authorize bypassing them.

### Native writers and revocation

On Linux with a local FUSE device and a running kernel configuration that advertises passthrough, a workspace write can create a top-level generated directory declared by a literal directory-only rule in the workspace's `.agentignore`. Loop gives the new directory separate backing storage during the command, so installed data can use instruction-shaped names. A file with the same spelling remains an ordinary workspace file. When scratch and the checkout are on different filesystems, Loop stages on the checkout filesystem under its protected, owner-only `.loop` directory.

If this backing cannot be established or the checkout contains descendant mounts, ordinary protected workspace execution remains available and automatic output isolation is unavailable. Existing directories and ordinary source retain live writes and protected-path guards. A verified shared inode stays read-only through the projected view while its approved checkout name can be removed or atomically replaced. Unprojected paths retain native read-only mounts.

After descendant cleanup, Loop publishes each new output only if the route was authorized at launch, remains authorized by the current declaration, and has no competing destination. On hosts with private Linux user runtime storage, writable workspace views share the physical identities of newly published directories. Earlier writers can continue regardless of the ignore declarations they started with, and moving a published directory or its subdirectories outside that root remains blocked.

Only valid declarations authorize generated writes. When a concurrent writer can reach a destination through an unguarded scope, or mount aliases make that scope ambiguous, Loop refuses publication and preserves the existing checkout entries. Kernels without the qualified FUSE capability retain the ordinary native workspace policy.

A tightened hard policy cancels active native attempts owned by the current Loop manager and rejects stale admissions, including a change during final admission callbacks. Cancellation requests cleanup and preserves the backend's cleanup result. It does not retroactively restrict an existing process or descriptor, and macOS cannot generally prove detached-child retirement. Concurrent commands intentionally share checkout content. In particular, a writer approved to read a source and write the checkout can publish those bytes there. Independently launched host programs remain outside this boundary.

### Limits and network scope

These commands change specific limits independently.

```text
/permissions limit add workspace read-root system-temp
/permissions limit add workspace network-origin https://my-host.local
/permissions limit set workspace private-network allow
/permissions limit set session local-network deny
/permissions limit classify workspace read-root approval
/permissions limit list
```

The supported roots include `workspace`, `app-temp`, and `system-temp`. Add `system-temp` only when Loop needs to read across applications' temporary files. `/permissions limit list` shows each effective filesystem and network-origin limit's value, hard or approval-controlled classification, scope, and source. Built-in read-root limits, including unchanged legacy copies of those defaults, permit an explicitly approved sandbox request for an enforceable external root.

Each collection in `limit_classifications` is `hard` or `approval`. Its `sources` map must cover exactly `readable_roots`, `writable_roots` and `network_origins`, with values `builtin`, `legacy`, `user` or `session`. Load a saved workspace policy lacking classifications with all three hard and marked legacy. Change only a legacy hard read collection equal as a set to `{workspace, app-temp}` to approval-controlled on load, retaining its provenance. Changing a collection’s value makes it hard with user or session provenance.

Offer trusted reclassification in the same command only when a legacy hard read limit blocks the requested scope, with no session value or classification override, no namespace recovery decision and automatic approval off. Display the requested roots and default to keeping the hard limit. Apply the review choice only at the same policy revision. Review the command’s exact external read scope separately. Deliberately set hard roots remain hard until a trusted user runs `/permissions limit classify <workspace|session> <read-root|write-root|network-origin> approval`. Automatic reads bound to a validated executable do not count as requested external data roots.

The classification change makes future scoped requests eligible for approval without adding roots to the saved limit. Network origins accept glob patterns. Loop applies this list to destination checks even when it is classified as approval-controlled. See [network grant conditions](network.md#http-mediation). The default `*` is a ceiling rather than authorization. Adding the first specific origin replaces `*`, so the limit becomes narrower. Private-network access has its own hard limit. Trusted `app.allow_direct_host_execution` controls the explicit host tool. User and administrator process denials also apply to [harness-owned host fallback](scope.md#harness-owned-host-fallback). No `/permissions limit host-process` setting exists.

When migrating policies from before version 5, separate local, broad and ingress authority from HTTP egress. Older unscoped HTTP allow defaults and rules require review. Scoped HTTP permissions and existing asks/denies are preserved. An old broad-network command approval does not authorize the new broad scope. An allow rule with neither an action nor an exact target cannot authorize local, broad or ingress networking. Explicitly selecting the unsupervised preset can allow those actions, subject to hard limits. Upgrading an existing policy does not implicitly select it.

## Permission presets

Presets replace defaults and rules in one selected scope. Enforcement limits and other scopes stay in force. Loop previews the change and asks for confirmation, with cancellation selected by default. The `unsupervised` preset adds a warning before confirmation. It does not enable YOLO or direct-host execution.

```text
/permissions preset list
/permissions preset show supervised
/permissions preset diff workspace observe
/permissions preset replace workspace observe
```

The table shows each preset’s policy before [mandatory checks](permissions.md#boundaries). For example, the `workspace` preset allows replacement at the policy level, and the direct file tool still requires a fresh decision.

| Preset | Behavior |
| --- | --- |
| `observe` | Allow reads. Deny other operations. |
| `supervised` | Allow scoped reads and attempt-local communication. Ask for sandbox process execution, file changes, other network access and session changes. |
| `workspace` | Allow scoped reads, file creation and replacement, and attempt-local communication. Ask for sandbox process execution, deletion, other network access and session changes. |
| `locked` | Deny every operation that requires authority. |
| `unsupervised` | Allow operations, subject to enforcement limits. |

## Review and revoke approvals

`run_command` approvals are sandbox-only. List or remove them with `/permissions sandbox list` and `/permissions sandbox remove <session|workspace|user> <id>`. Host execution requires the separate trusted gate and exact host approval. Version-one session, workspace, and user host records remain inactive and are never converted into sandbox grants. Inspect them with `/permissions host list` or `/permissions host trusted`. Remove them with `/permissions host remove <id>` or `/permissions host untrust <session|workspace|user> <id>`. Fixed trusted `/sandbox` management has its own authorization and cannot execute arbitrary agent shell source.

In the application, ordinary permission decisions can reach the session timeline and audit database. The [audit disclosure gap](privacy.md#implementation-and-limits) includes denied requests. For each native command, standing origin-policy decisions are recorded after the network broker closes, once per origin and verdict. Interactive origin decisions are recorded when answered. Denied host operations and removal of legacy host records use minimized audit records without shell source, output or credentials. Canonical tool calls and complete tool traces retain their original command and result content.

Export audit events as JSONL with `/app audit <destination>`. For [existing destinations](reports.md#existing-destinations), choose how to save at the prompt or explicitly authorize replacement with `force=true`.
