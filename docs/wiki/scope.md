# Command scope and host access

[Wiki](README.md) · [Permissions](permissions.md) · [Jobs](jobs.md) · [Discovery](discovery.md) · [Isolation](isolation.md)

## Contract

The supervised default requests consent even for a read-only command. Explain intent, the workspace root, writes and additional access before asking. Combine findings, show relevant lifetimes and allow expansion. Inspectors can require review but cannot certify safety. Explicit read-only checkout scope leaves session scratch writable.

Keep three decisions distinct. The requested scope states what the command needs. Policy and explicit review bound what it may receive. The qualified backend must enforce the intersection. A sandbox grant never authorizes an unrestricted host process. Host eligibility is trusted, default-off configuration. A separate exact request and authorization are necessary even after a failed sandbox attempt.

## Acceptance

| Scenario | Required observation | Enforcement | Checks |
| --- | --- | --- | --- |
| `scope.review` | Inspect a script with both Git changes and destructive operations. Combine findings and present the prepared scope before launch. | [inspection](../../src/loop/permissions/inspection.py), [facade](../../src/loop/execution/facade.py) | [unit · inspection](../../tests/unit/permissions/test_inspection.py "test_command_inspection_collects_every_default_finding_from_nested_shell"), [unit · facade](../../tests/unit/execution/test_facade.py) |
| `scope.writes` | Compare omitted write roots, explicit empty roots and exact file grants. Keep private scratch and enforce each reviewed scope. | [coordinator](../../src/loop/execution/coordinator.py), [contracts](../../src/loop/execution/sandbox/contracts.py), [facade](../../src/loop/execution/facade.py) | [unit · facade](../../tests/unit/execution/test_facade.py "test_facade_selects_ordinary_workspace_write_or_explicit_scope"), [unit · coordinator](../../tests/unit/execution/test_coordinator.py), [integration · write scopes](../../tests/integration/execution/test_write_scopes.py), [integration · application storage](../../tests/integration/execution/test_application_storage.py) |
| `scope.inference` | With the scratch default, compare a trusted literal read with an opaque launcher. Offer eligible checkout writes in the ordinary decision and keep automatic approval alone narrow. | [inspection](../../src/loop/permissions/inspection.py), [manager](../../src/loop/permissions/manager.py), [facade](../../src/loop/execution/facade.py) | [unit · system](../../tests/unit/tools/test_system.py "test_command_tool_keeps_only_selected_stock_reads_narrow"), [unit · manager](../../tests/unit/permissions/test_manager.py), [unit · inspection](../../tests/unit/permissions/test_inspection.py), [unit · facade](../../tests/unit/execution/test_facade.py) |
| `scope.git` | Compare true, false and inferred Git writes in an existing repository, then inspect a linked worktree. Bind only the applicable metadata directories. Refuse creation without the checkout write root. | [system](../../src/loop/tools/system.py), [facade](../../src/loop/execution/facade.py), [manager](../../src/loop/permissions/manager.py), [contracts](../../src/loop/execution/sandbox/contracts.py) | [unit · system](../../tests/unit/tools/test_system.py "test_git_write_grant_uses_regular_metadata_directory"), [unit · manager](../../tests/unit/permissions/test_manager.py) |
| `scope.host` | Save a sandbox grant, then separately request host execution. Require host eligibility and exact authorization. Agent and direct host calls identify a disabled gate or policy denial before asking for approval. Change cwd and invalidate the match. An explicit host ask still requires fresh consent. | [permissions manager](../../src/loop/permissions/manager.py), [system](../../src/loop/tools/system.py), [tool registry](../../src/loop/tooling/tool_registry.py), [coordinator](../../src/loop/execution/coordinator.py), [sandbox commands](../../src/loop/execution/sandbox/commands.py), [sandbox catalog](../../src/loop/sandbox_catalog.py), [permissions commands](../../src/loop/permissions/commands.py) | [unit · coordinator](../../tests/unit/execution/test_coordinator.py "test_explicit_host_ask_requires_one_time_consent_despite_trusted_grant"), [unit · system](../../tests/unit/tools/test_system.py "test_explicit_host_tool_explains_the_effective_denial"), [unit · permissions commands](../../tests/unit/permissions/test_commands.py), [unit · permissions manager](../../tests/unit/permissions/test_manager.py), [integration · coordinator](../../tests/integration/execution/test_coordinator.py) |
| `scope.reservation` | Keep a live job’s planned roots when the working directory changes. Refuse to recompose its shared authorities until settlement. Allow disjoint reservations. | [facade](../../src/loop/execution/facade.py), [tool registry](../../src/loop/tooling/tool_registry.py), [command authorities](../../src/loop/command_authorities.py), [loop](../../src/loop/loop.py), [coordinator](../../src/loop/execution/coordinator.py) | [unit · command authorities](../../tests/unit/test_command_authorities.py "test_reservations_retain_each_identity_and_allow_disjoint_composition"), [integration · shared authorities](../../tests/integration/execution/test_shared_authorities.py), [unit · loop](../../tests/unit/test_loop.py) |
| `scope.binding` | Retarget an approved read alias or redirect generated scratch through a link. Refuse to reuse the original approval even if a broader root also covers the new target. Refuse an exact write when a symlink appears before launch. | [protection](../../src/loop/permissions/protection.py), [contracts](../../src/loop/execution/sandbox/contracts.py) | [unit · contracts](../../tests/unit/execution/sandbox/test_contracts.py "test_request_binds_external_read_alias_and_rejects_retargeting"), [integration · contracts](../../tests/integration/execution/test_contracts.py) |
| `scope.legacy` | Distinguish a customized inherited hard read limit from one deliberately set hard. Changing the former classification still requires an independent decision on the requested command. | [permissions manager](../../src/loop/permissions/manager.py), [permissions models](../../src/loop/permissions/models.py), [facade](../../src/loop/execution/facade.py) | [unit · permissions manager](../../tests/unit/permissions/test_manager.py "test_legacy_roots_remain_hard_until_trusted_reclassification"), [unit · facade](../../tests/unit/execution/test_facade.py) |

## Implementation and limits

Ordinary checkout writes take effect immediately. [Staged Linux outputs](isolation.md#linux-workspace-view) have a separate publication step. The host path runs with the account’s full authority, including access outside the sandbox. Remembered approvals require matching authority within their lifetime. Neither launcher recognition nor an apparently benign command grants rights.

Reserve the execution service, permission manager and instructions manager by object identity before starting the job. Keep the planned paths and hold the reservation through worker settlement. Jobs may share these objects, but a session cannot rebind any of them until its last reservation is released. Disjoint managers can proceed independently.

## Review and defaults

Shell commands have a separate sandbox approval path. New policies require approval for sandbox process execution (`process.execute: ask`), and provide private session scratch. The prepared scope shows any additional workspace writes. Workspace reads do not require a separate default approval. A trusted user can explicitly set `process.execute` to `allow` for automatic sandbox commands. This changes command prompting only, not native confinement, filesystem grants, hard denials, or direct-host eligibility.

Requested write roots and exact file names are evaluated for create, replace and delete capabilities. Filesystem allow admits the scope, ask requests approval, and deny refuses it. Additional reads, network access and Git metadata authority receive their own policy checks. Implicit native runtime roots and private scratch are also evaluated against ordinary filesystem rules. For scratch, default asks become allows. A default allow for an additional external data read becomes ask. A saved write-path grant satisfies only default asks for matching writes. Explicit restrictions and default denies still apply.

A narrower deny or withheld ask under a directory capability refuses the encompassing request when it cannot be compiled into the native boundary. Approving the parent never overrides that restriction. Because native exec currently uses an encompassing capability, narrower exec restrictions refuse the command rather than pretending to restrict what readable interpreter source can do. A `process.execute` rule does not grant these permissions or authorize running a command outside the sandbox.

On qualified Linux, ordinary commands can communicate over IPv4 and IPv6 loopback with descendants in the same attempt when `network.local` allows it. On macOS, `local_ipc: true` additionally requests pathname Unix stream and datagram sockets beneath `LOOP_LOCAL_SOCKET_DIR`. Ordinary offline commands create no IPC attachment. A local `ask` resolves before setup, and `deny` creates no local socket resource. `/permissions limit set <workspace|session> local-network deny` or a managed `deny_local_networks` restriction disables the applicable local path for subsequently admitted attempts.

Stop an already running command to end its existing local communication. A general `network: true` command grant cannot enforce a hard private-network or local-network deny or a restricted origin list. The default private-network limit therefore denies that request with policy-change guidance. On qualified Linux or macOS installations, a command can instead request exact HTTP(S) `egress_origins`. Loop checks each origin against the effective network permission and hard origin limit and mediates approved connections while keeping direct networking isolated.

With local networking denied, the mediated path remains usable, but the payload cannot use its ordinary local-network capability. User and managed denies still take precedence over YOLO. A stronger origin rule that cannot be enforced through visible HTTP requests or opaque HTTPS tunnels is unavailable rather than widened. A trusted user can deliberately change the user-controlled private-network limit and request general networking again. The resulting grant can reach private host services.

Scoped IP loopback remains unqualified in the current macOS backend. See [network protocols](network.md), [job behavior](jobs.md) and [Linux sandbox management](isolation.md#manage-the-linux-sandbox).

With `process.execute: ask`, review the command and its proposed filesystem, runtime and network access. Choose **Deny** to decline or **Allow once** to approve only this attempt. When eligible, **Allow for this session**, **Allow in this workspace** and **Allow for this user** remember the reviewed command scope. When the application stores trusted workspace policy outside the checkout, new workspace approvals are saved with that policy, independently of other workspaces.

Existing workspace approvals saved in user policy remain available for review and revocation. **Show full scope** displays the bound paths and executable identities. **Show reduced scope** returns to the summary. Offer only a one-time decision when prompting for ingress or when [fresh review is required](#approval-identity).

## Ordinary command writes

Omitting `write_roots` or passing `write_roots: null` with `write_files` also absent or null uses the ordinary workspace policy. Its base scope includes private session scratch. The owner can include workspace writes in the base scope with `/permissions sandbox workspace-write on`. An empty `write_roots` list requests private scratch for directory writes. For an interactive command using the ordinary workspace policy, Loop keeps recognized reads and scratch operations narrow.

Prepare one scope before asking so the user can approve or decline without guessing a launcher's output paths. For example, with the scratch default, supervised process approval, an interaction supporting fresh human review and no policy restriction, `./build` with both write arguments omitted proposes the whole checkout. Under automatic process approval alone, the same opaque invocation stays scratch-only. An independent ask, inspection finding, other access prepared for review or requested backend option can still trigger the proposal. YOLO skips this workspace expansion. A stale selection, an existing write path (including a Git metadata root) or a prohibited expansion keeps the original scope subject to its own checks. Explicit write lists and saved tasks bypass this inference.

To keep a scratch-only request narrow, every simple command separated by a newline, `;`, `&&`, `||` or `|` must pass inspection. Strip recognized redirects and require no remaining write finding. Accept literal words and simple path arguments rooted at `$WORKSPACE_ROOT`, `$TMPDIR` or `$LOOP_OUTPUT_DIR`, including braced or double-quoted forms. Recognize `:`, `[`, `cd`, `echo`, `false`, `printf`, `pwd`, `test`, `true`, `command -v` and `command -V`. For `cat`, `cmp`, `cut`, `grep`, `head`, `ls`, `tail`, `wc` and Git invocations without a mutation finding, require both the selected spelling and resolved executable to pass native system trust checks. An unrecognized command leaves writes uncertain. Recognition never narrows an owner-enabled checkout grant.

Process rules, filesystem policy, administrator limits and hard protections apply to every request. Loop combines the reasons for fresh review when it recognizes a Git mutation, destructive command or risky redirection. This inspection is heuristic. An approved command can change files within its granted scope without a separate prompt for each change. With scratch-only native writes, simple redirections to a fixed path beneath `$TMPDIR` or `$LOOP_OUTPUT_DIR` do not add a fresh review.

## Optional sandbox capabilities

The command includes any backend resources it needs in the same process approval. On an enrolled workspace the agent can request one or more advertised `runtime_services` for an individual command. The owner can approve that use without enabling the service for the workspace. An owner-enabled workspace service also applies to recognized project commands. Platform-specific mechanisms are implemented by the backend.

| Resource | Authority and limits |
| --- | --- |
| Read-only access to hard-linked files | A qualified Linux backend offers metadata lookup when a visible group has names outside the selected scope. The receiver checks the account and private temporary roots first and can search approved filesystem metadata for remaining same-filesystem peers. Read limits, denied paths and private names still apply. The process sees verified shared files read-only through its approved paths. |
| Look up system users and groups | The host directory service can return account and group metadata, including directory-supplied password fields, and contact directory servers while direct command networking is disabled. |
| Use process pools for parallel work | Executables that cannot load Loop’s macOS compatibility library can request host POSIX named semaphores. The native owner filter protects live unrelated objects. Names and capacity are shared, and forced termination can leave a same-user object that another command can open or unlink. |

Host account lookup and raw macOS semaphore access default to off and can be requested independently. Compatible programs can use private named semaphores by default. A protected administrator policy can prohibit any option key using `forbidden_backend_options`. Listing `process_pools` also disables the private macOS semaphore interface. The command tool advertises only services available under the current backend and enrollment. An imported checkout policy cannot enable them.

Owners can inspect the workspace settings with `/permissions show workspace` and revoke an option with `/permissions sandbox <backend-option> off`. Revocation invalidates past command approvals containing that option in the workspace and requests cancellation of affected owned jobs. A subsequent explicit request requires a new decision. Saved tasks use only the optional services in their owner-controlled definition.

On qualified macOS and Linux backends, a normal foreground command can ask about eligible network origins as its client connects. The terminal presents the destination and scope choices together, then restores any unfinished chat message when the review closes. **Deny** closes the connection. **Allow once** grants that exact origin to the attempt. **Allow for this session**, **Allow in this workspace** and **Allow for this user** also save an exact rule for later commands in the selected scope.

Managed asks still need fresh approval. A saved exact origin rule makes general network requests for that command tool ineligible while the rule applies, because the broad grant cannot enforce it. If live review was enabled at launch, a waiting poll from the owning session can review a new origin after the command returns a job handle. Use previously authorized origins for a zero-wait launch or a command without an interactive owner. On macOS, compatible clients also receive local TLS verification, and an administrator can set `http_proxy` in `forbidden_backend_options` to restrict the mediator to Unix SOCKS. See [scoped command egress](network.md#http-mediation).

## Sandbox paths

Use `/permissions path list` to inspect the system and installed runtime presets and your saved path rules. System and runtime presets supply default read and execution access. Saved grants and restrictions affect sandboxed commands and their descendants.

| Access | Effect |
| --- | --- |
| `read` | Make an existing directory readable and executable. Writes still require their own scope and approval. |
| `write` | Supply read access and a reusable grant for an explicit `write_roots` request at or beneath this directory. |
| `write-file` | Supply a reusable grant for an explicit `write_files` request at this exact workspace path. The parent must already exist. |
| `read-only` | Supply read and execution access and refuse any writable scope that overlaps this directory. |
| `deny` | Block an exact file or directory, its descendants and the current target of a denied symlink. |

Use canonical absolute paths for grants. Directory and exact-file grants retain their declared kind, even if the path changes later. Restrictions take precedence across session, workspace and user scopes. An enclosing write request that includes a `read-only` directory is refused so the command can request a smaller scope. An ordinary command uses the owner’s selected scope or supplies its own write paths. Process approval, explicit filesystem rules, hard resource limits and administrator restrictions still apply. A denial intersecting a required native system mount can make native execution unavailable until the conflict is resolved.

```text
/permissions path list
/permissions path set workspace read '/opt/my runtime'
/permissions path set workspace write '/path/to/build-out'
/permissions path set workspace write-file '/absolute/path/to/workspace/.coverage'
/permissions path set user read-only '/path/to/reference-data'
/permissions path set user deny '/opt/my runtime/private'
/permissions path remove user '/opt/my runtime/private'
```

Session rules last until the session policy resets or its runtime closes. A [workspace switch](workspace.md#location-controls) that tears down the runtime loses these rules even if Loop rebuilds the previous workspace after a failed switch. Workspace and user rules are stored in the corresponding policy's `sandbox_paths` mapping. Existing `allow` entries load as `read`. Removing a rule restores applicable presets and decisions from other scopes. Changes apply to new commands, and Loop requests cancellation for live attempts affected by withdrawn grants or new restrictions. To disable a shipped installation preset, deny its installation prefix.

A command approval covers only its displayed command and bound authority. A replaced directory, changed runtime alias or rekeyed workspace requires another command decision. Earlier approvals with weaker identity binding remain visible for removal. To grant or restrict a path for other commands, use the path commands above. Saved path access remains subject to process approval, administrator policy and protected-resource checks.

## Scope arguments

Commands have no general network grant by default. Eligible foreground attempts can use [mediated destinations](network.md#http-mediation) under current policy. Recognized private components such as `.ssh`, `.aws`, `.config`, `.loop`, and `Library` remain protected inside granted workspace, restricted temporary, skill, tool and system runtime directories, including case variants. [Fresh data scratch](isolation.md#session-directories) is a separate generation with different name restrictions. Separate requests can require approval for any of the following actions.

- Read a directory outside the workspace.
- Use the network.
- Change or create Git metadata.
- Expand other sandbox access.

Ask for the project operation in chat. Loop prepares the scope before execution and shows whether the command can write project files. Choose **Allow once** for this run or **Deny** to decline. When available, a remembered approval covers the same reviewed scope. **Show full scope** and **Show reduced scope** toggle the details. The agent requests additional runtime services only for a command that needs them.

Loop recognizes executable links in a project’s local tool installations and can suggest installed programs mentioned by a directly selected shell launcher. The approval shows each additional readable directory, including its neighboring files. The prepared request includes the runtime paths it identified. Already approved installation roots can supply the stable directory aliases used by the linked tools. Discovery inspects bounded, readable project paths and does not execute project code. Dynamic command names and nonstandard installation layouts may require a separately selected runtime. An uninstalled dependency or incompatible interpreter still needs to be supplied by the project environment.

### Root and file arguments

For `run_command`, use JSON `null` to omit `read_roots`, `write_files`, `executable_grant`, `runtime_services`, `ingress_port`, or `egress_origins`. The exact top-level strings `"none"` and `"null"` are treated as JSON `null`, regardless of capitalization. An empty string in one of these fields requests no additional capability. An empty string in `read_roots` or `write_roots` is equivalent to an explicit empty list, so an empty write scope uses private scratch. List entries and other strings undergo normal validation and authorization.

The `read_roots` and `write_roots` command arguments accept lists of specific existing directories. Omit `write_roots` or pass `write_roots: null` with `write_files` absent or null to use the owner’s workspace policy. An explicit list of exact writes suppresses that preference, including an empty `write_files` list accepted by the runtime. The model schema asks for a nonempty list or null. Pass `write_roots: []` to keep directory writes in private scratch. Existing commands using `write_roots: "scratch"` also select private scratch. A list such as `write_roots: ["scratch"]` names the existing checkout directory `$WORKSPACE_ROOT/scratch`.

Set the program’s output locations before launching, according to the selected scope. Saved tasks retain their declared write lists. Loop binds their identities, shows the actual roots in the approval, and rechecks policy before launch. A requested external write root cannot include the workspace, private host components, or Loop's configured policy and state roots. The native sandbox still denies protected workspace control paths. An explicit directory or file scope replaces the ordinary preference.

Use `["$WORKSPACE_ROOT"]` for an explicit whole-checkout scope, or name an existing output subdirectory for narrower writes. Command results show the writable directories in `write_scope.roots`. `git_write` separately requests Git metadata authority. Creating a repository also requires the workspace in the requested directory write scope. Loop does not relax a denied scope or automatically replay a failed command. A hard read or write limit denies an outside root. A trusted user can first [reclassify an eligible legacy read limit](permissions.md#limits-and-network-scope) in the same call. That decision changes the limit classification only. The exact read still requires its own authorization.

See [limit classifications and provenance](permissions.md#limits-and-network-scope) for the controls on external access.

Use `write_files: ["$WORKSPACE_ROOT/report.json"]` to create, update, or remove just that file on a backend that advertises exact file writes. A workspace-relative path such as `report.json` also works. Request at most 128 distinct exact files. Each parent must be a real existing directory. Admission accepts an absent entry or a single-link regular file and rechecks both the entry and parent before launch. `write_scope.files` reports the selected names. macOS confines the grant to regular files.

Each preparation binds the parent directory and the leaf’s absence or device and inode. A symlink at the leaf or in its parent path at recheck invalidates the request. A later invocation checks the name anew. A different single-link regular file at that name can qualify under the same remembered command if the remaining authority matches.

Linux grants authority at the exact name and applies the target's own permissions when following any symlink created there during execution. A subsequent exact-file request refuses an existing symlink. An older Linux installation requires `/sandbox refresh` to offer this capability. [Save an exact write grant](scope.md#sandbox-paths).

Use scratch or an approved output directory when a program creates temporary siblings or database sidecars. For a project whose coverage runner accepts `COVERAGE_FILE`, use `$TMPDIR/.coverage` for scratch output. For Loop's own suite, follow the [isolated coverage recipe](../../tests/README.md#running-pytest-inside-loop-on-macos).

### Git and side effects

With `git_write: null`, Loop proposes metadata writes in the fresh approval for recognized operations on an existing repository, including changes to branches, staging, commits and repository-local configuration changes. A blank `git_write` value fails validation. Read-only commands such as `git branch --show-current` need no Git write grant. Use `git_write: false` to suppress the proposal or `git_write: true` for Git invocations Loop cannot identify. Repository creation needs `git_write: true` and the workspace already among the directory write roots when binding the request. An owner-enabled checkout default can supply it. Later write inference cannot. Saved verification commands use their declared scope.

For an existing repository with directory `.git`, `git_write: true` prepends that directory to the requested write roots. False adds nothing. Both leave `git_create` false. A linked worktree instead binds the resolved directory from the single-link regular `.git` file’s `gitdir: ` pointer and, when present, the directory from its single-link regular `commondir` file. Resolve relative pointers from each containing directory and require a `HEAD` file at each target. Include those external roots for a recognized Git read or metadata grant, and include them in writes only for a grant. A Git finding can still require fresh review when the requested scope excludes metadata writes.

Git reads the repository’s configured identity and uses the sandbox’s private home for per-user configuration. If identity is missing, use an owner-approved repository-local `user.name` and `user.email`, or supply `GIT_AUTHOR_NAME`, `GIT_AUTHOR_EMAIL`, `GIT_COMMITTER_NAME` and `GIT_COMMITTER_EMAIL` just for the commit. The commit and its hooks share the same sandbox. Git metadata approval covers the index and refs. Hooks that temporarily restore unstaged files or write reports need separate checkout write scope for those paths.

When the filenames are fixed, include them in `write_files`. Use a directory scope when the hook also creates temporary siblings. [Git commit identity and hooks](https://git-scm.com/docs/git-commit).

Tools can create sidecars, caches or temporary files beside their named outputs. Configure them to use the fresh per-attempt `$LOOP_OUTPUT_DIR` for private output, or use the private session `$TMPDIR` for files shared across commands. Request a dedicated existing directory in `write_roots` for outputs that belong in the checkout. Each of these scopes lets the checkout remain read-only elsewhere.

### Creation and platform restrictions

Archives and dependencies can contain files named like project instructions, including `.agents/skills` and `SKILL.md`. Install or extract that data into private output to keep it outside the checkout's protected instruction tree. Bind a program's output-location environment variable in `tools.sandbox_environment` or the saved task's `environment` to use private output with an unchanged command. [Sandbox environment configuration](configuration.md).

On a qualified [Linux workspace view](isolation.md#linux-workspace-view), a literal top-level directory rule in the workspace’s `.agentignore` can also separate a newly created output directory from the live source. It cannot grant write access or reclassify an existing directory.

On macOS, a command with an approved directory write scope can clean up existing skill-shaped data in a top-level directory excluded by the repository's ignore rules. The compatibility library delegates removal of single-link files and empty directories to an attempt-local service that rechecks directory identities, scope, and hard path rules. Seatbelt continues to enforce creation, writes, moves, and access to project instructions. Executables that refuse loader injection require a separate data output location when they encounter the protected names.

On macOS and Linux, approved writes can generate `.gitignore` sidecars in a new child tree under a granted workspace directory or its covered working directory. Loop preserves the ignore rules of those directories and their existing child trees, along with the guards on Git metadata, agent instructions, and `.agentignore`. If the existing child paths exceed the native policy's size budget, the workspace `.gitignore` guard applies at every depth. Private scratch remains available for generated output on either platform.

When requesting additional sandbox access, the model can provide a `reason`. The approval prompt shows that explanation and the requested paths, executables, and network or Git scope to the user.

Loop decides declared filesystem capabilities before launch. Shell inspection can explain likely effects, but cannot grant workspace or Git writes. Commands with an approved directory write capability can modify ordinary files there without a separate prompt for each file.

### Redirection review

Discarding output (`2>/dev/null`), duplicating a descriptor (`2>&1`) or closing one (`2>&-`) alone does not add a destructive-command finding. Inspect the remaining operations independently. For example, `report > notes.txt 2>&1` still has a file redirect. Absence of a finding does not grant write or execution authority.

## Approval identity

Apply policy to both the submitted and executed source if they differ, for example when configured variable assignments precede the command. After hard limits, resolve [matching operation rules](permissions.md#matching-targets) for each operation across all lifetimes. A matching deny wins. A managed ask requires a fresh human decision even with an exact allow and becomes a denial under YOLO. Among ordinary rules, an allow with a typed target precedes asks, which precede untargeted allows. Apply defaults only when no rule decides. Across the plan, deny precedes ask and ask precedes allow. Refuse a directory grant if a nested restriction cannot be enforced. A saved sandbox command is checked separately and cannot override a surviving ask rule.

Skip saved approvals and request fresh review for an explicit ask rule, a default ask on `filesystem.list`, `filesystem.read` or `filesystem.execute`, or an inspection finding marked fresh. Otherwise check matching grants in session, workspace and user order when consent is needed. YOLO can supply one-time consent even for an ordinary explicit sandbox ask or a fresh finding. Automatically prepared access such as inferred checkout writes or backend services requires an exact approval even under YOLO. Verify the policy revision and bound paths again before launch.

A sandbox record contains `id`, `scope`, `source`, `similar` and `signature`. New IDs are UUIDv4 strings. Reject duplicate IDs in a collection and unknown fields. Compare the signature for equality and separately compare the exact submitted source for new records (`similar` false).

### Saved sandbox signature

For compatibility use the lowercase SHA-256 hex digest of the UTF-8 Python `repr` of the following [tuple](../../src/loop/execution/sandbox/contracts.py). Preserve tuple nesting, request order and native `Path` representations except where specified.

```text
(identity, relative_cwd, directories, read_roots, automatic_tool_reads,
 read_aliases, executable_identities, roots, network, environment,
 generated_environment, generated_values, path_roots, policy_version,
 git_create, file_creation_mask, scratch_root is not None, scratch_data,
 alias_identities, sorted_denials, sorted_protected_roots)
```

- Set `workspace` to the manager’s workspace ID or else the request’s. Use that string as the base identity for session and workspace rules and prefix it with `user:` for user rules. With backend options replace it by the **string** `repr((base, workspace, namespace_generation, revisions))`. The workspace configuration supplies the generation and one `(name, revision_or_None)` pair per sorted option in the revisions tuple.
- Use `str(cwd.relative_to(workspace_path))`, including `.` at the root. Build `directories` in first-occurrence order from cwd, workspace path, read roots, write roots, exact write parents, alias parents, alias targets, real PATH directories and TMPDIR. Omit the identity at `scratch_root` or, if absent, TMPDIR. Each entry renders as `DirectoryIdentity(path=…, device=…, inode=…)`. For `roots` convert each write root to a string, using `"workspace"` at the checkout root.
- Executables use `(name, spelling, resolved, device, inode)`, PATH entries use `(spelling, resolved)` and alias identities use `(alias, device, inode, target)`. Keep the separate read alias paths. For hard denials deduplicate both configured names and resolved targets from sandbox path denials and workspace or administrator designations. Protected read roots include configured host roots and the managed directory and expectation path when present. Sort these two collections into separate tuples. Exclude the manager’s transient staging denial from the signature.
- Keep sorted environment pairs excluding generated names. Deduplicate generated names in first-seen order and include the corresponding tuple of `(name, "relative", suffix)` triples. Strip the `str(Path(TMPDIR))` prefix only at a path boundary, retaining the leading slash on a child suffix or an empty suffix for TMPDIR itself. For a valid in-scratch spelling without that exact prefix use `(name, "literal", value)`.

For an ordinary command insert `PATH`, `LANG` (value `C`), `WORKSPACE_ROOT`, `TMPDIR`, `TMP`, `TEMP`, `XDG_CACHE_HOME`, `HOME` in that order. The last five point at session scratch, with `/cache` appended for `XDG_CACHE_HOME`. In insertion order select every value equal to scratch or beginning with its slash-terminated prefix, except `WORKSPACE_ROOT`. Normally this yields exactly those last five names. Compute the reusable approval before adding `LOOP_OUTPUT_DIR`. The native launch adds `output-<attempt UUID as 32 lowercase hex digits>` under scratch as that variable’s value. Linux appends its name to the generated list on the transport copy. A new attempt ID alone does not invalidate approval.

Append the following fields in order, omitting inapplicable entries. Each listed tuple occupies one field unless explicitly expanded.

1. Executed source when it differs from submitted source.
2. `"write-files"` and the nonempty tuple of exact paths as two fields. Leaf identities belong to the individual launch check.
3. Workspace executable identities, then egress origins, each only when nonempty.
4. `"local-network-denied"` when local networking is off, then `"separate-broad-network-v1"` when general networking is on.
5. Each sorted backend option as its own field, then the hardlink source directory identities tuple if nonempty.
6. For ingress append three fields, `"attempt-ingress-v1"`, port and attempt ID. This confines consent to the reviewed attempt.

Existing similar-command approvals compare the first two literal space-separated words only when the entire source consists of simple words made of ASCII letters, digits or `_./:@+=,-`. Exclude a second word starting with a hyphen and the first words `python`, `python3`, `sh`, `bash`, `zsh`, `node`, `ruby`, `perl` and `env`. Require a word boundary and the same authority signature. This compatibility rule cannot match a host request.

## Direct-host authorization

`request_host_command` is visible only while trusted `app.allow_direct_host_execution` permits it and tool-wide host policy allows a request. Dispatch and final launch recheck eligibility and policy. The exact command and cwd, agent-supplied reason, unrestricted authority and possible repeated effects are shown before consent. Choose deny, allow once, or explicitly remember the exact command for the session, workspace or user. YOLO supplies one eligible approval without persisting it. Generic process allows and sandbox approvals never provide host consent.

Use a separate host request when the task explicitly calls for a host run. Direct and agent requests receive the same host policy check before review. A user can enable eligibility for the current session from [settings and access](../user/settings.md#run-a-project-check). Ordinary command requests can use the harness-owned fallback.

Current host grants bind version 2, exact source, canonical workspace-relative cwd, the reviewed PATH and the host tool identity. Session grants also bind scratch path, device and inode. Session and workspace grants also bind the workspace and working directory identities. User grants intentionally span workspaces at the same relative cwd. An explicit host `ask` requires one-time approval even under YOLO or when a remembered grant exists. Matching source does not freeze mutable scripts or dependencies.

### Trusted host record

Persist both workspace and user grants in the [user policy](permissions.md#policy-shape) under `trusted_host_command_rules`. Session grants live in memory. Emit an object with distinct `id` (new UUIDv4 string), integer `authorization_version` 2, `signature`, virtual `cwd`, `source` label `<exact command>` and `scope` (`workspace`, `user` or in-memory `session`). A missing version reads as inactive version 1. Reject unknown fields, a slash in the label or a noncanonical lowercase 64-hex digest. The cwd is `$WORKSPACE_ROOT` optionally followed by slash-separated components, with no empty, `.` or `..` component.

Compute the signature over the UTF-8 Python `repr` of one tuple using lowercase SHA-256 hex. Begin with `(2, source, relative_cwd, path, "request_host_command")`. Use the actual submitted command string, the relative directory string (`.` at the root) and the process PATH string or `None` if absent. Append fields individually in order.

- For workspace and session scope append the absolute workspace string, its device and inode integers and the manager’s workspace ID. Below the root append the canonical cwd device and inode as well.
- For session scope then append the absolute scratch string, device and inode.

Require a canonical existing cwd under the active root. When checking a supplied launch environment require exactly `PATH` (fallback `/usr/bin:/bin`), `LANG=C`, `WORKSPACE_ROOT`, `TMPDIR`, `TMP`, `TEMP` and `XDG_CACHE_HOME`. All three temporary names point at scratch and the cache at its `cache` child. A different environment cannot reuse the grant.

Older grants that lack the required identity remain inspectable and revocable until renewed. Use `/permissions host trusted` and `/permissions host untrust [session|workspace|user] <id>` for durable grants. `/permissions host list` and `/permissions host remove <id>` inspect and revoke session retry records. Disabling the trusted gate leaves every grant dormant.

A separately authorized host process has the user's unrestricted filesystem and network authority, subject to independent operating-system restrictions. Sandbox and direct-file hard denials apply within their respective boundaries. Inspect possible effects before authorizing a repeat execution.

The trusted command `/permissions host trust [session|workspace|user] '<command>'` installs an exact grant for the workspace root. It requires an interaction supporting fresh human host input, defaults to session scope and asks for confirmation unless YOLO confirms the user’s instruction. Revocation without a scope also defaults to session. The grant remains subject to the gate and current policy.

Host results carry `boundary: host` and an unrestricted-authority notice. Fixed trusted `/sandbox` management remains a separate human operation.

Unlike a sandbox job, the host call runs to its outcome under the configured command runtime limit and cancellation signal. It provides no wait or poll handle. The result identifies the host boundary, authority notice, exit code, possible effects and per-stream capture. Retain output independently when possible. A capture failure is not proof of no effects. Invalidate affected instruction state after completion or possible effects.

### Harness-owned host fallback

When an ordinary `run_command` encounters an eligible sandbox failure, the harness alone decides whether to offer a retry of the same shell source in the same working directory. A foreground agent call can keep waiting after native job handoff and service the review before returning its result to the model. A background job can use a later positive wait from its owning session. `app.allow_direct_host_fallback` defaults to true and controls this path. `app.allow_direct_host_execution` controls the separate `request_host_command` tool.

Require fresh human approval by default, including in YOLO and with a remembered grant. A trusted `app.yolo_auto_approve_host_fallback` setting allows a one-time automatic decision while fallback and YOLO are enabled and the foreground owner is available. Record that decision separately from interactive approval. A user host rule requiring fresh approval still prompts, and administrator restrictions still apply. [Trusted configuration](configuration.md#command-and-execution-settings)

Require a native unavailable or denied outcome with no possible effects, or a completed failure with a permission error naming the same path as a complete, attempt-bound native denial. Exclude startup matches, built-in private names and paths protected by the attempt's admitted policy. The review shows the source, working directory, reported evidence, unrestricted authority, and possible repeated effects. Missing evidence, failed cleanup, timeouts and job cancellation prevent fallback. Headless reads and zero-wait polls can inspect the job without claiming its review. Saved verification, interactive terminals, additional native services including attempt-local IPC, mediated access and rewritten shell source retain their sandbox scope. Mediated access includes an attempt that requested a live origin decision. Metadata used solely to verify hardlinks can accompany an otherwise eligible sandbox attempt.

Consume the offer once under the current foreground interaction. The same session scratch and authority owners must still be bound. Recheck the fallback gate, user and administrator host policy, the sandbox approval's policy revision, the command's bound paths, current host PATH, selected skills and cancellation before execution. Recheck the effective opt-in before launching an automatically approved retry. Use private scratch and retain separate output from each attempt. Host execution inherits restrictions from the process that launched Loop.
