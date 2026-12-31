# Installation and recovery

[Wiki](README.md) · [Workspace](workspace.md) · [Isolation](isolation.md) · [Sessions](sessions.md)

## Contract

Separate inspection, review and mutation. Resolve the profile, active workspace and ownership before proposing any removal. Bind an approved plan to that selection, recheck filesystem identity and mounts, preserve unrelated objects and refuse ambiguous ownership. A retained session can still need its working directory. Keep sessions on ordinary reset. Leave package removal to the installer.

An interactive request for offline work must settle the conversation, close the runtime, release its shared lease and hand the original launch environment and selected paths to the CLI. A model request, diagnostic or ordinary tool permission cannot supply administrative consent. Inspection of mounts for cleanup must not require constructing or qualifying a command sandbox.

## Acceptance

| Scenario | Required observation | Enforcement | Checks |
| --- | --- | --- | --- |
| `maintenance.review` | Decline a destructive plan or replace a reviewed target before application. Preserve unrelated data and refuse removal of the replacement. | [maintenance plans](../../src/loop/application/maintenance.py), [maintenance CLI](../../src/loop/cli/maintenance.py), [repository](../../src/loop/workspace/repository.py), [permissions manager](../../src/loop/permissions/manager.py) | [unit · maintenance plans](../../tests/unit/application/test_maintenance.py "test_cleanup_refuses_replaced_workspace_location"), [unit · maintenance CLI](../../tests/unit/cli/test_maintenance.py) |
| `maintenance.handoff` | Request offline maintenance from the conversation. Observe closure before the host operation takes its lease. | [main](../../src/loop/main.py), [application commands](../../src/loop/application/commands.py) | [unit · main](../../tests/unit/test_main.py "test_app_handoff_releases_the_runtime_and_profile_lease_before_maintenance"), [unit · application commands](../../tests/unit/application/test_commands.py) |
| `maintenance.recover` | A changed scratch identity is reported separately. Require a reviewed copy before adopting salvageable files. | [scratch recovery](../../src/loop/application/scratch_recovery.py), [doctor](../../src/loop/application/doctor.py) | [unit · scratch recovery](../../tests/unit/application/test_scratch_recovery.py "test_reviewed_copy_preserves_history_data_and_inert_links"), [unit · doctor](../../tests/unit/application/test_doctor.py) |
| `maintenance.diagnose` | Inspect status without opening a conversation. Preserve available installation details when usage is partial. Host doctor reports a permission error when the selected active location no longer matches its saved locator. | [diagnostics](../../src/loop/cli/diagnostics.py), [doctor](../../src/loop/application/doctor.py), [application installation](../../src/loop/application/installation.py), [status](../../src/loop/application/status.py), [repository](../../src/loop/workspace/repository.py) | [unit · diagnostics](../../tests/unit/cli/test_diagnostics.py "test_status_preserves_installation_and_workspace_output_when_user_usage_is_partial"), [unit · doctor](../../tests/unit/application/test_doctor.py), [unit · application installation](../../tests/unit/application/test_installation.py), [unit · maintenance plans](../../tests/unit/application/test_maintenance.py) |
| `maintenance.qualification` | Disable startup diagnostics. Still select the runtime backend, skip the pre-input health check and reuse the live qualification for interactive doctor. Without a runtime, test a ready installation on explicit doctor and close the backend. A failed core probe alone offers no repair. | [runtime](../../src/loop/application/runtime.py), [facade](../../src/loop/execution/facade.py), [doctor](../../src/loop/application/doctor.py), [health](../../src/loop/execution/sandbox/commands.py), [CLI](../../src/loop/cli/diagnostics.py) | [unit · health](../../tests/unit/execution/sandbox/test_commands.py "test_sandbox_health_uses_installed_state_and_existing_qualification"), [unit · runtime](../../tests/unit/application/test_runtime.py), [unit · doctor](../../tests/unit/application/test_doctor.py), [unit · CLI](../../tests/unit/cli/test_diagnostics.py "test_doctor_checks_state_without_entering_the_application") |

## Implementation and limits

Inspection and irreversible actions have different prerequisites. The CLI can report faults on an unqualified host. Administrator authentication and on-host recovery need independent verification. Never infer that an uninstalled package or an unrecoverable directory was successfully removed from a partial result.

The lease is a nonblocking advisory lock on the account home directory inode obtained from the OS account database. It coordinates participating processes across profiles, even when `HOME` differs. Conversations, previews, status, ordinary doctor, benchmarks and explicit policy initialization share it. Host install, doctor with `--fix` and non-preview clean, reset, uninstall and recovery require exclusive access. Interactive `/app doctor` keeps the conversation’s shared lease, including with `fix=true`. The host CLI selects its paths from the inherited environment before loading any diagnostic or benchmark `.env` settings. The interactive handoff restores the launch environment and explicitly passes the selected profile and active workspace.

## Application maintenance

Use `/app` for application diagnostics and maintenance. The slash commands use the active workspace, including after a workspace switch. Offline changes first ask whether to close the conversation. After shutdown, Loop takes the maintenance lease and shows the normal terminal prompts. Declining to close keeps the conversation open. The handoff and native sandbox changes require fresh human confirmation even in YOLO mode.

| Slash command | Effect |
| --- | --- |
| `/app dirs` | Show the workspace name, ID and existing paths. Also the default for `/app`. |
| `/app logs <path>` and `/app audit <path>` | [Export filtered operational records](reports.md#operational-exports). |
| `/app status` | Report the package, native setup, and storage usage. |
| `/app doctor [offline=true] [fix=true]` | Check live settings, permissions, native sandbox qualification, and the configured endpoint. Doctor reports when the session is using temporary recovery defaults. Use `fix=true` to offer reviewed native repair. |
| `/app cleanup [scope=workspace\|user] [keep_sandbox=true]` | Open offline review for selected Loop storage and native setup. |
| `/app reset [scope=workspace\|user] [purge=true]` | Open offline review to restore defaults. Session data is kept by default. |
| `/app install [skip_sandbox=true]` | Initialize user settings in a host terminal and offer any required native setup. |
| `/app uninstall [purge=true] [keep_sandbox=true]` | Open offline review for Loop-managed removal, then show how to finish package removal. |
| `/app recover [scope=workspace\|user] [session=<id>]` | Open offline review for eligible legacy macOS scratch bindings. |

**Live repair.** `/app doctor offline=true fix=true` stays in the active runtime. Offer the indicated native operation only if inspection finds a repair and the interaction supports fresh host approval. Invoke the [native management review](isolation.md#manage-the-linux-sandbox) on a worker and retain the current session on refusal. Startup may offer the same repair directly on the terminal owner before the editor starts. Neither path performs the shutdown and exclusive handoff used by `/app install`. The standalone `loop doctor --offline --fix` needs the exclusive lease even when no repair is available.

### Offline actions

Use the host CLI for scripting, machine-readable status, previews, or maintenance before starting a conversation. Spell long option names in full. Workspace scope is selected from the terminal's current directory or its Git worktree root. Exit other Loop sessions in the same OS account before making offline changes. If exclusive maintenance is active, a new Loop session exits with code 1 before opening the workspace. `--dry-run` displays the resolved targets.

The default scope is `workspace` wherever a scope is accepted. Uninstall always uses user scope. Host prompts require both standard input and standard output on terminals. `--yes` confirms local cleanup, reset, or uninstall. Scratch recovery and native setup or removal require direct terminal review. Native changes may require administrator authentication. Closing review input or interrupting offline maintenance exits with code 130 and releases the lease. After approval, cleanup shows the current removal step while work is in progress. With redirected output, progress goes to stderr. Retry an interrupted purge with the same scope and profile to review the remaining targets.

After a workspace identity is attached to a different checkout, maintenance by workspace path follows the active attachment. If a profile override points to a checkout's `.loop` directory, workspace maintenance treats the profile files there as shared. Cleanup refuses recursive removal of a storage directory that contains the current checkout or another verified workspace. Status excludes that directory from its estimate and reports the reason.

| Command | Effect |
| --- | --- |
| `loop status [--json]` | Report the Python distribution state, native setup, storage locations, and allocated bytes for the current workspace and user storage. The workspace total overlaps the user total. Large or changing trees, unreadable workspace catalogs, and unverifiable storage paths produce a lower bound. Status identifies excluded paths such as settings aliases and stale scratch bindings. Each hard link counts toward the scan limit, and the linked file's bytes count only once. |
| `loop recover [--scope workspace\|user] [--session <id>] [--dry-run]` | Preview or approve copying eligible legacy macOS scratch into a fresh private generation. Keeps the original working files and saved conversation. |
| `loop doctor [--offline] [--fix]` | Check effective configuration, saved permission policy and its registry, native sandbox readiness, and backend model discovery. `--offline` skips the provider request. `--fix` offers a reviewed Linux setup or refresh when applicable. |
| `loop install [--skip-sandbox]` | Check the settings destination before offering native setup, then initialize user settings after setup succeeds. Use `--skip-sandbox` to initialize settings only, and the original package manager to install the executable itself. |
| `loop clean [--scope workspace\|user] [--keep-sandbox] [--dry-run] [--yes]` | Remove the selected Loop settings, policies, stored sessions, workspace registrations, and verified scratch. User scope also removes shared logs and offers to remove native setup. |
| `loop reset [--scope workspace\|user] [--purge] [--dry-run] [--yes]` | Restore the selected settings and permission defaults on next launch, including clearing interrupted permission enrollments. Keeps sessions, working files, and verification tasks by default. `--purge` removes the selected stored data. |
| `loop uninstall [--purge] [--keep-sandbox] [--dry-run] [--yes]` | Remove native setup and hand package removal to the original installer. Use `--purge` to remove user and workspace data as well. |

If a checkout was replaced at its registered path, run `loop doctor --offline` **before** starting an interactive session. Doctor can detect a mismatch against the recorded locator. [Startup can refresh that locator](workspace.md#catalog-resolution) and hide the mismatch.

Host doctor checks the saved central policy and only inspects an eligible checkout policy when the central file and import marker are absent. It does not import or compare the copies. After an [interrupted import](workspace.md#import-recovery), preserve the original before reset. Even a reset that keeps sessions can remove both the central workspace policy and the checkout's `.loop/permissions.yaml`. The import marker is selected for removal only on purge.

### Reading status

The top-level JSON fields are `version`, `installation`, `sandbox`, `directories` and `storage`. Missing distribution metadata yields `development` and `source checkout`. Otherwise the interpreter's package version accompanies `installed distribution`. Native health reports `state` (`ready`, `missing`, `stale`, `unavailable` or `unsupported`), `detail`, optional repair action `repair` (`install`, `refresh` or null) and Boolean `removable`. The directory keys are `configuration`, `data`, `state` and `workspace`.

Each of `storage.user` and `storage.workspace` reports `allocated_bytes`, Boolean `complete` and a `warnings` array when applicable. Text output uses [decimal storage units](reports.md#display-units), marks incomplete totals as partial, and shows at most three warnings per scope. The measurement walks the storage selected for purge, up to 100,000 entries per scope, and sums `st_blocks × 512` once per device and inode. Each scratch namespace has a separate 100,000-entry limit for unregistered generations. The workspace scan does not apportion shared databases by record. A successful status command returns 0 even for partial usage or an unavailable sandbox.

### Removal and installer handoff

Workspace scope selects the checkout and its still-bound registration. User scope includes retained IDs even without a verified location and considers checkout-local files only at verified registered locations. A registered checkout must have a canonical absolute path and match its saved locator. See [catalog resolution](workspace.md#catalog-resolution) for how that locator can change. Select central workspace directories only by canonical UUID. Verify external scratch against the stored binding and a recognized private namespace.

The plan pins each selected entry's parent and target device and inode. Verify current ownership and type without following the final link. A selected file must be regular with one link. Recheck at removal, refuse recursive deletion if mount inspection fails or finds a mount, and use the opened parent for removal. These checks cover selected roots. Purging a workspace data or bound scratch tree **deletes its contents**, including files saved there by hand. Only containers marked for empty removal are preserved when nonempty. The lease cannot stop unrelated writers and the checks do not freeze a tree during review.

When native removal applies, resolve it before deleting local storage. A failed or declined removal stops the plan. Reset never removes native setup, including with `--purge`. Remove verified external scratch before its owning workspace database. For workspace purge, prune the selected records from audit and telemetry before deleting the registration. For a reset that retains registrations, clear selected policy enrollments after removing the policy files. Each step can commit independently. Earlier removals survive a later refusal.

`--keep-sandbox` on user cleanup or uninstall retains the host sandbox and its hooks. Checked Linux removal retains the protected, inactive lock and capacity directories used by subsequent setup. Workspace cleanup removes records attributed to the workspace from the shared SQLite stores. Shared operational logs are retained until user cleanup. Reset and cleanup remove unpublished settings files left by interrupted writes in the selected scope. A purge removes verified scratch files and prunes empty generation folders and project-local `.loop` folders.

User purge also removes unpublished workspace rekey copies and prunes empty Loop scratch, workspace storage, and selected default profile folders. Cleanup retains custom profile directories and unrelated entries outside selected trees. Unregistered scratch generations stay in place because they may belong to another storage profile. A conflicting recorded binding can prevent the plan from being built. Set any `LOOP_CONFIG_HOME`, `LOOP_DATA_HOME`, and `LOOP_STATE_HOME` overrides in the shell to select a profile for maintenance.

Uninstall returns exit code 0 when the selected Loop-managed steps complete and prints the package-removal handoff. A failed operation returns 1, and a declined review returns 2. Remove the executable with the same installer and environment you used to install Loop. For example, run `pipx uninstall loop` for a pipx tool, `uv tool uninstall loop` for a uv tool, or `python -m pip uninstall loop` with the interpreter for a pip installation. On Linux, if systemd reports a stale view of Loop's boot unit, have an administrator reload the unit definitions with `sudo systemctl daemon-reload` before retrying removal or refresh.

### Recover retained scratch

When status finds a scratch directory with a changed identity, it reports the excluded directory and measures the verified storage. On macOS, `loop recover --dry-run` lists private external scratch candidates when the old record lacks a volume UUID, the inode matches, and the device number changed. Review the displayed paths and confirm they contain the working files you expect before approving a copy. Use `--session <id>` to select one binding or `--scope user` to review registered workspaces, including retained storage for checkouts that are unavailable.

Recovery needs enough free space for the copy. Stop other writers using the old directory before approving. Loop preserves ordinary files, their extended attributes, and the literal targets of symbolic links. Multiply linked regular files, unowned entries, special files and changes of device make the affected copy fail. The new generation keeps restricted scratch-name rules. Recovery records the reviewed original for future scoped purge. The original stays at its old path until cleanup.

Only active bindings with a current volume UUID are eligible. The old volume cannot be authenticated. Recheck the namespace, generation and files directory inodes, current device and volume UUID around the copy. Check source entry revisions and require the destination on the same volume. Revalidate the session database and replace the old binding conditionally. Discard a failed copy or a copy whose old binding no longer matches. An uncertain commit can leave a completed copy in place. Recovery handles each reviewed candidate separately and returns 1 for partial success. An empty selection returns 0.

Absolute links and paths embedded in files can still depend on the original. User-scope status reports generations without a binding in the selected profile as excluded storage. That includes unrecorded originals from earlier recoveries and scratch owned by other profiles. Unresolved bindings require their original filesystem identity for normal access or cleanup.

### Backend diagnosis

Offline mode or unavailable settings skip the backend check. Untrusted [diagnostic routing](providers.md#openai-compatible-endpoints) yields a warning without a request. Otherwise send one discovery GET to the configured endpoint's `/models` route with a three-second deadline and no redirects. Require an uncompressed catalog of at most 2 MiB. HTTP 404, 405 and 501 produce warnings because generation may still work. Authentication, connection and invalid catalog failures are errors. Host doctor returns 1 if native readiness remains unresolved after any repair or another check reports an error. Warnings alone do not fail it.

Each application runtime [selects and qualifies its command backend](isolation.md#platform-probes) before registering tools, even with `app.startup_diagnostics` off. That setting enables a separate advisory check by default, once before the main app takes input. It checks endpoint discovery and sandbox health and can offer reviewed repair in an interactive terminal.

Status inspects the installation alone. Startup diagnostics and live `/app doctor` inspect it again and reuse the service’s qualification result, including failure. The standalone `loop doctor` has no live result. When the installation reports ready, it selects, tests and closes a temporary backend even with `--offline`. Any other installation state returns its own finding before a probe. Recheck health after repair.

For example, `loop status` can report `ready` and exit 0 while `loop doctor --offline --fix` fails the core probe and exits 1. Doctor then reports `unavailable`, preserves `removable` and sets `repair` to null. It advises retrying in a normal terminal. There is no repair prompt for a failed probe alone. A failed optional macOS terminal check leaves the core result ready.

On macOS, installation readiness checks for an executable `/usr/bin/sandbox-exec`. Linux checks the protected installation and listener. Verified absence offers `install`. A different retained runtime reports `stale` and offers `refresh`, even when the protocol remains compatible. Incomplete setup or invalid listener authority can also offer `refresh` with state `unavailable`. An inaccessible record, different account, pending boot unit reload, inspection timeout or boot recovery in progress can require intervention or a retry without a repair offer.

Declining a repair or encountering an unavailable endpoint leaves the conversation and local commands available under their existing permissions. Sandboxed commands require a qualified native sandbox.
