# Workspace identity and startup

[Wiki](README.md) · [Configuration](configuration.md) · [Sessions](sessions.md) · [Maintenance](maintenance.md)

## Contract

A workspace is the Git working tree or, without Git, the directory of launch. A profile holds the workspace catalog, user policy, audit and telemetry. Resolve an active workspace to a durable ID before opening its sessions and policy. A path is a location and a locator is a move hint. The catalog owns identity independently of telemetry. Its [resolution order](#catalog-resolution) matters when a directory is replaced.

| Transition | Required effect |
| --- | --- |
| Start | Take the shared application lease, resolve profile and workspace, reject storage overlap, initialize the catalog, load scoped settings, policy and stores, and expose the runtime only after its consumers and command providers are ready. |
| Partial failure | Unwind acquired resources, including the previous logging setup. Surface cleanup failure. Never continue with a partially replaced runtime. |
| Switch | Stop and close the previous runtime before rebuilding services for the target. For a recoverable failure rebuild the previous workspace. A shutdown or failed rollback ends the transition. |
| Quit | Prevent new work, settle execution, close resources, then release the lease. An offline operation obtains its own lease. |
| Import | Preserve source files and avoid duplicating completed transfers on retry. Once marked complete, use central storage for migrated data. Check the [recovery limits](#import-recovery) for the identity exception and incomplete writes. |

## Acceptance

| Scenario | Required observation | Enforcement | Checks |
| --- | --- | --- | --- |
| `workspace.identity` | Attach a moved checkout and retain the saved ID. Forget the mapping and retain its data. Rekey a copy and keep both identities distinct. | [workspace commands](../../src/loop/workspace/commands.py), [workspace models](../../src/loop/workspace/models.py), [repository](../../src/loop/workspace/repository.py) | [unit · repository](../../tests/unit/workspace/test_repository.py "test_repository_attach_forget_rekey_and_conflicts"), [unit · workspace commands](../../tests/unit/workspace/test_commands.py), [unit · workspace](../../tests/unit/workspace/test_workspace.py) |
| `workspace.rollback` | Fail registration or a recoverable switch and observe disposal, logging restoration and a usable previous workspace after switch rollback. | [main](../../src/loop/main.py), [runtime](../../src/loop/application/runtime.py) | [unit · main](../../tests/unit/test_main.py "test_run_application_restores_workspace_when_switch_rebuild_fails"), [unit · runtime](../../tests/unit/application/test_runtime.py) |
| `workspace.storage` | Reject overlap between a workspace and protected storage. Retry an interrupted legacy import without deleting source records or enabling checkout-supplied host services. | [application paths](../../src/loop/application/paths.py), [migration](../../src/loop/application/migration.py), [SQLite store](../../src/loop/session/store/sqlite.py), [telemetry](../../src/loop/telemetry/adapters/sqlite.py), [audit](../../src/loop/permissions/audit.py), [logging](../../src/loop/telemetry/logging.py), [hashing](../../src/loop/utils/hashing.py) | [unit · migration](../../tests/unit/application/test_migration.py "test_migration_coordinates_owned_importers_and_copies_policy"), [unit · application paths](../../tests/unit/application/test_paths.py), [unit · repository](../../tests/unit/workspace/test_repository.py), [unit · telemetry](../../tests/unit/telemetry/adapters/test_sqlite.py), [unit · audit](../../tests/unit/permissions/test_audit.py), [unit · logging](../../tests/unit/telemetry/test_logging.py) |

## Implementation and limits

The installed command, [repository launcher](../../main.py) and `python -m loop.main` share a launcher. Explicit host arguments select CLI dispatch before the interactive runtime. The synchronous launcher owns its event loop. An async host awaits `run_application_async()`. The separate [minimal chat example](instructions.md#implementation-and-limits) currently fails during composition. Runtime services are replaceable as a group. Do not retain a previous workspace’s bound tool or backend consumers across a switch.

Interactive startup reads the launch environment and [settings](configuration.md), including the launch directory's nearest `.env` up the tree. Resolve the starting directory and use the nearest ancestor including itself with an existing `.git` marker, file or directory. Keep the starting directory as the active directory within that root. After catalog initialization load the user and project settings, run any legacy import and then compose the runtime. Switching reuses the process environment and profile. A switch request resolves its target before shutdown, holds a nonblocking switch guard through the transition and releases it even on failure. Rebuilding the previous runtime does not undo a catalog registration already committed during resolution.

Publish process telemetry after command registration. Keep it through command cleanup and restore the previous owner before closing the adapter. A failed startup rollback prevents another recovery attempt. Close only after conversation execution settles and on the owning event loop for asynchronous resources. Cleanup is idempotent and attempts all acquired resources even after an individual failure. A cancellation waits for cleanup to settle.

## Storage and location commands

The application uses one active workspace per process. Sessions and workspace policies belong to that workspace. User policy, the workspace registry, telemetry, the audit database and `app.log` are shared across workspaces.

Run `/app dirs` to see existing paths. A missing or blank override selects the platform's user directory for `loop`. Other values must be absolute after home expansion. Resolve aliases. The roots may coincide with one another. Startup and doctor check each root and the account scratch directory for overlap with the checkout in either direction, including existing directory identity. Move the conflicting storage or choose a disjoint workspace.

| Root override | Contents relative to the root |
| --- | --- |
| `LOOP_CONFIG_HOME` | User `config.toml` and `permissions.yaml`. The workspace settings override stays at `.loop/config.toml` in the checkout. |
| `LOOP_DATA_HOME` | `workspaces.db` and, under `workspaces/<workspace-id>/`, `sessions.db` and `permissions.yaml`. |
| `LOOP_STATE_HOME` | `telemetry.db`, `audit.db` and `app.log`. |

New CLI sessions keep working files in a private directory under `~/.loop-scratch` or under `scratch` below `LOOP_DATA_HOME`. Loop prefers a path without whitespace and requires a location outside the checkout. Quote `$TMPDIR` in shell commands so they work with either path. Existing sessions reopen their recorded working directories while those locations remain safe and outside the active checkout.

### Catalog resolution

The SQLite catalog uses WAL and full synchronization. A `workspaces` row holds `workspace_id`, `name`, `name_source`, `created_at_ns` and `updated_at_ns`. A `workspace_locations` row holds `location_id`, the workspace ID, a unique `canonical_path`, optional `locator_kind` and `locator`, `first_seen_at_ns`, `last_seen_at_ns` and `status` (`active` or `inactive`). Timestamps are epoch nanoseconds. Normal discovery resolves a workspace in this order under an immediate transaction.

1. An active exact path currently wins. Startup refreshes last seen and locator. **Identity limit.** Even a replacement directory with a different locator can reopen the old sessions and select the old workspace policy. The stronger [maintenance check](maintenance.md#offline-actions) only detects a mismatch while the old locator remains recorded. Do not rely on startup to distinguish reused checkout paths.
2. With no path match, use a unique active locator match only when the old path no longer exists. Update the path and last seen. The hint is ASCII `device:inode` from the directory stat, tagged `posix_inode` on macOS and Linux. It can be missing, reused or changed by moving to another filesystem. There is no persistent macOS bookmark. An ambiguous hint cannot pick a winner.
3. Otherwise try the oldest workspace row from a distinct checkout-local `.loop/workspaces.db`. An unreadable SQLite catalog supplies no identity. A matching legacy ID with a still-existing active path elsewhere requires rekey. A missing former path permits relocation. With no legacy row create a UUIDv4. New names come from the directory or default to `Untitled workspace`.

Only the confirmed locator move automatically refreshes a directory-derived name or upgrades a default name. User names stay fixed. The repository also allows a trusted provider or remote to refresh its own name and a non-default source to replace a default.

### Location controls

- `/workspace` or `/workspace show` looks up the current ID. `/workspace list` shows active locations ordered by name and ID. `/workspace rename <name>` saves a trimmed nonempty user name.
- `/workspace attach <path> [workspace-id]` discovers the workspace normally without an ID. With an ID, confirm associating the exact resolved directory with that known identity. Refuse an active path belonging to another ID or another existing active location for this ID. Deactivate prior mappings before attaching.
- `/workspace forget <id-or-path>` deactivates a location mapping without deleting the workspace's stored data.
- `/workspace rekey <path>` gives a copied workspace a fresh identity while retaining the original identity and data.
- `/workspace switch <id-or-path>` tries an active ID first, then discovery from an existing directory. On a recoverable failure Loop attempts to rebuild the previous workspace. A rollback failure ends the switch.

**Runtime lifetime.** A failed lookup before teardown keeps the running workspace. After teardown, a successful switch, a switch back and a recoverable failure that restores the prior workspace all construct fresh configuration and permission managers. This also applies when switching to the same ID. Reuse the launch environment and profile, read the selected files again and start without the previous runtime’s session settings, permission defaults or in-memory grants. Durable policy and saved conversations remain in their stores. Choosing `/new` or `/resume` within a running workspace keeps the managers.

For example, save `app.yolo=true` as a trusted user setting and override it with session `false`. A new conversation still has automatic approval off. A rebuilt workspace can announce automatic approval as active again, including after recovering the prior workspace. Trust validation and managed restrictions still apply. A restored workspace means restored location, without a promise of the prior in-memory authority.

### Rekey and legacy import

Forget and rekey require confirmation. Serialize rekey using a nonblocking process lock. Choose a new UUIDv4 and find the previous ID by the active registered path or legacy identity. A copied checkout with neither has no implicit source for central data. If the previous UUID has a storage directory, copy into an unused `.<new-id>.rekey.tmp` staging directory, take a consistent SQLite backup of sessions and rewrite each top-level session `workspace_id`. Publish the directory before committing the catalog. Roll back the copy if catalog registration fails. A missing source directory requires no copy. Leave the old identity and data available. The new ID has its own [policy enrollment](permissions.md#policy-storage-and-recovery). Copying policy bytes does not enroll their generation for the new ID.

**Working files after rekey.** A database backup includes working-directory records, but lookup requires both workspace ID and session ID. The rewritten conversation therefore has no matching working-directory binding in the new workspace. Its lock namespace is independent. Normal first-use rules apply, including legacy adoption if eligible. Otherwise it receives fresh working storage. This holds for both absolute and store-relative bindings. The original workspace still owns its files. Use the original session for work that depends on them.

A separate one-time import reads the checkout's `.loop` directory in the following order. Preserve sources and skip aliases of the corresponding destination.

| Legacy source | Transfer and retry |
| --- | --- |
| `sessions.db` | Only if the destination is absent, use SQLite backup to a temporary file and replace the destination. No merge into existing sessions. |
| `permissions.yaml` | Skip the user policy and any existing destination. If a parsed mapping has either backend option key, clear both to `backend_options: []` and `command_backend_options: {}` before writing. Preserve undecodable or unparseable input for [policy recovery](permissions.md#policy-storage-and-recovery). |
| `telemetry.db` | Bind new records to this workspace. Remap their payload IDs in the same transaction. |
| `permissions-audit.jsonl` | Bind records to this workspace in a separate transaction. Malformed JSON aborts it. |
| `app.log` | Append missing lines under the destination lock using a stable identity across checkout moves. |

### Telemetry transfer

The source `telemetry_records` table must include `record_id`, `timestamp_ns`, `observed_ns`, `signal`, `event_name`, `event_sequence`, `attributes` and `schema_version`. The importer checks column names without gating on the source SQLite `user_version` or the record's `schema_version` value. It copies shared fields, including optional `severity`, `session_id`, `message_sequence`, `trace_id`, `span_id`, `parent_span_id` and `payload_sha256`. It overrides `workspace_id` and ignores unknown columns.

Skip an existing `record_id` anywhere in the profile before looking up its payload. For every new record with a non-null `payload_id`, find that ID in the source `telemetry_payloads`. Copy `encoding`, `size_bytes` and `payload` unchanged into a new row and use its generated ID. Two new records sharing an old payload receive separate copies. Unreferenced payloads stay behind. There is no digest verification on import. A missing referenced row or failed insert rolls back the batch.

The **destination** uses SQLite `user_version` 1. Initialization rejects a newer version. For a compatible older database it adds a missing `workspace_id` column and workspace time index, fills null workspace IDs from the initializing workspace and removes the top-level `workspace.root` attribute from readable JSON objects. This upgrade runs before source transfer. Imported attributes can still contain legacy paths.

### Audit and log identities

Both readers translate CRLF and bare CR to LF. Preserve spaces and include the final LF in the hash input when present. Leave an unterminated last line unterminated. Compute lowercase hexadecimal SHA-256 on UTF-8 text before reformatting JSON.

- **Audit** requires strict UTF-8 and a JSON object per line. Use a truthy `record_id` or hash the translated line alone. Ignore duplicate IDs across the profile, even across workspaces. Absent `timestamp_ns` and `process_id` default to zero, `event_name` to `permission.legacy`, `payload` to `{}` and `schema_version` to 1. Store the payload as compact JSON with sorted keys.
- **Log** replaces invalid UTF-8 with U+FFFD. Hash `<workspace-id>:<line-number>:<line>` with literal colons and a one-based decimal line number. For example, the first `{}` line with CRLF for workspace `w` hashes the bytes `w:1:{}\n` where `\n` is one LF byte. A standalone import without a workspace ID uses the resolved source path instead. Under `app.log.lock`, skip `migration_id` values retained in destination `app.log*` files excluding `*.lock`. Write the new ID and current workspace ID onto JSON objects. Wrap other JSON values as `message` with `level` set to `UNKNOWN`. For malformed JSON use the line without its terminator as the message.

### Import recovery

After processing eligible sources Loop tries to create an empty private `.loop/.central-storage-v1` file. With no source it creates no marker. An existing marker suppresses all five transfers, including later arrivals. It carries no workspace ID. The current `.loop/config.toml` remains a project setting.

**Identity exception.** [Catalog discovery](#catalog-resolution) still consults `.loop/workspaces.db` before the importer checks the marker. Opening a marked checkout under a fresh profile can therefore adopt the legacy ID even though the session and policy transfers are skipped.

A failure before marking can leave earlier stores committed. A failed marker write can leave a completed transfer eligible again. Retry skips existing session and policy files, known database IDs and retained log IDs. Rotating away the only log copy or changing a source line or its position can lead to another append.

**An interrupted policy copy needs review.** Loop writes directly to a newly created destination. Even an empty or truncated file blocks another copy, and a retry can write the marker before runtime policy validation. Preserve both versions before any reset. Use [host doctor](maintenance.md#offline-actions) to check the saved policy and follow [policy recovery](permissions.md#policy-storage-and-recovery) for invalid files. Compare the files with the backend option clearing rule above. A valid policy and a marker alone cannot establish that every rule transferred.
