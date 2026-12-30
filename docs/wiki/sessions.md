# Sessions and recovery

[Wiki](README.md) · [Conversation](conversation.md) · [Context](context.md) · [Reports](reports.md)

## Contract

The session is the ordered record of conversation items and events. Persist progress before acknowledging durable input. A second writer must fail on a stale revision. A second executor must fail to acquire ownership. Neither conflict licenses overwriting another run. A read, including a declined recovery, preserves activity time.

Allocate a fresh UUIDv7 at creation so early records share the session identity. Save on first durable admission or history, carrying earlier in-memory choices. On restart bind to the same workspace, validate the logical snapshot and its artifacts, settle abandoned interaction ownership, then resolve the unfinished run before redelivering ordinary waiting work. An old permission decision is display data only.

## Acceptance

| Scenario | Required observation | Enforcement | Checks |
| --- | --- | --- | --- |
| `sessions.concurrency` | Load twice. Save one copy and reject the stale copy. Reject a concurrent executor without altering either history. | [session manager](../../src/loop/session/session_manager.py), [store adapter](../../src/loop/session/store/adapter.py), [SQLite store](../../src/loop/session/store/sqlite.py) | [unit · session manager](../../tests/unit/session/test_session_manager.py "test_async_session_commit_rejects_a_stale_revision_without_publishing"), [unit · SQLite store](../../tests/unit/session/store/test_sqlite.py) |
| `sessions.dispatch` | Reopen a pending dispatch with revised project guidance. Retain the baseline, replay the revision after the second message and reject a pending ID pointing to the first dispatch. | [session](../../src/loop/session/session.py), [window](../../src/loop/session/window.py), [instructions](../../src/loop/instructions/models.py) | [unit · session](../../tests/unit/session/test_session.py "test_session_archive_validates_dispatch_replay_boundaries"), [unit · window](../../tests/unit/session/test_window.py), [architecture · examples](../../tests/architecture/test_documentation.py) |
| `sessions.restart` | Crash after queue delivery but before consumption. Restore the input once after recovery. Persist consumption with the message. | [session](../../src/loop/session/session.py), [session models](../../src/loop/session/models.py), [conversation controller](../../src/loop/conversation/controller.py) | [unit · conversation controller](../../tests/unit/conversation/test_controller.py "test_controller_restores_and_records_durable_input_delivery"), [unit · session](../../tests/unit/session/test_session.py) |
| `sessions.rewind` | Rewind a consumed message, save and reopen. Keep the queued text in events, close removed admissions and redeliver only unrelated waiting input. | [session](../../src/loop/session/session.py), [session manager](../../src/loop/session/session_manager.py) | [unit · session](../../tests/unit/session/test_session.py "test_session_rewind_removes_subsequent_consumptions_and_preserves_waiting_inputs") |
| `sessions.effects` | Reopen a batch with a result, a started call without a result and an undispatched call. Keep the result, assess each call in order and require a fresh decision before repeating an uncertain effect. | [session](../../src/loop/session/session.py), [runner](../../src/loop/agent/runner.py) | [unit · runner](../../tests/unit/agent/test_runner.py "test_runner_skips_completed_calls_in_a_partially_recovered_batch"), [unit · session](../../tests/unit/session/test_session.py) |
| `sessions.title` | Accept a manual rename while an automatic title is pending. The manual choice wins. | [naming](../../src/loop/session/naming.py), [session manager](../../src/loop/session/session_manager.py), [session commands](../../src/loop/session/commands.py) | [unit · session manager](../../tests/unit/session/test_session_manager.py "test_async_automatic_name_does_not_overwrite_a_user_rename"), [unit · naming](../../tests/unit/session/test_naming.py) |
| `sessions.identity` | Generate independent session identities. Keep metadata alone from creating history. Reject a reference that disagrees with its stored bytes on either adapter. | [identifiers](../../src/loop/utils/identifiers.py), [session](../../src/loop/session/session.py), [memory](../../src/loop/session/store/memory.py), [SQLite store](../../src/loop/session/store/sqlite.py) | [unit · memory](../../tests/unit/session/store/test_memory.py "test_store_rejects_contentless_reference_metadata_that_disagrees_with_an_artifact"), [unit · identifiers](../../tests/unit/utils/test_identifiers.py), [unit · SQLite store](../../tests/unit/session/store/test_sqlite.py) |
| `sessions.sources` | Reopen two file attachments with identical bytes. Share storage, retain separate handles and deny continuation only for the newly protected path. | [SQLite store](../../src/loop/session/store/sqlite.py), [reference restoration](../../src/loop/session/session_manager.py), [cached operations](../../src/loop/tools/web.py) | [unit · artifact ownership](../../tests/unit/session/store/test_sqlite.py "test_store_rolls_back_artifacts_and_collects_released_content"), [unit · cached access](../../tests/unit/tools/test_web.py), [unit · session manager](../../tests/unit/session/test_session_manager.py), [architecture · attachment](../../tests/architecture/test_documentation.py) |
| `sessions.scratch` | Resume saved working files from a new process. Serialize recovery with an active export. Release memory-only storage when its owner closes. | [session manager](../../src/loop/session/session_manager.py), [SQLite store](../../src/loop/session/store/sqlite.py), [memory](../../src/loop/session/store/memory.py) | [unit · session manager](../../tests/unit/session/test_session_manager.py "test_session_working_directory_follows_selection_and_saved_resumes"), [integration · scratch](../../tests/integration/session/test_scratch.py), [unit · memory](../../tests/unit/session/store/test_memory.py) |
| `sessions.approval` | Enable automatic approval and turn it off again during review of an uncertain retry. Reject the old answer at admission and keep recovery pending. | [runner](../../src/loop/agent/runner.py), [permissions manager](../../src/loop/permissions/manager.py), [session manager](../../src/loop/session/session_manager.py) | [unit · runner](../../tests/unit/agent/test_runner.py "test_uncertain_retry_rejects_changed_yolo_generation"), [unit · session manager](../../tests/unit/session/test_session_manager.py) |
| `sessions.migration` | Load an embedded preview with its complete snapshot. Commit the converted session and referenced bytes together. Reject incomplete data and concurrent changes without a partial upgrade. | [session](../../src/loop/session/session.py), [SQLite store](../../src/loop/session/store/sqlite.py) | [unit · SQLite store](../../tests/unit/session/store/test_sqlite.py "test_store_migrates_legacy_references_atomically_on_load") |
| `sessions.timeline` | Accept an unpresented tool call. Reject duplicate item events, consumption of different text and transitions that settle an input or interaction twice. | [session](../../src/loop/session/session.py), [session models](../../src/loop/session/models.py), [items](../../src/loop/models.py) | [unit · session](../../tests/unit/session/test_session.py "test_session_deserialization_rejects_invalid_lifecycle_event_timelines") |

## Implementation and limits

The library manager defaults to memory. The CLI uses SQLite. The logical reader accepts versions 1–14 and 16–21, migrates 1–14 and 16–18, and writes version 21. **Compatibility gap.** Version 15 had a writer but is rejected. Distribution and a requirement to open those files remain unresolved. Keep originals intact. A representative authorized fixture, inspection and actual load with interrupted work are needed to resolve support. Archive export has no in-app import path.

## Record format

The current compact JSON object has integer `version`, string `id`, nullable `name` and `name_source`, ordered `messages`, `events`, `compactions`, `windows` and `dispatches`, nullable `pending_dispatch`, integer `tokens`, nullable `usage_boundary`, `model`, `context_window`, optional `model_preference`, nullable `workspace_id` and `instruction_working_directory`, and `active_skills` as pairs of name and definition path. Keep timestamps in UTC and convert for local display. Logical migration belongs here even if a different store is used.

Require a nonempty ID, a nonnegative token count and a positive capacity when supplied. Exclude Booleans from those counts. A supplied workspace ID must be nonempty. The optional `model_preference` contains a nonempty model ID and nullable `reasoning_effort`. Each message envelope has `type` and `data`. Its optional `data.metadata` can carry `response_id`, `model` and `usage` for the whole response. Avoid [counting that usage](reports.md#usage-and-coverage) once per item.

| Type | Payload and pairing |
| --- | --- |
| `message` | Role, content and any context references. A reference records kind, path, source and fragment as applicable, total and included bytes, truncation, optional tail boundary, handle, cursor, version and media type. |
| `reasoning` | Content, optional summary, encrypted content, status and provider ID. Never synthesize opaque data from visible text. |
| `tool_call` | Call ID, tool name and argument string, optional provider ID and retained-output target. The runner stores `{}` and clears the target for private arguments, including terminal control. The original arguments remain available for the live invocation only. |
| `tool_result` | Call ID, output and artifacts. For recovery scan backwards and pair each call with the nearest still-unmatched later result of that ID. An artifact records handle, source, reloadability and any file or listing sources. |

### Attachment records

Omit `message.data.context` for no attachments. Otherwise write an ordered array of objects like this first occurrence of [two files with identical bytes](#sqlite-storage). Use the project-relative display path, here for 5,120 letters A with a 3,072-byte head and 1,024-byte tail. Byte coordinates are zero-based. The first [continuation](results.md#read-bounded-text) starts at the end of the head.

```json
{
  "kind": "file",
  "path": "A.txt",
  "file_sources": [
    "/w/A.txt"
  ],
  "size_bytes": 5120,
  "included_bytes": 3072,
  "tail_start_byte": 4096,
  "truncated": true,
  "handle": "6e52bffce7f54ecbb096c176a97f247c",
  "next_cursor": "WzEsIjZlNTJiZmZjZTdmNTRlY2JiMDk2YzE3NmE5N2YyNDdjIiwzMDcyXQ",
  "version": "sha256:05014e32c06367e43d69f0cb267c78b645c85380f1087c899c41de87cc887451",
  "media_type": "text/plain"
}
```

- `kind` is `file` or `directory`. Omit absent `fragment` (heading string), `source_path` (virtual path for stale-section checks), `tail_start_byte` (integer) and `file_sources` (absolute physical path strings without NUL). Use `file_sources` for listing authority on directories. An absent source list records unknown provenance. An empty array records no filesystem dependency. Never infer a grant from the display path.
- Require a handle and version even when the preview fits. Write `next_cursor` as null for an untruncated occurrence. Write `media_type` as a MIME string or null. Reject inconsistent [range, handle and cursor metadata](instructions.md#reference-identity).
- Store complete bytes separately. Exclude `content`, `tail_content`, `payload_start_bytes`, `reused` and `payload_redacted` from the occurrence. A logical message can decode without the blob, but reopening the saved session requires verified bytes for every reference.

### Saved model windows

A window requires nonempty `id` and `model`, string `route`, `layout` (`leading`, `inline` or `suffix`), `settings`, `baseline` and ordered `tools`. Track nullable `initial_reasoning_effort` and `checkpoint_id`, Boolean `follows_default` (default false) and `provider_state_start` (omit zero, at most message count). A tool has `name`, `description`, JSON Schema `parameters`, `strict` (default true) and optional usage `instructions` (omit when null). Settings require `agent_name`, allow nullable `file_input_mode` (`text` or `native`) and carry the [four command durations](configuration.md#command-and-execution-settings). Resolve omitted waits within the cap. Discard a legacy `timezone` pin. Reject unknown window, settings, dispatch and revision fields.

The base route is the backend class name, a colon and the normalized endpoint. Use an empty endpoint without a base URL. Otherwise lowercase scheme and authority, strip user information and trailing path slashes, retain path case and omit query and fragment. For the OpenAI adapter, if either organization or project environment value is nonempty, append a colon and the lowercase SHA-256 hex of the ASCII-escaped UTF-8 JSON pair `[OPENAI_ORG_ID, OPENAI_PROJECT_ID]` in that order, using null for absent entries and one space after the comma. The route binds provider state to its deployment. A URL alone is insufficient.

Both baseline and revision snapshot keep `content`, integer `generation`, nullable `working_directory`, ordered `active_skills` pairs, ordered `sections`, `digest` and nullable `suffix`. Persist stable instructions without a transient suffix. Each section carries `kind`, `content` and nullable `source`, `reference` and `name`. A captured file uses the five reference fields in the [pending example](#pending-dispatch-example). Its digest covers the original capture before rendering. Use unprefixed lowercase SHA-256 hex over UTF-8 for instruction digests. Reject a baseline with a nonempty suffix or a digest inconsistent with its content. File captures independently validate their content digest.

A dispatch requires nonempty `id` and `window_id` and a zero-based message boundary `position`. Keep nullable `revision` (`snapshot` plus exact rendered `content`), nullable `reasoning` (an object with nullable `effort`) and `reasoning_after_checkpoint` (default false). Store the pending dispatch ID separately. [Window construction](context.md#checkpoint-coverage-and-replay) owns the projection. Keep [request and run metrics](reports.md#saved-metrics) with their events.

### SQLite storage

| Table | Columns and relationships |
| --- | --- |
| `sessions` | Text primary key `id`, text `name`, `name_source`, `created_at`, `updated_at` (ISO timestamps in UTC), integer `message_count`, text `session` (logical JSON), integer `revision`. |
| `reference_artifacts` | Text primary key `digest` (`sha256:` plus lowercase hex), unique text `handle`, nonnegative integer `size_bytes`, blob `content`. |
| `session_reference_artifacts` | Text pair `session_id` and `digest` as primary key. Cascade session deletion and restrict deletion of referenced bytes. |
| `working_directories` | Text pair `workspace_id` and `id` as primary key, text `generation`, integer `device` and `inode`, integer flags `retired` and `ordinary_names` (0 or 1), nullable text `volume_uuid`. |

On physical upgrade inspect columns. Add missing revision at 1, `ordinary_names` at 0 and `volume_uuid` at null. Add missing name columns and backfill rows missing either value from the readable snapshot, falling back to an initial title and source. Leave unreadable snapshots intact. On load by ID require the stored artifact. Verify byte count and identity and share immutable bytes until all associations are gone.

**Identical bytes from different sources.** Attach `A.txt` and `B.txt`, each containing 5,120 ASCII letters A. Their [digest](instructions.md#reference-identity) is identical. Store one blob and one session-to-digest association. Keep the first stored handle on the blob, but preserve each independently captured handle, cursor and original sources in its message. On reopen, verify the bytes by digest and restore the cache entry for each handle with its own authority. With a new hard denial for A, a [cached continuation](results.md#read-bounded-text) at byte 3,072 for A fails with `tool.denied`. B can still continue under its own read permission. Never use a shared digest or the blob’s handle to inherit another path’s access.

For a supplied session object, missing bytes may instead be seeded from complete inline content, including an empty snapshot, after verifying digest and exact byte length. Reference activation alone must not publish the session. A scratch binding has its own lifetime. Physical indexes, locking and blob layout are storage concerns, independent of logical versions.

A new session starts at revision 0. Skip a history-free initial save. Insert revision 1 only into a vacant identity, then compare and advance by one per successful save. A missing row on update or an existing row on insertion is a conflict. An older physical table lacking revisions starts its existing rows at 1. In SQLite, preserve activity time for bookkeeping and unchanged serialized content. Publish the new in-memory revision only after the store succeeds.

Execution excludes a competing manager or foreground owner by store scratch namespace and session ID. At first entry acquire the nonblocking private directory lock under `.locks`, keyed by the SHA-256 hex digest of the UTF-8 session ID. On contention return a session execution conflict and release provisional ownership. Reentrant work can share its authorized owner. A detached job retains the manager’s binding and lock while allowing that manager a new foreground turn when only jobs remain. Release resources on the last exit. This is separate from compare-and-save and [workspace rekey](workspace.md#rekey-and-legacy-import).

For example, an idle export waiting for a replacement decision still owns the session. A second manager attempting recovery gets `SessionExecutionConflictError` immediately. It cannot revoke the first manager’s question. After owner death the next successful open revokes the abandoned request once. A successful answer or refusal instead records settlement by the live owner.

## Snapshot example

This complete logical fixture models a crash between presenting two calls. The model response has already committed both calls. Only the first has entered the presentation timeline. IDs and times are illustrative.

```json
{
  "version": 21, "id": "demo", "name": null, "name_source": null,
  "messages": [
    {"type":"message","data":{"role":"user","content":"Check two clocks"}},
    {"type":"tool_call","data":{"call_id":"a","name":"get_current_datetime","arguments":"{}","id":null}},
    {"type":"tool_call","data":{"call_id":"b","name":"get_current_datetime","arguments":"{\"timezone\":\"UTC\"}","id":null}}
  ],
  "compactions": [], "windows": [], "dispatches": [], "pending_dispatch": null,
  "tokens": 0, "usage_boundary": null, "model": null, "context_window": null,
  "workspace_id": null, "instruction_working_directory": null, "active_skills": [],
  "events": [
    {"id":"e1","created_at":"2026-01-01T12:00:00Z","type":"conversation_item","item_index":0},
    {"id":"e2","created_at":"2026-01-01T12:00:01Z","type":"conversation_item","item_index":1}
  ]
}
```

Expect `resolve_uncertain_tools`. Call `a` is `outcome_unknown` even though it has no execution start. Call `b` is `not_started`. Removing event `e2` makes both unstarted. With a matching result for `a`, only `b` needs dispatch.

IDs within windows and within dispatches must be unique. Checkpoint references must resolve. Dispatch positions cannot go backwards, precede their checkpoint or exceed the message count. A non-null pending dispatch identifies the last dispatch. The nullable usage boundary is an integer from zero through message count, never a Boolean. Reject unknown item discriminators and non-integer or unsupported versions before mutation.

### Pending dispatch example

This reduced version 21 fixture isolates two inline dispatches. The first saw `Brief`. The user added a second message and the project file changed to `Verbose`. Dispatch `b` was admitted but has no completed response. Recovery selects `query_model`. Project the [baseline](context.md#baseline-rendering), both user messages and the saved revision in that order. Keep the revision on a compatible retry even if the file changes again. Setting `pending_dispatch` to `a` instead must fail.

Use the [section identity](instructions.md#project-instructions) of kind `agents`, source `/w/AGENTS.md` and absent name for both captures. Write the [revision](context.md#checkpoint-coverage-and-replay) as shown, with a newline inside each tag, literal non-ASCII and one space after each JSON separator. Order replacements by the new sections and removals by the previous sections. Keep the rendered string for replay.

```json
{
  "version": 21,
  "id": "s",
  "name": "Explain",
  "name_source": "initial",
  "messages": [
    {"type":"message","data":{"role":"user","content":"Explain"}},
    {"type":"message","data":{"role":"user","content":"Include examples"}}
  ],
  "compactions": [],
  "windows": [
    {
      "id": "v",
      "route": "OpenAIBackend:http://localhost:8000/v1",
      "model": "m",
      "layout": "inline",
      "settings": {
        "command_job_runtime_limit_seconds": 3600.0,
        "command_max_wait_seconds": 180.0,
        "command_default_initial_wait_seconds": 30.0,
        "command_default_poll_wait_seconds": 60.0,
        "agent_name": "Loop",
        "file_input_mode": null
      },
      "baseline": {
        "content": "Brief",
        "generation": 1,
        "working_directory": "/w",
        "active_skills": [],
        "sections": [
          {
            "kind": "agents",
            "content": "Brief",
            "source": "/w/AGENTS.md",
            "reference": {
              "workspace_id": "w",
              "workspace_relative_path": "AGENTS.md",
              "captured_absolute_path": "/w/AGENTS.md",
              "content_digest": "ac40ae1e8d41291c59c7f09640725d31f88930b2074aad8adb17959d97bc1497",
              "captured_content": "Brief"
            },
            "name": null
          }
        ],
        "digest": "ac40ae1e8d41291c59c7f09640725d31f88930b2074aad8adb17959d97bc1497",
        "suffix": null
      },
      "tools": [],
      "initial_reasoning_effort": null,
      "checkpoint_id": null,
      "follows_default": false
    }
  ],
  "dispatches": [
    {"id":"a","window_id":"v","position":1,"revision":null,"reasoning":null,"reasoning_after_checkpoint":false},
    {
      "id": "b",
      "window_id": "v",
      "position": 2,
      "revision": {
        "snapshot": {
          "content": "Verbose",
          "generation": 2,
          "working_directory": "/w",
          "active_skills": [],
          "sections": [
            {
              "kind": "agents",
              "content": "Verbose",
              "source": "/w/AGENTS.md",
              "reference": {
                "workspace_id": "w",
                "workspace_relative_path": "AGENTS.md",
                "captured_absolute_path": "/w/AGENTS.md",
                "content_digest": "2cd57109145ab1cb603c7417e2c382756f332d0fc0f9a43b4d461f7d55f5a09f",
                "captured_content": "Verbose"
              },
              "name": null
            }
          ],
          "digest": "2cd57109145ab1cb603c7417e2c382756f332d0fc0f9a43b4d461f7d55f5a09f",
          "suffix": null
        },
        "content": "<instruction_revision>\n{\"replace\": [[\"agents:0a95c22b44f0d094d987395a\", \"Verbose\"]], \"deactivate\": [], \"order\": [\"agents:0a95c22b44f0d094d987395a\"]}\n</instruction_revision>"
      },
      "reasoning": null,
      "reasoning_after_checkpoint": false
    }
  ],
  "pending_dispatch": "b",
  "tokens": 0,
  "usage_boundary": null,
  "model": "m",
  "context_window": 8192,
  "workspace_id": "w",
  "instruction_working_directory": "/w",
  "active_skills": [],
  "events": [
    {"id":"e1","created_at":"2026-01-01T00:00:00Z","type":"conversation_item","item_index":0},
    {"id":"e2","created_at":"2026-01-01T00:00:01Z","type":"run_started","run_id":"r","started_at":"2026-01-01T00:00:01Z"},
    {"id":"e3","created_at":"2026-01-01T00:00:02Z","type":"conversation_item","item_index":1}
  ]
}
```

### Legacy attachment example

This synthetic version 7 input tests a multibyte boundary. It is a read fixture. New records use the [current attachment format](#attachment-records).

```json
{
  "version": 7, "id": "legacy7", "name": "Read", "name_source": "initial",
  "messages": [{"type": "message", "data": {
    "role": "user", "content": "Read", "context": [{
      "kind": "file", "path": "a.txt", "content": "é", "snapshot_content": "é!",
      "truncated": true, "size_bytes": 3, "included_bytes": 2
    }]
  }}],
  "events": [], "compactions": [], "tokens": 0, "model": null,
  "context_window": null, "instruction_working_directory": null, "active_skills": []
}
```

Reconstruct a conversation event for item zero at the Unix epoch. Externalize the three UTF-8 bytes of `é!` under a new handle with a forward cursor at 2. Keep provenance unknown. Recovery selects `query_model`. A saved conversion binds the store workspace if needed and writes version 21 without inline bytes. Reject `included_bytes=1` because it disagrees with the encoded preview.

### Compatibility rules

- For versions 1–8 normalize absent identity, title from the first user message when available, name source, capacity, instruction directory and active skill list. Before 4 there are no checkpoints. Versions 5, 6 and 8 retain their event lists. Version 5 moves top-level completion timing and counters into metrics, summing model and tool durations for active time. For other versions in 1–8 reconstruct item and checkpoint events at their boundaries with epoch timestamps. Versions through 9 have no bound workspace ID on conversion.
- For versions 4–11 externalize legacy embedded references. Through 10 a reasoning item without a summary moves old content to summary and clears content. Below 18 decode portable context from role and content in the old wrapper. Preserve recorded native provenance where available.
- Missing window and dispatch lists default to empty. Absence of provider state requires portable replay. Validate after normalization. A physical storage upgrade cannot confer support for an unknown logical version.

In versions 4–11 inspect each entry in a message’s `data.context` array. Read string `path`, string preview `content`, complete string `snapshot_content`, Boolean `truncated` and integer `size_bytes` and `included_bytes` (exclude Booleans). Only for an untruncated entry may a null or missing snapshot fall back to the preview. Require the complete UTF-8 bytes to start with the preview, both byte counts to match and truncation to equal `included_bytes < size_bytes`. Assign a random UUID4 hex handle, the [content digest and cursor](results.md) at the included offset (cursor only if clipped) and the media type inferred from the path, defaulting to `text/plain`. Never reconstruct missing bytes from a changed file.

For pre-18 checkpoint context entries read `{provider, data}`. With provider `loop` take only `role` and `content` from the data. Otherwise retain the native `data` wrapper. For `openai` with a saved checkpoint route include that route and the checkpoint model.

SQLite load uses the row’s identity, naming metadata, revision and UTC timestamps. Reject a foreign workspace and bind an unowned record to this store’s workspace. The default migration saves outdated or newly bound records with the original activity time under revision control. Validate the session, complete artifacts and associations before publishing them in one transaction. Reading with `migrate=False` leaves the converted record unpublished.

## Event dictionary

Every event has `id`, UTC `created_at` and `type`. The timeline orders events. Message and compaction indices are zero-based. The following fields are additional to the envelope. A question mark denotes an optional or defaulted field.

| Type | Payload |
| --- | --- |
| `conversation_item` | `item_index` |
| `permission` | `result` with [operations, policy, approval and effective decision](#permission-event) |
| `input_queued` | `input_id session_id content priority sequence bypass_commands? run_id?` |
| `input_priority_changed` | `input_id priority sequence` |
| `input_delivered` | `input_id` |
| `input_consumed` | `input_id item_index` |
| `input_rejected` | `input_id` |
| `input_recalled` | `input_id` |
| `turn_recalled` | `input_ids?` |
| `interaction_requested` | `request_id session_id run_id? operation_id? kind question?` with kind confirm, prompt or terminal |
| `interaction_settled` | `request_id outcome selection?` |
| `run_started` | `run_id started_at` |
| `model_request_completed` | `run_id? metrics` |
| `run_completed` | `stop_reason started_at metrics run_id?` |
| `run_segment_completed` | `run_id timing` |
| `run_failed` | `run_id` |
| `run_retry_started` | `run_id` |
| `tool_execution_started` | `call_id` |
| `tool_execution_completed` | `call_id succeeded duration_seconds` |
| `compaction` | `compaction_index` |

### Permission event

Use the [recordable projection](reports.md#session-export-commands) before saving. For example, this is a default read authorization for a file with no planned mutation. A decision alone proves neither execution nor success.

```json
{
  "id": "p1", "created_at": "2026-01-01T00:00:00Z", "type": "permission",
  "result": {
    "operations": [{
      "tool_id": "read_text_file", "action": "filesystem.read",
      "target": {
        "kind": "file", "path": "/w/a",
        "expected_exists": null, "expected_digest": null, "expected_kind": null,
        "expected_device": null, "expected_inode": null, "expected_size": null,
        "expected_mtime_ns": null, "expected_ctime_ns": null, "expected_link_count": null,
        "expected_mode": null, "expected_parent_device": null, "expected_parent_inode": null,
        "recursive": false, "manifest": []
      },
      "reason": null, "resource": "/w/a"
    }],
    "policy": {
      "decision": "allow", "reason": "The filesystem.read default is allow.",
      "sources": ["default:workspace:filesystem.read"]
    },
    "decision": "allow", "prompted": false, "prompt": null,
    "reason": "The filesystem.read default is allow.", "source": "policy",
    "approval_choice": null, "installed_rule_ids": []
  }
}
```

- Write defaults as shown. Policy decisions are `allow`, `ask` or `deny`. The effective decision normally resolves to allow or deny. Keep ordered string arrays for policy sources and installed rule IDs. The prompt is nullable text. A response can be `deny`, `once`, `session`, `workspace` or `user`. Preserve the source and explanation independently of the response.
- Treat `source` as an open string. Current ordinary sources include `policy` for direct decisions or a new denial on recheck, `user` for an interactive choice, `yolo` for automatic approval, `headless` when review is unavailable, `persistence` for save failure, `cancelled` for interrupted settlement and `expired` for a late review. [Live origins](network.md#live-review-races) also use `origin_review_expired` and `egress_transition`. For example, decline an origin that still requires review. Record policy `ask`, effective `deny`, source `user`, prompt `Allow access to https://example.org?`, choice `deny`, operation reason null and effective reason `Origin approval declined.`
- For each operation keep string `tool_id`, [action](permissions.md#inspect-a-decision), typed `target`, nullable text `reason` and computed string `resource`. Use the [target table](permissions.md#matching-targets) for the discriminator, identity fields and resource calculation. A persisted rule fingerprint is never an operation target.
- Filesystem actions use `file`. Expected existence is nullable Boolean. Kinds are `file`, `directory` or `symlink`. Digests are unprefixed hexadecimal SHA-256 when supplied. Other expected fields are nullable integers. For a recursive operation, each manifest entry carries POSIX `relative_path` (root `.`), `kind`, integers `device`, `inode`, `size`, `mtime_ns`, `mode`, nullable integers `ctime_ns`, `link_count` and nullable `digest`. Use metadata of the entry itself.
- `network.request` uses `network_origin` or `network`. For the latter also write `addresses` as a string array defaulting to empty, with method default `GET` and `sends_body` default false. Omit the origin-only display flag. `network.local` and `network.broad` require matching `network_access` scope. `network.ingress` requires `network_ingress`.
- `process.execute` uses `process` with a string array for `argv`. The decoder defaults an absent boundary to `host`. Fresh host decisions have an empty operation list. `session.mutate` uses `session` with a string identifier. Never apply a replayed event as a grant.

### Timeline validation

Require exactly one conversation event for each non-call item and at most one for each call. Every checkpoint needs exactly one compaction event. Reject out-of-range indices and execution events without any call of that ID. Presentation may lag the saved response.

Queue admissions and interaction requests must name this session and have unique IDs within each category. A request can settle once. An input can be delivered repeatedly until settled. A priority change must precede delivery and preserve sequence. Consumption requires a user message with identical text at the recorded index. Consumption, rejection, input recall and turn recall each require an open admission. Input recall also requires no delivery.

Run starts require a fresh ID and no open run. Segment and failure records must match the open run. After failure require a matching retry start before another failure, model receipt or completion. A model receipt must match the current run ID, including null outside a run. A completion with an ID must match the open run. Legacy completions without an ID also close the run.

## Replay rules

Order the mailbox by lowest priority number, then sequence. The current controller assigns −1 for a rewind replacement, 0 for steering and 1 for ordinary input. Reduce `input_queued` by input ID with session, content, priority, sequence and command-bypass intent. Apply priority changes in order. Delivery alone remains recoverable. Consumption links the message index. Rejection, recall and turn rewind close the corresponding admissions. Keep pending interaction requests separate by request ID and settle them as answered, revoked or failed.

An [atomic rewind](conversation.md#atomic-rewind) removes the selected and later user messages and their `input_consumed` events. For messages admitted through the queue, **the consumed text remains in the saved `input_queued` events**. Editing a waiting input replaces its queued text in place. Keep delivery and priority events, close the discarded input IDs with `turn_recalled` and give any replacement its own ID. This prevents redelivery while preserving earlier completed effects, valid checkpoint coverage and unrelated waiting input.

For a started turn use two boundaries, the selected user item’s index and its event position. Retain the earlier items and append any later results paired to earlier calls, in result order with corrected indices. Keep tool start and completion events for retained call IDs until a discarded call reuses the ID. Keep settlements for earlier requests. Preserve queue admissions, priority, delivery, rejection and recall events across the cut. For other events keep only the prefix. This drops later model receipts, run metrics, segment timings and compaction events. Trim checkpoints to the retained event count.

Keep windows whose provider state starts at or before the item boundary and whose checkpoint, if any, survives. If the active window would be lost, check the last surviving window. If its route, model and layout match, copy the active window’s `follows_default` to it. Otherwise append the active window with checkpoint cleared and provider state starting at the cut. Retain dispatches through the cut for retained windows and clear pending dispatch. Keep the token count only when `usage_boundary` is known and at or before the cut. Otherwise reset it to zero with unknown boundary.

Scan from `metrics.item_count` of the last `run_completed` with `stop_reason = completed`, or zero. The other reasons (`cancelled`, `max_turns`, `steered`, `paused`, `stopped` and `recovery_required`) leave that boundary in place. An empty suffix with no active or unsuccessful run needs no recovery. Otherwise use this order.

1. With no remaining items but unfinished work, query the model. In a nonempty suffix a later user item supersedes an earlier generation.
2. With no calls, finalize an unsuperseded assistant reply. Otherwise query the model.
3. For each call, prefer a matched result (`result_available`). An unresolved execution start **or presentation in the event stream** makes a missing result `outcome_unknown`. Otherwise it is `not_started`.
4. Any unknown outcome takes priority (`resolve_uncertain_tools`), then unstarted calls (`execute_tools`). With all results settled, finalize an unsuperseded trailing message or reasoning item, otherwise query the model. Re-evaluate the latest user intent before proceeding. No inference from elapsed time can convert uncertainty into success.

A `conversation_item` event naming the call’s message index counts as presentation even if the display was interrupted. Add the ID on `tool_execution_started`, remove it on `tool_execution_completed` regardless of success and clear the set on successful run completion. A remaining ID affects every unresolved occurrence sharing it. A completion marker alone is not a result. The recovery action describes the whole batch. Visit calls in original order, skipping settled results. Do not sort calls by uncertainty.

**Replay limitation.** The reader accepts a call with a start and completion but no presentation or result. With its ID cleared, the call becomes `not_started`. Ordinary dispatch can repeat an effect without the special retry confirmation. This inconsistent state is outside the [normal runner’s save sequence](generation.md#agent-runs).

Supersession compares the last user **message** with the last assistant message, reasoning or call in the suffix. A queued or delivered correction alone does not count. Once consumed as a later user message it supersedes the generation. Rebuild file observations from prepared model context for the pending calls. Authorization recorded before the crash confers no retry privilege.

For each unknown, capture the generation of the automatic-approval setting before asking. YOLO prevents capture. At callable dispatch require the same generation with YOLO still off, even if it was toggled back while waiting. If the setting changes before admission, return `recovery_required` with the call still pending. Do not retry the approval in a loop or fabricate a result. A later change cannot undo an admitted invocation. Without a fresh decision a superseded unknown gets a warning and an interrupted result. Otherwise keep recovery pending when confirmation is unavailable.

## Crash and retry examples

- Given calls A and B sharing an ID followed by one result, the result belongs to B. A with a presentation event but no result remains unknown even without a start record. Without presentation, A is `not_started` if the shared ID has no unresolved start.
- Ask about each uncertain repeat with default refusal and recheck retry eligibility. Declining a repeat records `tool.execution_interrupted` with an unknown-outcome warning. An explicitly superseded unstarted call instead records cancellation before execution. Preserve earlier results in both cases. Where fresh confirmation is unavailable, do not repeat unknown work. Without superseding input, recovery can remain blocked.
- A permission correction is admitted separately from prompt settlement. If the process stops after admission, the input is recoverable. An abandoned prompt needs ownership to settle and cannot turn the correction into consent. A full queue leaves the correction as a draft. See [ownership and storage](jobs.md#ownership-and-storage).

## Titles and workspace binding

The CLI stores saved conversations in a database for the active workspace under Loop's data directory. Use `/app dirs` to see the locations. A Git worktree is one workspace. Outside Git, the launch directory is the workspace. Sessions cannot be resumed from another workspace. A fresh session starts in memory. Its first user message supplies a provisional name if the session is still unnamed. In asynchronous runs, Loop starts a separate title request as soon as it has saved the first non-empty assistant response, while the agent continues handling that response. Synchronous `Loop.run()` starts naming after the agent run completes.

Name sources are `initial`, `generated` and `user`. Collapse whitespace and trim surrounding punctuation and markup. Shorten provisional names at 48 characters and other names at 80, preferring a word break in the second half and appending an ellipsis on truncation. Use `Untitled session` for an empty provisional name. Reject an empty manual name.

Title requests use the first user message and the first nonblank assistant text, keeping both ends of each within 500 characters. The OpenAI-compatible backend filters recognized credentials before excerpting. Send these as untrusted JSON fields `user_message` and `assistant_message` in a tool-free request outside the conversation. Request a structured string field `title` in the conversation language. Six words is prompt guidance. Automatic requests reserve at most 512 tokens for output, including any reasoning. The OpenAI-compatible backend uses a low advertised reasoning effort when available and skips corrective generation if structured validation fails.

A failed request leaves the provisional name in place, and a user rename takes precedence over any pending title. Use `/rename` without a name to request a title with the backend's usual generation and structured-output retry settings.

Model-assisted naming is the default. Library callers can use `LocalSessionNameGenerator` for deterministic local titles.

**Instruction directory on resume.** The stored `instruction_working_directory` records the last effective directory. In the interactive runtime, `/resume` restores the window and attempts to [restore active skills](instructions.md#restoring-activations) against the current instruction manager. It does not change the process directory or rebase a saved absolute path. After a move from `/old` to `/new`, keep captured text for replay and discover current guidance from the active scope. An old skill path cannot silently activate a different definition. For a new `Loop.create_default`, choose the explicit working directory, otherwise the nonempty saved path, otherwise the process directory. This is a choice by presence. With default managers, construction can select a missing `/old` without creating it or switching to the current directory. Supply `working_directory="/new"` when moving the session.

## Session history and recovery

Each session records an ordered history of messages, generation requests, tool calls, compactions, permission decisions, and run summaries. Loop saves each completed model request with its response, including requests that produce tool calls. The run summary includes the requests, settled tools, and measured execution segments saved before a durable stop and carried through recovery. `/resume` displays the conversation, the prompts shown at the time, and the aggregate run statistics. Past permission decisions are shown for reference and never become current grants.

If Loop finds history from an incomplete run at startup or during `/resume`, it offers to recover. If you decline, send a message to resume with new instructions or use `/continue` or `/retry` to recover without adding a message. These options also resume a run paused with `/pause`, interrupted, settled with `/stop`, or waiting after you declined the turn-limit prompt. Loop continues from the last saved boundary and asks for confirmation before repeating each tool call whose external outcome is unknown.

Loop saves a fresh session when it accepts queued input or records a conversation item, run event, tool action, or interactive decision. Names and skill selections made before that point carry into the first save. Legacy records that contain only session settings are hidden from history listings and can still be opened by ID.

### Session commands

- `/sessions` lists saved sessions from least to most recently updated. Each row shows the ID, name, update time and message count. The table shortens fields with an ellipsis when space is tight. Copy an ID into `/resume <id>` to reopen the session. Use `/sessions export <id> [path]` to export it.
- `/session` and `/sessions show` display the current session. `/session export [path]` and `/export` export that session. `/export <id> [path] [format]` selects a persisted session without resuming it. For an explicit destination on the active session, use `/export destination=<path>`.

- Type a space after `/resume` or `/sessions resume` to browse every other saved session, most recently updated first. Use the arrow keys to scroll through the names or type part of a name or ID to narrow the list. Reviewing a saved session, including declining recovery, preserves its activity date. Continuing work updates that date.
- `/new` starts a new, unpersisted session.
- `/rename <name>` and `/session rename <name>` set the current session’s title. A manual title takes precedence over pending automatic naming. Omit the name to generate a title from a completed exchange. To rename a saved session by ID, use `/sessions rename <id> <name>` with an explicit name.

Each session has private working storage shared by commands using `$TMPDIR` and file tools using `$TMPDIR/...`. Fresh generations permit ordinary data names, including `.loop` and `Library`. Restricted scratch keeps its private-name restrictions until explicitly discarded. Trusted session metadata, policies, and ownership locks remain outside the writable data root. Saved sessions retain these files across application restarts on the same machine.

Storage is isolated by database, workspace, and session identity. Selecting a different conversation is allowed while idle and rejected during model or tool execution. Working storage is kept separately from conversation history and is not included in Markdown or archive exports. It has no automatic expiry. Copy important deliverables into the workspace. Validated existing storage in the same namespace is adopted in place. Bound storage that is missing, replaced or unsafe causes an explicit recovery failure instead of an empty replacement.

SQLite locates its private namespace under the database parent at `scratch/<key>`. The key is the lowercase hexadecimal SHA-256 digest of the UTF-8 database basename, one NUL byte and the UTF-8 workspace ID. With no binding, check for a legacy entry named by the session ID digest under that namespace. Open it as a private directory without following links. Refuse an unsafe entry and adopt a valid directory in restricted mode. A retired binding prevents legacy adoption. New generations use `<uuid-hex>/files` under a configured trusted scratch root or `<session-digest>.<uuid>/files` under the store namespace when no external roots are configured. If configured roots are all unusable, fail recovery.

When the filesystem provides a persistent volume UUID, Loop records it with the directory inode so device renumbering at boot or remount does not block resume. An older binding is upgraded only after its original device and inode still match. If those identifiers cannot be verified, recovery requires restoring the original storage or an owner-verified repair. Native ownership locks exclude cooperating harness operations on one session while allowing independent sessions to run concurrently. They do not terminate detached macOS writers or revoke old file descriptors.
