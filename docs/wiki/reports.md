# Usage and exports

[Wiki](README.md) · [Sessions](sessions.md) · [Privacy](privacy.md) · [Assessment](assessment.md)

## Contract

Link each completed model request to its exchange and reconcile its usage once, even across interrupted work, duplicated metadata or a partial audit copy. Count cached input within input and thinking within output. Preserve missing fields rather than manufacturing zeroes. A context occupancy measurement describes a window, unlike a cumulative billable total.

User-initiated writes share one collision decision. Keep the requested format, default to cancellation, review a different occupied path again and honor destination-specific identity checks. This workflow never authorizes an agent mutation. A transcript records old decisions for understanding and conveys no reusable grants.

## Acceptance

| Scenario | Required observation | Enforcement | Checks |
| --- | --- | --- | --- |
| `reports.usage` | Combine overlapping saved metrics and receipts from an interrupted run. Count the request once. Skip foreign or unreadable sessions without rewriting them. | [usage](../../src/loop/session/usage.py), [session commands](../../src/loop/session/commands.py), [models](../../src/loop/models.py) | [unit · session commands](../../tests/unit/session/test_commands.py "test_usage_workspace_filters_unreadable_snapshots_without_rewriting_them"), [unit · usage](../../tests/unit/session/test_usage.py), [unit · session manager](../../tests/unit/session/test_session_manager.py) |
| `reports.receipts` | Reopen a run with one measured request and two identical copies in its summary. Count two requests and use the settled timing once. | [events](../../src/loop/session/models.py), [metrics](../../src/loop/models.py), [runner](../../src/loop/agent/runner.py), [usage](../../src/loop/session/usage.py) | [unit · usage](../../tests/unit/session/test_usage.py "test_summary_counts_duplicate_samples_by_occurrence_and_uses_settled_timings_once"), [unit · session](../../tests/unit/session/test_session.py) |
| `reports.prefill` | Match committed controls by deployment and settings. Preserve the reference count paired with its latency. With a matching baseline, suppress estimates inside the timing spread. | [usage](../../src/loop/session/usage.py), [metrics](../../src/loop/models.py), [presentation](../../src/loop/interaction/response.py) | [unit · usage](../../tests/unit/session/test_usage.py "test_prefill_calibration_selects_the_shortest_recent_controls_and_keeps_pairs"), [unit · metrics](../../tests/unit/test_models.py), [unit · presentation](../../tests/unit/interaction/test_response.py) |
| `reports.collision` | Cancel an existing destination, choose an occupied alternate, then request a numbered copy. Preserve the existing files and selected format. | [file write](../../src/loop/interaction/file_write.py), [session commands](../../src/loop/session/commands.py) | [unit · session commands](../../tests/unit/session/test_commands.py "test_export_command_numbered_copy_keeps_occupied_and_concurrent_entries"), [unit · file write](../../tests/unit/interaction/test_file_write.py) |
| `reports.disclosure` | Export visible reasoning and nonsecret choices. Protect the live database and its sidecars through aliases. | [exporter](../../src/loop/session/exporter.py), [application commands](../../src/loop/application/commands.py) | [unit · exporter](../../tests/unit/session/test_exporter.py "test_export_protects_session_database_aliases_and_sidecars"), [unit · application commands](../../tests/unit/application/test_commands.py) |
| `reports.archive` | Read a versioned archive with a verified snapshot. Refuse publication when referenced bytes are missing or inconsistent. | [exporter](../../src/loop/session/exporter.py), [session](../../src/loop/session/session.py), [session manager](../../src/loop/session/session_manager.py) | [unit · exporter](../../tests/unit/session/test_exporter.py "test_archive_export_contains_versioned_session_and_verified_artifacts"), [unit · session](../../tests/unit/session/test_session.py), [unit · session manager](../../tests/unit/session/test_session_manager.py) |
| `reports.records` | Export audit records for an empty selection. Create an empty result. Reject an operational destination aliasing an active log. | [application commands](../../src/loop/application/commands.py), [audit](../../src/loop/permissions/audit.py), [SQLite adapter](../../src/loop/telemetry/adapters/sqlite.py) | [unit · application commands](../../tests/unit/application/test_commands.py "test_audit_export_creates_empty_file_when_no_records"), [unit · audit](../../tests/unit/permissions/test_audit.py), [unit · SQLite adapter](../../tests/unit/telemetry/adapters/test_sqlite.py) |
| `reports.quantities` | Read long timings and large counts in compact units. Carry rounded values into the next unit and retain exact numeric report records. | [formatters](../../src/loop/utils/quantities.py), [presentation](../../src/loop/interaction/response.py) | [unit · run report](../../tests/unit/interaction/test_response.py "test_run_stats_render_long_intervals_and_keep_exact_metrics"), [unit · quantity boundaries](../../tests/unit/utils/test_quantities.py) |
| `reports.wait` | Count overlapping waits once. Restore the outer run and operation correlation after a nested call or failure. | [timing](../../src/loop/telemetry/timing.py), [interaction context](../../src/loop/utils/interaction_context.py) | [unit · timing](../../tests/unit/telemetry/test_timing.py "test_run_timing_attributes_overlapping_work_and_wait_once"), [unit · interaction context](../../tests/unit/utils/test_interaction_context.py) |

## Implementation and limits

The same interaction serves session, log, audit and benchmark exports. A ZIP is a portable report with continuation material, without an in-app importer. Treat reports as sensitive. Estimates depend on available measurements. Retain the distinction between an audit copy and a usage receipt.

### Display units

Human-readable reports share decimal byte units such as `kB` and `MB` and decimal count prefixes such as `k` and `M` for tokens and token rates. Scaled values round to the nearest hundredth, with ties going to the even hundredth. Omit trailing zeroes. Nearby measurements can round to the same display value. Durations combine days, hours, minutes and seconds as needed, retaining the existing second precision for each measurement. Round before carrying into the next unit. Totals, percentages, limits, and rates use the original numbers for calculation. Structured exports retain numeric byte sizes, token counts, and seconds. Byte positions and numeric tool or configuration inputs use their exact units.

## Usage and coverage

Token counters use provider usage. Cached tokens are included in input tokens, and reasoning tokens are included in output tokens. A run total for a token field requires that every completed model request report that field. Session and workspace reports sum available request counts, reconciling saved receipts, run totals, and identifiable provider response metadata from older history. When old metadata may overlap with a receipt, the receipt and run summary supply the counts.

A reported total and one component can supply the other component. Reports show token-record coverage when some sessions have no counts and label input, output, and total as partial when those sums cannot be reconciled. For context occupancy, Loop uses a positive reported total or sums the reported input and output counts when both are available. The context line shows the latest completed request's submitted reasoning effort and includes the configured value in parentheses if it differs.

`/session` shows the currently configured effort. When usage is insufficient, generation budgeting keeps the latest usable context measurement. A restored checkpoint can supply that measurement for the window that created it.

`/usage [scope]` shows current-session usage and its last recorded context occupancy by default. Use `/usage session <id>` to inspect a saved session without resuming it. Tab completion offers saved session names and IDs. Use `/usage last` for the latest completed run and most recent measured model request, `/usage overall` for compatible sessions in the active workspace including the active session once it has history, or `/usage all` for the session, workspace, and latest completed run in one report.

The named form also works, for example `/usage scope=last`. Only session scope accepts a session ID. An explicit active ID uses the in-memory snapshot. Failure to load a requested session is an error. Workspace aggregation skips missing, invalid or foreign snapshots and reports how many it skipped. Usage inspection leaves stored snapshots untouched. In `last` the latest request can come from an unfinished run after the latest completed run. The combined `all` view omits that separate request section.

### Saved metrics

These are the JSON payloads inside [session events](sessions.md#event-dictionary). Required fields must be present. Only nullable fields accept null. They default to null unless required. Loop writes nulls except where marked **omit if null**. Unknown fields inside these records are ignored on read and lost on rewrite. The current reader allows ordinary Pydantic conversions such as numeric strings to numbers. Write durations as finite nonnegative numbers of seconds and counts as integers.

| Record | Fields |
| --- | --- |
| `model_request_completed.metrics` and each `model_calls` entry | Require `duration_seconds`. Nullable `model` (string) and `time_to_first_chunk_seconds`. Default `usage` to `{}`. Also nullable (**omit if null**) are `estimated_output_tokens` (nonnegative), `stream_timing` (token timing), `generation_timing`, `requested_settings`, `submitted_reasoning` and `prefill_baseline`. |
| `usage` on a request or run | Nullable counts (**omit if null**) include `input_tokens`, `output_tokens`, `total_tokens`, `cached_tokens`, `reasoning_tokens`. Negative values can load but do not supply counts for arithmetic. An explicit zero is a measurement. |
| `requested_settings`, `submitted_reasoning` | The first contains nullable `reasoning_effort` and `temperature` (number from 0 to 2). The second requires nullable `effort`. Efforts match `^[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}$`. A missing settings object means unknown. A null value inside a recorded setting means provider default. |
| Token timing | Require positive `seconds`. Nullable fields (**omit if null**) are nonnegative `tokens` and `reported_rate` (finite nonnegative tokens per second). Prefer that rate to `tokens / seconds`. If both are missing, the interval supplies no speed. |
| `generation_timing` | Nullable token timings `prefill` and `decode`. Boolean `prefill_excludes_cache` defaults to false and is written only when true. |
| `prefill_baseline` | Require nonnegative `tokens`, positive `seconds` and nonnegative `spread_seconds`. |
| `run_completed.metrics` | Require `active_duration_seconds`, `model_duration_seconds`, `tool_duration_seconds`, nonnegative `message_count` and `item_count`. Default `model_calls` and `tools` to `[]`, `usage` to `{}`. Nullable `elapsed_duration_seconds`, `model` (string), `context_tokens` (nonnegative) and `context_window` (positive). Also nullable (**omit if null**) are `timing`, `turn_count` and `compaction_count` (both counts nonnegative). |
| Each run `tools` entry | Require `name` (string), `duration_seconds` and `succeeded` (Boolean). |
| Run `timing` and `run_segment_completed.timing` | Require all seven durations in seconds, including zeroes. The keys are `model`, `tools`, `compaction`, `sizing`, `retry_wait`, `user_wait` and `overhead`. |

For example, the minimal request input `{"duration_seconds":1}` becomes `{"duration_seconds":1.0,"time_to_first_chunk_seconds":null,"model":null,"usage":{}}`. Explicit null for `usage` fails. Inside `usage`, a null count and an absent count both disappear. A run's message and item counts cover the entire conversation through the run boundary. The model and tool durations sum their respective operation records. Active time sums exclusive stages except user waits. The optional legacy elapsed time can include waits.

### Reconciling receipts

1. For each session identify the first nonempty usage record for each nonempty provider response ID on reasoning, assistant messages or tool calls. Partition history at run boundaries using the run's item count or the visible item boundary when that count is zero. Include gaps and the unfinished tail.
2. Count all request receipts. For each summarized call in order, consume one matching receipt from the same run if available. Compare the entire normalized request record, including timing and settings. Append only unmatched summary calls. One receipt and two identical summary entries give two measured calls. Missing and null optional fields normalize alike, but a recorded default effort and an unknown setting differ. A differing duration also prevents a match even with identical usage. The separate comparison against historical responses below uses counts alone.
3. Use nonnegative counts. Infer a missing input, output or total when the other two determine a nonnegative result. If the historical and measured sequences have equal length and agree on every shared count in order, use history to fill gaps. Otherwise match identical count sets by occurrence. Add leftover historical responses only if all measured calls found matches. This conservative rule can omit a distinct response when attribution is ambiguous.
4. If a known run turn count is covered by the observations, prefer complete per-field sums, then the run aggregate, then available partial sums. Otherwise take the larger available value for each field from the aggregate and the observations. For example, a run with two turns, one receipt of 50 input and 9 output, and a summary of 140 input and 180 total reports 140 input and 40 output. Only one request contributes a measured duration.
5. Count the greater of observed and declared turns in a completed run, and the greater of tool settlements and summarized tools. Count committed compactions from session state. Sum available counts across scopes and sessions. Use the completed run timing once in place of its segments and add committed segments from unfinished work. Averages use matching measured requests.

## Timing

The run footer shows turns, tool calls, compactions, token counts, time to completion, stage timings, and speed. Active completion time sums measured execution segments, including input preparation and excluding pauses and user waits. Request receipts saved before an unclean shutdown remain usable. Stage time from an interrupted segment is available once that segment's timing record has committed. Session title generation is outside the agent run. Context sizing, retries, and compaction time appear as run stages. Request receipts track logical model turns through the backend.

Charge each monotonic interval in seconds to the highest active stage, in descending priority — user wait, retry wait, presentation, compaction, tools, model, sizing, overhead. Count simultaneous waits once. In a ten-second segment with user waits from seconds 2 to 6 and 4 to 8, the union covers six seconds and leaves four active seconds. Include preparation since admission and presentation in overhead. Active time includes explicit retry waits. A nested run has its own clock and restores the previous clock on exit. Individual request and tool wall times can overlap other stages.

- **First token** is the client time to the first nonempty streamed chunk of answer, reasoning, or function arguments. Reports average first-token latency over the requests with measurements and show average request duration when they cover multiple calls.
- **Prefill** uses `~` for a client estimate. Loop learns a baseline from recent normal requests on the same deployment, model, and generation settings. Warm requests also require the same context window and reported cache depth. With at least two comparable observations, Loop divides the additional uncached tokens by the increase in first-token time. It reads `below resolution` when there are no additional tokens or the time increase fails to clear the observed timing spread and a one-millisecond floor. Until a reference is available, `(TTFT)` marks uncached tokens divided by the full first-token time, including queueing, transport, cache restoration, and first-token generation. A fully reused prompt reads `fully cached`.
- **Decode** uses `~` for the client estimate of output after the first arrival divided by the observed wall time from the first to the last content arrival. Terminal presentation can delay client reads. The stage breakdown accounts for presentation as Loop overhead. Loop uses reported counts for whole streamed answers and raw reasoning that match the completed response. Other visible content uses text estimates bounded by reported usage where available. An estimate needs content arrivals at least one millisecond apart. Reports pool matching counts and intervals. Previously saved engine rates appear alongside client estimates and have no `~`.
- **E2E output** divides output tokens by full model request duration across matching completed calls, including time to first token, and uses `~` when the output count is estimated. Request and run reports use the available input, output, and total counts to fill a missing count when the arithmetic allows it. Markdown exports also show per-request results.

The session manager keeps the last 64 eligible observations from successful commits. Require a window with a route, a served model, recorded requested settings, a consistent input and cache count, and positive first-token time no greater than request duration. Match route, requested and served models, requested settings, submitted reasoning and cached token count. For a positive cache count also match session and window. A fully cached control is eligible. For a target with uncached input, choose up to three controls aged zero through five minutes with the smallest uncached counts no greater than the target's, newest retained first on ties.

With two or three controls take the lower median latency and its paired token count. Require positive extra tokens and extra latency strictly greater than both one millisecond and the range of control latencies. For comparable controls at 10, 12 and 14 ms, a 15 ms target adds 3 ms over the median, within the 4 ms spread. Report `below resolution` for that request in the absence of a usable provider rate. A matched reference that fails this test supplies no raw TTFT fallback.

Save each selected reference with its request. For each phase prefer a usable provider rate on that call. Provider prefill requires explicit cache exclusion or zero reported cache. Usage reports pool provider and remaining client rates separately. For client prefill use the adjusted pool if available, otherwise the raw TTFT pool from calls without a baseline. Weight each rate by its own interval divided by the pool's total interval. Two measurements of 10 tokens in one second and 30 tokens in two seconds give 40/3 tokens per second. [Assessment](assessment.md#task-and-request-metrics) combines sources differently. Calibration sends no extra requests and leaves TTFT and Decode unchanged.

## Session destinations and contents

With no `destination`, Loop generates `loop-session-<session-id>.md` in the process working directory. IDs longer than 100 characters or containing anything outside ASCII letters, digits, hyphens and underscores use the lowercase SHA-256 hex digest of the UTF-8 ID with surrogate pass-through. `format=archive` generates a `.zip` name. With an explicit destination the format alone selects Markdown (default) or ZIP, regardless of the extension. See [existing destinations](#existing-destinations) for replacement and copy options.

Markdown exports and ZIP manifests include the name and canonical root path of the owning workspace, the latest saved model assignment when known, and UTC creation, last saved activity, and export times. Fresh sessions have a creation time and gain an activity time when first saved. Older saved sessions use their stored creation and activity times. Loop refreshes the workspace name from the registry when it can confirm the current identity and path. Otherwise, it uses the metadata captured when the workspace was opened. Workspace fields are available when the export is composed with workspace context.

Markdown exports start with session usage and include conversation messages, tool calls and results, displayed reasoning, and timeline markers such as a recalled turn. Model request usage, timing, and recorded generation settings appear after the response text and before its tools. Each request shows the configured reasoning effort and temperature at dispatch, including mid-session changes. If Loop submitted a different effort or used the provider default after a fallback, the request shows that setting separately.

The submitted effort describes the request sent to the provider. Older request records omit settings that were unavailable. For older sessions, Loop recovers request positions from saved response boundaries and labels measurements with an unknown position in the run summary. Tool calls that lack a presentation event appear before their saved results or at the next known history boundary. Completed runs show the same aggregate statistics as the terminal.

Markdown uses one blank line between prose blocks and preserves spacing inside literal code and tool output. Reasoning uses the summary when available, otherwise the provider-returned reasoning text, matching the session display. JSON tool results are pretty-printed in JSON code blocks, and other results are preserved as text. Empty identifiers and identifiers containing nonprintable characters are labelled as JSON and encoded so their original values can be recovered.

Markdown exports omit encrypted provider continuation state and captured file contents. Archive manifests include session totals, and the serialized session preserves input admission records, individual model request and run measurements, and generation settings. Archives include verified referenced file snapshots. Treat both formats as sensitive because they may contain local paths, conversation text, and tool data. Archives may also contain captured context and provider state.

Continuation archives include the model instruction baseline and dispatch revisions alongside the saved conversation. Markdown exports show the conversation. Loop does not currently import an archive back into its session store.

### Sharing after recall or edit

**A ZIP can contain recalled text even when its conversation is empty.** A [rewind](conversation.md#atomic-rewind) removes the affected messages from the conversation and future model context. In `session.json` the [admission event](sessions.md#event-dictionary) `input_queued` keeps its `content`. Recalling a waiting message closes its admission with `input_recalled`. For messages already consumed, `turn_recalled.input_ids` lists the admissions closed by the rewind. Editing a started message queues the replacement separately. Editing a still-waiting message updates its admission in place.

Recompute usage from the [events that survive rewind](sessions.md#replay-rules). For example, rewinding the first user message removes the following request receipts and run summary from the session totals even if the provider charged for both attempts of a retry. The saved occupancy count and historical usage totals are separate.

Markdown skips queued input text and shows a marker for a rewound turn. Review the [session title](sessions.md#titles-and-workspace-binding) in either format because it can still contain text from the removed exchange. Recall cannot withdraw a request already sent to a provider, undo external effects, clear terminal scrollback or alter earlier exports and separate audit records.

### ZIP layout

| Member | Contents |
| --- | --- |
| `manifest.json` | UTF-8 JSON with `format` equal to `loop-session-archive`, integer `format_version` 1, `session_file` equal to `session.json`, `session_id`, `exported_at`, aggregate `usage` excluding `model_calls`, and `artifacts` sorted by digest. Known metadata includes `created_at`, `updated_at`, `workspace_name`, `workspace_path`, `model`, `preferred_model` and `reasoning_effort`. Dates are ISO 8601. |
| `session.json` | The [session persistence snapshot](sessions.md#snapshot-example), with its own version and structured events. |
| `artifacts/sha256/<hex>` | One uncompressed byte string per distinct reference digest. Each manifest entry has `digest` (`sha256:<hex>`), `path` and `size_bytes`. An empty list is valid. |

For each message context reference, require a version, prefer transient snapshot bytes, accept empty bytes for a declared zero length, otherwise load by digest from the store. Verify both byte length and digest before publishing. Missing or corrupt content aborts export. This does not capture an entire working directory or a live command.

### Session export commands

```text
/session export
/session export format=archive
/session export ./session.md
/session export ./session.zip format=archive
/export
/export format=archive
/export destination=./session.md
/export <session-id>
/export <session-id> ./saved-session.zip archive
/export <session-id> destination=./saved-session.zip format=archive
/sessions export <session-id>
/sessions export <session-id> ./saved-session.md format=archive
```

The first positional argument of `/export` is the exact saved ID. Omit it for an active snapshot and name the destination explicitly. Selecting a saved ID loads it without resuming and can persist a supported legacy migration. Session export protects the backing database and its sidecars, including aliases of those paths.

Markdown exports include ordered tool calls, results, permission outcomes, and nonsecret interactive decisions with their displayed question, selected choice, and request identity. An interactive response shows elapsed wait only for paired, ordered timestamps. The tool's wall time includes this wait. Terminal prompt events are omitted from this rendering. Free-text and secret prompt answers are omitted. Older sessions may show an interaction without its question or selection because those details were not recorded. Archive exports retain the structured events. Neither format turns an exported approval into reusable authority.

For a `permission` event, Markdown prints “Permission decision” followed by Policy (policy decision), Outcome (effective decision and optional approval choice in parentheses), Source and Reason. Fence the effective `reason` as text, lengthening the backtick fence until absent from the value. This section omits operation detail. Other sections can expose call arguments and results.

The session and archive keep the [structured permission event](sessions.md#permission-event). An ordinary file operation can retain its entire supplied diff in `operations[].reason`, even on denial. For a network target marked for origin-only display, replace its URL with its origin. If any target is a host process, clear all operations, set the prompt to null and substitute “Host process authorization decision.” and “Host process policy decision.” for the effective and policy reasons respectively.

## Operational exports

Use `/app logs <destination>` for application logs and `/app audit <destination>` for the separate [audit stream](privacy.md#activities-and-audit). Both require a destination and stream UTF-8 JSONL. An empty selection produces an empty file. Both accept `workspace_id`, inclusive `start_ns` and `end_ns` in epoch nanoseconds, exact `event_name` and `force` (false by default). Example filters are `/app logs errors.jsonl severity=ERROR` and `/app audit decisions.jsonl decision=deny`.

**Logs include all workspaces by default.** Read matching `app.log.*` files in descending numeric suffix order, then other matching files, then the active log. Preserve line order within files. This is rotation order without a timestamp sort or a simultaneous snapshot of all files. Filter `severity` against `level` ignoring case and `event_name` against `event.name`. Recover missing numeric `timestamp_ns` from ISO `timestamp` when possible. A time filter excludes unmeasurable records. A malformed JSON line becomes an `UNKNOWN`-level message. Refuse the log source paths and aliases as destinations.

**Audit defaults to the active workspace.** Try to flush queued telemetry for up to two seconds first. A failed flush warns even if saved records export successfully. Sort by `timestamp_ns`, then `record_id`. Each object has those two fields plus `workspace_id`, `process_id`, `event_name`, `schema_version` and `payload`. Match `session_id` and `decision` exactly inside the payload. Refuse destinations matching the audit or telemetry database, including sidecars and aliases.

**Review audit content before sharing.** The export writes the saved payload without further redaction. A direct `permission.decided` record can include operation reasons such as a file edit diff, including text from the original file. A proposed change can appear even if it never ran. An ordinary direct decision uses the same recordable fields as the [session event](#session-export-commands), adding `operation_count` when host minimization removed the operations. It has no payload `session_id`, so a session filter excludes it even if the session recorded the decision. The separate telemetry summary of the decision carries fewer fields and is outside the [audit relay](privacy.md#activities-and-audit).

## Existing destinations

Session exports, `/app logs`, `/app audit`, and benchmark reports offer the same choices if the destination exists. Choose **Yes** to replace it, **No** or Enter to cancel saving, **Save a numbered copy** to keep both files, or **Choose a different path** to enter a new destination. A numbered copy uses the first available sibling from `name-1.ext` through `name-100.ext`. If those names are occupied or too long for the filesystem, Loop asks for a different path.

Session and operational exports resolve relative names from the process working directory. Benchmark exports use the supplied active directory. Expand the home path and resolve the parent, treating a final symlink as a directory entry. An occupied new path prompts again. On **Yes**, compare device, inode and change time in nanoseconds without following the final link. A changed destination loses overwrite consent. For `/app logs` and `/app audit`, `force=true` authorizes replacement as part of the command.

Stage a private file beside the destination, flush and sync it, then publish by exclusive hard link or by replacement when authorized. A racing creation can cause a fresh collision or advance the numbered search. The review check and final replacement are separate operations. Each writer protects its own reserved paths. The shared prompt does not forbid every other Loop storage path. SQLite protection covers the database, `-wal`, `-shm` and `-journal`, including case variants in the same directory and existing filesystem aliases.
