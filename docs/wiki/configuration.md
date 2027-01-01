# Settings and live changes

[Wiki](README.md) · [Workspace](workspace.md) · [Providers](providers.md) · [Context](context.md) · [Scope](scope.md)

## Contract

Resolve a typed, validated snapshot before publishing it. Keep the saved layer, the effective value and the value a running component has already captured distinct. This makes changes immediately observable without silently changing an admitted request or enabling a privileged mode through checkout data. The following rules apply to interactive `/config` operations.

| Input | Result for an ordinary field |
| --- | --- |
| Session set | Replace the in-memory override only. |
| User or workspace set | Persist to that file only. Update the session value if one exists or if a higher layer would otherwise hide the edit. |
| User reset | Persist the built-in value. Remove the affected session override, reinstating a temporary default if another layer masks the reset. |
| Workspace reset | Remove workspace and affected session overrides. Inherit from remaining layers. |
| Session reset | Use the built-in value for this session. |
| Reload succeeds | Re-read both files with the captured environment and clear all session overrides even if the files have identical contents. |
| Reload fails | Report the validation problem without secrets. Retain the last good settings and overrides. |

## Acceptance

| Scenario | Required observation | Enforcement | Checks |
| --- | --- | --- | --- |
| `configuration.mask` | With a session override, set a user value masked by a workspace value. Observe the user choice now, then the workspace choice after unchanged reload absent an environment override. | [configuration commands](../../src/loop/configuration/commands.py), [configuration manager](../../src/loop/configuration/manager.py), [constants](../../src/loop/constants.py) | [unit · configuration commands](../../tests/unit/configuration/test_commands.py "test_config_set_applies_every_scope"), [unit · configuration manager](../../tests/unit/configuration/test_manager.py) |
| `configuration.trust` | Reject checkout overrides for YOLO, direct-host eligibility and both harness fallback settings. Fail a user YOLO save and verify that no new automatic authority escapes. | [configuration models](../../src/loop/configuration/models.py), [configuration manager](../../src/loop/configuration/manager.py), [configuration commands](../../src/loop/configuration/commands.py), [permission manager](../../src/loop/permissions/manager.py) | [unit · configuration manager](../../tests/unit/configuration/test_manager.py "test_host_gate_is_trusted_session_or_private_user_configuration"), [unit · fallback gate](../../tests/unit/configuration/test_manager.py "test_harness_fallback_gate_defaults_to_enabled_and_uses_trusted_scopes"), [unit · configuration commands](../../tests/unit/configuration/test_commands.py) |
| `configuration.activation` | While idle, change compact choices and operational recording. Apply at the next relevant operation. During execution accept only live fields and preserve window-bound inputs until rebuild. | [runtime](../../src/loop/application/runtime.py), [configuration commands](../../src/loop/configuration/commands.py), [prefix](../../src/loop/agent/prefix.py), [loop](../../src/loop/loop.py) | [unit · configuration commands](../../tests/unit/configuration/test_commands.py "test_reset_compact_choices_applies_after_a_set_override"), [unit · runtime](../../tests/unit/application/test_runtime.py), [unit · prefix](../../tests/unit/agent/test_prefix.py) |
| `configuration.repair` | Retain the previous snapshot on validation failure. Refuse to reset a changed file. After a successful save and failed runtime update, retry unapplied fields on the next reload. | [configuration manager](../../src/loop/configuration/manager.py), [configuration commands](../../src/loop/configuration/commands.py) | [unit · configuration commands](../../tests/unit/configuration/test_commands.py "test_config_reload_retries_failed_runtime_settings_without_disk_edits"), [unit · configuration manager](../../tests/unit/configuration/test_manager.py) |
| `configuration.environment` | Supply a named override for a saved field. Resolve the matching setting and keep the saved layer intact. Honor exported values over dotenv entries. Reject invalid values before use. | [configuration manager](../../src/loop/configuration/manager.py), [configuration models](../../src/loop/configuration/models.py), [launcher](../../src/loop/main.py) | [unit · configuration manager](../../tests/unit/configuration/test_manager.py "test_named_environment_fields_precede_saved_values_and_session_overrides"), [unit · main](../../tests/unit/test_main.py), [architecture · documentation](../../tests/architecture/test_documentation.py) |

## Implementation and limits

Configuration schema 1 and [policy schema](permissions.md) evolve independently. A settings repair cannot disable mandatory policy. A failure to apply an already saved change to a live consumer needs separate reporting. Do not claim that a successful write restarted the component.

Serialize command mutations through publication and application. On reset or reload, apply compact-choice changes and disabling trusted execution settings first. Then reconfigure logging and telemetry, reporting unavailable sinks separately. Refresh the backend once for changed backend fields except `backend.file_input_mode`, then apply remaining settings on their owners. Retain fields without an application status for retry at the next reload, including changes picked up from disk during another save. An application failure can leave earlier updates and the saved file intact.

The Python manager’s `set`, `reset` and `unset` default to workspace scope. Direct `set` honors existing precedence unless passed `apply_to_session=True` as in the CLI. Durable `unset` removes a workspace entry or restores the user default and leaves session overrides in place. `unset_session` removes just the named override. Removing an absent workspace or session entry fails. `load` retains session settings and defaults to the process environment. `reload` accepts a replacement environment and otherwise reuses the captured one.

## Config files and scope

The CLI creates a complete, commented user configuration in the platform-native application configuration directory. An optional `.loop/config.toml` contains workspace-specific overrides. Loop writes private files, but an existing workspace file may be shared or versioned. Masked input protects the terminal. A saved key is ordinary TOML text.

Most settings resolve in increasing order of priority from built-in defaults through user configuration, workspace overrides, environment variables and session overrides. Interactive `/config` edits normally prompt for an omitted scope.

Only trusted user configuration and session settings can override `app.yolo`, `app.allow_direct_host_execution`, `app.allow_direct_host_fallback` or `app.yolo_auto_approve_host_fallback`. For these fields, both set and reset default to session without a scope prompt. Reject these fields in a workspace file, even when false. Resetting the entire workspace preserves trusted session settings. Loop ignores unrelated environment variables such as `APP` and `APP__YOLO`.

## See all settings

The generated file contains every setting and its built-in value. This example records the defaults. Settings that can be unset, such as `context_window`, `file_input_mode`, `model`, `temperature`, and `reasoning_effort`, appear as commented `<unset>` entries because TOML has no null value.

Existing version 1 files with a `[loop]` settings table remain readable as `[app]`. Loop writes the current table name when that file is next saved. A file containing both tables is rejected because their precedence is ambiguous. Discard the retired `compaction_threshold` percentage during load. Only the token reserve can override automatic headroom.

```toml
# user config.toml
config_version = 1

[backend]
base_url = "http://localhost:8000/v1"
default_model = "nvidia/Qwen3.6-35B-A3B-NVFP4"
api_key = "local-api-key"
# context_window = <unset>
max_retries = 2
request_timeout_seconds = 600.0
# max_generation_seconds = <unset>
# max_response_chars = <unset>
# max_output_tokens = <unset>
repetition_detection = "auto" # "off" | "client" | "server" | "both" | "auto"
# repetition_penalty = <unset>
repetition_min_pattern_size = 1024
repetition_max_pattern_size = 16384
repetition_min_count = 3

# file_input_mode = <unset>
# retention_policy = <unset>
structured_output_mode = "auto"
structured_output_max_retries = 1
hyperparameter_policy = "fallback"

[conversation]
input_mode = "queue" # "queue" | "steer"

[app]
agent_name = "Loop"
# model = <unset>
# temperature = <unset>
# reasoning_effort = <unset>
stream = true
debug = false
startup_diagnostics = true
compact_choices = true
allow_direct_host_execution = false
allow_direct_host_fallback = true
yolo = false
yolo_auto_approve_host_fallback = false
compaction_mode = "append" # "append" | "prepend"
# compaction_reserve_tokens = <unset>
prompt_on_recoverable_error = true
max_agent_turns = 25

[web]
user_agent = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:153.0) Gecko/20100101 Firefox/153.0"

[context]
mode = "basic" # "basic" | "off"
show_timezone = true
show_country = false
show_workspace_path = false
# timezone = <unset>
# country = <unset>

[tools]
sandbox_environment = {}
sandbox_path_aliases = []
command_job_runtime_limit_seconds = 3600.0
command_max_wait_seconds = 180.0
# command_default_initial_wait_seconds = <unset>
# command_default_poll_wait_seconds = <unset>

[logging]
level = "INFO"
max_bytes = 5242880
backup_count = 3

[telemetry]
queue_capacity = 4096
batch_size = 128
flush_seconds = 0.1
shutdown_timeout = 2.0
sqlite_busy_timeout_ms = 2500
```

### Validation

Accept an omitted version or the integer `1`. Reject unknown fields, malformed sections and invalid supplied values in each file and named environment source, even if a higher layer would hide them. Merge by field, replacing a table-valued field as a unit. Validate the combined settings again, including waits against the active cap. An unset optional user default removes its assignment.

- Context and output limits, timeouts, repetition penalty and token reserve must be positive when supplied. Backend durations and penalty must be finite. Retry counts are nonnegative. Temperature ranges from 0 to 2 inclusive.
- Repetition pattern sizes and count are nonnegative. The minimum size cannot exceed the maximum. A positive maximum requires a count of at least two. Check supplied pairs within each source and the final combination. See [response controls](providers.md#repetition-and-response-limits).
- Log levels are `DEBUG`, `INFO`, `WARNING`, `ERROR` and `CRITICAL`. Rotation size is positive and backup count is nonnegative. Telemetry counts, intervals and timeouts must be positive. Flush and shutdown intervals cannot exceed the platform thread timeout.

## Edit settings while Loop is running

Loop validates settings at startup and requires existing configuration paths to resolve to regular files. If loading fails, it reports a redacted diagnostic and asks whether to retry after repair, use built-in defaults for this session, or halt. The defaults bypass ignores saved and environment settings, turns YOLO and direct-host execution off, and leaves saved files intact until you explicitly save replacement settings. Saving from defaults archives the original file first.

Ordinary single-field file edits lock and reread the target, preserving unrelated edits and TOML formatting. Validate before replacing it with a private temporary file. An empty workspace document removes the override file. A save from recovery defaults checks the captured file before archival and refuses a concurrent change. Missing user configuration is initialized from defaults. Check the destination before sending requests.

On reload validation failure, Loop offers retry, continuing with the last valid settings, or halting. When one invalid file can be verified, recovery also offers to archive it in a private directory and reset that scope. Verify the moved file’s identity and bytes before installing defaults. Preserve a replacement that appeared in the meantime. User recovery creates defaults and workspace recovery restores inheritance. Environment and ambiguous failures require manual repair.

Use `/config` to browse, inspect, change, or reset effective settings. Completion offers the available names and values.

```text
/config
/config get app.temperature
/config get app.temperature scope=user
/config get scope=workspace
/config set app.temperature 0.7 scope=session
/config set app.stream false scope=workspace
/config set app.yolo true
/config get app.yolo
/config set app.yolo false scope=session
/config secret backend.api_key
/config reset app.temperature scope=workspace
/config reset
/config reload
```

`/config get <path> scope=<user|workspace|session>` displays the value explicitly set in that loaded layer. You can also pass the scope after the setting path, as in `/config get app.temperature user`. An absent field appears as **Not set**. Use `/config get scope=<scope>` to list the public entries present in a layer. Omit the scope to inspect effective values and their sources.

During an active run you can inspect public settings and use [the allowed live edits](#active-run-fields). Reject other edits, entry of secrets, reset and reload locally. Do not queue them. A paused run still owns execution.

`/config set` applies the chosen value in the current workspace runtime for every supported scope. A user or workspace edit saves only to the selected file. Loop updates a session override for the setting if one already exists or if a higher-priority layer would mask the saved value. Session edits apply in memory within the workspace runtime. A successful reload or [runtime rebuild](workspace.md#location-controls) resolves the saved values in their usual order.

`/config secret` uses [silent input](conversation.md#secret-input), then asks for a scope if needed. Cancelling leaves the stored value unchanged. Ordinary `get` and `set` operations reject secret fields.

For an ordinary reset with no scope, selecting a scope confirms the reset. With an explicit scope ask separately, defaulting to refusal. Cancelling leaves the settings alone. Trusted execution fields bypass both questions when the scope is omitted. For example, `/config reset app.yolo` immediately applies the session default of false. Adding `scope=session` asks first. Neither form changes a saved user value.

`/config reload` validates both files and clears all session settings overrides, even if neither file changed. Notify runtime owners about effective changes and earlier unapplied edits. An unchanged `app.model` alone does not reset a different [conversation model](providers.md#model-and-effort-commands). This includes temporary overrides created by `/config set` when another layer would mask the saved value. Environment values take precedence over workspace values, then user values, then built-in defaults. If validation fails, the last valid configuration and session settings remain active.

Live settings, including logging and telemetry, apply to the next relevant operation. Startup diagnostics apply at startup. A model window pins `app.agent_name`, `backend.file_input_mode` and the four command timings until rebuild so in-flight work and request recovery retain their original settings. API-key input and configuration output are masked.

`app.compact_choices` defaults to `true`. Interactive terminals put choices on the question line, trying shorter labels when the full labels are too wide and showing just the shortcuts when the shorter labels also exceed the available space. Press Tab for the full labels. Loop prints the full list if the shortcuts cannot fit, input is masked, or autocomplete is unavailable. Use `/config set app.compact_choices false` and choose session, workspace, or user scope to always print the full list starting with the next prompt.

### Active run fields

The following settings declare `context_update`. All other fields require `session_idle`. Scope and trust restrictions still apply. Admission of an edit and activation in a consumer are independent.

| Section | Fields that can be set during execution |
| --- | --- |
| `app` | `stream debug allow_direct_host_execution allow_direct_host_fallback yolo yolo_auto_approve_host_fallback compaction_mode compaction_reserve_tokens prompt_on_recoverable_error max_agent_turns` |
| `web` | `user_agent` |
| `tools` | `sandbox_environment sandbox_path_aliases command_job_runtime_limit_seconds command_max_wait_seconds command_default_initial_wait_seconds command_default_poll_wait_seconds` |

For example, set `app.max_agent_turns` to 12 in the workspace, 15 in the environment and 18 in the session. During execution, `/config set app.max_agent_turns 9 scope=user` saves 9 to the user file, changes the temporary value to 9 and updates the runner. After a round requiring further work, compare turns since last confirmation against the current positive limit, including turns before the edit. At nine or more ask to continue, default no. A completed answer returns before that check. Zero removes the limit. Once idle, a failed reload retains 9. A successful reload without file changes exposes 15.

## Command and execution settings

The command settings name four separate durations. `tools.command_job_runtime_limit_seconds` sets the finite, positive deadline for the whole command, starting when the native process launches. `tools.command_default_initial_wait_seconds` sets the default wait for `run_command`, and `tools.command_default_poll_wait_seconds` sets the default wait for `poll_command_job`. Leaving them unset uses 30 and 60 seconds respectively, each bounded by `tools.command_max_wait_seconds`.

This cap defaults to 180 seconds and may be configured from 0 through 3,600 seconds. Explicitly configured default waits must be finite, nonnegative, and within the cap. A poll with wait `0` does not wait for completion. An initial wait of `0` still requires [admission or earlier settlement](jobs.md), including any required review. A poll ends when its wait expires or the command completes, regardless of output arriving during the wait. Active context windows retain their command timings until the next context rebuild. Each job keeps the runtime limit it started with. Runtime limits that exceed the clock's ability to preserve the native preparation deadline are rejected.

Ordinary commands inherit the selected search path. When a project launcher or a linked workspace executable identifies an additional installed runtime, the command approval includes its readable paths. The settings below provide explicit overrides for other installations and project-specific environment variables.

Set `tools.sandbox_environment` to a table of non-secret variables for sandboxed commands. String values are literal. A literal `PATH` replaces the inherited search path for both executable lookup and execution. Other entries are assigned after the shell enters confinement. Use `{ output = "relative/path" }` to set a variable to a path beneath that command's private `$LOOP_OUTPUT_DIR`. Use `.` to select the output directory itself. Loop creates the attempt directory. The command creates any additional directories or files. Loop reserves `IFS` and its generated workspace, home, temporary, cache and transport variables.

```toml
[tools.sandbox_environment]
REPORT_FILE = { output = "report.json" }
```

Set `tools.sandbox_path_aliases` to exact absolute directory symlinks when an already approved runtime needs an alternative spelling. Loop activates an alias when a saved read rule or the command's requested read roots cover its target. Unavailable aliases stay dormant. A command that selects an executable through an unapproved alias needs explicit read access to the canonical runtime directory. A declaration of a variable, search path or alias grants no file or network access. [Sandbox command and runtime access](jobs.md#run-shell-commands).

To select an installed Bash by name, put its `bin` directory first in the configured search path. Include the system directories your commands use and grant read access to the actual runtime directory and any support directories through `/permissions path set workspace read` if they are outside the platform preset. For commands that automatically traverse the entire checkout, put this setting in user configuration or apply it for the session. A workspace-local `.loop` directory is protected, including its metadata on macOS.

Traversal tools using that configuration layout must exclude the protected directory through their own discovery options. On macOS, Loop still starts command text in Dash and an absolute `#!/bin/bash` shebang still selects Apple's Bash. [Sandbox paths](scope.md#sandbox-paths).

```toml
[tools.sandbox_environment]
PATH = "/path/to/installed/bash/bin:/usr/bin:/bin"
```

Host account lookup and stock process pools start off on macOS. The agent can request an available service when the command needs it, and the owner reviews its effects in the prepared command approval. A previously enabled workspace service is included when an ordinary command invokes a recognized project launcher or build recipe. A saved verification task uses only the services in its owner-controlled definition. [Optional sandbox capabilities](scope.md#optional-sandbox-capabilities).

Use a TOML table or a quoted JSON object with `/config set tools.sandbox_environment`. For `tools.sandbox_path_aliases`, use a TOML array or a quoted JSON array with `/config set`. A saved verification task can supply its own `environment` object through `/verify save`. Use `{"output":"report.json"}` for a task-specific output path. Task entries override workspace entries of the same name.

For installations with versioned directories, you can put a stable directory symlink on `PATH` and declare the exact symlink in `tools.sandbox_path_aliases`. The separate read scope must cover the current target. Loop revalidates bound search directories and executable identities at admission. If the install changes during approval, submit a fresh request after the upgrade.

`app.allow_direct_host_execution` is off by default. A trusted user may enable the explicit `request_host_command` tool for the session with `/config set app.allow_direct_host_execution true`, or persist it with `scope=user`. Workspace configuration, environment variables, permission presets, and model requests cannot enable it. Persistent activation uses the same owner-private storage checks as YOLO. `/config get app.allow_direct_host_execution` shows its effective state and source. Enabling it makes the tool eligible for the next context window. Disabling it withdraws dispatch authority immediately, invalidates pending approvals, and leaves remembered grants dormant. It does not terminate an already running host process. [Harness-owned host fallback](scope.md#harness-owned-host-fallback) has its own approval path.

When enabled, `request_host_command` requests a separate unrestricted run with the exact command, working directory and an agent-supplied reason. Managed host prohibitions and explicit host denies still apply. An explicit host `ask` requires one-time human approval. With YOLO also enabled, eligible host requests can execute without a prompt and do not save a grant. Sandbox resource denials do not constrain an authorized host run.

`app.yolo` is off by default. Enabling it skips Loop confirmation prompts for eligible operations, so the agent can request private data, change or delete files, and use networks. Ordinary commands remain sandboxed. If the separate trusted `app.allow_direct_host_execution` setting is enabled, eligible explicit host requests run unrestricted without a prompt. Hard policy denies, invalid identities, and unavailable enforcement still stop requests.

`app.allow_direct_host_fallback` defaults to true and controls eligibility for [harness-owned host fallback](scope.md#harness-owned-host-fallback). To disable harness retries, set `/config set app.allow_direct_host_fallback false` for the session or add `scope=user` to persist it. Resetting it restores the built-in eligibility. Changing it invalidates pending host offers. The model-visible host tool has its own setting.

`app.yolo_auto_approve_host_fallback` is a separate opt-in and defaults to false. With YOLO and fallback eligibility active, it allows the owning foreground call or poll to approve an eligible fallback once. A trusted user can set it with `/config set app.yolo_auto_approve_host_fallback true` for the session or add `scope=user` to persist it. Changing it invalidates pending host offers. A host policy that requires fresh human approval or denies the host operation takes precedence.

Loop displays this warning before a human `/config set app.yolo true` takes effect. To keep YOLO active after restart, explicitly run `/config set app.yolo true scope=user`. A session setting takes precedence over the saved value. A child process launched inside a native sandbox inherits that sandbox even when its own YOLO setting is enabled. `/config get app.yolo` shows the effective state, source, and saved user value. A session `false` masks a saved user `true` until replaced, cleared by a successful reload or lost when the workspace runtime closes. Reload or a workspace switch can therefore reveal saved activation. It warns before activation and still checks managed policy.

To disable it now and on restart, run `/config set app.yolo false scope=user`. This command replaces an existing session `true` too. A library caller editing only the durable layer without requesting session application can leave the session value in effect. Startup announces whether a trusted saved activation is active or suppressed by managed policy. Persistent activation requires an owner-private, real user configuration directory and file. An untrusted or ambiguous saved activation fails closed.

When loading a trusted execution setting, require a TOML boolean. For a saved opt-in beyond the defaults, verify that the user file is outside the workspace in a real private directory. Require a regular file owned by the user, mode `0600`, one link, no extended access ACL and unchanged identity and bytes on verification. During explicit YOLO activation, withhold newly granted automatic authority through runtime application and publication. Recheck managed policy before publication. Settle a cancelled mutation, and on failure preserve only previously active authority that has not since been revoked. Disable automatic decisions if rollback cannot be verified.

YOLO grants each eligible request once and does not save an approval rule. Recovery of an uncertain tool result still needs a separate explicit decision. Disabling YOLO affects new decisions. Stopping a run can leave a handed-off command active. [Cancel the job and check cleanup](jobs.md#lifecycle-and-revocation). An installed [protected administrator policy](permissions.md#optional-administrator-policy) can prohibit YOLO activation, deny operations, require sandbox execution, prohibit host execution, or require a fresh human decision. YOLO cannot override those restrictions. Managed enforcement is unavailable on an unmanaged installation.

During ordinary execution `conversation.input_mode = "queue"` admits plain text as a follow-up after the current run. Set it to `"steer"` for deferred correction. See [explicit interruption, paused runs and resumption](conversation.md#input-and-presentation) for exceptions.

## Environment and time

`[context]` uses the normal user, workspace, and session scopes. Workspace settings override user settings, and session edits apply within the current workspace runtime. For example, `/config set context.show_country true scope=session` opts into country disclosure for the current process. Basic disclosure supplies the execution OS and architecture, command shell, and the `$WORKSPACE_ROOT` alias. Set `show_workspace_path` to disclose the resolved tool directory. [Benchmark trials](assessment.md#repeatable-inputs) omit their temporary directory and use the assessment start for automatic date and offset fields. Set `mode = "off"` to disable automatic disclosure. The clock and runtime path guidance remain available.

Loop supplies the local date only in a verified request suffix, outside replayed history. `show_timezone` controls the timezone name and offset in that suffix. Routes without a verified suffix use `get_current_datetime` for the date and time. This keeps a date or offset change from rewriting the existing prefix when a session is reopened. Both the automatic date and the clock use a configured IANA `timezone` override, then the trusted client timezone, then host local time. Timezone changes apply immediately.

To reproduce the disclosure, wrap lines in `<environment_context>` and `</environment_context>` with LF separators and no final newline. Emit `key: value` for present, nonempty fields in this order — `current_date timezone utc_offset operating_system architecture shell workspace workspace_path country`. Use an ISO calendar date, the selected zone and signed offset, host system and machine names, `/bin/sh` and `$WORKSPACE_ROOT`. Escape XML metacharacters including both quotes. Replace CR, LF, tab, vertical tab, form feed, U+001C–001E, U+0085, U+2028 and U+2029 with decimal character references. Backslash-escape any remaining unencodable code point for UTF-8.

With `show_country` enabled, Loop uses a configured two-letter `country` override or the explicit region from the process locale. Locale discovery checks `LC_ALL`, `LC_TIME`, and `LANG` in that order. The region reflects locale settings. Loop omits the field when the effective locale supplies no two-letter region. Country disclosure defaults to off. Disclosure controls apply as soon as they are loaded or edited. The environment block is generation-only. A deployment that requires leading guidance can render it in the leading prompt. A deployment that reuses turn checkpoints can replay prior blocks in a live window while the disclosed facts still match. Those blocks stay out of saved sessions.

## Environment variables

At interactive launch, search upward from the starting directory for a `.env` file. Inherited environment values take precedence over entries from that file. Load it once before profile and workspace selection. A workspace switch does not search again. Restart after changing shell exports or `.env`. [Diagnostic routing](providers.md#openai-compatible-endpoints) has additional trust checks.

The CLI accepts these named settings. Resolve ordinary fields using [layer precedence](#config-files-and-scope). See [all settings](#see-all-settings) for types and stored defaults, including optional values. Unset wait values inherit the [effective wait defaults](jobs.md#launch-and-wait).

| Environment variable | Setting |
| --- | --- |
| `BASE_URL` | `backend.base_url` |
| `DEFAULT_MODEL` | `backend.default_model` |
| `OPENAI_API_KEY` | `backend.api_key` |
| `CONTEXT_WINDOW` | `backend.context_window` |
| `OPENAI_MAX_RETRIES` | `backend.max_retries` |
| `LOOP_REQUEST_TIMEOUT_SECONDS` | `backend.request_timeout_seconds` |
| `LOOP_MAX_GENERATION_SECONDS` | `backend.max_generation_seconds` |
| `LOOP_MAX_RESPONSE_CHARS` | `backend.max_response_chars` |
| `LOOP_MAX_OUTPUT_TOKENS` | `backend.max_output_tokens` |
| `LOOP_REPETITION_DETECTION` | `backend.repetition_detection` |
| `LOOP_REPETITION_PENALTY` | `backend.repetition_penalty` |
| `LOOP_REPETITION_MIN_PATTERN_SIZE` | `backend.repetition_min_pattern_size` |
| `LOOP_REPETITION_MAX_PATTERN_SIZE` | `backend.repetition_max_pattern_size` |
| `LOOP_REPETITION_MIN_COUNT` | `backend.repetition_min_count` |
| `OPENAI_HYPERPARAMETER_POLICY` | `backend.hyperparameter_policy` |
| `USER_AGENT` | `web.user_agent` |
| `LOOP_COMMAND_DEFAULT_INITIAL_WAIT_SECONDS` | `tools.command_default_initial_wait_seconds` |
| `LOOP_COMMAND_JOB_RUNTIME_LIMIT_SECONDS` | `tools.command_job_runtime_limit_seconds` |
| `LOOP_COMMAND_DEFAULT_POLL_WAIT_SECONDS` | `tools.command_default_poll_wait_seconds` |
| `LOOP_COMMAND_MAX_WAIT_SECONDS` | `tools.command_max_wait_seconds` |
| `LOOP_AGENT_NAME` | `app.agent_name` |
| `LOOP_CONVERSATION_INPUT_MODE` | `conversation.input_mode` |
| `LOOP_MODEL` | `app.model` |
| `LOOP_TEMPERATURE` | `app.temperature` |
| `LOOP_REASONING_EFFORT` | `app.reasoning_effort` |
| `LOOP_STREAM` | `app.stream` |
| `LOOP_DEBUG` | `app.debug` |
| `LOOP_STARTUP_DIAGNOSTICS` | `app.startup_diagnostics` |
| `LOOP_COMPACTION_MODE` | `app.compaction_mode` |
| `LOOP_COMPACTION_RESERVE_TOKENS` | `app.compaction_reserve_tokens` |
| `LOOP_PROMPT_ON_RECOVERABLE_ERROR` | `app.prompt_on_recoverable_error` |
| `LOOP_MAX_AGENT_TURNS` | `app.max_agent_turns` |
| `LOOP_LOG_LEVEL` | `logging.level` |
| `LOOP_LOG_MAX_BYTES` | `logging.max_bytes` |
| `LOOP_LOG_BACKUP_COUNT` | `logging.backup_count` |
| `LOOP_TELEMETRY_QUEUE_CAPACITY` | `telemetry.queue_capacity` |
| `LOOP_TELEMETRY_BATCH_SIZE` | `telemetry.batch_size` |
| `LOOP_TELEMETRY_FLUSH_SECONDS` | `telemetry.flush_seconds` |
| `LOOP_TELEMETRY_SHUTDOWN_TIMEOUT` | `telemetry.shutdown_timeout` |
| `LOOP_TELEMETRY_SQLITE_BUSY_TIMEOUT_MS` | `telemetry.sqlite_busy_timeout_ms` |

The CLI supplies its configured `backend.base_url` to the adapter and defaults to the [local compatible endpoint](#see-all-settings). A non-empty `base_url` passed to `OpenAIBackend` takes precedence over `OPENAI_BASE_URL`. To use the SDK's default OpenAI endpoint, leave `OPENAI_BASE_URL` unset and omit `base_url` in Python or set `backend.base_url = ""` in the CLI.

## Web requests

The `fetch_content` and `fetch_file` tools send a browser-like user agent by default. Set `[web].user_agent` in user or workspace configuration, or set `USER_AGENT`, to change it.
