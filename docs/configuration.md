# Configuration

## Config files and scope

The CLI stores a complete, commented user configuration in the platform-native application configuration directory. An optional `.loop/config.toml` contains workspace-specific overrides. Both files are private to your account; do not commit secrets from the local override.

Most settings resolve in this order, from lowest to highest priority: built-in defaults, user configuration, workspace overrides, environment variables, and session overrides. Configuration edits ask for a scope when one is omitted. `app.yolo` accepts a trusted user setting or a session setting. `/config set app.yolo` defaults to session scope. Workspace files cannot control YOLO, and unrelated environment variables such as `APP` and `APP__YOLO` are ignored.

The application uses one active workspace per process. Sessions and permission policies belong to that workspace. Telemetry, the audit database, and the `app.log` file are shared across workspaces.

Set `LOOP_CONFIG_HOME`, `LOOP_DATA_HOME`, or `LOOP_STATE_HOME` to override the corresponding platform-native directory. Run `/app dirs` to see the resolved locations. Keep profile directories disjoint from the active workspace. If they overlap, startup and doctor identify the conflicting path so you can move the storage or use a different workspace.

New CLI sessions keep working files in a private directory under `~/.loop-scratch` or under `scratch` below `LOOP_DATA_HOME`. Loop prefers a path without whitespace and requires a location outside the checkout. Quote `$TMPDIR` in shell commands so they work with either path. Existing sessions reopen their recorded working directories while those locations remain safe and outside the active checkout.

Use these commands to manage workspace identities and locations:

- `/workspace attach <path> [workspace-id]` registers a location or associates it with an existing workspace identity.
- `/workspace forget <id-or-path>` deactivates a location mapping without deleting the workspace's stored data.
- `/workspace rekey <path>` gives a copied workspace a fresh identity while retaining the original identity and data.
- `/workspace switch <id-or-path>` switches the active workspace and rebuilds workspace-scoped services. If rebuilding fails, Loop restores the previous workspace.

Forget and rekey require confirmation. Loop imports legacy sessions, policies, logs, and audit records into the new stores without deleting the original files. Interrupted imports can be retried safely.

## See all settings

The generated file contains every setting and its built-in value. The example below shows commonly used settings. Settings that can be unset, such as `context_window`, `file_input_mode`, `model`, `temperature`, and `reasoning_effort`, appear as commented `<unset>` entries because TOML has no null value.

Existing version 1 files with a `[loop]` settings table remain readable as `[app]`; Loop writes the current table name when that file is next saved. A file containing both tables is rejected because their precedence is ambiguous.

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
structured_output_mode = "auto"
structured_output_max_retries = 1
hyperparameter_policy = "fallback"

[conversation]
input_mode = "queue" # "queue" | "steer"

[app]
agent_name = "Loop"
# temperature = <unset>
# reasoning_effort = <unset>
stream = true
debug = false
startup_diagnostics = true
compact_choices = true
yolo = false
compaction_mode = "append" # "append" | "prepend"
# compaction_reserve_tokens = <unset>
prompt_on_recoverable_error = true
max_agent_turns = 25

# Web requests use a browser-like user agent by default.
# See "Web requests" below to override it.

[context]
mode = "basic" # "basic" | "off"
show_timezone = true
show_country = false
show_workspace_path = false
# timezone = "Europe/Luxembourg"
# country = "LU"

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

## OpenAI-compatible endpoints

Loop checks sandbox setup and sends a bounded, authenticated model-catalog request before the first prompt. Set `app.startup_diagnostics = false` or export `LOOP_STARTUP_DIAGNOSTICS=false` to disable these checks. `/app doctor` remains available. The probe uses supported HTTP(S) routes from verified owner-private user settings or the inherited environment. Review and export any backend routing supplied by a workspace or its dotenv file before probing it, including custom headers and provider organization or project settings. Opening the conversation restores saved model preferences locally. Loop resolves model metadata when you start model work or run a command that needs it. Model requests use the effective settings from all supported layers.

Set `backend.base_url` to the server's OpenAI-compatible base URL, including any deployment prefix. Set `backend.api_key` for authentication and `backend.default_model` to a model ID exposed by the server. Loop uses Responses where available and selects Chat Completions when the endpoint lacks Responses or an operation has a different supported contract. A route change requires a pre-generation capability rejection or known model or server metadata. Opaque Responses state requires a Responses route that can replay it.

`backend.context_window` sets an optional upper bound. Loop discovers the selected model's active capacity from deployed metadata and uses the smaller value when both are available. When the endpoint does not expose a deployed limit, Loop uses the configured value if present.

Structured output uses the wire's JSON Schema field when supported. In `auto` mode, an explicit schema capability rejection can also use prompt guidance and local schema validation while preserving the wire required by attached media. `native` requires the provider's schema field. `prompt` uses prompt guidance and local validation on the selected wire. Loop validates the final answer against the schema after any requested tool rounds and after checking any streamed completion and output limits. Function calling, reasoning, usage, modalities, provider token counts, and native compaction depend on the deployed model and endpoint. Loop uses portable compaction for ordinary history when native compaction is unavailable.

Loop uses the endpoint's OpenAPI request schemas, model metadata, and explicit capability rejections to choose supported operations. Feature discovery uses the configured origin and deployment prefix and reads optional OpenAPI and native metadata documents up to 2 MiB. Tokenizer fallbacks require a compatible request shape, and Loop estimates usage locally when an exact provider count is unavailable.

When `backend.retention_policy` requires `store=false`, Loop sends that field for generation and compatible Chat input counts. Loop uses Chat Completions only when the endpoint advertises an unambiguous, writable top-level boolean `store` field that accepts `false`. A request that requires Chat Completions fails before generation when discovery cannot establish that contract. Auto structured output can use prompt guidance and local validation over Responses when only the Chat schema route is known and the storage control is unavailable.

## Edit settings while Loop is running

Loop validates settings at startup and requires existing configuration paths to resolve to regular files. If loading fails, it reports a redacted diagnostic and asks whether to retry after repair, use built-in defaults for this session, or halt. The defaults bypass ignores saved and environment settings, turns YOLO and direct-host execution off, and leaves saved files intact until you explicitly save replacement settings. Saving from defaults archives the original file first; a concurrent edit requires reloading before saving. Missing configuration is created from defaults. It uses the built-in backend settings, so check the destination before sending requests. On reload failure, Loop offers retry, continuing with the last valid settings, or halting. When a specific invalid file can be verified, recovery also offers to archive it in a private directory and reset that scope; environment and ambiguous failures require manual repair. Changes made through `/config` preserve comments and formatting in the configuration file.

Use `/config` to browse, inspect, change, or reset effective settings. Completion suggests setting names and values:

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
/config reset  # prompts for scope and confirmation
/config reload
```

`/config get <path> scope=<user|workspace|session>` displays the value explicitly set in that loaded layer. You can also pass the scope after the setting path, as in `/config get app.temperature user`. An absent field appears as **Not set**. Use `/config get scope=<scope>` to list the public entries present in a layer. Omit the scope to inspect effective values and their sources.

`/config set` applies the chosen value in the current process for every supported scope. A user or workspace edit saves only to the selected file. Loop updates a session override for the setting if one already exists or if a higher-priority layer would mask the saved value. Session edits apply in memory. A reload or a new process resolves the saved values in their usual order. Use `/config secret` for credentials.

`/config reset <setting>` resets one setting. `/config reset` resets every setting supported by the selected scope. A workspace reset clears the affected workspace and session overrides and uses the inherited environment, user, or built-in value. Trusted execution settings belong to the user and session scopes. A user reset saves built-in defaults and clears the affected session overrides. If the workspace or environment would mask a user reset, Loop applies the default for the current session. A session reset applies built-in defaults for the selected settings without writing either file.

`/config reload` validates both files, clears all session overrides, and applies the resulting values even if neither file changed. This includes temporary overrides created by `/config set` when another layer would mask the saved value. Environment values take precedence over workspace values, then user values, then built-in defaults. If validation fails, the last valid configuration and session settings remain active.

Live settings, including logging and telemetry, apply to the next relevant operation. Startup diagnostics apply at startup. Settings pinned to a model window apply when that window is rebuilt so in-flight work and request recovery retain their original settings. API-key input and configuration output are masked.

`app.compact_choices` defaults to `true`. Interactive terminals put choices on the question line, trying shorter labels when the full labels are too wide and showing just the shortcuts when the shorter labels also exceed the available space. Press Tab for the full labels. Loop prints the full list if the shortcuts cannot fit, input is masked, or autocomplete is unavailable. Use `/config set app.compact_choices false` and choose session, workspace, or user scope to always print the full list starting with the next prompt.

The command settings name four separate durations. `tools.command_job_runtime_limit_seconds` sets the finite, positive deadline for the whole command, starting when the native process launches. `tools.command_default_initial_wait_seconds` sets the default wait for `run_command`, and `tools.command_default_poll_wait_seconds` sets the default wait for `poll_command_job`. Leaving them unset uses 30 and 60 seconds respectively, each bounded by `tools.command_max_wait_seconds`. This cap defaults to 180 seconds and may be configured from 0 through 3,600 seconds. Explicitly configured default waits must be finite, nonnegative, and within the cap. A wait of `0` returns immediately. A poll ends when its wait expires or the command completes, regardless of output arriving during the wait. Active context windows retain their command timings until the next context rebuild. Each job keeps the runtime limit it started with. Runtime limits that exceed the clock's ability to preserve the native preparation deadline are rejected.

Ordinary commands inherit the selected search path. When a project launcher or a linked workspace executable identifies an additional installed runtime, the command approval includes its readable paths. The settings below provide explicit overrides for other installations and project-specific environment variables.

Set `tools.sandbox_environment` to a table of non-secret variables for sandboxed commands. String values are literal. A literal `PATH` replaces the inherited search path for both executable lookup and execution. Other entries are assigned after the shell enters confinement. Use `{ output = "relative/path" }` to set a variable to a path beneath that command's private `$LOOP_OUTPUT_DIR`. Use `.` to select the output directory itself. Loop creates the attempt directory. The command creates any additional directories or files. Loop reserves `IFS` and its generated workspace, home, temporary, cache and transport variables.

```toml
[tools.sandbox_environment]
REPORT_FILE = { output = "report.json" }
```

Set `tools.sandbox_path_aliases` to exact absolute directory symlinks when an already approved runtime needs an alternative spelling. Loop activates an alias when a saved read rule or the command's requested read roots cover its target. Unavailable aliases stay dormant. A command that selects an executable through an unapproved alias needs explicit read access to the canonical runtime directory. A declaration of a variable, search path or alias grants no file or network access. [Sandbox command and runtime access](tools.md#run-shell-commands).

To select an installed Bash by name, put its `bin` directory first in the configured search path. Include the system directories your commands use and grant read access to the actual runtime directory and any support directories through `/permissions path set workspace read` if they are outside the platform preset. For commands that automatically traverse the entire checkout, put this setting in user configuration or apply it for the session. A workspace-local `.loop` directory is protected, including its metadata on macOS. Traversal tools using that configuration layout must exclude the protected directory through their own discovery options. On macOS, Loop still starts command text in Dash and an absolute `#!/bin/bash` shebang still selects Apple's Bash. [Sandbox paths](permissions.md#sandbox-paths).

```toml
[tools.sandbox_environment]
PATH = "/path/to/installed/bash/bin:/usr/bin:/bin"
```

Host account lookup and stock process pools start off on macOS. The agent can request an available service when the command needs it, and the owner reviews its effects in the prepared command approval. A previously enabled workspace service is included when an ordinary command invokes a recognized project launcher or build recipe. A saved verification task uses only the services in its owner-controlled definition. [Optional sandbox capabilities](permissions.md#optional-sandbox-capabilities).

Use a TOML table or a quoted JSON object with `/config set tools.sandbox_environment`. For `tools.sandbox_path_aliases`, use a TOML array or a quoted JSON array with `/config set`. A saved verification task can supply its own `environment` object through `/verify save`. Use `{"output":"report.json"}` for a task-specific output path. Task entries override workspace entries of the same name.

For installations with versioned directories, you can put a stable directory symlink on `PATH` and declare the exact symlink in `tools.sandbox_path_aliases`. The separate read scope must cover the current target. Loop revalidates bound search directories and executable identities at admission. If the install changes during approval, submit a fresh request after the upgrade.

`app.allow_direct_host_execution` is off by default. A trusted user may enable it for the session with `/config set app.allow_direct_host_execution true`, or persist it with `scope=user`. Workspace configuration, environment variables, permission presets, and model requests cannot enable it. Persistent activation uses the same owner-private storage checks as YOLO. `/config get app.allow_direct_host_execution` shows its effective state and source. Enabling it makes the tool eligible for the next context window. Disabling it withdraws dispatch authority immediately, invalidates pending approvals, and leaves remembered grants dormant. It does not terminate an already running host process.

When enabled, `request_host_command` requests a separate unrestricted run with the exact command, working directory and an agent-supplied reason. Managed host prohibitions and explicit host denies still apply. An explicit host `ask` requires one-time human approval. With YOLO also enabled, eligible host requests can execute without a prompt and do not save a grant. Sandbox resource denials do not constrain an authorized host run. A sandbox failure never enables this setting or executes a host retry.

`app.yolo` is off by default. Enabling it skips Loop confirmation prompts for eligible operations: the agent can request private data, change or delete files, and use networks. Ordinary commands remain sandboxed. If the separate trusted `app.allow_direct_host_execution` setting is enabled, eligible explicit host requests run unrestricted without a prompt. Hard policy denies, invalid identities, and unavailable enforcement still stop requests; the native sandbox remains active for ordinary sandboxed commands. Loop displays this warning before a human `/config set app.yolo true` takes effect. To keep YOLO active after restart, explicitly run `/config set app.yolo true scope=user`. A session setting takes precedence over the saved value. A child process launched inside a native sandbox inherits that sandbox even when its own YOLO setting is enabled. `/config get app.yolo` shows the effective state, source, and saved user value. A session `false` masks a saved user `true` only until restart; set `scope=user` to `false` to keep it off. A user `false` does not erase an active session `true`; disable that session too. Startup announces whether a trusted saved activation is active or suppressed by managed policy. Persistent activation requires an owner-private, real user configuration directory and file. An untrusted or ambiguous saved activation fails closed.

YOLO grants each eligible request once and does not save an approval rule. A failed sandbox command never automatically launches a host command. Recovery that could repeat a previous effect or needs a missing choice stays unresolved for an explicit action. Disabling YOLO affects new decisions; a process already running may retain its admitted authority, so stop the active run when immediate withdrawal is needed. An installed [protected administrator policy](permissions.md#optional-administrator-policy) can prohibit YOLO activation, deny operations, require sandbox execution, prohibit host execution, or require a fresh human decision; YOLO cannot override those restrictions. Managed enforcement is unavailable on an unmanaged installation.

While an agent run is active, `conversation.input_mode = "queue"` admits plain text as a follow-up that runs after the current operation settles. Set it to `"steer"` to admit plain text at steering priority and stop the run at its next safe boundary. Explicit `/queue` and `/steer` commands override this setting.

## Environment and time

`[context]` uses the normal user, workspace, and session scopes. Workspace settings override user settings, and session edits apply for the current Loop process. For example, `/config set context.show_country true scope=session` opts into country disclosure for the current process. Basic disclosure supplies the execution OS and architecture, command shell, and the `$WORKSPACE_ROOT` alias. Set `show_workspace_path` to disclose the resolved tool directory. Set `mode = "off"` to disable automatic disclosure. The clock and runtime path guidance remain available.

Loop supplies the local date only in a verified request suffix, outside replayed history. `show_timezone` controls the timezone name and offset in that suffix. Routes without a verified suffix use `get_current_datetime` for the date and time. This keeps a date or offset change from rewriting the existing prefix when a session is reopened. Both the automatic date and the clock use a configured IANA `timezone` override, then the trusted client timezone, then host local time. Timezone changes apply immediately.

With `show_country` enabled, Loop uses a configured two-letter `country` override or the explicit region from the process locale. Locale discovery checks `LC_ALL`, `LC_TIME`, and `LANG` in that order. The region reflects locale settings. Loop omits the field when the effective locale supplies no two-letter region. Country disclosure defaults to off. Disclosure controls apply as soon as they are loaded or edited. The environment block is generation-only. A deployment that requires leading guidance can render it in the leading prompt. A deployment that reuses turn checkpoints can replay prior blocks in a live window while the disclosed facts still match. Those blocks stay out of saved sessions.

## Context window settings

The first model request pins the agent name, instruction template, file input mode, ordered tool definitions, and four command timing values. Changes to these settings show as pending in `/config` with their current effective values. The next window uses the saved values after a successful compaction, an actual model or provider switch, or when a new session starts. Reopening a session restores the pinned values.

When the backend context limit is configured or discovered, Loop checks pending generation and planned compaction against their context budgets. This can add a separate input-token count request before generation, including when retrying an already admitted request. Generation requires input space plus an output reserve sized to the model's context limit. A smaller `backend.max_output_tokens` lowers the reserve within the endpoint’s supported range. The default Responses endpoint requires at least 16 output tokens. Loop also lowers the requested output limit when necessary to fit the remaining capacity, using an estimate when the provider cannot count the prepared input. With `backend.max_output_tokens` unset, Loop uses the available output budget when it can size the request. The provider determines the limit when no budget is available. `app.compaction_reserve_tokens` can trigger compaction earlier on the next new model request. A value at least as large as the model window selects automatic sizing for that model.

`app.compaction_mode` controls portable summarization. The default `"append"` adds a summary task to an eligible generation prefix. `"prepend"` always uses the standalone prompt with dedicated leading instructions. Routes that support trailing application guidance combine current guidance and disclosed environment facts in one final message for generation. Append can reuse the history before that message. Loop uses a standalone prompt when the generation prefix embeds earlier request-local guidance or a deployment requires those facts in the leading field. Standalone summaries apply the configured temperature and reasoning effort. After a restart or change to the request format, prefix reuse becomes eligible once generation completes on the current client with the current rendering. Native compaction takes priority in either mode.

When reading older TOML files, Loop discards `app.compaction_threshold` and preserves any explicit token reserve. A percentage has no single token equivalent across model windows, so legacy-only files use automatic sizing. The retired key is removed the next time Loop saves the file. The old `LOOP_COMPACTION_THRESHOLD` environment variable has no effect.

Temperature and reasoning effort apply on the next model request. On routes that support append-only reasoning changes, Loop keeps the initial request-level effort and replays changes at their original positions. Other endpoints use the current effort on each request. Replacing a backend client on the same route for a timeout or credential change preserves the window.

## Configure the backend from Python

Pass settings directly to `OpenAIBackend` when using a different server or model:

```python
from loop import OpenAIBackend

backend = OpenAIBackend(
    base_url="https://my-host.local/v1",
    api_key="your-api-key",
    default_model="your-model-id",
    max_retries=2,
    request_timeout_seconds=600.0,
    repetition_detection="auto",
    repetition_min_pattern_size=1024,
    repetition_max_pattern_size=16384,
    repetition_min_count=3,
)
```

## Backend behavior

### Repetition and response limits

For compatible local models, `repetition_detection = "auto"` sends optional repetition settings to the server and records a sanitized advisory when Loop detects a substantial exact repeated block. `client` and `both` opt in to client-side cancellation. `server` uses the client detector only if the server rejects its extension. A server `repetition_detected` result is retried once. These server settings are optional and fall back gracefully.

`request_timeout_seconds` limits idle time between transport activity; it is not a total generation deadline. Loop has no generation-duration or response-length limit by default. For unattended deployments, set `max_generation_seconds`, `max_response_chars`, or `max_output_tokens` when a budget is needed. Write large artifacts with file tools instead of returning them as chat text.

### File mentions

The selected backend chooses the default format for complete text references. Set `file_input_mode="text"` to send text or `file_input_mode="native"` to use the backend's attachment format. Split previews are sent as text ranges.

Project-path mentions use immutable content snapshots so resumed conversations can read the original version. A mention snapshots up to 10 MiB per file, or up to 1 MiB for a Markdown section. Use `read_text_file` for larger text files. Text previews share a 64 KiB aggregate budget per group and use up to 4 KiB per reference. Large text files show both ends and provide inward continuations and search through `read_cached_content`. Directory previews show the beginning of their listings. Binary mentions still require an eager attachment of up to 4 KiB, in a group of at most two references.

Cached reads and searches check the original project sources against current policy. For a saved snapshot without recorded source authority, retrieve omitted content through a fresh authorized read of the source.

## Environment variables

The `loop` command accepts environment overrides for automation:

| Setting                     | Environment variable                        | Built-in default               |
| --------------------------- | ------------------------------------------- | ------------------------------ |
| Base URL                    | `BASE_URL`                                  | `http://localhost:8000/v1`     |
| Backend model               | `DEFAULT_MODEL`                             | `nvidia/Qwen3.6-35B-A3B-NVFP4` |
| API key                     | `OPENAI_API_KEY`                            | `local-api-key`                |
| Context window              | `CONTEXT_WINDOW`                            | unset                          |
| Automatic retries           | `OPENAI_MAX_RETRIES`                        | `2`                            |
| Temperature                 | `LOOP_TEMPERATURE`                          | unset                          |
| Reasoning effort            | `LOOP_REASONING_EFFORT`                     | unset                          |
| Hyperparameter policy       | `OPENAI_HYPERPARAMETER_POLICY`              | `fallback`                     |
| Web user agent              | `USER_AGENT`                                | browser-like user agent        |
| Command runtime limit       | `LOOP_COMMAND_JOB_RUNTIME_LIMIT_SECONDS`    | `3600.0`                       |
| Command initial wait        | `LOOP_COMMAND_DEFAULT_INITIAL_WAIT_SECONDS` | `30.0`                         |
| Command completion poll     | `LOOP_COMMAND_DEFAULT_POLL_WAIT_SECONDS`    | `60.0`                         |
| Maximum command wait        | `LOOP_COMMAND_MAX_WAIT_SECONDS`             | `180.0`                        |
| Agent name                  | `LOOP_AGENT_NAME`                           | `Loop`                         |
| Active input mode           | `LOOP_CONVERSATION_INPUT_MODE`              | `queue`                        |
| Model                       | `LOOP_MODEL`                                | unset                          |
| Stream responses            | `LOOP_STREAM`                               | `true`                         |
| Debug responses             | `LOOP_DEBUG`                                | `false`                        |
| Compaction mode             | `LOOP_COMPACTION_MODE`                      | `append`                       |
| Compaction reserve          | `LOOP_COMPACTION_RESERVE_TOKENS`            | unset                          |
| Prompt on recoverable error | `LOOP_PROMPT_ON_RECOVERABLE_ERROR`          | `true`                         |
| Maximum agent turns         | `LOOP_MAX_AGENT_TURNS`                      | `25`                           |
| Log level                   | `LOOP_LOG_LEVEL`                            | `INFO`                         |
| Log size                    | `LOOP_LOG_MAX_BYTES`                        | `5242880`                      |
| Log backups                 | `LOOP_LOG_BACKUP_COUNT`                     | `3`                            |
| Telemetry queue capacity    | `LOOP_TELEMETRY_QUEUE_CAPACITY`             | `4096`                         |
| Telemetry batch size        | `LOOP_TELEMETRY_BATCH_SIZE`                 | `128`                          |
| Telemetry flush interval    | `LOOP_TELEMETRY_FLUSH_SECONDS`              | `0.1`                          |
| Telemetry shutdown timeout  | `LOOP_TELEMETRY_SHUTDOWN_TIMEOUT`           | `2.0`                          |
| SQLite busy timeout         | `LOOP_TELEMETRY_SQLITE_BUSY_TIMEOUT_MS`     | `2500`                         |

The CLI supplies its configured `backend.base_url` to the adapter and defaults to the local compatible endpoint above. A non-empty `base_url` passed to `OpenAIBackend` takes precedence over `OPENAI_BASE_URL`. To use the SDK's default OpenAI endpoint, leave `OPENAI_BASE_URL` unset and omit `base_url` in Python or set `backend.base_url = ""` in the CLI.

## Hyperparameters and retries

`temperature` and `reasoning_effort` are optional per-agent settings, so agents can share a backend with different controls. `/reasoning` shows the current setting. `/reasoning <level>` saves the advertised level with its model for the session and as the workspace preference. Choose `/reasoning default` to save Provider default explicitly. In TOML, set `reasoning_effort = "default"` to override a lower-priority preference with Provider default. Environment settings continue to control the startup model and effort when set.

Loop reads explicit effort choices from the configured endpoint's model catalog. When that catalog is silent, it can read graded settings from a matching native model record, llama.cpp template metadata, or Ollama model details. Native discovery targets the active model or the model named in a combined selection and does not send an inference request. Completion offers only Provider default when there is no verified effort list. If the lookup fails when applying an effort, Loop reports the failure and keeps the current setting. Endpoints that publish only general reasoning support, or that use deployment-specific mappings without advertising a list, can still be configured with a value documented for the deployment. `/models` shows efforts reported by the catalog or already discovered locally.

Loop warns and uses Provider default if the configured reasoning effort is outside a known model's choices or the provider explicitly rejects it before generation. A rejection affects only the current generation, and a rejected mid-conversation effort update resets to Provider default at its position. The configured preference remains in place for later requests. A deployment with incomplete or stale metadata may require another retry. Completion continues to reflect the model's declared capabilities.

`hyperparameter_policy` controls sampling settings such as temperature. Its default `"fallback"` omits temperature when the provider declares or reports it as unsupported. `"strict"` sends the configured temperature and preserves provider errors for that control. Reasoning fallback applies under either policy. Set either `temperature` or `top_p`. The OpenAI API recommends changing one sampling control at a time.

Connection, timeout, conflict, rate-limit, and server failures use bounded exponential-backoff retries from the OpenAI SDK. If retries run out, the interactive loop offers to retry the response. If the selected model is missing, Loop discovers available models and lets the user choose a replacement. Python callers receive normalized backend exceptions and can handle them directly.

## Web requests

The `fetch_content` and `fetch_file` tools send a browser-like user agent by default. Set `[web].user_agent` in user or workspace configuration, or set `USER_AGENT`, to change it.
