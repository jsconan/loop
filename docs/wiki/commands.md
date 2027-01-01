# Commands and completion

[Wiki](README.md) · [Conversation](conversation.md) · [Instructions](instructions.md) · [Tools](tools.md)

## Contract

Resolve command names, aliases and availability using the same capabilities for help, dispatch and completion. Offer contextual parameters only after the relevant action is selected. Where positional values are offered, omit a redundant parameter name unless the user starts typing that name. Sort visible names after filtering. The provider owns its grammar and capabilities. Help is mandatory. Exit aliases are configurable. Consume a malformed, unavailable or unknown command locally so an input error can neither leave the app nor become a provider request.

The ordinary prompt interprets the marker. Literal queue, steering and permission corrections bypass dispatch. Preserve that intent in editor recall while the original command-like first word remains. Direct user tool calls and verification shortcuts have a distinct authority and result surface from agent calls.

## Acceptance

| Scenario | Required observation | Enforcement | Checks |
| --- | --- | --- | --- |
| `commands.surface` | Bind an interactive owner. Offer help before startup, add exit during conversation, and check the [unresolved pause restriction](conversation.md). Idle-only actions currently remain unavailable while paused. Check pending-response, continuation and retry independently. | [composition](../../src/loop/application/runtime.py), [controller](../../src/loop/conversation/controller.py), [controls](../../src/loop/conversation/commands.py), [manager](../../src/loop/commands/command_manager.py) | [unit · controls](../../tests/unit/conversation/test_commands.py "test_provider_declares_state_capabilities_and_response_completion"), [unit · controller](../../tests/unit/conversation/test_controller.py), [unit · composition](../../tests/unit/application/test_runtime.py), [architecture · registry](../../tests/architecture/test_documentation.py) |
| `commands.local` | Submit a bare marker, unknown command and invalid argument. Show a diagnostic, keep input open and send nothing to the model. | [command](../../src/loop/commands/command.py), [command manager](../../src/loop/commands/command_manager.py), [commands context](../../src/loop/commands/context.py), [commands models](../../src/loop/commands/models.py) | [unit · command manager](../../tests/unit/commands/test_command_manager.py "test_handle_user_command_reports_invalid_and_unknown_commands"), [unit · command](../../tests/unit/commands/test_command.py) |
| `commands.arguments` | Reject a misplaced remainder or unsupported signature before registration. Inject command context only at the declared leading position. | [commands utils](../../src/loop/commands/utils.py), [command](../../src/loop/commands/command.py) | [unit · commands utils](../../tests/unit/commands/test_utils.py "test_argument_model_rejects_invalid_remainder_declarations"), [unit · command](../../tests/unit/commands/test_command.py) |
| `commands.completion` | Change a marker and hide an unavailable command. With the synchronous worker busy, keep eligible command suggestions without reading live adapters. | [completion manager](../../src/loop/completion/manager.py), [command](../../src/loop/completion/adapters/command.py), [completion models](../../src/loop/completion/models.py), [conversation controller](../../src/loop/conversation/controller.py) | [unit · conversation controller](../../tests/unit/conversation/test_controller.py "test_controller_commands_appear_in_help_and_complete_values_while_busy"), [unit · completion manager](../../tests/unit/completion/test_manager.py), [unit · command](../../tests/unit/completion/adapters/test_command.py) |
| `commands.mentions` | Complete a marked path with spaces. Refresh expired candidates and discard delayed results after a root change. Leave unmarked prose alone. | [adapters adapter](../../src/loop/completion/adapters/adapter.py), [marker](../../src/loop/completion/adapters/marker.py), [project path](../../src/loop/completion/adapters/project_path.py) | [unit · project path](../../tests/unit/completion/adapters/test_project_path.py "test_async_project_path_completion_discards_results_after_root_change"), [unit · adapters adapter](../../tests/unit/completion/adapters/test_adapter.py), [unit · marker](../../tests/unit/completion/adapters/test_marker.py) |
| `commands.direct` | Directly request a registered tool. Validate arguments and enforce file boundaries. Present its result without adding a model call. | [tooling commands](../../src/loop/tooling/commands.py), [tool registry](../../src/loop/tooling/tool_registry.py) | [unit · tool registry](../../tests/unit/tooling/test_tool_registry.py "test_call_command_resolves_virtual_paths_before_execution"), [unit · tooling commands](../../tests/unit/tooling/test_commands.py) |
| `commands.literal` | Queue a message beginning with the help marker. It reaches message preparation as text. | [conversation commands](../../src/loop/conversation/commands.py), [conversation controller](../../src/loop/conversation/controller.py) | [unit · conversation controller](../../tests/unit/conversation/test_controller.py "test_queue_requires_a_run_and_preserves_command_like_text"), [unit · conversation commands](../../tests/unit/conversation/test_commands.py) |
| `commands.runner` | Race two synchronous callers invoking async handlers on one owner. Create one runner. Refuse foreign-thread reuse. | [command manager](../../src/loop/commands/command_manager.py), [tool registry](../../src/loop/tooling/tool_registry.py), [loop](../../src/loop/loop.py) | [unit · command manager](../../tests/unit/commands/test_command_manager.py "test_sync_runner_is_created_once_for_concurrent_callers"), [unit · tool registry](../../tests/unit/tooling/test_tool_registry.py) |

## Implementation and limits

Application composition determines the available providers. A library session can lack terminal or conversation controls. See [interactive examples](../user/commands.md). Completion does not authorize an operation. The [control surface divergence](conversation.md#implementation-and-limits) affects the interrupt spelling and commands available during a pause.

## Availability

A registered command is available when every required capability is present. With no capability provider expose the full registry. Otherwise take a fresh snapshot. A command without declared live capabilities requires `session_idle`. The controller supplies the following sets.

| Controller state | Available capabilities |
| --- | --- |
| Before startup or after settlement | `session_idle`, `context_read`, `context_update` |
| Running normally | `conversation_active`, `conversation_control`, `context_read`, `context_update` plus the applicable additions below |
| Stopping, stopped during shutdown or end reported | Only `context_read` |

Add `run_active` while a run is active and `pending_response` when a prompt awaits an answer. Add `session_idle` only when neither applies. Add both `run_continuable` and `run_retryable` on pause, or while inactive with a bound session whose recovery state is nonempty. The bound session’s `continuable` currently equals `recovery_pending`. The narrower failure marker `retry_pending` controls writing a retry authorization, independently of command visibility. Pause retains ownership, so [continuation](conversation.md#pause-and-interruption) can become available while idle-only commands stay unavailable.

### Interactive registry

These are the current CLI registrations before filtering. The first column omits the configurable marker. Arguments are in binding order. A suffix `?` allows omission at binding time. A suffix `*` marks a remainder of zero or more tokens. All other fields bind at most one token. Individual actions can still require values, refuse a live edit or open a separate prompt. A pending question owns the editor even when other commands are registered.

| Command | Arguments | Required capabilities | Behavior |
| --- | --- | --- | --- |
| `help` | — | `context_read` | [Current choices](#availability) |
| `exit quit` | — | `conversation_control` | [Shutdown](conversation.md#capacity-and-final-delivery) |
| `status` | — | `context_read conversation_active` | [Activity](conversation.md#live-activity) |
| `queue steer` | `message*` | `conversation_active` | [Input priority](conversation.md#input-and-presentation) |
| `edit recall` | — | `conversation_active` | [Drafts and rewind](conversation.md#atomic-rewind) |
| `respond` | `answer*` | `pending_response` | [Prompt routing](conversation.md#permission-prompts-and-redirection) |
| `pause stop interrupt` | — | `run_active` | [Run signals](conversation.md#pause-and-interruption) |
| `continue` | — | `run_continuable` | [Continuation](conversation.md#pause-and-interruption) |
| `retry` | — | `run_retryable` | [Recovery](sessions.md#replay-rules) |
| `usage` | `scope? session_id?` | `context_read` | [Usage](reports.md) |
| `config` | `action? path? value? scope?` | `context_read context_update` | [Settings](configuration.md#edit-settings-while-loop-is-running) |
| `permissions` | `arguments*` | `context_read context_update` | [Policy](permissions.md#inspect-a-decision) |
| `new` | — | `session_idle` | [Fresh session](sessions.md#session-commands) |
| `rename` | `name?` | `session_idle` | [Titles](sessions.md#titles-and-workspace-binding) |
| `resume` | `session_id` | `session_idle` | [Saved work](sessions.md#session-commands) |
| `session` | `action? destination? name? format?` | `session_idle` | [Active session](sessions.md#session-commands) |
| `sessions` | `action? session_id? destination? name? format?` | `session_idle` | [Session list](sessions.md#session-commands) |
| `export` | `session_id? destination? format?` | `session_idle` | [Destinations](reports.md#session-destinations-and-contents) |
| `check models` | — | `session_idle` | [Discovery](providers.md) |
| `model` | `name? effort?` | `session_idle` | [Selection](providers.md#model-and-effort-commands) |
| `reasoning thinking effort` | `level?` | `session_idle` | [Reasoning](providers.md#model-and-effort-commands) |
| `compact` | — | `session_idle` | [Compaction](context.md#context-compaction) |
| `skills` | `action? name?` | `session_idle` | [Catalog](instructions.md) |
| `use` | `name` | `session_idle` | [Activation](instructions.md#activation-and-dependent-calls) |
| `call` | `name arguments*` | `session_idle` | [Direct tool](#direct-tools) |
| `tools` | `action? name? arguments*` | `session_idle` | [Tool list and invocation](#direct-tools) |
| `verify` | `action? name? document? wait_seconds?` | `session_idle` | [Saved checks](jobs.md#saved-verification-tasks) |
| `workspace` | `action? name? workspace_id?` | `session_idle` | [Identity](workspace.md#storage-and-location-commands) |
| `app` | `action? arguments*` | `session_idle` | [Maintenance](maintenance.md) |
| `sandbox` | `action? details?` | `session_idle` | [Linux management only](isolation.md#manage-the-linux-sandbox) |
| `benchmark` | `model? output? export? details? repeats? format?` | `session_idle` | [Assessment](assessment.md#model-benchmark) |

## Command registration and routing

At the ordinary input prompt, a bare command marker, an unknown command or invalid arguments produce a diagnostic. Loop keeps the conversation open and consumes the command locally. The command manager always provides help. Embedders can choose exit names or pass `exit_command_names=None` to `CommandManager` to omit its exit commands.

Terminal completion is available while typing. Use `/` for commands and their known values, `@` for visible files and directories relative to the working directory, and `$` for discovered skill names. Matching is case-insensitive and accepts fragments at the beginning, middle, or end. File completion respects `.gitignore` and `.agentignore`. It can suggest names such as `.env` that [read policy](permissions.md#private-names-and-aliases) will refuse. Conversely an ignored path can be absent from suggestions while an explicit file tool read is allowed. The `/permissions` command completes operations, scopes, decisions, limits, classifications, registered tools, current rule identifiers, and the configured policy namespace identity for initialization.

The examples use the default command marker, `/`. When embedding Loop, pass `command_marker=":"` to `Loop.create_default` to use `:` for terminal command input and completion. A directly constructed `CommandManager` accepts the same setting as `marker`. Each configured marker must be a single printable, non-alphanumeric, non-whitespace character. Command and mention markers must be distinct.

### Registration and arguments

`@command` declares metadata on a callable. Each manager resolves its own registration, with explicit arguments taking precedence over a `CommandRegistration`, then declared metadata, then the callable’s name and first docstring paragraph. Require a description and a unique, nonempty name without whitespace or a leading marker. Register aliases as separate names. A provider supplies registrations through `get_commands()` and can supply completion sources through `get_completion_providers()`.

At the start of input, strip one marker and split off the first word. Dispatch by exact case-sensitive name. Programmatic `call` and `call_async` take the unprefixed name. An optional first parameter annotated `CommandContext` receives the interaction, marker, name, execution mode, capabilities and command catalog. Require annotations for ordinary parameters, preserving order and defaults. Reject positional-only and variadic arguments. Accept at most one `Annotated[tuple[str, ...], CommandRemainder()]` as the last field.

1. Split argument text using POSIX shell quoting with no expansion. Accept pre-split tokens for nested calls. Reject malformed quoting.
2. Split on the first `=` when the left side is a Python identifier. Bind a known non-remainder name once. Otherwise place that token unchanged in the remainder or reject it. Quoting alone cannot turn `a=b` into a positional filename. Use `./a=b` or `destination=a=b`.
3. Assign other tokens to the first unbound field, then the remainder. Reject surplus tokens without a remainder. Pass the remainder as strings. For example, `/queue` and `/steer` join those tokens with single spaces and bypass command dispatch on delivery. Message preparation can still resolve mentions.
4. For each regular value try JSON decoding. Keep raw text when decoding fails or when only the string validates for that field. Validate the entire argument model before invocation. Thus `count=3` can set an integer, and a string field can keep `003`.

For example, `/respond two words` joins its remainder as `two words`. Submitting the command requires a direct-answer route. At the permission editor the same input can instead be [literal redirection](conversation.md#permission-prompts-and-redirection). At the ordinary prompt `/rename two words` fails before invocation. Use `/rename "two words"` to pass one value.

### Suggestions

Follow the selected grammar child or its next node, switching to the provider’s parameter schema when supplied. Exclude assigned fields. Infer values for `Enum`, `Literal`, optional finite and boolean annotations. A command can declare a dynamic domain with `Annotated[str, CommandCompletion(provider=session_values)]` for a zero-argument session-value provider.

Match a case-folded substring in the display label or inserted value. Explicit provider order comes first. Otherwise rank exact label, basename prefix, label prefix, basename substring, then other matches. Break ties by label and adapter order. Deduplicate identical insertions at the same offset. The default shared limit is 100. Exempt lists such as resumable sessions neither consume that allowance nor stop at it. A failed adapter reports diagnostics and allows other adapters to contribute.

Library authors can extend completion with `CompletionManager` and `CompletionAdapter`. Use `MarkerCompletionAdapter` for another marker, or implement `CompletionAdapter` for a custom keyword grammar. Each adapter owns its value source and activation rules. Project path suggestions cache a visible snapshot by resolved root for five seconds by default. Async discovery rechecks the directory reference after resolution and traversal and discards results for a changed root.

The prompt tries the execution gate without blocking. The synchronous callback adapter holds it while executing, so the busy prompt uses the command adapter alone and can still complete eligible commands. The CLI’s async owner shares the UI event loop and does not hold this worker gate during execution. With the gate available, the full completion manager can run. Command suggestions still depend on current capabilities.

### Runner ownership

The command manager and tool registry each allocate their own async runner lazily under a lock for synchronous invocation of async handlers. Bind it to the first qualifying caller’s thread. An existing running event loop, a closed owner or a different thread prevents this bridge. When an async callback needs it, report `command.async_required` or `tool.async_required` and direct the caller to the asynchronous API. Do not start a competing event loop or move an open runner between threads.

Use the async command API inside an event loop even for synchronous commands. Await native handlers on the owner loop. Dispatch synchronous handlers with copied context through a bounded executor, currently two workers and two waiting places per manager. Context-aware synchronous handlers require an interaction that relays worker calls to its owner. Reject saturation with `command.dispatch_busy`. Settle admitted work before propagating cancellation. Await returned awaitables on the dispatch loop, rejecting a future bound to another loop. A synchronous handler returning an awaitable through the synchronous API requires async dispatch.

## Direct tools

Use `/help` for available commands and `/tools` for registered tools. Both lists are alphabetical. To invoke a tool directly, use `/call <tool> [arguments]` or `/tools call <tool> [arguments]`. The terminal shortens long argument values in the middle. These commands express user authority. They can perform real operations without the agent’s ordinary policy dialogue.

Bind the outer command first. Even after positional arguments, a named assignment to an already bound outer field fails locally. For example, `/tools call control_command_terminal handle=H action=interrupt` binds `action` twice, whereas `/call control_command_terminal handle=H action=interrupt` passes both assignments to the tool parser. It still needs a qualified terminal and an accessible job. Both spellings reserve `name`, so use `/call activate_skill review` instead of `/call activate_skill name=review`.

Resolve the exact registered name and validate arguments. Plan through continuations, retaining prerequisites and checking file boundaries at each phase. Invoke with user-command context and no provider call ID. For ordinary tools the registry omits agent permission evaluation and additional authorization callbacks. Execution-authorized tools keep their own checks. Direct host calls use the same host policy precheck as agent calls and then require separate [host consent](scope.md#direct-host-authorization).

For a direct `read_text_file`, the file service still rechecks read policy. With a matching managed `ask` on an ordinary file and YOLO off, it currently treats the exact planned root as already authorized. The read can succeed without another prompt or an agent `permission.decided` event. A managed deny, including an `ask` converted to deny under YOLO, instead stops the read. A hard-protected path can fail earlier in planning. A directory grant does not satisfy a child’s independent managed `ask`. Verify direct and model-originated calls separately when assessing [administrator policy](permissions.md#optional-administrator-policy).

Present the result to the user. The command handler does not append it as a model tool exchange. This says nothing about files or other side effects a subsequent read could disclose. [Job ownership](jobs.md#status-and-diagnosis) additionally separates user jobs and their output from model access.
