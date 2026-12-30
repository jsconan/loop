# Tool interfaces and dispatch

[Wiki](README.md) · [Permissions](permissions.md) · [Generation](generation.md) · [Results](results.md)

## Contract

Derive the public definition, validation and call from one typed callable. Keep declarations passive and overrides local to the registry. Accept undecorated callables. Inject the current invocation context separately so a reused definition cannot inherit another caller’s interaction or permissions. Share one live tool view with the agent. Preserve declaration order in model requests even when UI lists are sorted.

Preflight before advertising. Warn on degradation and omit broken tools. A broken required tool halts headless and YOLO registration. Interactive continuation needs a deliberate decision. At invocation, resolve the registered tool, validate the entire argument object, plan effects, authorize at the protected boundary and check later discovered effects separately. Never let a model’s assertion of user approval supply authority.

## Acceptance

| Scenario | Required observation | Enforcement | Checks |
| --- | --- | --- | --- |
| `tools.registry` | Override the same callable differently in two registries. Verify signatures, context and order remain independent. Share one backend between two agents and check each request carries that agent’s definitions. | [tool](../../src/loop/tooling/tool.py), [tool registry](../../src/loop/tooling/tool_registry.py), [tools catalog](../../src/loop/tools/catalog.py), [agent](../../src/loop/agent/agent.py), [Loop](../../src/loop/loop.py), [CLI composition](../../src/loop/application/runtime.py), [constants](../../src/loop/constants.py), [exports](../../src/loop/__init__.py) | [unit · tool registry](../../tests/unit/tooling/test_tool_registry.py "test_independent_registries_allow_the_same_name_and_isolate_runtime_state"), [unit · tools catalog](../../tests/unit/tools/test_catalog.py), [unit · Loop](../../tests/unit/test_loop.py "test_shared_backend_receives_each_loops_agent_scoped_tools"), [unit · runtime](../../tests/unit/application/test_runtime.py), [unit · constants](../../tests/unit/test_constants.py) |
| `tools.preflight` | Fail a required tool in headless mode. Do not silently publish an incomplete registry. Warn on degraded optional availability. | [tool registry](../../src/loop/tooling/tool_registry.py), [tooling models](../../src/loop/tooling/models.py) | [unit · tool registry](../../tests/unit/tooling/test_tool_registry.py "test_yolo_reports_broken_required_tool_without_choosing_recovery") |
| `tools.cancel` | Interrupt borrowed work. Preserve its owner’s control and report uncertainty when it cannot be settled here. An intermediate child finishing cannot certify the enclosing tool’s result. | [tool](../../src/loop/tooling/tool.py), [runner](../../src/loop/agent/runner.py) | [unit · tool](../../tests/unit/tooling/test_tool.py "test_unhosted_borrowed_future_keeps_the_tool_outcome_unknown"), [unit · runner](../../tests/unit/agent/test_runner.py) |
| `tools.entry` | Revoke admission after preparing a coroutine but before its task runs. Neither call the body nor start activity. Preserve the uncertainty of an unadmitted retry. | [tool entry](../../src/loop/tooling/tool.py), [tool registry](../../src/loop/tooling/tool_registry.py), [runner](../../src/loop/agent/runner.py) | [unit · tool](../../tests/unit/tooling/test_tool.py "test_coroutine_tool_checks_admission_at_body_entry"), [unit · runner](../../tests/unit/agent/test_runner.py) |
| `tools.dispatch` | Cancel a worker before and after submission. Preserve caller context, await admitted work and refuse further use after an ambiguous submission failure. | [asyncio](../../src/loop/utils/asyncio.py), [tool registry](../../src/loop/tooling/tool_registry.py) | [unit · tool registry](../../tests/unit/tooling/test_tool_registry.py "test_worker_submission_failure_quarantines_ambiguous_executor"), [unit · asyncio](../../tests/unit/utils/test_asyncio.py), [integration · asyncio](../../tests/integration/utils/test_asyncio.py) |
| `tools.arguments` | Resolve annotations on callable objects and partials. Inject only a typed leading context. Reject additional authorization when no supporting registry is present. | [tooling utils](../../src/loop/tooling/utils.py), [callables](../../src/loop/utils/callables.py), [tooling context](../../src/loop/tooling/context.py) | [unit · tooling utils](../../tests/unit/tooling/test_utils.py "test_takes_tool_context_identifies_only_a_typed_first_parameter"), [unit · callables](../../tests/unit/utils/test_callables.py), [unit · tooling context](../../tests/unit/tooling/test_context.py) |
| `tools.clock` | Request an explicit zone and check that local time and UTC describe the same instant. | [clock tool](../../src/loop/tools/dates.py), [date conversion](../../src/loop/utils/dates.py) | [unit · clock tool](../../tests/unit/tools/test_dates.py "test_clock_converts_one_instant_and_leaves_its_default"), [unit · date conversion](../../tests/unit/utils/test_dates.py), [integration · timezone](../../tests/integration/test_timezone.py) |

## Implementation and limits

Synchronous and asynchronous entry points preserve outcomes subject to [runner ownership](commands.md#runner-ownership). A callback can implement a single mode through the dispatch adapter. Cancellation can take as long as a noncooperative extension. Only an explicit final-result declaration can preserve a child’s completion as the enclosing result during cancellation. Keep uncertainty durable.

The CLI builds a registry with `create_default_tool_registry()`, supplying the selected execution service, policy, interaction and runtime settings. It passes the registry to `Loop.create_default`. A Python call to `Loop.create_default` without `tool_registry=` gets a new empty registry. Each agent holds a live view. Sharing a registry makes later registrations visible in both live views. An existing [model window](context.md#context-window-settings) can still omit a new tool until rebuild. Adding the first skill activation tool can itself require a rebuild. Sharing a backend alone leaves their catalogs independent. The backend receives definitions per request. Dispatch belongs to the registry.

Importing a tool leaves it unregistered. Pass selected callables to `ToolRegistry` to restrict the catalog. `ToolRegistry(BUILTIN_TOOLS)` loads the declarations but supplies no native service by itself. A sandbox command then returns `sandbox.unavailable`. The built-in factory selects a service for the host when none is supplied. Close the registry after use. This also closes its execution service, including an injected one. Session composition binds the new session only on success and refuses a change while commands are active.

## Built-in interface

This is the declaration order before capability filtering. Bare names are required. A trailing `?` means the callable defaults to null. The `=` form gives any other default as JSON. Wire schemas can still require an explicit null. The host request, terminal control and optional command arguments depend on availability. Use the actual offered schema. [File operations](files.md), [retained evidence](results.md), [command jobs](jobs.md), [network requests](network.md) and [skills](instructions.md) define effects and continuation rules.

| Tool | Parameters in declaration order | Effect |
| --- | --- | --- |
| `get_current_datetime` | `timezone?` | Return the current local time, UTC instant, and timezone offset. |
| `search_retained_output` | `query handle?` | Find matching lines and nearby context in captured command output. |
| `list_folder` | `path entry_type="all" recursive=false include?` | List visible files and folders by directory, type, depth, and optional name globs. |
| `read_text_file` | `path start_line=1 start_byte? end_byte? max_lines? max_bytes=16384 section?` | Preview both ends of large UTF-8 files or read a bounded range. |
| `search_text` | `path query regex=false case="smart" include? context_lines=0 max_results=100 max_bytes=16384` | Search selected files and folders with structured matches. |
| `write_text_file` | `path content` | Write a UTF-8 file after authorization. |
| `edit_text_file` | `path old_content new_content replace_all=false` | Replace exact UTF-8 text with ambiguity checks. |
| `delete_path` | `path` | Delete an authorized file, link, or folder tree. |
| `activate_skill` | `name` | Load instructions from the catalog of unloaded skills. |
| `manage_skills` | `action name? path? start_byte? start_line=1 end_byte? max_lines? max_bytes=16384 section?` | Manage active skills and their bounded resources. |
| `resolve_executable` | `name cwd="."` | Check executable availability and identify any additional read access. |
| `run_command` | `command cwd="." read_roots? write_roots? write_files? executable_grant? network=false runtime_services? ingress_port? local_ipc=false egress_origins? git_write? reason? wait_seconds? interactive=false` | Run shell commands inside the host OS sandbox. |
| `inspect_command_jobs` | — | List owned command continuations. |
| `poll_command_job` | `handle wait_seconds? stdout_cursor? stderr_cursor?` | Wait for an owned command to complete and return its status with available stdout and stderr pages. |
| `read_command_output` | `handle stream cursor? max_bytes=16384` | Immediately read another page when a poll page is not enough. |
| `cancel_command_job` | `handle` | Request cancellation of an owned job. |
| `control_command_terminal` | `handle action content? rows? columns?` | Send bounded input or controls to an owned native terminal. |
| `request_host_command` | `command reason cwd="."` | Request unrestricted execution under separate host authority. |
| `fetch_content` | `url` | Fetch authorized HTTP(S) text into a bounded cache. |
| `fetch_file` | `url path sha256?` | Stage an authorized HTTPS file in private session scratch. |
| `read_cached_content` | `handle? cursor? start_line? max_lines? max_bytes=16384 start_byte? end_byte? query? case="smart"` | Search retained text or seek by line, byte offset, or cursor in either direction. |

### Model definitions

The [ordered definitions](tool-definitions.json) are the reference example for this contract. Each line inside the array holds one tool. Preserve the order of the array and the keys within each definition for request comparisons. `instructions` supplies separate request guidance. Use the [wire projection](providers.md#tool-exchanges-across-protocols) for the other fields. This example combines all platform capabilities, both requestable services in alphabetical order, default tool timing, no platform-specific description suffixes and host eligibility. No installation needs to offer that combination.

To derive a particular offer, apply these changes to the reference.

- Terminal support gates `control_command_terminal`. For `run_command`, check terminal, mediated egress, local IPC, ingress and exact file writes for `interactive`, `egress_origins`, `local_ipc`, `ingress_port` and `write_files` respectively. Keep a field if supported or requestable. Append available capability guidance with one space. Without `egress_origins` omit the guidance from “Keep ordinary online commands” through “cannot use the proxy.”
- Restrict `runtime_services` to the requestable names in backend order. Keep the corresponding description entries in that order. With none, drop the field and the final two sentences about advertised services and explicit command review. Automatic services are never choices.
- In `run_command` and `poll_command_job` update the numeric wait maximum and the descriptions with the configured maximum, initial or poll default and job runtime limit, formatted as general decimal numbers. [Wait behavior](jobs.md)

For each present capability append the corresponding literal suffix to the field description. On Linux omit the second egress sentence when live origin review is unavailable.

| Platform | Field | Suffix |
| --- | --- | --- |
| Linux | `ingress_port` | Start the service on 127.0.0.1:$LOOP_INGRESS_PORT in this command. |
| Linux | `egress_origins` | Proxy-aware HTTP(S) clients use the private HTTP proxy automatically. A foreground command in the active session can ask the user to approve an exact origin as it connects. |
| macOS | `ingress_port` | Use exec to start a foreground Unix-socket service at $LOOP_INGRESS_SOCKET. TCP-only and descendant-only servers cannot be published. |
| macOS | `local_ipc` | Place Unix socket paths beneath $LOOP_LOCAL_SOCKET_DIR. The harness prepares and retires this private directory automatically. Use a separate command for general networking. |
| macOS | `egress_origins` | A foreground command in the active session can ask the user to approve an exact origin as it connects. Use egress_origins to pin a destination list or to authorize background commands. Compatible clients use a private HTTP proxy and scoped system certificate checks. Protected system clients can use Unix SOCKS. |

`request_host_command` is advertised when the trusted direct-host setting is enabled and host policy permits the tool. It requests a separate unrestricted command with exact approval. It is hidden by default. Registry names are sorted by case-folded spelling. Model definitions preserve registration order, omit unavailable platform tools and drop unsupported arguments from both properties and required names. Apply platform guidance, requestable services and live settings when building each definition. The registry looks up calls by registered name and validates against the callable model. Filtering the advertisement alone cannot enforce permissions.

Strict model tool schemas require nullable arguments even when unused. Supply JSON `null` (unquoted) for an unused nullable argument. Argument descriptions identify when a value is needed for a particular action or continuation mode. Optional numeric ranges in file, cached-content, and skill-resource reads also accept an empty string or the case-insensitive strings `"none"` and `"null"` as unset. Cached-content cursors, terminal dimensions, and content for terminal control actions other than `write` accept the same spellings.

An unset file-listing or search filter matches all visible files within the authorized root. These filters accept `"none"` and `"null"` regardless of case and reject a blank scalar. A list such as `["None"]` supplies a literal glob. File paths, search text, skill names, and terminal input retain their literal meaning. Normal validation, access authorization, and read limits still apply.

## Read the exact time

Call `get_current_datetime` with an IANA timezone such as `Europe/Luxembourg` or `UTC`, or a signed fixed offset such as `+05:45`. Omit `timezone` or pass JSON `null` to use the default. The clock uses the effective `context.timezone` override when supplied, then the trusted client timezone, then host local time. In the CLI, `/call get_current_datetime timezone=Europe/London` selects a zone for that call.

The result contains `datetime`, `utc`, `timezone`, `utc_offset`, and `weekday` for one captured instant. A fixed offset returns `timezone: null` and has no daylight saving rules. A host offset is returned with `timezone: null` when the IANA name is unavailable. Invalid names, bare time abbreviations such as `CST` and `EST`, and malformed offsets produce a structured argument error. Existing stored clock results retain their original value.

The clock accepts timezone identifiers and offsets. For a place name, the agent chooses the corresponding timezone first and asks for the region when the place is ambiguous or spans multiple zones. The clock performs no outbound lookup. Routes without a verified request suffix use it for the current date and time to preserve the prompt prefix.

## Context-aware tools

The [declaration example](../user/extensions.md#declare-a-tool) defines `describe_tool` and imports `ToolRegistry` for the examples below. Inject `ToolContext` at dispatch and omit it from the advertised schema.

For a model-originated call, `context.call_id` carries its provider identifier. Providers can reuse identifiers across responses. Correlate retries with the original occurrence and use a durable operation key when deduplicating an external mutation. The identifier alone cannot guarantee exactly-once effects. Direct user commands supply `None`. See [recovery matching](sessions.md#replay-rules).

### Python dispatch and receipts

`ToolRegistry.call(name, arguments, ...)` and `await registry.call_async(name, arguments, ...)` return a JSON string. Pass an argument **object encoded as text**, with no injected context field. Use the async API inside a running event loop. Both methods accept keyword-only `interaction`, `instructions_manager`, `permission_manager`, `call_id`, `execution_started`, `file_observations` and `cancellation_event`, all defaulting to `None`. Use a separate registry or explicit collaborators for independent policies.

`call_with_timing` and `call_with_timing_async` additionally accept a final `execution_admission` predicate and return `(output, seconds)`. Measure execution separately from permission review. A normal rejection before invocation returns zero seconds. For example, with the [declared tool](../user/extensions.md#declare-a-tool) still registered, awaiting `registry.call_with_timing_async("describe_tool", '{"value":"ok"}', call_id="a")` yields JSON containing `"result": "describe_tool (a): ok"` and a nonnegative elapsed time.

A failure has `ok=false` and a `problem` object with string `code`, `title`, `detail`, `severity` (`warning`, `error` or `fatal`), Boolean `retryable`, nullable `operation`, opaque `instance` and object `metadata`. Branch on the code. Passing `{"value":"ok","context":{}}` to this tool produces `tool.invalid_arguments` with `metadata.fields` identifying the extra key and `metadata.guidance` for correction. An ordinary timeout raised inside a tool produces `tool.execution_failed`. Neither result implies that an external interruption can safely be retried.

After a confirmed, normalized result, an interrupted call can instead raise `ToolExecutionInterrupted` (a `KeyboardInterrupt`) or `ToolExecutionCancelled` (an `asyncio.CancelledError`). Import both from `loop.tooling`. Each carries the serialized `output` and `duration` in seconds. Preserve the interruption even when recording that receipt. For example, cancel a task awaiting `call_with_timing_async` while the async tool is running. If the tool handles cancellation and returns `"settled"` after cleanup, dispatch finishes normalization and raises `ToolExecutionCancelled` with success output containing `"result": "settled"`. If the tool propagates the cancellation without a result, there is no such receipt. See [child task ownership](#extension-cancellation) for the earlier, unnormalized boundary.

### Before callable entry

For model calls distinguish the session’s execution intent, [live activity](conversation.md#live-activity) and the eventual result. A normal planning or authorization rejection returned by the registry is an unsuccessful result with zero execution duration. It has no execution-start callback. After an authorized plan, the runner checkpoints and persists `tool_execution_started` before invoking the tool. A command can still require its own authorization. An intent record alone cannot prove callable entry.

An ordinary exception caught by the tool execution wrapper, including a failed startup before entry, yields `tool.execution_failed`. A structured problem keeps its own code. Without entry there is no local activity start or finish. The runner can still save the failed result. Classify success only for a JSON object with `ok` equal to Boolean true.

A cancellation during the final asynchronous permission check is distinct from a returned denial. If a decision was reached, the permission manager attempts [audit and session recording](permissions.md#concurrent-policy-edits) before propagating a pending cancellation. A grant already published can survive. At this point the runner may have logged presentation but has no execution-start or result receipt. An ordinary task cancellation leaves that call for [uncertain recovery](sessions.md#replay-rules). If a scoped interrupt settles pending calls instead, the interrupted result warns that the outcome is unknown for an already presented call. A permission audit alone cannot establish callable entry or a committed tool result.

When asynchronous worker dispatch proves cancellation before start on an ordinary call, save `tool.execution_interrupted` with the before-execution explanation and zero duration before propagating cancellation. Shield publication of a known result through settlement. An uncertain invocation without an authoritative result requires recovery. A retry that never gained fresh admission cannot replace the earlier uncertainty with a no-effect receipt. Apply the [retry rules](sessions.md#replay-rules).

### Extension cancellation

For asynchronous dispatch of blocking work each registry has four worker threads and four additional places in the queue. Copy the caller’s context, relay owner services to the dispatch loop and recheck admission at entry. Return `tool.dispatch_busy` when capacity is exhausted. If submission may have succeeded but the dispatcher has no confirmation, prevent entry through that gate and refuse further worker use with `tool.dispatch_unavailable` until the registry is replaced. Closing on a running loop with unsettled workers raises an error. Otherwise shutdown waits for submitted work.

Synchronous tools can use `context.confirm()` and `context.authorize_additional()`. Native async tools should await `context.confirm_async()` and `context.authorize_additional_async()` so input and runtime-discovered permissions stay on the owner loop. Direct async calls run context-free synchronous tools through bounded worker admission. Context-aware synchronous tools must be dispatched by `ToolRegistry` so their owner services can be relayed safely.

To transfer cancellation ownership for asynchronous work returned by a synchronous tool or callback, return `OwnedToolTask(coroutine)` with a native coroutine that has not started and has not been scheduled or shared with another owner. Loop starts it on the dispatch loop, tracks cancellation from its first execution, and settles it before releasing the invocation. A handle may be claimed by one dispatcher. Access before transfer must be externally synchronized, and operations on a running loop use its thread.

Loop creates the handle's inner task directly, so a configured task factory still wraps the runner's task but does not wrap that inner task. A raw native coroutine returned directly is an exclusive handoff, so its creator must not also schedule it or share it with another owner. Raw returned tasks, futures, and custom awaitables are borrowed and must be settled by their own owner. Do not return a newly scheduled task as owned work without the handle.

When directly awaiting a handle inside an async tool, use `OwnedToolTask(coroutine, final_result=True)` only if its settled result or failure is the final outcome of the entire registered tool, even if cancellation prevents the rest of the tool from running. The tool author must establish this contract. Do not derive it from model-controlled input or use it for a helper or intermediate step. This declaration lets Loop retain that outcome during interruption without resuming the enclosing tool.

Without it, the enclosing tool remains uncertain if cancellation interrupts it. Direct callers can catch `OwnedToolTaskCancelled`, an `asyncio.CancelledError` subclass, to inspect the declared final `result` or `error` while still observing cancellation.

If another interrupt occurs while a synchronous tool receipt is being recorded, its durable publication may be incomplete. Loop does not repeat an uncertain write automatically. Inspect the recovered session before retrying. When normalization has completed, synchronous API callers can inspect the normalized output on `ToolExecutionInterrupted` while the interruption propagates.

### Preflight and planning

Tools may declare a `preflight` check that returns a `ToolPreflightResult`. Ready tools are registered normally. Record preflight problems in registration order, log them and warn through the interaction when available. Register a degraded tool. Omit a broken tool. A check that raises an ordinary exception counts as broken with `tool.preflight_error`. For a required broken tool only an explicit interactive choice to continue permits registration to proceed. Headless registration and YOLO mode halt.

Tool definitions sent to the model keep registration order. Each registry accepts undecorated callables and can override metadata without changing the callable or other registries.

```python
registry = ToolRegistry()
registry.register(
    describe_tool,
    name="describe_value",
    description="Describe one value.",
)
```

Use `ToolRegistration` to compose these overrides in bulk.

```python
from loop import ToolRegistration

registry = ToolRegistry(
    [
        ToolRegistration(
            describe_tool,
            name="describe_value",
            description="Describe one value.",
            actions=frozenset(),
            operation_planner=None,
        )
    ]
)
```

The Python API uses one shared `OMIT` marker of type `Omit` for omission. Omitting `operation_planner` inherits the passive declaration. Explicitly passing `None` removes the declared planner for that registry only. Pure tools declare no actions. Reject a nonempty action set without a planner. Execution authorization requires a context-aware process planner. Separately approved host tools require a service and use their own authorization path.

The context provides invocation metadata and access to the injected user interaction service. For loop-managed calls it also exposes instruction-scope observation through the active `InstructionsManager`.

Resolve explicit overrides before declaration defaults. Fall back to the callable name and the first docstring paragraph, joining its lines with spaces. Reject duplicate names or a missing description. Inject a leading `ToolContext` or `ToolContext | None` positionally. Reject later context parameters. All remaining parameters need annotations and must accept keyword binding. Preserve defaults and constraints, forbid extra arguments and use Pydantic’s JSON validation and conversions. For strict definitions require every property in order, default object schemas to `additionalProperties: false` and remove null defaults. Repeat through nested definitions, properties, array items and union or intersection alternatives.

An empty argument string is treated as `{}`. Unknown names yield `tool.unknown`. Invalid arguments yield `tool.invalid_arguments` with field errors and correction guidance. Validate before invoking the planner. Resolve annotated virtual paths, plan on a copy and bind each operation to the registered tool name. Reject actions outside the declared set, including prerequisite and boundary actions. For each phase check hard boundaries, then [file observations](files.md#edit-files-while-a-model-is-running), then authorize the phase’s operations. Only then run its continuation and accumulate the authorized prerequisites. Return the final canonical arguments and operations to the tool. Runtime discoveries need their own checks. An ordinary planning value or I/O error gives `tool.planning_failed`. A structured problem keeps its own code.

Serialize a returned value under `{"ok": true, "result": ...}` and a problem under `{"ok": false, "problem": ...}`. Convert returned Pydantic models to JSON values. Keep registry receipts separate from the tool’s own value. [Bounding](results.md#streams-and-retained-search) can replace an oversized serialized result with a preview.
