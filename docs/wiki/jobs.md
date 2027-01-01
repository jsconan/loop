# Command execution and lifecycle

[Wiki](README.md) · [Scope](scope.md) · [Isolation](isolation.md) · [Network](network.md) · [Results](results.md)

## Contract

One admission owns one supervised attempt. Preserve the submitted POSIX shell and its pipeline exit semantics. Discovery, permission review, launch, wait, output retrieval, cancellation and cleanup are separate stages. A qualified backend is required for sandboxed execution. A foreground call can request a separately authorized host attempt after an eligible sandbox failure.

| Boundary | State and recovery |
| --- | --- |
| Prepare | Validate cwd, authority, supported options and paths. Review the process and prepared scope together. No running indicator while awaiting consent. |
| Launch | Bind owner, policy and resources. Supervise the actual process. Start activity at dispatch. |
| Wait expires | Hand off the same job. A foreground agent call can keep waiting to review host fallback. Other calls return the existing job handle and available output. |
| Runtime expires or cancel requested | Request termination, preserve known status and distinguish incomplete cleanup. A request to cancel is not proof of process death. |
| Result | Report the shell’s status, capture and cleanup independently. A sandbox denial can be incidental. Do not attribute a failure without evidence. |

## Acceptance

| Scenario | Required observation | Enforcement | Checks |
| --- | --- | --- | --- |
| `jobs.dispatch` | Reject an unqualified backend. Keep the original result after policy refusal, timeout or ambiguous dispatch. | [coordinator](../../src/loop/execution/coordinator.py), [facade](../../src/loop/execution/facade.py) | [unit · coordinator](../../tests/unit/execution/test_coordinator.py "test_nonzero_exit_timeout_and_cancel_do_not_offer_host"), [unit · facade](../../tests/unit/execution/test_facade.py) |
| `jobs.host-fallback` | With the direct-host tool hidden, the enabled harness settles an eligible failure within the same foreground agent call after handoff. A background job can use a later owning wait. Launch once after fresh consent, or automatically with YOLO and its separate trusted opt-in. Retain the sandbox evidence. A disabled fallback, refusal, cancellation or stale authority starts no host process. | [coordinator](../../src/loop/execution/coordinator.py), [facade](../../src/loop/execution/facade.py), [jobs](../../src/loop/execution/jobs.py) | [integration · approval and gates](../../tests/integration/execution/test_coordinator.py "test_sandboxed_tool_requests_fresh_host_fallback_with_direct_tool_hidden"), [unit · evidence](../../tests/unit/execution/test_facade.py "test_host_fallback_requires_native_failure_evidence"), [unit · policy](../../tests/unit/execution/test_coordinator.py "test_yolo_host_fallback_opt_in_respects_explicit_host_policy"), [integration · foreground handoff](../../tests/integration/execution/test_command_jobs.py "test_agent_command_reviews_host_fallback_after_handoff"), [integration · background handoff](../../tests/integration/execution/test_command_jobs.py "test_detached_host_fallback_uses_fresh_owner_interaction"), [unit · ownership](../../tests/unit/execution/test_jobs.py "test_host_fallback_is_consumed_once_by_the_attached_waiter") |
| `jobs.wait` | Return a live handle on initial wait expiry. Poll the same handle to completion. Keep the runtime deadline, reject over-limit waits and refuse a foreign owner. | [facade](../../src/loop/execution/facade.py), [jobs](../../src/loop/execution/jobs.py), [system](../../src/loop/tools/system.py) | [unit · jobs](../../tests/unit/execution/test_jobs.py "test_job_poll_waits_for_completion_not_for_output"), [unit · facade](../../tests/unit/execution/test_facade.py), [integration · command jobs](../../tests/integration/execution/test_command_jobs.py) |
| `jobs.handoff` | Preserve a stop racing with handoff. After handoff interrupt a poll and inspect the same running job. Only a separate job cancellation or other termination condition stops it. | [jobs](../../src/loop/execution/jobs.py), [facade](../../src/loop/execution/facade.py) | [unit · jobs](../../tests/unit/execution/test_jobs.py "test_cancellation_arriving_during_handoff_is_retained"), [integration · command jobs](../../tests/integration/execution/test_command_jobs.py) |
| `jobs.scope` | Run a saved check with an explicit read-only checkout. Revalidate its declared authority. Do not make its output available as agent evidence. | [verification](../../src/loop/application/verification.py), [coordinator](../../src/loop/execution/coordinator.py), [facade](../../src/loop/execution/facade.py) | [unit · verification](../../tests/unit/application/test_verification.py "test_verification_dispatch_uses_native_process_approval_and_its_own_scope"), [integration · verification](../../tests/integration/execution/test_verification.py) |
| `jobs.definition` | Replace a saved task with identical bytes during the prompt. Detect the changed file identity and refuse dispatch. | [verification](../../src/loop/application/verification.py), [coordinator](../../src/loop/execution/coordinator.py) | [unit · verification](../../tests/unit/application/test_verification.py "test_verification_cannot_launch_after_task_changes_during_approval") |
| `jobs.diagnosis` | Return a nonzero shell status and an unrelated denial. Preserve both without inferring the cause or every pipeline stage’s outcome. | [system](../../src/loop/tools/system.py), [permission messages](../../src/loop/execution/sandbox/diagnostics.py), [Linux diagnostics](../../src/loop/execution/sandbox/linux/diagnostics.py), [macOS backend](../../src/loop/execution/sandbox/macos/backend.py) | [unit · system](../../tests/unit/tools/test_system.py "test_executable_failure_hint_preserves_unknown_cause_and_effects"), [unit · Linux backend](../../tests/unit/execution/sandbox/linux/test_backend.py "test_backend_adds_only_local_observations_to_completed_results"), [unit · diagnostics](../../tests/unit/execution/sandbox/linux/test_diagnostics.py), [unit · macOS denial monitor](../../tests/unit/execution/sandbox/test_macos_denial_monitor.py) |
| `jobs.ownership` | Observe a terminated leader with a same-group child. Clean up the owned group without ever signalling a recycled group ID. | [process](../../src/loop/utils/process.py), [supervision](../../src/loop/execution/sandbox/linux/supervision.py) | [integration · process](../../tests/integration/utils/test_process.py "test_supervisor_terminates_same_group_descendant_after_parent_exit"), [unit · process](../../tests/unit/utils/test_process.py), [unit · supervision](../../tests/unit/execution/sandbox/linux/test_supervision.py) |
| `jobs.terminal` | Keep authorized terminal output flowing beyond the final capture limit. Refuse a foreign terminal and preserve ownership through EOF. Drain the hangup tail and distinguish a PTY EOF from pipe failure. | [jobs](../../src/loop/execution/jobs.py), [process](../../src/loop/utils/process.py), [Linux supervision](../../src/loop/execution/sandbox/linux/supervision.py), [macOS backend](../../src/loop/execution/sandbox/macos/backend.py) | [unit · process](../../tests/unit/utils/test_process.py "test_supervise_process_observes_output_beyond_final_capture"), [integration · command jobs](../../tests/integration/macos/test_command_jobs.py), [unit · jobs](../../tests/unit/execution/test_jobs.py), [unit · Linux supervision](../../tests/unit/execution/sandbox/linux/test_supervision.py "test_terminal_reader_applies_pty_eof_only_to_owned_stdout") |
| `jobs.disconnect` | Fail during process creation or lose the controlling connection. Preserve uncertainty when cleanup cannot be established. Do not treat a reused control group as the old workload. | [supervision](../../src/loop/execution/sandbox/linux/supervision.py), [Linux receiver](../../src/loop/execution/sandbox/linux/runtime.py) | [unit · supervision](../../tests/unit/execution/sandbox/linux/test_supervision.py "test_supervise_payload_cancels_on_bound_control_and_confirms_cleanup"), [integration · spawn disconnect](../../tests/integration/linux/test_spawn_disconnect.py) |

## Implementation and limits

Job handles and terminal state are process-local. Scratch can persist with the session. A cancelled job, closed terminal or lost owner can leave effects. Inspect the actual output, side effects and cleanup before considering any new command.

## Run shell commands

The harness exposes only arguments supported by the selected native backend. Some advertised options, such as macOS local IPC, still require a native check after approval. Transport instructions in the model-visible argument descriptions come from that backend and describe its usable endpoint and clients directly. The model does not select an operating-system branch. Backend refresh updates these descriptions together with capability availability. A request still requires ordinary policy approval and native admission.

`run_command` runs POSIX shell text in the live workspace. Use `.` to source POSIX scripts and invoke the required interpreter explicitly when a script uses other syntax. Loop reports the shell's exit status, so let verification failures propagate. Its default whole-command runtime limit is one hour. Set the finite positive deadline with `tools.command_job_runtime_limit_seconds` or `LOOP_COMMAND_JOB_RUNTIME_LIMIT_SECONDS`. The native result envelope retains at most 1,000,000 decoded characters per stream, while an independent observer writes the complete drained stdout and stderr to private process-local spool files.

This envelope limit does not discard observed command output. When a completed command has more captured output, the preview includes a `next_tool_call` with the `read_cached_content` arguments for the next page. If output cannot be spooled, including when the filesystem is full, Loop requests cancellation and reports `command_output.capture_failed`. Successfully written output remains available while the application process is alive. A timeout can still return output captured before the deadline.

### Launch and wait

Loop preserves the submitted shell text and can prepend configured environment assignments. The process approval covers both forms when they differ. Every completed sandbox command labels `exit_status.scope` as `shell`. For a recognized pipeline in a simple command list, it also sets `exit_status.pipeline_stages` to `unobserved`. Completed polls carry the exit status in `result.metadata`. A final command such as an output filter or a trailing `echo` can report zero after an earlier command failed and hide that failure from host fallback. Run verification commands directly and use the retained preview or pagination to shorten displayed output. If a compound command already ran, check the relevant stage separately when another execution is safe.

A reservation counts toward the active job limit while status is `preparing`, including time awaiting approval. Admission changes it to `running` before native preparation. An initial wait of zero still requires admission or earlier settlement. Any settled job is `complete`, including refusals and timeouts. Check the outcome, exit status, possible effects and cleanup separately.

After admission, `run_command` waits for the original supervised process for `tools.command_default_initial_wait_seconds` by default (30 seconds when unset). Set `wait_seconds` to change this first wait. `poll_command_job` uses `tools.command_default_poll_wait_seconds` by default (60 seconds when unset). Both calls share the independently configurable `tools.command_max_wait_seconds` cap (180 seconds by default, at most 3,600 seconds). Clamp the built-in defaults to the configured cap. Reject an explicit wait outside zero to the cap, a nonfinite value or a Boolean.

Explicit defaults must fit within the cap. If the process settles during the initial wait, the call returns its result. At expiry the job continues under its original deadline. With fallback enabled, an ordinary foreground agent call with live approval input keeps waiting after handoff so the harness can act on its result. A zero-wait launch, terminal or library call can return a job handle and output handles for the same process. Native preparation after approval has a separate 60-second ceiling. The configured runtime begins when the native process launches. Linux permits up to five seconds beyond the command deadline to deliver the bounded result and verify cleanup, including a one-second cgroup membership check.

A preparation timeout prevents the command from launching. After a timeout or transport failure, executing the source again requires a separate command call.

Sandbox approval occurs within the original call. The same live owner can service an eligible [host review](scope.md#harness-owned-host-fallback) before or after handoff. The offer retains no terminal authority. A claimed review is part of the foreground call, and host execution has its own deadline. Its result has `boundary: host` and preserves sandbox evidence and output handles in `sandbox_attempt`. Use `wait_seconds=0` when an immediate continuation is needed. An unsettled result or an unclaimed host offer includes a top-level `next_tool_call` for `poll_command_job` with the exact handle and both stream cursors. When `host_approval_pending` is true, the suggestion uses a positive wait within the configured cap if the cap permits it, even when the default poll is immediate. Use those arguments to continue the same job. If the handle is rejected, use `inspect_command_jobs` to find the retained job in the current session.

It lists owned jobs, their elapsed time, captured runtime limits, byte counts, and output handles. `poll_command_job(handle, wait_seconds=None)` waits for job completion or timeout. Output arriving during the wait never ends it early. A sandbox poll returns one bounded page from both stdout and stderr along with lifecycle status. A pending review reports `host_approval_pending`. Once a review settles, later polls return the host result or refusal. Use the host result's output continuations for that attempt. Existing job stream cursors still address the sandbox output. A page with unread bytes includes a ready `read_command_output` call with the top-level job handle and its stream cursor. The separate `output_handles` values identify artifacts for `read_cached_content`.

A completed stream whose page ends before its captured output also includes its retained `tail` when available. For sequential reads, copy `stdout.next_cursor` and `stderr.next_cursor` exactly. See [job cursors](#job-cursors) for offset, validation and restart rules. If capture is incomplete, the amount of output beyond that end is unknown.

`read_command_output(handle, stream, cursor=null, max_bytes=...)` returns another immediately available UTF-8 page from `stdout` or `stderr` when the poll pages are insufficient. If a cursor is at the current end while the job is running, use that same cursor again later to read newly captured output. Per-job output is stored in files so unread output does not disappear as the process runs. `read_cached_content` can continue a stream from its returned artifact handle after the command-job handle expires.

Until the initial call hands off ownership, cancellation of the originating run also signals the job. Check for cancellation on both sides of that transition. After handoff a later stop of the original run or interruption of a poll leaves the job active. Cancelling an asynchronous poll propagates cancellation to that caller. Poll again with the same handle and last cursor. If the job remains active without another stop request, expect `running` with `cancel_requested: false`. An abandoned [origin review](network.md#live-review-races) can resume on a subsequent owning poll while the job and broker are live.

`cancel_command_job(handle)` requests cancellation. Use polling or inspection to see when cleanup settles. Each new `run_command` call starts a new job. Completed calls remain in session history and are not repeated during recovery. Interrupted calls may resume under the normal recovery and approval rules.

**Completion race.** The first completion publishes the result once. A later cancellation has no effect. Cancellation first sets `cancel_requested`, discards pending terminal input and wakes waiters. It does not choose the final outcome. A successful result can coexist with `cancel_requested=true`. For an ordinary launch, check for a completed result after the initial wait, then hand off. Completion by that check returns the result directly. Completion between the check and rendering the handle can yield a job response already marked `complete`. Interactive launches take the job response path even on early completion.

### Job cursors

Allocate three independent UUIDv4 handles as 32 lowercase hex digits. The top-level `handle` addresses the job. Encode each [forward content cursor](results.md#read-bounded-text) with `output_handles.stdout` or `output_handles.stderr` respectively. The job handle alone cannot determine either cursor. After stdout `éx` the encoded triple is `[1,"<stdout artifact handle>",3]`, counting UTF-8 bytes. Return a cursor at the page end while any bytes remain or the job is unfinished, even at the current end. Return a stream read suggestion only for already available unread bytes.

Before a poll waits, validate both cursors against the streams as they stand. A malformed cursor, wrong stream handle, backward direction or offset beyond captured bytes starts that stream at zero and adds its diagnostic to `cursor_errors`. Keep the other cursor. This check ignores character boundaries. If the starting offset points inside a UTF-8 character, such as byte 1 of `éx`, decoding the page after the wait fails the entire poll with `command_job.invalid_poll`, whether running or complete. A standalone job read rejects either kind of error with `command_output.invalid_read`. If the page limit cuts through a character, omit that partial character unless it is the first. A one-byte read at zero in this example returns all of `é` and advances to byte 2.

Start poll pages and tails at 16 KiB per stream. Fit the full success envelope, using default Python JSON spacing and ASCII escaping, to 20 KiB less 512 bytes before adding cursor errors. If oversized and any tails exist, halve the largest returned tail byte span for both streams when the JSON list of tails exceeds half the budget or the page allowance is zero. Otherwise halve both page allowances. Round down and render again. With no remaining page allowance or tails to reduce, return the status for outer [result bounding](results.md#streams-and-retained-search).

### Interactive terminals

On successful admission, `run_command(interactive=true)` opens one owned pseudo-terminal and returns a session-owned handle after approval. Loop offers `interactive` and `control_command_terminal` together. [Platform probes](isolation.md#platform-probes) differ. macOS requires a separate terminal probe. Linux offers both after core qualification and can still refuse a terminal request if the installed receiver lacks support. Loop offers `egress_origins` only with mediated egress.

The live registry updates after native backend selection or refresh. An existing [model window](context.md#context-window-settings) can keep its older, narrower definitions. Adding terminal support can leave the next same-window request without either addition. Withdrawing an advertised tool or argument forces a rebuild at preparation.

Use `control_command_terminal` with `action=write` and `content` to send 1 to 4,096 UTF-8 bytes, `action=resize` with `rows` and `columns` from 1 to 500, `action=eof` or `action=interrupt` for canonical terminal controls, or `action=close` to cancel and forget the terminal after cleanup settles. The input queue holds up to 65,536 bytes including frame headers and refuses overflow. Count a write as its UTF-8 bytes plus three, a resize as five and EOF or interrupt as one each. Dequeue in order and release the frame’s budget on dequeue. Cancellation through the job or settlement clears pending controls. Queue acceptance does not guarantee delivery. Closing waits up to five seconds. A `closed: false` result retains the handle for pending cleanup. Read status and output pages with `poll_command_job`. Pass each stream's returned cursor to continue.

Use `read_command_output` when more output pages are needed. The PTY merges stdout and stderr into one stdout stream. The Linux receiver retains the master, and the macOS supervisor acquires a controlling terminal before Seatbelt applies. Both expose only the slave to the sandboxed process. A shell can start an interactive sub-session, and process-created private inner PTYs work.

On `POLLHUP`, keep reading queued output even if cleanup has requested a stop. A hangup alone does not mean the queue is empty. Treat an empty read or `EIO` on the owned PTY master as EOF and flush the incremental decoder. An `EIO` on a pipe is a read failure. An interrupted drain without EOF can leave the retained prefix readable with an unknown remainder.

Before spooling terminal text, preserve LF, map every other C0 control to U+2400 plus its value, DEL to U+2421 and C1 to U+FFFD. Stream cursors and byte counts address the **rendered UTF-8**. An ESC becomes `␛` and advances the byte offset by three. This also applies to ANSI and OSC sequences.

Loop does not execute terminal output as host terminal control or present it as a permission prompt. Agent-requested control arguments are removed from saved session history and routine tool display. Do not put secrets in model-generated input because the model provider has already seen those arguments. The CLI also accepts direct user controls through `/call control_command_terminal handle=<handle> action=write content=<text>`. Typed text is visible in the local input line. Interactive requests cannot combine with mediated egress.

Terminal programs may echo input into retained output and saved tool results. Optional provider response traces may also contain the model's original terminal arguments. Neither agent input nor direct CLI text should be treated as a masked secret-entry surface.

### Stream storage and ownership

The separate stdout and stderr spools preserve each stream in the order received after the trusted command-entry marker is verified. Concurrent writes across the two streams have no guaranteed total order. Native observer frames are delivered independently of the bounded final result envelope. `read_command_output` pages at most the tool content byte limit at a time and does not wait for new output. Read a cached stream handle through `read_cached_content`.

If supplied to the job reader with a valid cursor, Loop returns the cache reader's exact continuation in `problem.metadata.next_tool_call`. A cache cursor can also be supplied by itself because it contains the handle. There is no per-stream capture or cursor-ring ceiling. Available filesystem space is the practical storage limit. Output spools and their artifact handles are private and process-local.

At final result construction, set `capture_complete` per stream only if the native discarded count is known and either zero or backed by observed streaming output. Overflow of the bounded native result can therefore coexist with complete capture. Without streaming, a capped fallback alone is incomplete. An undrained stream reports `capture_complete: false` and `discarded_characters: null`. A drain failure makes an otherwise normal capture unavailable. Preserve an already determined timeout or cancellation. See [capture metadata](results.md#streams-and-retained-search).

Exposed stream artifacts remain available until application exit. Inline results can discard unreferenced streams. [Job handles](#job-retention) have a shorter lifetime. Job handles are bound to their original scratch generation. An active job retains the selected session's native ownership lease, so switching or retiring that session is refused until the job settles. Retained handles are available again when that session is selected.

Job inspection and reads report `elapsed_seconds` from admission until the job settles, including native preparation and cleanup, and `runtime_limit_seconds` reports the captured hard execution limit. Elapsed time is `null` before admission and for a job that fails before admission. It is not the command's precise native runtime. Tool execution durations in session exports can also include time spent waiting for approval. Polling returns once the job settles or its wait expires. Output pages are read separately, and the final status summary omits stdout and stderr content.

Standalone registries without a session manager use the permission manager's own scratch directory and hold its ownership lease until the command settles. A standalone command whose instructions point at independently owned scratch is refused before launch. Bind the instructions to the permission manager's scratch or provide the matching session owner. A registry cannot change session ownership while command handles are active or retained.

### Lifecycle and revocation

The result's `lifecycle` separates `cancel_requested`, a known `main_process` exit, and `descendant_cleanup`. Linux reports `verified_absent` only after the authenticated receiver checks its original kernel cgroup membership. Failures to complete that check remain `uncertain`. macOS retains Seatbelt confinement for detached children, but process-group signaling cannot prove that detached descendants exited, so cleanup remains `uncertain` after a command may have run.

Application shutdown stops new command admission, requests cancellation, and waits up to five seconds for workers and up to five additional seconds for active native operations. It retains the selected backend while a native operation uses it and closes it when the final use settles. An unsettled worker still has uncertain cleanup. A lost Linux client connection causes the installed receiver's systemd control group to be killed, but a disconnected client cannot treat that event alone as verified cleanup. A crash invalidates process-local handles and requires recovery through inspection of saved state and the installed service.

Policy changes affect future command admission. Already-running commands may retain inherited file descriptors and network access. Withdrawing a path or service grant or adding a hard denial can [signal cancellation](permissions.md#native-writers-and-revocation) without immediately revoking inherited resources. Cancel the owned job when an immediate stop is required, and inspect the final cleanup verdict before treating termination as established. Mediated egress and ingress have separate live policy checks. See [job retention](#job-retention) for handle limits.

It does not currently impose per-command CPU, memory, process-count, or disk quotas on either platform. Linux uses its installed systemd cgroup for ownership and cleanup rather than resource quotas. Command output spools and workspace writes can consume available disk until the host or filesystem limit intervenes.

## Job retention

A job manager admits at most four active jobs and retains at most eight entries. A claimed host review and its execution use one of the same four slots. If all slots are occupied, an unclaimed offer remains available to a later owning waiter within its retention window. At the retention limit, evict inactive jobs oldest sandbox completion first. Lookup and inspection omit inactive jobs 600 seconds after sandbox settlement. Reads do not renew the window. Use `read_cached_content` with a previously exposed stream artifact handle to continue beyond expiry. A still-running job is subject to its execution deadline. Retained stream artifacts have a separate, process-local lifetime. Enforce the owning session and user-only restriction even after job eviction.

## Status and diagnosis

Command results describe the sandbox attempt and indicate whether the attempt may have had effects. When an interrupted attempt may have changed state, inspect the output and state before continuing because another attempt could repeat effects. Failed commands include a bounded set of observed denial candidates when available. `inspect_command_jobs` also shows records buffered for retained successful commands. Regular command results and polls still show warnings from command output and recovery hints.

Model-visible diagnostics render an unrecognized absolute resource path as `<external>`. Captured command output retains its original path text. Collection can be incomplete. `startup_denial_baseline` describes availability of observations from a separate qualification run. A matching candidate records an observation in both runs. Attribution of timing, cause, or impact requires independent evidence. The observations confer no permission to access resources or retry a command.

Jobs started directly with `/call run_command` or `/verify run` and their cached output stay on the user command surface. Use `/call` to inspect, poll, control, or read those jobs and to continue a command started by the agent. Agent tools see only jobs and retained job output from agent dispatch.

### Failure evidence

For a failed command, `sandbox_diagnostics` identifies the requested command operation and logical working directory separately from any failed operation. It reports a required native capability only when a prelaunch capability check established that prerequisite. Otherwise the missing right may be unknown. The failure stage and source describe where a boundary failure was reported, while `cause_confidence` remains `unknown` unless attribution is established.

Recognized native denial records can supply an operation and sanitized target for each candidate. Truncated records do not assert a complete target. macOS can wait briefly for records beyond the startup observations. On Linux, an eligible shell exit with permission-error output can use [receiver audit evidence](isolation.md#linux-attempt-audit) even when the kernel's printk rate limit drops journal records. The client can also use journal records bound to the receiver, installed namespace and boot. It checks journal receipt against the attempt's monotonic start and the kernel audit timestamp against its realtime start, then isolates and deduplicates matching records from the bounded backlog. It can wait up to one second for late journal delivery if no receiver evidence arrives. Missing native records leave the cause unknown. `sandbox_approval_supported` is `false` for a failed prelaunch native capability check and otherwise unknown. An eligible typed no-effects result may name `request_host_command` as a separate next request when the direct-host tool is enabled and there is no foreground review. A nonzero exit alone does not qualify for host review. No diagnostic authorizes host execution.

`sandbox_diagnostics.recovery` can suggest how to check a name-resolution or connectivity error reported by the command, even when native observations are unavailable. `reported_origins` lists up to four HTTP(S) origins mentioned in that output, with paths, query strings and credentials excluded. Verify that the task needs the destinations before requesting them. A program's locked dependency list can still cause downloads. Use its supported offline or reuse-installed invocation with prepared inputs.

If the original client cannot use the advertised proxy, a compatible client can stage approved inputs in private scratch for offline use. A runtime-service hint can appear after a successful exit if the program handled a native denial with a fallback. `parallel_fallback` reports a permission-related switch to serial execution described by the command's output, including when native denial records are missing. Reviewable services are listed only when allowed by the current policy and supply arguments for a new approval.

If a program reports a temporary-file failure, check whether it honors the attempt's private `TMPDIR`. For example, macOS system Bash 3.2 uses a shared temporary directory for here-documents. Select an approved runtime that honors private temporary storage for workloads that need to spool them.

On macOS, a backend that has passed its native enforcement probe can run while a replacement denial stream starts. The result reports diagnostic collection as unavailable when no other evidence was collected. After a slow launch, Loop can omit the extra kernel-log query while retaining observations already buffered by the live stream. A refused diagnostic setup, including an audit-hook veto, prevents launch and does not create a host retry offer.

For long-running checks, keep progress visible while retaining the full report. With an approved stock Bash, `bash -o pipefail -c './scripts/check 2>&1 | tee "$LOOP_OUTPUT_DIR/check.log"'` streams the output to the current job and saves it in private scratch. A failed check produces a nonzero exit even when `tee` succeeds. When a poll reports that the job is running, keep polling that handle through quiet intervals until the supervisor reports completion or the configured deadline.

When a command fails with write-denial or permission evidence, `write_scope.retry` explains how to address the failure while preserving the requested operation, options, configuration and outputs. For generated files, use the program’s supported output setting to change where it writes in that invocation. For a relevant fixed output path, merge `arguments_to_merge` into the original `run_command` arguments when present. Its `write_files` contains the previous exact file scopes and eligible paths from native write-denial observations.

Native creation denials that suggest a group of generated siblings or a sidecar of a declared exact file lead to private output or a dedicated write directory. Use the same approach for caches. Check for effects before issuing another command. Each attempt is independently authorized under the current policy.

### Process group lifetime

On the shared POSIX supervision path observe leader exit without reaping when possible. While the leader is still waitable, signal the owned group for cleanup before reaping the leader. A numeric group identifier can be reused after reap. If ownership is lost, skip the signal. Give readers a common cleanup interval to reach EOF. Preserve uncertainty when cleanup or draining is incomplete. A child closing its output pipes does not prove that the process ended. Separate native containment is needed for detached descendants.

## Ownership and storage

Native advisory ownership locks serialize cooperating harness operations on the same saved session. Independent sessions can run concurrently. Recovering abandoned interactions requires ownership, so a competing loader cannot revoke a live request. Blocking prompts and confirmations retain the selected session's ownership through durable settlement, including idle command requests. Cancellation during registration or while input is pending revokes the matching request without granting a late approval.

Ownership remains held until revocation settles. Ordinary idle input still permits session selection. Locks close on exec and live outside the command-writable leaf. Ownership does not revoke old writable descriptors. Library callers can retire working files with `SessionManager.discard_working_directory()`. It commits a fresh generation before cleaning the validated retired root and reports incomplete cleanup. Child processes inherit the sandbox restrictions.

Linux verifies descendant cleanup before returning a successful result. When its native receiver observes a full client disconnect during spawn or supervision, it exits. Systemd sends SIGKILL to remaining service processes, and installation capacity remains reserved until the cgroup is empty. A lost client connection does not itself establish cleanup. On macOS, detached children can outlive command completion and cleanup while retaining their restrictions.

Neither deletion, reopening nor an ownership lock establishes descendant termination or an exclusive-writer guarantee. Working files are ordinary retained filesystem state, without an atomic snapshot of them and the conversation database.

Logical path metadata reduces incidental disclosure of host locations, but does not guarantee path secrecy. Captured command stdout and stderr are preserved in previews, continuations and recorded tool results, subject to capture and decoding limits. Commands such as `pwd` can expose physical paths to the model. File contents, user input and approved communication can also contain paths or other sensitive data. Existing credential filtering at the model boundary still applies.

A command stream changed by that filtering has `payload_redacted: true` in the model-facing result, while the stored result remains unchanged. Previously saved results and continuations remain as recorded. Their original output cannot be recovered if it was rewritten. The sandbox shares the host kernel and provides less isolation than a virtual machine. It does not protect against a malicious program already running outside the sandbox under your account, or impose strict limits on command memory use or process counts.

Offline commands can still disclose readable data through output sent to the model or permitted local communication. A general `network: true` grant allows general connections. A mediated origin grant applies only at the [HTTP request or HTTPS tunnel boundary](network.md#transport-and-tunneling).

## Saved verification tasks

Agent requests to run tests use the ordinary command path and current approval policy. They require a qualified backend. Owner-operated shortcuts use the separate `/verify` command while idle.

Use the prepared project environment for verification that requires no dependency changes. `uv run --no-sync` reuses the installed environment. Dependency synchronization may require network and filesystem approval. On macOS, metadata lookups for built-in private entries such as regular `.env` files report that the entry is missing. Native admission refuses a granted tree that contains a protected symlink. A collector can still encounter a denial for a trusted exact path or an out-of-scope target.

If the path is outside the intended discovery set, use the test runner’s exclusion setting while preserving the original suite, coverage and worker options. For Loop's own suite, pass pytest options as arguments to the [isolated test launcher](../../tests/README.md#selecting-individual-tests). [uv project commands](https://docs.astral.sh/uv/concepts/projects/run/) · [pytest collection exclusions](https://docs.pytest.org/en/stable/example/pythoncollection.html).

For an owner-operated shortcut, save the exact command under a name and run it when needed. The saved command uses private session scratch and leaves the checkout read-only by default, including in a workspace that permits ordinary commands to write.

```text
/verify save checks './scripts/check'
/verify run checks
```

The shortcut name starts with a lowercase ASCII letter or digit and can contain up to 64 lowercase letters, digits, underscores or hyphens. `/verify list`, `/verify show NAME` and `/verify remove NAME` manage the private shortcuts. To replace one, save the same name again. Saving a command grants no process consent. At launch Loop checks its current definition, shows the command and requested resources for any required approval, and reports its normal result or job handle. Use `/verify run NAME wait_seconds=0` for an immediate handoff after admission. Check a running job with `/call poll_command_job handle=<handle>` in the same session. Its output is available only through the direct user surface.

For a shortcut that needs a specific working directory, environment or output scope, `/verify save` also accepts a shell-quoted JSON object. `command` is required. `cwd` defaults to `$WORKSPACE_ROOT`. `environment` overlays configured values for this command. Use a string or `{"output":"report.json"}` for a file under the attempt’s private output directory. Output paths must be nonempty and relative with no NUL or `..` component. `PATH` must stay literal. `read_roots`, `write_roots` and `write_files` default to empty lists and use normal command permission checks. A saved task cannot request a directory write covering the entire workspace or an ancestor. Reject unknown keys. `backend_options` lists the runtime services used by the saved task. Each service needs its own workspace opt-in, such as `/permissions sandbox process_pools on` on macOS, and is included in the command approval.

### Saved task format

After command argument parsing, treat a document as JSON only when the first non-whitespace character is `{` and the next non-whitespace character is `"` or `}`. Otherwise use the whole argument as command text. A command string must be nonempty. For example, with `pkg` an existing workspace directory, save a named task as follows.

```text
/verify save checks '{"command":"./check","cwd":"pkg","environment":{"REPORT":{"output":"report.json"}}}'
```

The file at `LOOP_DATA_HOME/workspaces/<workspace-id>/verification-checks.json` contains the following object directly, with no wrapper, version or task name. Save all defaults in this order as UTF-8, indented by two spaces with a final LF. Preserve path spellings. Sort the backend option names and reject duplicates or unknown options.

```json
{
  "command": "./check",
  "cwd": "pkg",
  "read_roots": [],
  "write_roots": [],
  "write_files": [],
  "backend_options": [],
  "environment": {
    "REPORT": {
      "output": "report.json"
    }
  }
}
```

Saving validates the definition. Running checks paths and current permissions. Resolve `pkg`, `./pkg`, `$WORKSPACE_ROOT/pkg` or its absolute spelling to the directory inside this checkout. Reject parent components even in `pkg/..`. An allowed symlink to `pkg` can resolve to its real location. A missing directory or a resolved cwd outside the checkout, including separate `$TMPDIR`, cannot launch. A relative `write_files` entry such as `summary` still binds to `$WORKSPACE_ROOT/summary`. The process itself resolves relative arguments under `pkg`.

Store a task as `verification-<name>.json` in the workspace’s private application data. Require a single-link regular file owned by the effective user with mode `0600` and at most 64 KiB. Read without following aliases. Saves and removals across all task names in this workspace compete for a nonblocking exclusive `.verification.lock`. If busy, immediately report “Another client is updating saved verification tasks. Try again.” and leave the old file untouched. Showing or selecting a task for launch does not take this lock. Save atomically. After approval, recheck the selected bytes, device, inode and nanosecond change timestamp. Even replacing the file with identical bytes during review invalidates the selection. For a changed, removed or unreadable task refuse launch with `sandbox.stale` and direct the owner to `/verify show NAME`.

Use an exact file or a bounded output directory for results that belong in the checkout. The command result’s `scratch.output_path` gives the location of private outputs for retrieval through the file tools.
