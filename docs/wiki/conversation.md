# Interactive control

[Wiki](README.md) · [Commands](commands.md) · [Sessions](sessions.md) · [Tools](tools.md)

## Contract

One owner advances a conversation. Keep the editor responsive, serialize state changes, acknowledge a durable admission only after persistence, and keep presentation with the UI owner. Prompt replies are correlated to a single live request. They never come from the normal input queue. A proposed call or a pending permission does not count as running work.

| From and stimulus | Transition | Retained state |
| --- | --- | --- |
| Active, queue | Accept a literal follow-up or reject at capacity | Current run continues, FIFO within priority |
| Active, steer | Admit before interrupting or deferring to a safe boundary | Steering precedes ordinary work. Withdrawing the last deferred steering before that boundary allows the run to continue. |
| Approval, correction | Revoke that request and admit literal steering if accepted | No grant or implicit command dispatch |
| Active, interrupt | Cancel the scoped run and settle at a safe boundary | Record cancellation and known outcomes, retain uncertainty |
| Active, pause | Park the same owner at a checkpoint | In-memory continuation |
| Active, stop | Settle the run and leave an incomplete durable boundary | Cold recovery without closing the application |
| Incomplete, new text | Incorporate the new message before continuing | Prior settled effects survive |
| Any, shutdown | Close admission, revoke interactions, close streams and drain owned work | No new model or tool dispatch. Restore durable pending inputs subject to the recovery rules below. |

## Acceptance

| Scenario | Required observation | Enforcement | Checks |
| --- | --- | --- | --- |
| `conversation.priority` | Fill the queue, then try to steer. Reject before interrupting. Free space and accept steering ahead of ordinary messages without reordering peers. | [conversation controller](../../src/loop/conversation/controller.py), [mailbox](../../src/loop/conversation/mailbox.py), [conversation models](../../src/loop/conversation/models.py) | [unit · conversation controller](../../tests/unit/conversation/test_controller.py "test_steering_precedes_queued_messages_and_keeps_corrections_in_submission_order"), [unit · mailbox](../../tests/unit/conversation/test_mailbox.py) |
| `conversation.steering` | Recall the last deferred correction before commitment. The current operation continues. After commitment or explicit interruption, withdrawal cannot undo the decision. | [conversation controller](../../src/loop/conversation/controller.py), [control](../../src/loop/control.py) | [unit · conversation controller](../../tests/unit/conversation/test_controller.py "test_withdrawn_deferred_steering_preserves_the_active_run"), [unit · control](../../tests/unit/test_control.py) |
| `conversation.prompt` | Request a scope with `/config set` both idle and during a run. Show the same selectable choices immediately. A turn-limit confirmation likewise takes over input without a second command. Restore the draft afterward. | [conversation prompts](../../src/loop/conversation/interaction.py), [console](../../src/loop/interaction/console.py), [interaction interface](../../src/loop/interaction/interaction.py), [utils models](../../src/loop/utils/models.py) | [integration · conversation controller](../../tests/integration/conversation/test_controller.py "test_active_config_command_opens_its_choice_prompt_immediately"), [unit · conversation controller](../../tests/unit/conversation/test_controller.py), [unit · conversation prompts](../../tests/unit/conversation/test_interaction.py), [unit · interaction interface](../../tests/unit/interaction/test_interaction.py) |
| `conversation.consent` | At a live permission prompt, send a literal correction. Revoke the grant request. A stale key or queued message must never supply approval. | [conversation controller](../../src/loop/conversation/controller.py), [console](../../src/loop/interaction/console.py) | [unit · conversation controller](../../tests/unit/conversation/test_controller.py "test_permission_review_admits_a_literal_message_before_interrupting"), [unit · console](../../tests/unit/interaction/test_console.py) |
| `conversation.private` | Keep masked answers out of ordinary chat history and defer background output. Restore the draft after leaving the prompt. | [console](../../src/loop/interaction/console.py), [interaction models](../../src/loop/interaction/models.py), [text](../../src/loop/utils/text.py) | [integration · console](../../tests/integration/interaction/test_console.py "test_masked_native_prompt_cannot_read_or_write_chat_history"), [unit · console](../../tests/unit/interaction/test_console.py), [unit · text](../../tests/unit/utils/test_text.py) |
| `conversation.rewind` | Open and cancel an edit, then submit an edit to a started message. Only submission rewinds and inserts the replacement before unrelated pending work. | [conversation controller](../../src/loop/conversation/controller.py), [session manager](../../src/loop/session/session_manager.py) | [unit · conversation controller](../../tests/unit/conversation/test_controller.py "test_controller_rewinds_only_after_the_conversation_owner_settles"), [unit · session manager](../../tests/unit/session/test_session_manager.py) |
| `conversation.lifetime` | Pause, continue, stop and resume. Verify prompt ownership, settled receipts and cleanup separately from sticky shutdown. | [conversation commands](../../src/loop/conversation/commands.py), [control](../../src/loop/control.py), [conversation controller](../../src/loop/conversation/controller.py) | [unit · control](../../tests/unit/test_control.py "test_pause_cannot_override_sticky_shutdown"), [unit · conversation commands](../../tests/unit/conversation/test_commands.py), [integration · conversation controller](../../tests/integration/conversation/test_controller.py) |
| `conversation.signals` | Keep an existing interrupt owner intact. On termination request shutdown. Restore signal ownership on exit from a temporary input scope. | [signals](../../src/loop/utils/signals.py), [main](../../src/loop/main.py) | [unit · signals](../../tests/unit/utils/test_signals.py "test_interrupt_scope_respects_existing_signal_ownership"), [unit · main](../../tests/unit/test_main.py) |
| `conversation.activity` | Withhold approval and observe no running indicator. Admit a tool, hide its activity under a private prompt and reject late updates after switching conversations. | [tool entry](../../src/loop/tooling/tool.py), [tool registry](../../src/loop/tooling/tool_registry.py), [console](../../src/loop/interaction/console.py), [interaction interface](../../src/loop/interaction/interaction.py) | [unit · tool registry](../../tests/unit/tooling/test_tool_registry.py "test_async_dispatch_keeps_event_loop_responsive_during_approval"), [unit · console](../../tests/unit/interaction/test_console.py) |

## Implementation and limits

The CLI uses `run_async`. An async owner task shares the UI event loop. The synchronous callback adapter (`run`) uses a separate execution thread. Both acknowledge UI calls and bound output backpressure. Their [completion paths](commands.md#suggestions) differ. The CLI enables `route_idle_commands` so idle commands reach the owner that restores model and instruction context after a session change. Edit and recall stay on the controller to observe delivery before the next run opens. During a run dispatch eligible commands on the controller.

**Control surface divergence.** The current CLI registers `/interrupt` despite a decision to remove that spelling. Recovery for cancelled work is established independently. The requested ability to run all commands during a pause, including export, is also absent. Pausing keeps the owner active, so idle-only operations still require settling the run. There is no established decision to alias pause and stop.

### Secret input

Keep secret answers out of ordinary input history. The asynchronous UI defers background rendering until masked input closes. The editor requests password masking, but limited terminals can still echo the reply. Use a trusted environment to supply credentials on those terminals.

### Embedding a conversation

The [working controller example](../user/extensions.md#responsive-conversation-execution) binds one session manager, command manager and control to a single-use `SessionController`. `ApplicationRuntime` uses the controller for an `AsyncInteractionInput` adapter. A synchronous adapter can call `Loop.run()` directly. Use `Interaction.terminal_context()` to reserve stdin for a direct terminal operation. The mailbox suspends ordinary editing until release. This handoff grants no permission.

Bracket a controlled run with `RunControl.execution()`. `interrupt()`, `pause()` and `request_stop_run()` report whether the request was accepted. Inspect `active`, `interrupted`, `paused` and `stop_requested` for state. Use `checkpoint()` or `wait()` and their async counterparts to observe cancellation and park during a pause. [Settlement rules](#pause-and-interruption) distinguish signals for one run from application shutdown.

`SessionController.stop()` can request shutdown from another thread. `running` stays true until owned execution settles. Never close or mutate live services from another owner. Use `ApplicationRuntime.close()` for synchronous resources and await `close_async()` on the owning event loop for asynchronous resources before it closes. Arbitrary synchronous extensions can delay shutdown indefinitely. Cooperative cancellation or an independent bound is needed for prompt shutdown.

## Input and presentation

Enter a message at the `You:` prompt. Use `/stop` to settle the active run and keep the conversation available. Send another message to resume with new instructions, or use `/continue` to resume without adding a message. Use `/exit`, `/quit`, or `q` to leave the application.

The interactive terminal shows what is running next to the editor and clears the working label when that work settles. Each completed operation leaves a line in terminal scrollback with its elapsed time and any known failure. The indicator for an agent model turn appears at generation dispatch, before streamed text. The OpenAI-compatible adapter signals immediately before the SDK submits generation, after route discovery and local validation. The indicator covers the request through response collection, including SDK retries. Context compaction and session naming have their own progress messages.

The editor stays available while the agent works. Plain text follows `conversation.input_mode`, which defaults to queueing a follow-up. In `steer` mode let the current generation or tool finish, then check for outstanding corrections before proceeding. Recalling or queueing the last such correction before commitment withdraws the steering request. After commitment the run settles even if that message is withdrawn.

`/queue <message>` selects ordinary priority. `/steer <message>` admits the correction first, then explicitly requests interruption during an active run. It signals cancellation-aware work and the async owner. Recalling the message cannot reverse this interruption. If the run finishes during admission, retain the accepted text for the next run. Between runs the async controller also accepts both commands while the conversation is open. Arguments use [command quoting](commands.md#registration-and-arguments) and remain message text even with a leading marker.

With no text, either command targets the highest sequence number among waiting, undelivered messages for the active session. Preserve sequence when changing priority. An explicit `/steer` requests interruption even when the target already has steering priority. Existing queued follow-ups can resume a run cancelled by `/interrupt`.

`/status` reports the mailbox count and the first applicable state in order. Pause and stop take precedence, followed by inactive retry, continuation or recovery, then interruption, cancellation in progress, settled cancellation, pending steering, a pending reply and finally idle or working.

`/edit` opens the newest waiting message or latest user message as a draft. The draft stays attached to that message through progress updates and final responses. The original conversation stays active while you type. Press Enter to save and send the replacement, or Ctrl+C to discard the draft. A message still waiting when you press Enter keeps its place in the queue. If the message has started processing, Loop rewinds from that message and sends the replacement.

`/recall` immediately removes the newest waiting message or rewinds from the latest user message, then opens its text in the editor. The recalled text pre-fills an ordinary prompt. Submitting it again creates a new input. Clearing it and typing a command leaves the message recalled. Ctrl+C here requests shutdown. Only `/edit` creates a cancellable edit draft. Replacing either message with a command runs that command. A message that begins with the command marker stays message text while its first word stays the same.

**Terminal interruption.** At ordinary input, including a partially typed message, console Ctrl+C or end-of-file returns `False`. The controller requests shutdown and waits for active work to settle. In an edit draft Ctrl+C returns the empty string and discards the edit, while end-of-file still requests shutdown. During a modal question the same `False` belongs to the caller of the question. It declines approval or cancels masked entry without acting as an application exit command. A closed input stream can then end the next ordinary prompt. Task cancellation and explicit run controls are separate signals.

### Restart and rewind

After a restart, the newest message may be waiting to be redelivered as part of session recovery. If Loop reports this status, use `/edit` or `/recall` again once the message starts processing.

A rewind interrupts active work and waits for cleanup before removing the selected message and the history that follows it from the saved conversation and future model context. This includes later user messages already added to the conversation, replies, and tool activity. Other inputs still waiting in the queue keep their place. Results that settled calls from earlier messages stay with those calls. File changes, external tool effects, and text already printed to terminal scrollback remain.

### Pause and interruption

Serialize requests on the run control. From active, pause parks. From active or paused, either scoped interrupt or cold stop wakes the owner and selects that settlement. Whichever of interrupt and cold stop is accepted first prevents the other. Repeating the selected request is idempotent while it is pending. An idle owner rejects these requests. A sticky shutdown supersedes scoped controls, signals cancellation and wakes waiters. It cannot be cleared by a later pause or by finishing this run.

Use `/pause` to park the active run at a safe boundary while its owner stays available. For a live pause, `/continue` and `/retry` first unpark the same invocation and return without starting recovery. A waiting checkpoint wakes up with its turn counter intact. Pausing after two turns of a three-turn allowance leaves one turn before the next applicable [limit check](generation.md#agent-runs). A new invocation after cold stop starts with a fresh allowance. Use `/stop` to settle the run at a safe boundary and leave a cold durable recovery point in the same conversation. Either `/continue` or `/retry` resumes a paused or incomplete run, including one stopped at the turn limit or after a failure. Sending a message also resumes a paused or stopped run and authorizes one recovery attempt after a recorded failure.

The new message is saved before recovery, and unstarted calls from the old response are cancelled so the next model request uses the new instructions. A live pause treats the message as steering even in queue mode. Messages queued before a stop remain parked until continuation or a newly submitted message. Continue, retry, and automatic recovery preserve completed results. A tool call with an unknown external outcome still asks before it is repeated.

Interruption acts at the next safe boundary. Partial model output is discarded, completed tool results are preserved, and remaining tool calls receive explicit interruption results instead of being executed. An uncertain external outcome stays marked unknown. In YOLO mode, a new user message can continue the conversation without replaying the uncertain call. A new action may repeat effects that already occurred. Pending approval requests are revoked. Corrections never grant tool permission. New work retains normal authorization, recovery, and turn-limit checks. `/interrupt` records a cancelled run that remains available for recovery. `/pause` parks the live run.

### Permission prompts and redirection

Blocking questions take over the editor immediately. Use the same console confirmation, completion and choice controls for synchronous and asynchronous requests, including a turn-limit decision and configuration scope selection during an active run. Save the ordinary draft first. Startup questions precede ordinary conversation input.

Pending means a live request awaits an answer. `/respond` without text leaves its prompt active. Where a direct answer is available, `/respond <answer>` accepts free text or matches a choice by index or full name without regard to case. An explicitly empty answer uses an available default, otherwise reject it. Reject an unknown choice. Never bypass an active editor, a scoped review, a terminal handoff or a masked prompt. Recheck request identity and revocation when delivering the answer.

When a tool requests approval, Loop displays the tool call and permission scope above the question. Compact choices appear on the question line. Press Tab to browse the full labels, or enter a shortcut or full label. In an unmasked menu, an exact shortcut highlights its row. Use the arrow keys to change the selection and Enter to submit. Use `/config set app.compact_choices false` to print the full list starting with the next prompt. Each scope view reads a fresh response from its own prompt.

For an ordinary operation or sandbox command review, offer **N** Deny, **Y** Allow once, then any available longer lifetimes in order — **S** session, **W** workspace, **U** user. Omit longer lifetimes for fresh-only decisions. The last choice, **F** Show full scope, switches to **R** Show reduced scope in the expanded view. Neither changes authority. Match the trimmed shortcut or full choice name ignoring case. These menus have no default. Empty input warns and asks again. With steering enabled, `1` and the compact label `Once` send messages. Use `Y` or `Allow once` to approve. Outside steering, unmatched input requires another selection. Separate confirmation questions can have defaults.

Loop discards leftover keystrokes when a scoped approval, confirmation, or masked prompt closes. Background terminal output waits until masked input closes. Queued messages stay in the conversation queue, and the editor restores unsent drafts after the review.

To redirect an active agent run from its permission prompt, type a message there and press Enter. Exact shortcuts and full choice labels still select their choices. Other nonblank text goes to the agent as a user message, including any leading slash. Admitting the message interrupts the run, revokes the approval request, and delivers the message ahead of ordinary follow-ups. If the queue is full, the same prompt restores the unsent text. Press Ctrl+C to cancel the permission prompt.

### Live activity

The proposed tool call appears in the transcript. Tool activity appears when the tool enters execution. For shell commands, it appears at native dispatch after approval and stays active while Loop supervises the command, including after a job handle returns. A nonzero command exit is included in the completion line. Detached command activity appears while the launching conversation owns the terminal. The launching workspace retains the audit records after that conversation closes. Approval and other private prompts own the screen while they are open. Direct `/call` and `/tools call` invocations use the same activity indicator and display their results.

Start model activity once on first dispatch within a generation, spanning retries and collection. A failed preflight produces no activity. For an ordinary tool, perform the final admission check in the invoking worker or coroutine task immediately before callable entry. A failed task startup leaves the indicator off. The command supervisor owns the indicator for command tools. A recovery event or tool proposal alone cannot start it.

Use the editor’s terminal capabilities. An interactive editor can still show activity with redirected output. Keep live labels out of plain text. Restore activity only after the outermost terminal reservation ends. Clear it on close and ignore late callbacks from a previous conversation. Report display failures safely without replacing the underlying outcome. [Audit events](privacy.md#activities-and-audit) record settlement independently of display and session persistence.

Callbacks post to the UI loop. Present completed lines in the order the loop processes them, with no total order promised between concurrent producers. A normal completion flushes a partial line first. During a terminal reservation, defer completion lines while allowing ordinary output to pass. When the outermost reservation ends, release pending completions in order. Separate each from a partial line with a newline. A masked prompt defers the entire queued render. Redraw activity around the editor and preserve the draft independently of the printed lines.

### Display and selection

Timestamps, tool identities, model input and output tokens, available cache counts, latency, duration, and command exit codes are recorded in the profile’s telemetry and audit storage. Run `/app dirs` to locate the profile and `/usage last` for the latest run’s usage. Usage fields depend on the provider’s reported data. The live indicator requires cursor control. Completion lines use ordinary terminal output, including when it is redirected. When Loop hands the terminal to an external program, completion lines wait until the program releases it.

For a list of choices, type the index shown in parentheses to highlight its row in the full menu. Use Up or Down to move to another choice and Enter to submit the highlighted row. The index stays editable, so you can keep typing a longer index such as `10`. You can also type the choice name or search by part of its name and browse the matches with the arrow keys or Tab.

### Capacity and final delivery

Up to 16 messages, including corrections, may wait behind active work. Reserve one additional slot for a command so a full queue cannot by itself prevent recovery. Among eligible messages, order edited replacements after rewind first, then steering, then ordinary input. Preserve submission order within each priority. Persist a durable admission before acknowledging it. If the mailbox refuses it, reject the admission in the session and inform the user. Rejected steering does not interrupt the run.

On reopen, attempt [session recovery](sessions.md#replay-rules). While recovery is pending, park ordinary messages but admit commands and new text marked for resumption. A settled run whose latest completion was cancellation or steering can also resume through queued input when no run remains open. Restore pending identities without duplication as space permits. Skip an admission belonging to a different session. Record delivery before processing, then resolve mentions and consume the admission atomically with its canonical user message. A failed mention or skill preparation can reject the delivered input before generation. Memory-only sessions cannot restore inputs after process exit.

For example, admit a steering correction during an approval and crash while the run is still open. On recovery revoke the question. Steering priority alone cannot release the stored input. Handle the [unfinished run](sessions.md#replay-rules) first. If recovery remains pending, accept a recovery command or a new message for resumption. With no open run and a latest completion of `cancelled` or `steered`, queued text can resume work. A latest `stopped` completion does not give that permission. The initial recovery offer precedes ordinary input even when the mailbox is already populated.

`/stop` changes run state and leaves the conversation owner, controller, and application runtime in place. `/exit` and `/quit` close the application. Shutdown during a run leaves its durable boundary available for recovery when the session is resumed. Pause, stop, continue, and retry use run state and durable events. They do not cancel or rebuild the owner. Loop checks the state at safe execution boundaries, and a stop waits for the current operation to reach one.

Blocking operations without a cancellation hook can run to their existing deadlines before observing interruption or shutdown. Unbounded custom tools can delay either indefinitely. When asynchronous tool dispatch is canceled before a queued tool or callback enters its worker, that callable does not start. Its bounded queue slot remains occupied until the executor discards the canceled entry. Already-running work settles. When owned async work has already received cancellation, a later interruption waits for it to settle, even if the work clears its cancellation state.

Returned tasks and futures without explicit ownership are borrowed, so Loop waits for their owner to settle them and does not cancel them. Such work must impose its own deadlines. Immediate cancellation of arbitrary tools requires a cancellable execution contract rather than terminating their worker thread.

If worker submission fails without proving whether a worker started, Loop refuses new work on that pool while already-admitted work settles. It does not replay the failed operation or automatically replace the uncertain pool. Recreate the registry, or restart Loop for the process-wide fallback pool. A synchronous `ToolRegistry.close()` called on a running event loop refuses while worker dispatch or uncertain cleanup remains unsettled. Wait for dispatch to settle, or close the registry from a separate worker.

## Editor history

Use Up and Down at the `You:` prompt to browse and edit the current conversation's input history. The arrows move within a multiline draft until the cursor reaches the first or last line. `/new` starts with empty input history. `/resume` rebuilds input history from the selected conversation's saved user messages.

Loop keeps commands only in the active conversation's in-memory editor history. A caller-supplied input history can record messages according to its own policy. Recalled commands still run as commands, including when you select one while editing a pending message. Text sent to the agent, such as `/help` entered through `/queue`, remains message text when recalled if its first word stays the same. Masked prompts use history-free input.

## Atomic rewind

Recall withdraws a waiting admission under the mailbox lock. Opening an edit captures the admission or canonical user message identity without changing the conversation. Submitting the draft updates a still-waiting admission in place. Recall and submitted edits resolve an exact started message and fence the owner at an idle boundary. Shutdown can abandon a deferred rewind while it waits for the mailbox lock. Once the rewind starts writing, the writer settles its outcome before shutdown completes.

The session writer removes the conversation suffix from that message onward, closes each removed consumed admission and accepts an edited replacement in the same transaction ahead of other queued work. The original queued input can remain in [saved events](sessions.md#replay-rules) and in a [ZIP export](reports.md#zip-layout). Rewinding is unsuitable for erasing sensitive text. The rewind retains waiting admissions, compatible earlier checkpoints, recorded results of earlier calls, and settlements of earlier interactions.
