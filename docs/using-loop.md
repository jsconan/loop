# Using Loop

## Interactive conversation

### Start a conversation

Run the chat loop, which enables streaming:

```bash
uv run loop
```

When installed as a `uv` tool, run it from any directory with:

```bash
loop
```

Enter a message at the `You:` prompt. Use `/stop` to settle the active run and keep the conversation available. Send another message to resume with new instructions, or use `/continue` to resume without adding a message. Use `/exit`, `/quit`, or `q` to leave the application.

The interactive terminal shows what is running next to the editor and clears the working label when that work settles. Each completed operation leaves a line in terminal scrollback with its elapsed time and any known failure. The indicator for an agent model turn appears at generation dispatch, before streamed text. The OpenAI-compatible adapter signals immediately before the SDK submits generation, after route discovery and local validation. The indicator covers the request through response collection, including SDK retries. Context compaction and session naming have their own progress messages.

The editor stays available while the agent works. Plain text follows `conversation.input_mode`, which defaults to queueing a follow-up; set it to `steer` to stop the active run at its next safe boundary and process the text first. `/queue <message>` and `/steer <message>` select a priority explicitly. `/queue` and `/steer` without text change the newest message still waiting in the mailbox. `/status` reports whether Loop is idle, working, waiting for a response, or interrupting, along with the number of queued inputs.

Use `/interrupt` to end the active agent run while keeping the conversation open. Existing queued follow-ups remain accepted and resume the interrupted run afterward. Use `/steer <message>` to interrupt the active run and process a correction before those follow-ups. Multiple accepted corrections retain their submission order. Recalling or queueing the last deferred steering message before the run reaches its safe boundary lets the run continue. An explicit interruption already requested by `/steer` still takes effect. Queue and steering arguments remain message text even when they begin with the command marker.

`/edit` opens the newest waiting message or latest user message as a draft. The draft stays attached to that message through progress updates and final responses. The original conversation stays active while you type. Press Enter to save and send the replacement, or Ctrl+C to discard the draft. A message still waiting when you press Enter keeps its place in the queue. If the message has started processing, Loop rewinds from that message and sends the replacement.

`/recall` immediately removes the newest waiting message or rewinds from the latest user message, then opens its text in the editor. You can submit that text as a new input or leave the message recalled. Replacing either draft with a command runs that command. A message that begins with the command marker stays message text while its first word stays the same.

After a restart, the newest message may be waiting to be redelivered as part of session recovery. If Loop reports this status, use `/edit` or `/recall` again once the message starts processing.

A rewind interrupts active work and waits for cleanup before removing the selected message and the history that follows it from the saved conversation and future model context. This includes later user messages already added to the conversation, replies, and tool activity. Other inputs still waiting in the queue keep their place. Results that settled calls from earlier messages stay with those calls. File changes, external tool effects, and text already printed to terminal scrollback remain.

Use `/pause` to park the active run at a safe boundary while its owner stays available; `/continue` releases that same run. Use `/stop` to settle the run at a safe boundary and leave a cold durable recovery point in the same conversation. Either `/continue` or `/retry` resumes a paused or incomplete run, including one stopped at the turn limit or after a failure. Sending a message also resumes a paused or stopped run and authorizes one recovery attempt after a recorded failure. The new message is saved before recovery, and unstarted calls from the old response are cancelled so the next model request uses the new instructions. A live pause treats the message as steering even in queue mode. Messages queued before a stop remain parked until continuation or a newly submitted message. Continue, retry, and automatic recovery preserve completed results; a tool call with an unknown external outcome still asks before it is repeated.

Interruption acts at the next safe boundary. Partial model output is discarded, completed tool results are preserved, and remaining tool calls receive explicit interruption results instead of being executed. An uncertain external outcome stays marked unknown. In YOLO mode, a new user message can continue the conversation without replaying the uncertain call; a new action may repeat effects that already occurred. Pending approval requests are revoked; corrections never grant tool permission. New work retains normal authorization, recovery, and turn-limit checks. `/interrupt` records a cancelled run that remains available for recovery; `/pause` parks the live run.

When a tool requests approval, Loop displays the tool call and permission scope above the question. Compact choices appear on the question line. Press Tab to browse the full labels, or enter a shortcut or full label. Use `/config set app.compact_choices false` to print the full list starting with the next prompt. Each scope view reads a fresh response from its own prompt. Loop discards leftover keystrokes when a scoped approval, confirmation, or masked prompt closes. Background terminal output waits until masked input closes. Queued messages stay in the conversation queue, and the editor restores unsent drafts after the review. Press Enter on an empty editor or use `/respond` to open a pending question when prompted. Startup questions appear before ordinary conversation input begins.

To redirect an active agent run from its permission prompt, type a message there and press Enter. Exact shortcuts and full choice labels still select their choices. Other nonblank text goes to the agent as a user message, including any leading slash. Admitting the message interrupts the run, revokes the approval request, and delivers the message ahead of ordinary follow-ups. If the queue is full, the same prompt restores the unsent text. Press Ctrl+C to cancel the permission prompt.

The proposed tool call appears in the transcript. Tool activity appears when the tool enters execution. For shell commands, it appears at native dispatch after approval and stays active while Loop supervises the command, including after a job handle returns. A nonzero command exit is included in the completion line. Detached command activity appears while the launching conversation owns the terminal. The launching workspace retains the audit records after that conversation closes. Approval and other private prompts own the screen while they are open. Direct `/call` and `/tools call` invocations use the same activity indicator and display their results.

Timestamps, tool identities, model input and output tokens, available cache counts, latency, duration, and command exit codes are recorded in the profile’s telemetry and audit storage. Run `/app dirs` to locate the profile and `/usage last` for the latest run’s usage. Usage fields depend on the provider’s reported data. The live indicator requires cursor control. Completion lines use ordinary terminal output, including when it is redirected. When Loop hands the terminal to an external program, completion lines wait until the program releases it.

For a list of choices, type the index shown in parentheses to highlight its row in the full menu. Use Up or Down to move to another choice and Enter to submit the highlighted row. The index stays editable, so you can keep typing a longer index such as `10`. You can also type the choice name or search by part of its name and browse the matches with the arrow keys or Tab.

Up to 16 inputs, including corrections, may wait behind active work. A full queue explicitly rejects further inputs; rejected steering does not interrupt the current run. With a durable session store, Loop saves accepted text before confirming queue admission and restores unconsumed inputs when that session is reopened. Recovery of an interrupted run comes first; queued follow-ups stay pending until recovery is resolved. Inputs are consumed atomically with their canonical user messages, and attached paths are resolved and snapshotted at that point. Memory-only sessions cannot restore inputs after process exit.

`/stop` changes run state and leaves the conversation owner, controller, and application runtime in place. `/exit` and `/quit` close the application. Shutdown during a run leaves its durable boundary available for recovery when the session is resumed. Pause, stop, continue, and retry use run state and durable events; they do not cancel or rebuild the owner. Loop checks the state at safe execution boundaries, and a stop waits for the current operation to reach one. Blocking model reads and synchronous tools finish their current operation under existing deadlines before observing interruption or shutdown; unbounded custom tools can delay either indefinitely. When asynchronous dispatch is canceled before a queued tool or callback enters its worker, that callable does not start; its bounded queue slot remains occupied until the executor discards the canceled entry. Already-running work settles. When owned async work has already received cancellation, a later interruption waits for it to settle, even if the work clears its cancellation state. Returned tasks and futures without explicit ownership are borrowed: Loop waits for their owner to settle them and does not cancel them. Such work must impose its own deadlines. Immediate cancellation of arbitrary tools requires a cancellable execution contract rather than terminating their worker thread.

If worker submission fails without proving whether a worker started, Loop refuses new work on that pool while already-admitted work settles. It does not replay the failed operation or automatically replace the uncertain pool. Recreate the registry, or restart Loop for the process-wide fallback pool. A synchronous `ToolRegistry.close()` called on a running event loop refuses while worker dispatch or uncertain cleanup remains unsettled. Wait for dispatch to settle, or close the registry from a separate worker.

### Commands and completion

Use `/model` to see the active model and its current reasoning setting. Use `/reasoning` to show just the reasoning setting. Type a space after `/reasoning` to complete Provider default or an effort level advertised by the active model. `/reasoning high` selects `high` when the deployment advertises it. `/reasoning default` lets the provider choose. Changes apply to the next request and are saved for the current session and as the workspace preference. If the session saves and the workspace preference cannot be written, Loop reports that the change applies to the session only. `/effort` and `/thinking` are aliases. To choose both together, use `/model <model> <effort>`. Completion and validation use the named model's effort choices.

A new conversation starts with the workspace preference. Resuming a conversation restores its saved model and effort when available. When switching models without specifying an effort, Loop carries it over if the new model advertises the same level. Otherwise Loop reports the change and uses Provider default. If a provider rejects the saved model, Loop offers a replacement from the available models.

Terminal completion is available while typing. Use `/` for commands and their known values, `@` for visible files and directories relative to the working directory, and `$` for discovered skill names. Matching is case-insensitive and accepts fragments at the beginning, middle, or end. File completion respects `.gitignore` and `.agentignore`. The `/permissions` command completes operations, scopes, decisions, limits, classifications, registered tools, current rule identifiers, and the configured policy namespace identity for initialization.

The examples use the default command marker, `/`. When embedding Loop, pass `command_marker=":"` to `Loop.create_default` to use `:` for terminal command input and completion. A directly constructed `CommandManager` accepts the same setting as `marker`. Each configured marker must be a single printable, non-alphanumeric, non-whitespace character. Command and mention markers must be distinct.

Command arguments use shell-like quoting and may be supplied by position, by name, or both, for example `/command first-value count=3 enabled=true`. Each value is decoded independently and then validated against the command function's annotated parameter model. Command completion offers remaining `name=` parameters and infers values for `Enum`, `Literal`, optional finite, and boolean annotations. A command can declare a dynamic domain with `Annotated`, for example `Annotated[str, CommandCompletion(provider=session_values)]` for a zero-argument session-value provider.

Library authors can extend completion with `CompletionManager` and `CompletionAdapter`. Use `MarkerCompletionAdapter` for another marker, or implement `CompletionAdapter` for a custom keyword grammar. Each adapter owns its value source and activation rules.

Live completion sources are available while the conversation is idle. Completion is suspended during active execution so it cannot read changing session, policy, or instruction state.

### Mention files and skills

By default, use `@` to include project files or directories and `$` to refer to discovered skills. Project attachments apply the workspace's ignore rules and the file read or listing policy before adding context. Loop snapshots permitted content so the model sees bounded, consistent file contents. Explicit skill mentions help select matching skill metadata. Loop loads the skill instructions only when the model activates that skill.

Use `@docs/guide.md#setup` or an inline Markdown link such as `[Setup](docs/guide.md#setup)` to attach one section. Loop includes the heading and its subsections, stopping before the next heading at the same or higher level. Markdown links accept percent-encoded paths and fragments. Encode a literal `#` in a Markdown filename as `%23`. An exact `@` filename takes precedence. An unresolved explicit mention reports an error, and an unresolved ordinary link stays in the message as text.

When embedding Loop, `Loop.create_default(..., path_marker="%", skill_marker="~")` enables mentions such as `%README.md` and `~review`, including terminal completion. An injected `MentionManager` provides its own handlers, markers, and completion. With `!` as a mention marker, Markdown images stay literal and `![README.md]` is a bracketed mention.

Requests place a compact manifest and bounded previews before the user's message. Large text attachments show their beginning and end, with a separate label for the first line when the preview includes it in full. Loop can answer from those excerpts, continue from either edge, seek to a known location, or search the saved snapshot. An explicit fresh read uses the current file. Complete text files can use the configured native file format. [File mention limits and transport](configuration.md#file-mentions)

### Sessions

The CLI stores conversations in the active workspace. A Git worktree is one workspace. Outside Git, the launch directory is the workspace. Sessions are tied to their workspace and cannot be resumed from another one. The first user message creates the session and gives it a provisional name. In asynchronous runs, Loop starts a separate title request as soon as it has saved the first non-empty assistant response, while the agent continues handling that response. Synchronous `Loop.run()` starts naming after the agent run completes.

Title requests use at most 500 characters from each message in the first exchange, keeping both ends of a long message. The OpenAI-compatible backend filters recognized credentials before excerpting. Naming uses the session's backend in a tool-free request outside the conversation. Automatic requests reserve at most 512 tokens for output, including any reasoning. The OpenAI-compatible backend uses a low advertised reasoning effort when available and skips corrective generation if structured validation fails. A failed request leaves the provisional name in place, and a user rename takes precedence over any pending title. Use `/rename` without a name to request a title with the backend's usual generation and structured-output retry settings.

Model-assisted naming is the default. Library callers can use `LocalSessionNameGenerator` for deterministic local titles.

### Provider privacy and retention

Before sending requests, the OpenAI backend replaces credentials it recognizes in conversation text, attachments, and remote token-counting requests. Replacements cannot be expanded back to plaintext by model output or tool arguments. Detection is heuristic and may miss confidential text, personal information, or encoded secrets. Official OpenAI requests use `store=False`. Compatible servers may manage retention themselves; their transport setting does not guarantee provider-wide retention.

### Model request history

On routes with in-history instruction replay, Loop fixes the initial instructions for the window and appends revisions at the point they take effect. Revisions identify the sections replaced or deactivated. Compatible deployments can advertise the supported instruction role in their native template metadata. Loop sends request-local observations and environment facts in a final message. On supported deployments that restore prompts from turn checkpoints, Loop keeps earlier guidance at its original positions in the live window while the disclosed environment and request format stay the same. Those messages stay in memory and affect only the reply they precede. Without a verified in-history role on a compatible deployment, Loop supplies the effective project and skill instructions in a leading block. Edits to those instructions can reduce prefix cache reuse. Switching models or providers starts a new window at the next model request using eligible local history. If a saved session’s provider route is unavailable, select a model or explicitly change providers before sending history to the new route for a reply, compaction, or a generated title.

For sessions saved without a model window, the first request uses portable conversation history. Loop keeps messages and paired tool calls and results, assigns local call IDs for replay, and leaves old provider reasoning in the saved transcript.

A retry of an already admitted request on the same target keeps its instruction revision, and a supported reasoning change can still be appended. Automatic compaction checks the token budget on the next new request.

Loop rechecks request admission after provider discovery and before a protocol fallback. When the fallback changes how input is rendered, Loop sizes generation or a standalone summary for the new format before sending it. A reply already in progress keeps the model and context capacity resolved on its original backend. Loop saves that assignment with the completed reply. The new target applies to the next request.

Resume restores the session's admitted model choice. A session that followed the backend default uses the current default when available. `/new` starts from the current application model preference or the backend default. Loop offers a replacement when the backend identifies an unavailable model. Missing request resources are reported through the backend error path.

### Context compaction

Before a new model request, Loop compacts eligible history when pending generation reaches its input budget or planned compaction input plus required output reaches the model's context window. Loop selects the retained turns and any reusable checkpoint using the instructions and saved settings eligible for the rebuilt window, then sizes the history it would summarize. For a portable summary, it uses the configured backend's input count when available and estimates the request when it cannot be counted. Within an agent run, Loop reuses a verified count for scheduling and dispatch while the selected history, compaction route, and backend request format stay the same. Counting requires no summary inference. An explicit [token reserve](configuration.md#context-window-settings) can bring the trigger forward. When the deployed window is unknown, configure a context ceiling to enable automatic compaction. Use `/compact` while the session is idle. Like ordinary model execution, compaction holds exclusive session ownership until the checkpoint operation settles.

Compaction rebuilds with current instructions and saved settings eligible for the next window. Loop keeps the opening request and consecutive additions within a token budget, then places the middle checkpoint before any active turn and up to four complete recent turns. Recent completed turns have a combined budget of 20,000 estimated tokens. Loop uses the same target for the tool history of a long active turn and favors keeping its newest completed round verbatim, even above that target if it fits. Retained turns can carry obsolete details into the rebuilt prompt after the checkpoint has omitted them. The initial summary plan keeps older messages and completed tool rounds whole. If the measured rebuild exceeds its input budget, Loop can move more complete history into the checkpoint. The smallest fallback summarizes the optional opening as well. The current request and any unfinished tool round stay in the retained tail, and the complete transcript remains available for history and recovery. An empty middle needs no summary call. A failed or cancelled compaction keeps the previous window and leaves deferred settings pending.

Loop uses the provider's count for the prepared request when available. It detects compatible counting for text, attachments, and tool rounds and rechecks the target and append prefix eligibility before submitting summary history for counting or inference. Without a provider count, Loop can reuse positive usage from the current replay and estimate the newer items from the prepared input. This accounts for text redaction and skips attachment data that the prefix already supplies. A leading instruction rewrite since the usage observation or a model or route change uses an estimate of the current replay. When new input can change the request format, Loop uses the higher of the full replay estimate and the incremental estimate if both are available. A restored checkpoint needs a usage observation from its own replay before Loop uses the incremental estimate. Append mode can use observed usage as an upper bound for a prefix that ends at or before the recorded usage boundary and add the estimated cost of the summary task. Local estimates account for redaction in generation-only guidance and tool definitions, and allow extra room for digit-heavy text and for tool formatting on endpoints identified through loaded-instance metadata. Actual tokenizer usage can still differ from an estimate.

When a context limit is known, Loop can lower a configured output limit to fit the remaining context. It reports a context-limit error if the prepared request cannot be measured or compaction cannot make enough room for generation. Rebuilds account for retained context, instructions, tools, and reasoning together. If a local estimate rules out the usual retention plan, Loop checks the budget of the smallest replay that preserves the active request and any unfinished tool round before requesting a summary. Checkpoints record the size of the saved replay. Loop budgets request-local guidance at generation time and reuses a measured total when it already covers the same guidance. Loop verifies the first request using a rebuilt window, including a provider count for opaque checkpoint state. A replacement window that keeps an opaque checkpoint needs its own measurement. If the replay cannot be sized or fitted, Loop can retry the rebuild once for a fresh dispatch.

Reloading a session or switching models or providers leaves its checkpoint in place. Loop checks the selected deployment’s capacity while preparing a model request for an executing turn. If the prepared request exceeds the available budget, Loop tries eligible shorter replays even if the existing checkpoint already covers the full saved history. If the smallest replay still depends on an oversized portable checkpoint, Loop regenerates it from the covered transcript on the selected model, using chronological batches and a rolling summary as needed. Loop publishes the replacement only after the full rebuilt request fits and uses the selected deployment’s capacity for the reply. The prior checkpoint and complete transcript stay available if the rebuild fails.

After reopening a session that hit a context limit, decline the recovery prompt if it appears so you can switch models first. Use `/model <model>` to select a model with enough context for the saved request, any unfinished tool round, and the reply. Then enter `/continue` to resume the saved turn without resubmitting the request. Loop reuses recorded tool results.

Loop uses the backend's compaction endpoint automatically when its response can be replayed with the required history, retention, and generation headroom. Otherwise it summarizes the eligible history through the normal response endpoint. Automatic previews estimate native input when the deployment declares native support or has recently returned a replayable native checkpoint. When native support is unknown, Loop sizes the portable summary. It can still try an eligible native route during a rebuild when it has no measured portable summary. A stateless rejection of native compaction falls back to portable summarization on the same model. For compatible servers that return a generic `not_found` error, Loop recognizes the message prefix `this server keeps no responses (stateless);` from the compact endpoint. If the server changes that message, Loop needs a recognized route error code or a published API contract to identify the unsupported operation.

In [append mode](configuration.md#context-window-settings), Loop appends the summary task to the last completed generation input when that full prefix is eligible. The request keeps the original instructions, input order, and tool definitions for cache reuse. Recent messages and completed tool results within that prefix inform corrections and replay in the new window. The full-prefix task uses retained turns to select the earlier facts, constraints, decisions, and unfinished work needed to continue. Both full and shortened append requests can quote the short, already dispatched retained request to guide which earlier facts to summarize. The summary task leaves the request, its planned actions, and their status to the retained turns. The task asks the model to leave bulk logs and repeated outcomes in history. Unsent input and unfinished tool rounds stay outside the summary request. Full reuse requires a measured prior input and a complete tool boundary. Transient environment and evidence guidance stay outside compaction. An append summary can reuse an eligible prefix ending before this guidance. Loop uses a standalone prompt when the eligible generation prefix contains earlier replayed guidance. Reuse requires a settled generation on the current client with a known rendering. When updating a checkpoint, the task refers to a labeled checkpoint already in its prefix or includes a copy if it cannot identify that checkpoint there.

If the retained turns contain an attachment or opaque reasoning, Loop extends the prefix only through the last complete boundary before that data. The excluded items stay in the rebuilt context. If a retained attachment already lies inside the summary prefix, Loop uses the standalone prompt to keep the attachment in the rebuilt context only. If the extended request is too large or unusable, Loop can end the prefix at the summary boundary and then use the standalone portable prompt if needed. Loop rechecks eligibility before counting and sending the summary. A reported input count can bound a prefix that ends within that measured input. If that bound leaves too little room and the provider cannot count the shorter request, Loop estimates the shorter input directly. Generation-only leading guidance, an instruction revision beyond the boundary, binary attachments, or opaque provider state can require the standalone portable prompt. Loop also uses that prompt in prepend mode, when trimming attachments can change the request format, or when an append request exceeds provider limits, is incompatible with the endpoint, or produces an unusable summary. If an append summary leaves too little generation room, Loop tries the isolated prompt with the same retention before moving more history into the checkpoint. Cache reuse depends on the deployed renderer and which prefix checkpoints its cache retains. A shorter prefix can still reuse a checkpoint from an earlier request if that checkpoint remains inside the replayed prefix. Reusing cached input saves prefill work. The model still generates the new summary.

Portable replay omits an empty or ellipsis-only assistant item immediately before a tool call when both came from the same model response and the item has no attached context. Loop keeps the item in the saved transcript and replays the call with its matching result. The rest of the retained assistant text stays in the replay.

Both portable modes preserve exact facts needed to continue, applicable user requirements, and unfinished user assignments. During portable compaction, the complete active request can guide which earlier facts to keep. Loop quotes the consecutive user messages together when all have been dispatched to the same model, remain in the retained tail, and fit in 1,024 bytes. With that reference, the task asks for one short entry per needed historical answer, using any previous checkpoint as evidence to reassess. It keeps details that answer the retained request or support continuing work and leaves the request, its actions, and their status in the retained turn. Attachments and unsent additions stay outside this reference. If the reference leaves too little room for a standalone summary, Loop tries the same history without it. The task asks the model to retain applicable goals and confirmed outcomes and prune recheckable background state, superseded values, completed one-time instructions, and unrelated bulk output. Portable compaction accepts structured replies as a single JSON object with a `checkpoint_records` array. Loop rejects additional JSON wrappers and unkeyed record arrays. Loop saves the subject and value of retained records and discards supporting evidence and records marked for omission. A requested historical value can still be selected. An empty selection produces a checkpoint with coverage and no summary message. The retained turns stay available, and later compaction keeps the discarded history outside the retained context when reusing that coverage. Legacy prose can include literal JSON. Prose from an append request must appear inside the checkpoint markers. Loop rejects malformed record replies, ambiguous framing, and summaries that request a tool call. A reuse marker is valid only when the summary prompt offers it. An explicit provider refusal ends compaction with a warning and leaves the previous window active. If compaction was automatic, Loop continues the original generation request only when its input budget allows it. Loop records new portable checkpoints as quoted assistant context. Rebuilt windows use older messages and checkpoints as historical evidence. The latest user message remains the active request while Loop processes tool calls for that request and their matching results. The guidance asks the model to report relevant completed work as history, suggest actions only when the user asks for them or active work needs them, and use evidence about the specific state when reporting a current claim. A recorded matching tool result settles that call for the current request. The rebuilt instructions ask the model to report only what that result establishes, even if its earlier text claimed a different outcome. Ordinary tool calls use the registered function interface and go through the usual validation and authorization. A model-generated checkpoint can omit details or carry forward superseded ones. Later retained messages can correct the checkpoint, and the canonical transcript remains available for recovery.

Portable compaction uses estimates to group history around the previous summary. Before each inference it counts the prepared summary input when the provider supports counting and estimates the serialized prompt otherwise. The OpenAI-compatible backend filters standalone transcript fields before encoding them and sizes the same prepared summary it submits. It can reuse a recent count when the same prepared input becomes a batch. The remaining context can lower a configured output limit for that request. When a measured budget or an explicit provider input, output, or prefill-memory limit rules out the full request, Loop partitions it at a complete history boundary using estimated input sizes, then fits batches around the rolling summary. When updating a reusable textual checkpoint, Loop first splits the newly uncovered history and can retry from the canonical history if that update cannot finish. A fitting generation request can continue if an older attachment used only for the compaction preview is unavailable. Rebuilds still verify the attachments they use. Native checkpoints stay bound to their producing route and model. If the route can still replay a native checkpoint but cannot update it, an advancing compaction uses the canonical history. A continuation archive can contain plaintext saved by a compatible backend.

When a pending generation request cannot be sized or fitted, portable compaction can slice a historical message or completed tool round that exceeds the budget for a whole batch. Loop applies the backend’s disclosure policy to each complete source item before slicing its text. Each slice carries its source position and any matching tool-call identifier as quoted evidence. Loop processes every slice in order with the previous summary and retries rejected slices at smaller sizes. If the rolling summary crowds out a slice, Loop tries once to shorten that summary before retrying the pending slice. A summary that exceeds the budget even on its own goes through the same slicing process. If the final textual checkpoint leaves too little room for generation, Loop can try one more reduction using the space available beside the retained request. Loop keeps the previous window if the rebuilt request still cannot fit or summarization fails. The canonical messages and tool-call pairs remain intact. Manual compaction and automatic compaction for a fitting generation request use whole messages and tool rounds.

Older portable summaries migrate to ordinary messages. Older native checkpoints use their recorded route and model where available. Loop replays canonical history when it cannot establish native compatibility.

### Command paths and results

Use `$WORKSPACE_ROOT/...` for workspace files and `$TMPDIR/...` for session working files. File tools accept these prefixes and physical paths within their configured roots; commands and saved shell scripts use the same variables with normal quoted expansion, such as `cd "$WORKSPACE_ROOT"` and `cat "$TMPDIR/report.txt"`. Programs read these variables from their environment when constructing paths for subprocesses. Loop supplies the environment before starting the shell and passes command source and saved program text unchanged. File-tool metadata and command diagnostics use the same prefixes. Captured command output and file contents can disclose physical paths to the model and in saved results; the model boundary applies its separate credential filter. Command output is decoded as UTF-8 with replacement for invalid bytes. On Linux, eligible session scratch includes a private `/tmp` subtree with session retention; other uses of `/tmp` are outside that guarantee. On macOS, literal `/tmp` is the host's shared directory and is denied in the native sandbox; use `$TMPDIR` for private temporary files. Command results include the exit status and bounded stdout and stderr previews, including output captured before a timeout. The native result envelope retains at most 1,000,000 decoded characters per stream, while Loop independently spools the complete drained streams to private process-local files. Read larger output in cursor pages with `read_command_output` or `read_cached_content`; available disk space is the practical storage limit.

A command waits ten seconds by default for its supervised process and returns a handle if it is still running. Configure the whole-job deadline with `tools.command_job_runtime_limit_seconds`, the initial run wait with `tools.command_default_initial_wait_seconds`, the default completion poll with `tools.command_default_poll_wait_seconds`, and the shared maximum wait for either call with `tools.command_max_wait_seconds` (180 seconds by default). Both default waits must fit under the configured maximum, which can be set up to 3,600 seconds. Use `wait_seconds=0` for an immediate handle, then `inspect_command_jobs`, `poll_command_job`, and `cancel_command_job` to inspect, wait for completion, or stop that job. Polling waits for completion or timeout and never returns early just because output arrived; each result includes one bounded page from stdout and stderr. Use the returned `next_tool_call` arguments to continue waiting and reading from both streams. Null cursors restart reading at the beginning. An invalid poll cursor restarts its stream and reports a diagnostic alongside the job status. Use `read_command_output` when you need another page before the next completion wait; it returns immediately. Output is stored as the whole observed stream in a spool file, and its cursor does not expire while the application process remains alive. Command results distinguish requested cancellation, known main-process exit, and verified or uncertain descendant cleanup. Command-job handles expire after ten minutes, while output artifact handles remain process-local until application exit. Neither kind of handle survives an application restart.

On a host with a qualified native terminal capability, ask for `interactive=true` to run a terminal program in the sandbox. It returns a handle for the same process; `control_command_terminal` sends bounded input, resize, EOF, interrupt, or close; `poll_command_job` waits for completion and returns output pages. Pass each returned stream cursor to a later poll. Use `read_command_output` when more output pages are needed before the next wait. Loop uses the selected native backend's declared platform capability set to decide which command fields and tools to offer the model. Linux keeps the PTY master in its protected receiver. macOS uses a trusted launch bootstrap to create the controlling terminal before Seatbelt applies, then retains the master in the supervisor; the sandbox receives only its slave and may create confined inner PTYs. Terminal mode cannot combine with mediated HTTP(S) egress. If native terminal qualification fails, Loop omits the terminal argument and control tool without a host retry. The CLI can send direct input with `/call control_command_terminal handle=<handle> action=write content=<text>`. Terminal control characters in output are shown visibly instead of being applied to your host terminal. Model-requested terminal input is omitted from saved session history, but the model provider receives it; avoid sending secrets through agent-generated input.

The terminal may echo entered text into saved output, and the CLI input line is visible. Use this interface for nonsecret input; it does not provide masked password entry.

For sandbox behavior and approval requirements, see [Built-in tools and command sandbox](tools.md).

### Session history and recovery

Each session records an ordered history of messages, generation requests, tool calls, compactions, permission decisions, and run summaries. Loop saves each completed model request with its response, including requests that produce tool calls. The run summary includes the requests, settled tools, and measured execution segments saved before a durable stop and carried through recovery. `/resume` displays the conversation, the prompts shown at the time, and the aggregate run statistics. Past permission decisions are shown for reference and never become current grants.

Use Up and Down at the `You:` prompt to browse and edit the current conversation's input history. The arrows move within a multiline draft until the cursor reaches the first or last line. `/new` starts with empty input history. `/resume` rebuilds input history from the selected conversation's saved user messages.

Loop keeps commands only in the active conversation's in-memory editor history. A caller-supplied input history can record messages according to its own policy. Recalled commands still run as commands, including when you select one while editing a pending message. Text sent to the agent, such as `/help` entered through `/queue`, remains message text when recalled if its first word stays the same. Masked prompts use history-free input.

Token counters use provider usage. Cached tokens are included in input tokens, and reasoning tokens are included in output tokens. A run total for a token field requires that every completed model request report that field. Session and workspace reports sum available request counts, reconciling saved receipts, run totals, and identifiable provider response metadata from older history. When old metadata may overlap with a receipt, the receipt and run summary supply the counts. A reported total and one component can supply the other component. Reports show token-record coverage when some sessions have no counts and label input, output, and total as partial when those sums cannot be reconciled. For context occupancy, Loop uses a positive reported total or sums the reported input and output counts when both are available. The context line shows the latest completed request's submitted reasoning effort and includes the configured value in parentheses if it differs. `/session` shows the currently configured effort. When usage is insufficient, generation budgeting keeps the latest usable context measurement. A restored checkpoint can supply that measurement for the window that created it.

If Loop finds history from an incomplete run at startup or during `/resume`, it offers to recover. If you decline, sending a message resumes with those new instructions; `/continue` starts recovery without adding a message. Either command also resumes a run paused with `/pause`, interrupted, settled with `/stop`, or waiting after the turn-limit prompt was declined. Both commands continue from the last saved boundary and do not silently repeat a tool call whose external outcome is unknown; those calls require per-tool confirmation.

Loop saves a fresh session when it accepts queued input or records a conversation item, run event, tool action, or interactive decision. Names and skill selections made before that point carry into the first save. Legacy records that contain only session settings are hidden from history listings and can still be opened by ID.

Common session commands:

- `/sessions` lists saved session IDs, names, update times, and message counts. The table uses one row per session and shortens fields with an ellipsis when space is tight. Copy an ID into `/resume <id>` to reopen the session. Use `/sessions export <id> [path]` to export it.
- `/session` shows details for the current session; `/session export [path]` exports only that session. `/export` exports the current session; `/export <id> [path] [format]` selects a persisted session without resuming it. For an explicit destination on the active session, use `/export destination=<path>`.
- `/usage [scope]` shows current-session usage and its last recorded context occupancy by default. Use `/usage session <id>` to inspect a saved session without resuming it. Tab completion offers saved session names and IDs. Use `/usage last` for the latest completed run and most recent measured model request, `/usage overall` for compatible sessions in the active workspace including the active session once it has history, or `/usage all` for the session, workspace, and latest completed run in one report. The named form also works, for example `/usage scope=last`. Reports include settled work from unfinished runs, skip unreadable snapshots and snapshots owned by another workspace, and leave stored snapshots untouched. Aggregate active time covers saved run and segment timings. Counts can also include historical requests without saved timing. Averages use the matching measured requests.
- Type a space after `/resume` or `/sessions resume` to browse every other saved session, most recently updated first. Use the arrow keys to scroll through the names or type part of a name or ID to narrow the list. Reviewing a saved session, including declining recovery, preserves its activity date. Continuing work updates that date.
- `/new` starts a new, unpersisted session.
- `/rename [name]` gives the current session a name that automatic naming will not replace. `/session rename [name]` is an alias.
- If `path` is omitted, Loop creates `loop-session-<session-id>.md` in the current directory; long or filesystem-unsafe IDs use a stable hash in the filename. Use `format=archive` for a self-contained ZIP; the generated filename ends in `.zip`. If the destination already exists, Loop asks a yes-or-no question and defaults to no.

Markdown exports and ZIP manifests include the name and canonical root path of the owning workspace, the latest saved model assignment when known, and UTC creation, last saved activity, and export times. Fresh sessions have a creation time and gain an activity time when first saved. Older saved sessions use their stored creation and activity times. Loop refreshes the workspace name from the registry when it can confirm the current identity and path. Otherwise, it uses the metadata captured when the workspace was opened. Workspace fields are available when the export is composed with workspace context.

Markdown exports start with session usage and include conversation messages, tool calls and results, displayed reasoning, and timeline markers such as a recalled turn. Model request usage, timing, and recorded generation settings appear after the response text and before its tools. Each request shows the configured reasoning effort and temperature at dispatch, including mid-session changes. If Loop submitted a different effort or used the provider default after a fallback, the request shows that setting separately. The submitted effort describes the request sent to the provider. Older request records omit settings that were unavailable. For older sessions, Loop recovers request positions from saved response boundaries and labels measurements with an unknown position in the run summary. Tool calls that lack a presentation event appear before their saved results or at the next known history boundary. Completed runs show the same aggregate statistics as the terminal. Markdown uses one blank line between prose blocks and preserves spacing inside literal code and tool output. Reasoning uses the summary when available, otherwise the provider-returned reasoning text, matching the session display. JSON tool results are pretty-printed in JSON code blocks, and other results are preserved as text. Empty identifiers and identifiers containing nonprintable characters are labelled as JSON and encoded so their original values can be recovered. Markdown exports omit encrypted provider continuation state and captured file contents. Archive manifests include session totals, and the serialized session preserves input admission records, individual model request and run measurements, and generation settings. Archives include verified referenced file snapshots. Treat both formats as sensitive because they may contain local paths, conversation text, and tool data. Archives may also contain captured context and provider state.

Each session has private working storage shared by commands using `$TMPDIR` and file tools using `$TMPDIR/...`. Fresh generations permit ordinary data names, including `.loop` and `Library`; restricted scratch keeps its private-name restrictions until explicitly discarded. Trusted session metadata, policies, and ownership locks remain outside the writable data root. Saved sessions retain these files across application restarts on the same machine; storage is isolated by database, workspace, and session identity. Selecting a different conversation is allowed while idle and rejected during model or tool execution. Working storage is kept separately from conversation history and is not included in Markdown or archive exports. It has no automatic expiry; copy important deliverables into the workspace. Validated existing storage in the same namespace is adopted in place. Bound storage that is missing, replaced or unsafe causes an explicit recovery failure instead of an empty replacement. When the filesystem provides a persistent volume UUID, Loop records it with the directory inode so device renumbering at boot or remount does not block resume. An older binding is upgraded only after its original device and inode still match. If those identifiers cannot be verified, recovery requires restoring the original storage or an owner-verified repair. Native ownership locks exclude cooperating harness operations on one session while allowing independent sessions to run concurrently. They do not terminate detached macOS writers or revoke old file descriptors.

Continuation archives include the model instruction baseline and dispatch revisions alongside the saved conversation. Markdown exports show the conversation. Loop does not currently import an archive back into its session store.

Examples:

```text
/session export
/session export format=archive
/session export ./session.md
/session export ./session.zip format=archive
/export
/export format=archive
/export destination=./session.md
/export <session-id>
/export <session-id> ./saved-session.md archive
/export <session-id> destination=./saved-session.zip format=archive
/sessions export <session-id>
/sessions export <session-id> ./saved-session.md format=archive
```

Session exports, `/app logs`, `/app audit`, and benchmark reports offer the same choices if the destination exists. Choose **Yes** to replace it, **No** or Enter to cancel saving, **Save a numbered copy** to keep both files, or **Choose a different path** to enter a new destination. A numbered copy uses the first available sibling from `name-1.ext` through `name-100.ext`. If those names are occupied or too long for the filesystem, Loop asks for a different path. Relative paths are resolved from the current directory. If the new path already exists, Loop asks again. If the destination changes while you decide, Loop checks it again before writing. For `/app logs` and `/app audit`, `force=true` authorizes replacement as part of the command.

Session export protects the backing database and its sidecars, including aliases of those paths. Markdown exports include ordered tool calls, results, permission outcomes, and nonsecret interactive decisions with their displayed question, selected choice, and request identity. An interactive response shows the elapsed wait when both event timestamps are available. The tool's wall time includes this wait. Free-text and secret prompt answers are omitted. Older sessions may show an interaction without its question or selection because those details were not recorded. Archive exports retain the structured events; neither format turns an exported approval into reusable authority.

Other useful commands: `/use` loads a skill for later requests; `/tools` lists tools or `/tools call <tool> [arguments]` invokes one; `/skills` shows active and discoverable skills; `/call <tool> [arguments]` invokes a tool directly; `/check` checks backend and model availability. Use `/help` for command help, `/stop` to leave a recoverable run in the current conversation, and `/exit` or `/quit` to leave Loop.

### Use sessions from Python

Library callers can supply a `Session` or a persisted session identifier directly:

```python
from loop import Loop, Session, SessionManager, SQLiteSessionStore

fresh = Loop.create_default(backend, session=Session())
store = SQLiteSessionStore(".loop/sessions.db", workspace_id="workspace-id")
sessions = SessionManager(session_store=store, workspace_id="workspace-id")
resumed = Loop.create_default(backend, session="019c...", session_manager=sessions)
```

`Loop` does not choose or create a session file. To persist conversations, pass a session manager configured with a durable store. Without one, the session stays in memory.

### Model benchmark

Run `loop benchmark` in the terminal or `/benchmark` in an idle conversation. The benchmark uses your selected model and configured endpoint, with a fresh workspace and session for every trial. It exercises inferred and named skills, fixture test execution, command diagnosis, automatic and requested compaction, prompt replay, file snapshots, project instructions, and tool calls.

Use `--model MODEL` or `model=MODEL` for one run. In `/benchmark`, Tab completes parameter names, model IDs, repeat counts, Boolean and format values, and report paths relative to the active directory. Each case runs three times by default. Use `--repeats N` or `repeats=N` to run it one to ten times. The screen starts with the weighted score, critical pass count and errors. It reports total elapsed time, average task completion time, model turns, tool calls, token usage, throughput, and cache reuse. Use `--details` or `details=true` to show individual trial results.

Task averages count each completed trial once. Completion time, model turns, and token counts cover user actions and compaction requests. Judge calls are recorded separately. The report shows input, non-thinking output, and thinking tokens per task using trials with complete counts for that metric. The input/output ratio divides the summed input by the summed non-thinking output across the same trials with both counts. When the thinking breakdown is unavailable, the generated total remains available when reported. JSON keeps that total in `output_tokens` and lists the split counts in `non_thinking_output_tokens` and `thinking_tokens`. Prefill, decode and end-to-end output rates pool available request measurements by their matching durations. A tilde marks rates that include estimates.

Each run saves a Markdown report named `benchmark-<model>-<timestamp>.md` in the active working directory and prints its path. The timestamp is the UTC start time in the form `YYYYMMDDTHHMMSSZ`. Use `--format json` or `format=json` for the detailed JSON export. Use `--output PATH` or `output=PATH` to set a directory or an exact filename ending in `.md`, `.markdown`, or `.json`. An exact filename selects the format through its extension. Any explicit format must match that extension. When the destination exists, benchmark reports use the same destination choices as session exports. The report keeps its selected format at an alternate path. A host CLI run without an interactive terminal preserves an existing report and displays the score. Use `--no-export` or `export=false` for a screen-only run.

Ctrl+C cancels the benchmark. Loop waits for the worker to exit and removes its temporary files even if you press Ctrl+C again. If cleanup fails, Loop reports the cleanup errors alongside the original failure or interruption. In a conversation, `/benchmark` returns to the prompt after cleanup.

Both formats record the selected model ID, the service endpoint with URL credentials removed, generation settings, and any model IDs or deployment fingerprints the service returns. They include the weighted score, overall metrics, and pass counts and metrics for each case across its repeats. Markdown lists unmet checks. JSON stores the case summaries in `cases`, individual repeats in `trials`, and the evidence in `artifacts` keyed by original path. Artifacts can contain fixture transcripts, source snapshots, command output, and provider request and response bodies, stored as UTF-8 text or base64-encoded bytes. If the worker cannot complete its report, Markdown shows the run failure and any available worker diagnostic. JSON retains the available diagnostic artifacts. The CLI returns failure when a critical trial fails or infrastructure prevents a trial from completing.

**Prior prompt cache** estimates how much of the preceding prompt was cached. It is measured when the complete prior request and settings match, using the provider's cached-token count capped at the prior prompt length. **Total input cache** uses all current input, including the added tail. Both fractions weight measured pairs by their token counts. The byte estimate measures the eligible prior prompt separately. Prefix comparisons use accepted generation requests and exclude a final guidance message when the renderer replaces it. Rejected attempts remain in the JSON wire artifacts. Prefix and cache aggregates exclude compaction trials, whose observations are available in the JSON trial details. A dash indicates an unavailable measurement. The benchmark inherits the provider's existing cache state.

### Agent runs

Each user message starts a bounded agent run. The default limit is 25 model turns; set `max_agent_turns=0` to remove the limit. When the limit is reached, Loop asks whether to continue. Library callers can set a different limit with `Loop.create_default(..., max_agent_turns=10)` and inspect the agent through `loop.agent`.

The default `Agent` contains its identity, built-in instructions, and model-visible tools. Its identity and built-in instructions are always included and are not truncated. The same agent definition can be reused across sessions. `AgentRunner` manages each run; `Loop` handles input, commands, mentions, session names, and displayed metrics. Library callers can create an `Agent` with explicit `AgentInstructions` when they need different instructions.

The run footer shows turns, tool calls, compactions, token counts, time to completion, stage timings, and speed. Active completion time sums measured execution segments, including input preparation and excluding pauses and user waits. Request receipts saved before an unclean shutdown remain usable. Stage time from an interrupted segment is available once that segment's timing record has committed. Session title generation is outside the agent run. Context sizing, retries, and compaction time appear as run stages. Request receipts track logical model turns through the backend.

- **First token** is the client time to the first nonempty streamed chunk of answer, reasoning, or function arguments. Reports average first-token latency over the requests with measurements and show average request duration when they cover multiple calls.
- **Prefill** uses `~` for a client estimate. Loop learns a baseline from recent normal requests on the same deployment, model, and generation settings. Warm requests also require the same context window and reported cache depth. With at least two comparable observations, Loop divides the additional uncached tokens by the increase in first-token time. It reads `below resolution` when there are no additional tokens or the time increase fails to clear the observed timing spread and a one-millisecond floor. Until a reference is available, `(TTFT)` marks uncached tokens divided by the full first-token time, including queueing, transport, cache restoration, and first-token generation. A fully reused prompt reads `fully cached`.
- **Decode** uses `~` for the client estimate of output after the first arrival divided by the observed wall time from the first to the last content arrival. Terminal presentation can delay client reads. The stage breakdown accounts for presentation as Loop overhead. Loop uses reported counts for whole streamed answers and raw reasoning that match the completed response. Other visible content uses text estimates bounded by reported usage where available. An estimate needs content arrivals at least one millisecond apart. Reports pool matching counts and intervals. Previously saved engine rates appear alongside client estimates and have no `~`.
- **E2E output** divides output tokens by full model request duration across matching completed calls, including time to first token, and uses `~` when the output count is estimated. Request and run reports use the available input, output, and total counts to fill a missing count when the arithmetic allows it. Markdown exports also show per-request results.

Calibration uses up to three of the shortest observations from the last 64 eligible requests in this Loop process, within five minutes. It uses the lower median latency and its paired token count. Each selected reference is saved with its request for usage reports and exports. Summaries pool adjusted samples when available and use TTFT samples as a fallback. Calibration sends no extra requests and the TTFT and Decode measurements are unchanged.

An incomplete response that exhausts a context-bound output allowance can trigger one compaction when history has advanced beyond the previous checkpoint. Loop retries only if it can submit a higher output cap after compaction. For Chat Completions, a `length` finish qualifies only when the provider did not refuse the request and its reported completion-token count matches the submitted cap. Fixed output limits, unconfirmed caps, and requests that have no additional headroom end with an output-limit diagnostic. Tool calls require a completed response before they can execute.

The application audit includes content-free records for model dispatch, tool and command execution, committed usage, compactions, execution segments, and run completions. `usage.model_request_finished` records when response collection succeeds. `usage.model_request_completed` records usage after the response is saved. `usage.tool_execution_finished` records the duration and any failure of a local tool before Loop saves its result. `usage.tool_execution_completed` records the saved result. Use `/app audit <path> session_id=<id>` to export records associated with a session, with an optional event filter such as `event_name=usage.model_request_completed`. Workspace-level records are available when the session filter is omitted. Time filters use the stored audit timestamps. Records copied from telemetry retain their source timestamps. Audit records retain their original session event identifiers when session history is rewound. A failed copy to the audit log produces an operational warning. The original usage receipts remain in the telemetry database. Audit export protects both databases and their sidecars, including aliases of those paths.

### Project instructions

At startup, Loop indexes instruction files in the Git repository and loads the files that apply from the project root through the current working directory. `AGENTS.md` is the default filename. Library callers can set `agents_filenames=("AGENTS.md", "CUSTOM.md")`; Loop uses a later filename only when earlier names are absent in the same directory. More specific project instructions follow less specific ones, then runtime context, the skill catalog, and active skills. Optional YAML frontmatter is validated and removed before instructions are sent. The complete instruction document has a 64 KiB UTF-8 safety limit. If the combined instructions exceed the configured limit, Loop reports the problem before generation instead of silently dropping rules.

Use Markdown links such as `[Conventions](docs/project.md#conventions)` to point to supporting sections. Loop gives the model the virtual source path for workspace instruction files that contain links. Sources inherited from above the working directory use the read-only `$PROJECT_ROOT` prefix, which stays valid as the working directory changes within the project. The agent resolves relative links from the containing file and can pass the destination with its heading fragment to the file read tool. Reads happen on demand through normal file permissions.

A tool definition can supply usage instructions for its own operation. Loop includes those instructions with requests that offer the tool, in a section separate from the shared agent instructions. They count toward the instruction and model context budgets.

Successful file reads, directory listings, and writes within the selected workspace update the active instruction scope before the next model request. Paths resolving outside that workspace, including links to external build data, leave its instruction scope unchanged. Context diagnostics show source paths, sizes, and digests.

### File and command permissions

When the model requests a file write, Loop shows the operation and asks for confirmation. File and directory reads do not require confirmation. Routine shell commands run in the workspace sandbox without a separate prompt; extra read roots, Git metadata writes, network access, and host retries need separate approval.

On qualified macOS and Linux, a foreground shell command or a poll of its running job can pause while you review a newly encountered network origin. You can deny it, allow it for the attempt, or save the exact rule for the session, workspace, or user. A saved rule also applies to future attempts in its scope if the client stopped waiting for the connection while the job's approval was still active. [Scoped command egress](tools.md#run-shell-commands).

For an explicit no-prompt choice, `/config set app.yolo true` activates YOLO for this process and shows its authority warning before it takes effect. [Configuration](configuration.md#edit-settings-while-loop-is-running) explains persistent user scope, how to disable it, and the hard boundaries that still apply.

Ordinary commands use the workspace policy and include any eligible project write scope in the command review. When the checkout must stay read-only, use `write_roots: []` and configure the program's generated output under `$LOOP_OUTPUT_DIR` before launch. Approved workspace writes go to live files. Concurrent commands can change the same files. Loop does not detect these conflicts or roll back shell changes.

## Use the backend directly

```python
from loop import AnswerDelta, OpenAIBackend, create_default_tool_registry

backend = OpenAIBackend(
    base_url="http://localhost:8000/v1",
    api_key="local-api-key",
    default_model="nvidia/Qwen3.6-35B-A3B-NVFP4",
)
tools = create_default_tool_registry()
events = backend.get_response(
    input="Explain why the sky is blue in two sentences.",
    tools=tools.definitions(),
)

answer = "".join(event.text for event in events if isinstance(event, AnswerDelta))
print(answer)
```

## Asynchronous requests

```python
import asyncio

from loop import AnswerDelta, OpenAIBackend, create_default_tool_registry


async def main() -> None:
    backend = OpenAIBackend(
        base_url="http://localhost:8000/v1",
        api_key="local-api-key",
        default_model="nvidia/Qwen3.6-35B-A3B-NVFP4",
    )
    tools = create_default_tool_registry()
    answer_parts = []
    async for event in backend.get_response_async(
        input="Give me three names for a lunar rover.",
        stream=True,
        tools=tools.definitions(),
    ):
        if isinstance(event, AnswerDelta):
            answer_parts.append(event.text)
    answer = "".join(answer_parts)
    print(answer)


asyncio.run(main())
```

### Input, presentation, and response collection

`InteractionInput` defines synchronous prompts and confirmation. `InteractionOutput` defines presentation without reading input. `Interaction` combines both interfaces for existing adapters; the separate `AsyncInteractionInput` capability defines asynchronous prompts and confirmation. `ConsoleInteraction` implements all of them. Its `prompt_async()` and `confirm_async()` methods use native asynchronous terminal input with the same choices, completion, masking, defaults, and exit handling as synchronous prompts. Task cancellation propagates; terminal interruption or end-of-file returns `False`. Interrupted asynchronous confirmation declines the operation. Only one task should read a terminal's input at a time.

`ResponseCollector` validates normalized backend events without a UI or session store. Feed it events with `add()`, exhaust the source, then call `finish()`:

```python
from loop import ResponseCollector

collector = ResponseCollector()
for event in backend.get_response(input="Explain the result."):
    collector.add(event)
response = collector.finish()
```

The explicit `ResponseCompleted` event supplies authoritative final text and metadata. Missing completion, duplicate completion, and any event after completion raise `BackendResponseError`. Unknown extension events before completion are ignored. Partial text is never returned as a completed response.

`ResponsePresenter` renders accepted events through an `InteractionOutput`, suppressing repeated completed text for channels that already streamed. Create one presenter per response, use the output's `response_context()` to finalize rendering on success or failure, and validate each event with the collector before presenting it.

`SessionManager.response()` coordinates collection and presentation for a synchronous iterable; `response_async()` does the same for an asynchronous iterable. Both accept an output-only `interaction` override, finalize presentation on failure or cancellation, and leave session history and persistence unchanged. The event producer owns stream cleanup; use `aclosing()` when consuming an asynchronous generator. Inside an async function:

```python
from contextlib import aclosing
from loop import ConsoleInteraction, SessionManager

console = ConsoleInteraction()
sessions = SessionManager(interaction=console)
async with aclosing(backend.get_response_async(input="Explain the result.", stream=True)) as events:
    response = await sessions.response_async(events)
```

### Responsive conversation execution

`SessionController` runs a synchronous conversation on one execution thread while its asyncio loop owns UI input and presentation. Build the conversation with the controller's `interaction` and `control`, and use the supplied mailbox reader for ordinary conversation input. `Loop` restores the selected session's saved user messages through the interaction before reading input. The controller applies its command recognizer on the UI owner. Bind the same session manager to the controller for durable input. A standalone controller initializes history before its first ordinary prompt using its bound session's messages, or empty history when unbound.

```python
from loop import ConsoleInteraction, Loop, SessionController, SessionManager
from loop.conversation import ConversationCommands


async def chat(backend):
    controller = SessionController(ConsoleInteraction())
    sessions = SessionManager(interaction=controller.interaction)
    conversation = Loop.create_default(
        backend,
        interaction=controller.interaction,
        run_control=controller.control,
        session_manager=sessions,
    )
    controller.bind_session_manager(sessions)
    conversation.register_command_provider(ConversationCommands(controller))
    controller.bind_command_manager(conversation.command_manager)

    async def own_conversation(receive):
        await conversation.run_async(input_source=receive)

    await controller.run_async(own_conversation)
```

Synchronous callers can pass a synchronous conversation callback to `controller.run()`. That entry point owns its asyncio loop and cannot be called from a thread that already has a running event loop; async callers should use `run_async()`.

Each controller runs once. The injected `RunControl` owns a scoped interrupt, pause, or cold stop for each agent run: `interrupt()`, `pause()`, and `request_stop_run()` report whether the active run accepted the signal. `active`, `interrupted`, `paused`, and `stop_requested` report its state. `execution()` brackets controlled work; `checkpoint()` and `wait()` observe interruption and cold stop, and park through pause until continue. An interrupt records a cancelled run; interruption, pause and cold stop leave the durable boundary available for recovery. Pause keeps pending questions intact; interruption can revoke them. Scoped signals clear on settlement; application shutdown remains sticky.

`stop()` can request shutdown from the UI or another thread; `running` stays true until owned execution has settled. Do not directly mutate conversation services while it runs. Synchronous interaction adapters continue to use the existing direct `Loop.run()` path. `ApplicationRuntime` selects mailbox execution when its UI implements `AsyncInteractionInput` and refuses to close services while execution is active. Use `close()` for a synchronous runtime and await `close_async()` for a runtime that initialized asynchronous resources, on their owning event loop before it closes.

`Interaction.terminal_context()` reserves stdin for operations that read the terminal directly, such as administrator authentication. Synchronous adapters need no handoff. The mailbox UI asks for an explicit handoff, suspends its editor, and restores it after the scope exits. Questions inside that scope still use their normal explicit confirmation; handing over the terminal does not grant permission for an operation.

## Context-aware tools

A decorated function can request an explicit `ToolContext`. The registry injects it during dispatch, while the context parameter is omitted from the schema exposed to the model:

```python
from loop import ToolContext, ToolRegistry, tool


@tool
def describe_tool(context: ToolContext, value: str) -> str:
    """Return a value labeled with its registered tool name."""
    return f"{context.tool_name} ({context.call_id}): {value}"


registry = ToolRegistry([describe_tool])
```

For model-originated calls, `context.call_id` is the stable provider call identifier and can be used as an idempotency key by tools that perform external mutations. It is `None` for direct user-command invocations.

Synchronous tools can use `context.confirm()` and `context.authorize_additional()`. Native async tools should await `context.confirm_async()` and `context.authorize_additional_async()` so input and runtime-discovered permissions stay on the owner loop. Direct async calls run context-free synchronous tools through bounded worker admission; context-aware synchronous tools must be dispatched by `ToolRegistry` so their owner services can be relayed safely.

To transfer cancellation ownership for asynchronous work returned by a synchronous tool or callback, return `OwnedToolTask(coroutine)` with a native coroutine that has not started and has not been scheduled or shared with another owner. Loop starts it on the dispatch loop, tracks cancellation from its first execution, and settles it before releasing the invocation. A handle may be claimed by one dispatcher; access before transfer must be externally synchronized, and operations on a running loop use its thread. Loop creates the handle's inner task directly, so a configured task factory still wraps the runner's task but does not wrap that inner task. A raw native coroutine returned directly is an exclusive handoff: its creator must not also schedule it or share it with another owner. Raw returned tasks, futures, and custom awaitables are borrowed and must be settled by their own owner; do not return a newly scheduled task as owned work without the handle.

When directly awaiting a handle inside an async tool, use `OwnedToolTask(coroutine, final_result=True)` only if its settled result or failure is the final outcome of the entire registered tool, even if cancellation prevents the rest of the tool from running. The tool author must establish this contract; do not derive it from model-controlled input or use it for a helper or intermediate step. This declaration lets Loop retain that outcome during interruption without resuming the enclosing tool. Without it, the enclosing tool remains uncertain if cancellation interrupts it. Direct callers can catch `OwnedToolTaskCancelled`, an `asyncio.CancelledError` subclass, to inspect the declared final `result` or `error` while still observing cancellation.

If another interrupt occurs while a synchronous tool receipt is being recorded, its durable publication may be incomplete. Loop does not repeat an uncertain write automatically; inspect the recovered session before retrying. When normalization has completed, synchronous API callers can inspect the normalized output on `ToolExecutionInterrupted` while the interruption propagates.

Tools may declare a `preflight` check that returns a `ToolPreflightResult`. Ready tools are registered normally. Degraded tools are registered after a warning, while broken tools are logged, shown as a warning when an interaction is available, and omitted from the registry. Marking a tool `required=True` asks an interactive user whether to halt or continue without a broken tool; headless registration halts because continuing cannot be authorized.

Registries can also create tools from undecorated callables and override metadata locally without changing the callable or another registry:

```python
registry = ToolRegistry()
registry.register(
    describe_tool,
    name="describe_value",
    description="Describe one value.",
)
```

For declarative bulk composition, wrap locally configured entries in `ToolRegistration`:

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

Omitting `operation_planner` inherits the passive declaration; explicitly passing `None` removes the declared planner for that registry only. Pure tools declare no actions. Authority-bearing tools declare an action upper bound and an operation planner that canonicalizes arguments and returns the complete typed effect set before any implementation code runs.

The context provides invocation metadata and access to the injected user interaction service. For loop-managed calls it also exposes instruction-scope observation through the active `InstructionsManager`.

Tool declaration is passive: importing a tool does not register it anywhere. Compose the desired capabilities explicitly with `ToolRegistry(BUILTIN_TOOLS)` for all bundled tools, a selected tuple for a restricted backend, or no registry argument for a tool-less backend. Every backend without an injected registry receives its own empty registry; no registry state is shared globally.

## Agent Skills

At startup, the loop discovers `SKILL.md` files under `.agents/skills` from the repository root through the working directory, followed by `~/.agents/skills`. Discovery skips skills and `AGENTS.md` inside ignored project directories in the active workspace, including generated output containing its own checkout. Loop looks for `AGENTS.md` in the applicable directories and accepts links whose targets are visible within the same discovery root. Ignore rules apply to the containing project directory and to the resolved scope of linked definitions, so ignoring a visible project’s `.agents` directory for version control still allows its skills. Only each skill's YAML `name` and `description` are initially loaded and disclosed to the model. The catalog lists skills whose instructions are still unloaded. The agent infers which skills apply from the task, project guidance, and the files or tools involved. It activates applicable unloaded skills before dependent work and checks for newly applicable skills as the scope becomes clearer. An explicit skill selection also triggers activation when needed. The next model turn receives the complete Markdown instructions. When a reply proposes new activations alongside task actions, Loop defers those actions so the model can choose again with the skill instructions in context. Loaded skill descriptions share the catalog's metadata budget and use space remaining after required instructions. Activated skill identities persist with the session and are restored only while the same canonical definition remains available. The model can deactivate one or all skills when their instructions are no longer needed.

Instruction and skill frontmatter use YAML 1.2 by default, so unquoted values such as `yes` and `on` remain strings.

For skill discovery, the agent uses the visible catalog and loaded instructions. The `list` action in `manage_skills` provides information the current request still needs, such as entries omitted from the catalog. Resource listing locates needed resources with unknown paths. Resources with known paths can be opened directly.

`/use`, `/skills activate`, and the skill tools share the same activation state. Commands save successful changes immediately. The next model request receives the effective change. Resume restores an activation when the same skill is still discoverable. Mentioning a skill prioritizes its catalog entry for that request without activating it.

Skill files under `references/`, `scripts/`, and `assets/` remain unloaded until requested through `manage_skills`. Resource paths are confined to the activated skill root. Large text resources preview both ends and support continuation in either direction or a direct line or byte read. Text pages return at most 16 KiB. Binary assets use smaller forward base64 pages. Resource contents stay in tool results.

Skill links can point to a specific section, for example `[Setup](references/guide.md#setup)`. In `manage_skills` with `action="read_resource"`, pass `references/guide.md` as `path` and `setup` as `section`, or use the complete link destination as `path`. An exact filename takes precedence when using the complete destination. Keep the same section selection when continuing a read.

The complete instruction document retains a deterministic 64 KiB UTF-8 safety ceiling. Section-level sizes and stable content digests make prompt growth and cache-prefix churn observable. The effective context window is reported alongside context usage when the provider exposes a deployed limit or a ceiling is configured.

A minimal skill looks like this:

```markdown
---
name: review-changes
description: Review code changes for correctness, regressions, and missing tests.
---

Follow the repository's review workflow and report findings by severity.
```

## Application maintenance

Use `/app` for application diagnostics and maintenance. The slash commands use the active workspace, including after a workspace switch. Offline changes first ask whether to close the conversation. After shutdown, Loop takes the maintenance lease and shows the normal terminal prompts. Declining to close keeps the conversation open. The handoff and native sandbox changes require fresh human confirmation even in YOLO mode.

| Slash command                                              | Effect                                                                                                                                                                                                             |
| ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `/app dirs`                                                | Show the active workspace and application paths. Also the default for `/app`.                                                                                                                                      |
| `/app status`                                              | Report the package, native setup, and storage usage.                                                                                                                                                               |
| `/app doctor [offline=true] [fix=true]`                    | Check live settings, permissions, native sandbox qualification, and the configured endpoint. Doctor reports when the session is using temporary recovery defaults. Use `fix=true` to offer reviewed native repair. |
| `/app cleanup [scope=workspace\|user] [keep_sandbox=true]` | Open offline review for selected Loop storage and native setup.                                                                                                                                                    |
| `/app reset [scope=workspace\|user] [purge=true]`          | Open offline review to restore defaults. Session data is kept by default.                                                                                                                                          |
| `/app install [skip_sandbox=true]`                         | Initialize user settings in a host terminal and offer any required native setup.                                                                                                                                   |
| `/app uninstall [purge=true] [keep_sandbox=true]`          | Open offline review for Loop-managed removal, then show how to finish package removal.                                                                                                                             |
| `/app recover [scope=workspace\|user] [session=<id>]`      | Open offline review for eligible legacy macOS scratch bindings.                                                                                                                                                    |

Use the host CLI for scripting, machine-readable status, previews, or maintenance before starting a conversation. Spell long option names in full. Workspace scope is selected from the terminal's current directory or its Git worktree root. Exit other Loop sessions in the same OS account before making offline changes. If exclusive maintenance is active, a new Loop session exits with code 1 before opening the workspace. `--dry-run` displays the resolved targets. `--yes` confirms local cleanup, reset, or uninstall. Scratch recovery and native setup or removal require direct terminal review. Native changes may require administrator authentication. Closing review input or interrupting offline maintenance exits with code 130 and releases the lease. After approval, cleanup shows the current removal step while work is in progress. With redirected output, progress goes to stderr. Retry an interrupted purge with the same scope and profile to review the remaining targets.

After a workspace identity is attached to a different checkout, maintenance by workspace path follows the active attachment. If a profile override points to a checkout's `.loop` directory, workspace maintenance treats the profile files there as shared. Cleanup refuses recursive removal of a storage directory that contains the current checkout or another verified workspace. Status excludes that directory from its estimate and reports the reason.

| Command                                                               | Effect                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| --------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `loop status [--json]`                                                | Report the Python distribution state, native setup, storage locations, and allocated bytes for the current workspace and user storage. The workspace total overlaps the user total. Large or changing trees, unreadable workspace catalogs, and unverifiable storage paths produce a lower bound. Status identifies excluded paths such as settings aliases and stale scratch bindings. Each hard link counts toward the scan limit, and the linked file's bytes count only once. |
| `loop recover [--scope workspace\|user] [--session <id>] [--dry-run]` | Preview or approve copying eligible legacy macOS scratch into a fresh private generation. Keeps the original working files and saved conversation.                                                                                                                                                                                                                                                                                                                                |
| `loop doctor [--offline] [--fix]`                                     | Check effective configuration, saved permission policy and its registry, native sandbox readiness, and backend model discovery. Doctor also inspects a checkout policy awaiting import. `--offline` skips the provider request. `--fix` offers a reviewed Linux setup or refresh when applicable.                                                                                                                                                                                 |
| `loop install [--skip-sandbox]`                                       | Check the settings destination before offering native setup, then initialize user settings after setup succeeds. Use `--skip-sandbox` to initialize settings only, and the original package manager to install the executable itself.                                                                                                                                                                                                                                             |
| `loop clean [--scope workspace\|user] [--dry-run] [--yes]`            | Remove the selected Loop settings, policies, stored sessions, workspace registrations, and verified scratch. User scope also removes shared logs and offers to remove native setup.                                                                                                                                                                                                                                                                                               |
| `loop reset [--scope workspace\|user] [--purge] [--dry-run] [--yes]`  | Restore the selected settings and permission defaults on next launch, including clearing interrupted permission enrollments. Keeps sessions, working files, and verification tasks by default. `--purge` removes the selected stored data.                                                                                                                                                                                                                                        |
| `loop uninstall [--purge] [--dry-run] [--yes]`                        | Remove native setup and hand package removal to the original installer. Use `--purge` to remove user and workspace data as well.                                                                                                                                                                                                                                                                                                                                                  |

`--keep-sandbox` on user cleanup or uninstall retains the host sandbox and its hooks. Checked Linux removal retains the protected, inactive lock and capacity directories used by subsequent setup. Workspace cleanup removes records attributed to the workspace from the shared SQLite stores. Shared operational logs are retained until user cleanup. Reset and cleanup remove unpublished settings files left by interrupted writes in the selected scope. A purge removes verified scratch files and prunes empty generation folders and project-local `.loop` folders. User purge also removes unpublished workspace rekey copies and prunes empty Loop scratch, workspace storage, and selected default profile folders. Cleanup preserves foreign contents and custom profile directories. Scratch generations without a verifiable binding are left in place because they may belong to another storage profile. Set any `LOOP_CONFIG_HOME`, `LOOP_DATA_HOME`, and `LOOP_STATE_HOME` overrides in the shell to select a profile for maintenance.

Uninstall returns exit code 0 when the selected Loop-managed steps complete and prints the package-removal handoff. A failed operation returns 1, and a declined review returns 2. Remove the executable with the same installer and environment you used to install Loop. For example, run `pipx uninstall loop` for a pipx tool, `uv tool uninstall loop` for a uv tool, or `python -m pip uninstall loop` with the interpreter for a pip installation. On Linux, if systemd reports a stale view of Loop's boot unit, have an administrator reload the unit definitions with `sudo systemctl daemon-reload` before retrying removal or refresh.

When status finds a scratch directory with a changed identity, it reports the excluded directory and measures the verified storage. On macOS, `loop recover --dry-run` lists private external scratch candidates when the old record lacks a volume UUID, the inode matches, and the device number changed. Review the displayed paths and confirm they contain the working files you expect before approving a copy. Use `--session <id>` to select one binding or `--scope user` to review registered workspaces, including retained storage for checkouts that are unavailable.

Recovery needs enough free space for the copy. Stop other writers using the old directory before approving. Loop preserves ordinary files, their extended attributes, and the literal targets of symbolic links. Hard links, special files, and mount crossings make the affected copy fail. The new generation keeps restricted scratch-name rules. Recovery records the reviewed original for future scoped purge. The original stays at its old path until cleanup. Absolute links and paths embedded in files can still depend on the original. User-scope status reports generations without a binding in the selected profile as excluded storage. That includes unrecorded originals from earlier recoveries and scratch owned by other profiles. Unresolved bindings require their original filesystem identity for normal access or cleanup.

The backend check sends one discovery request to the configured endpoint and inspects up to 2 MiB of an uncompressed model catalog. OpenAI-compatible servers that omit model discovery can still respond to generation requests. Doctor reports that distinction and gives targeted guidance for connection, authentication, and setup failures. Startup diagnostics are enabled by default through `app.startup_diagnostics`. In an interactive terminal, startup offers checked repair when native setup is missing or needs a refresh. Declining a repair or encountering an unavailable endpoint leaves the conversation and local commands available under their existing permissions. Sandboxed commands require a qualified native sandbox.
