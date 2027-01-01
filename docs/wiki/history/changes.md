# Evolution by period

**Non-normative history.** This records changes and discarded alternatives. For behavior and engineering instructions use the [current wiki](../README.md).

[Feature index](README.md) · [July](changes.md#july-2026) · [August](changes.md#august-2026) · [September](changes.md#september-2026) · [October](changes.md#october-2026) · [November](changes.md#november-2026) · [December](changes.md#december-2026) · [January](changes.md#january-2027)

## July 2026

### From a greeting to a conversation

The project began with a greeting entry point. The first client and interactive loops introduced configurable model access, accumulated exchanges and streaming. Function calls exposed a failure mode in treating visible text as the whole assistant turn. The streamed item ID could differ from the function call ID needed to return a result. Retaining reasoning and provider response items through the tool round made protocol replay a responsibility separate from display.

Current owners · [Workspace identity and startup](../workspace.md) · [Model access and wire protocols](../providers.md) · [Agent turns and response events](../generation.md)

### One definition per tool

Separate schema lists, function maps and implementations required duplicate edits and argument checks. Typed callables and a registry brought schema construction, validation and dispatch together. July moved context injection to dispatch so a tool could use the caller’s interaction. August replaced shared registration with passive declarations and registry-local overrides. Supplying definitions per request allowed agents to share transport without sharing callable authority.

Current owners · [Tool interfaces and dispatch](../tools.md) · [Commands and completion](../commands.md)

### Local effects and guidance

File and shell operations introduced effects outside the conversation. Central confirmation and a console abstraction separated human decisions from tool code. The terminal gained editable input, formatted output and orderly handling of interruption and end of input. Project instruction lookup and ignore-aware listing added local context. An early prompt for reading ignored files gave way to a default denial, then to a distinction between discovery and permission to access a known path.

Current owners · [Authorization and policy](../permissions.md) · [Files, search and mutation](../files.md) · [Instructions, mentions and skills](../instructions.md) · [Interactive control](../conversation.md) · [Command execution and lifecycle](../jobs.md)

### Retrieval versus download

A draft interpreted fetching as saving a file. The first committed web tool returned approved HTTP(S) text with a configurable user agent. The aim was to preserve the source without rewriting it. August added bounded cached reads and separate authorization of redirect targets. December introduced a distinct download operation with a new-file destination and transfer checks. An ordinary fetch could cache content without creating a user-selected file.

Current owners · [Network authority and transfer](../network.md) · [Bounded evidence and continuations](../results.md) · [Files, search and mutation](../files.md)

### Engineering conventions

Early work moved initialization documentation to class docstrings and argument details for model tools to field declarations. Mirrored unit suites exercised public behavior. Distinct coding and testing procedures kept detailed rules available without adding them to every project request. September made full coverage an executable gate for the unit suite.

Current owners · [Development](../development.md)

## August 2026

### Independent conversation services

Extracting conversation state from the interactive loop separated the backend, rendering and persistence. A memory store supported process-local sessions while SQLite enabled restart. The simple chat entry point omitted project tools and instructions. Naming and listings made conversations discoverable. Ambiguous resume-by-name gave way to stable IDs with name-assisted completion. Assigning identity before the first save allowed telemetry to correlate work. A resumed model took priority over the default.

Rewriting every snapshot during inspection was rejected. The session interpreted old formats in memory and the manager coordinated persistence. A compatibility repair restored version 8 and retained its completion events to avoid false recovery. Later, some upgrades required a [checked save on load](#snapshot-integrity-and-cache-handles). A saved permission decision could be replayed for display without granting access.

Current owners · [Sessions and recovery](../sessions.md) · [Agent turns and response events](../generation.md) · [Workspace identity and startup](../workspace.md)

### Control without accidental dispatch

A local manager let domain providers add commands without changing the loop. Unknown commands stayed local. Completion and help later shared availability checks. Explicit lists and completion took over from implicit listing on bare shortcuts. Direct tool calls expressed a user decision, so ordinary calls skipped repeat agent approval. Later execution boundaries kept their own checks. September added grouped commands alongside the shortcuts. In October the initially rejected `/export` alias returned for either the current session or a saved ID.

Current owners · [Commands and completion](../commands.md) · [Interactive control](../conversation.md) · [Authorization and policy](../permissions.md) · [Usage and exports](../reports.md)

### Instructions on demand

July’s metadata catalog already deferred skill bodies until activation. Initially, returning a body in a tool result let stale guidance persist or disappear into history. In August, resolving duplicate names by scope, acknowledging activation briefly and projecting current active bodies into the next request separated discovery from continuing guidance. Recording activation with the result closed a restart gap. By August, long attachments already had saved full snapshots with shared preview space. File mentions were resolved at submission so paste and ordinary links could work without a completion event. Unresolved ordinary links remained prose.

The agent gained a reusable identity and versioned base instructions. Separating that definition from the runner and instruction manager allowed a caller to replace the base text without taking over project discovery or execution.

Current owners · [Instructions, mentions and skills](../instructions.md) · [Agent turns and response events](../generation.md)

### Portable model behavior

A backend contract separated conversation state from individual SDK response shapes. Keeping the requested model separate from the reported version prevented an alias resolving to a version from redirecting the next request. A compatible deployment rejecting native file inputs led to text transport by default for custom URLs. Structured output required local validation even with provider schemas. Normalized failures and bounded retries made it possible to offer an explicit model replacement. A single available replacement still required a choice.

Providers could return a fenced answer or just the value of a single string field. Narrow decoding rules preserved validation for those responses. Keeping the original model schema allowed stricter provider transport without redefining local optional fields. Buffering structured attempts until validation kept a failed attempt out of the successful stream. Its token cost still counted.

Current owners · [Model access and wire protocols](../providers.md) · [Agent turns and response events](../generation.md)

### Bounded work and durable summaries

Unbounded tool rounds led to an agent turn allowance and an explicit continuation decision. Summing successive request sizes counted replayed input repeatedly. Context management switched to occupied tokens and compacted history, leaving cumulative usage as a separate question. Persistent summaries and a manual operation allowed shorter requests while preserving conversation history. A separate token budget for instructions was dropped. Asking a backend under the instruction lock added hidden work and a bytes-per-token shortcut could underestimate cost.

Local byte ceilings survived. Full-request admission later accounted for tools, history and output together. The trigger and checkpoint representation changed in December.

Current owners · [Agent turns and response events](../generation.md) · [Context admission and compaction](../context.md) · [Sessions and recovery](../sessions.md)

### Policy and direct edits

A collection of confirmation prompts became a centralized effect policy with presets. Planning a whole operation exposed prerequisites before dispatch. Typed exact grants avoided turning approval of one target into trust in the entire tool. Scoped preset replacement covered defaults and rules together while preserving unrelated limits. September added user-wide grants alongside session and workspace approvals.

Deletion gained its own permission check. Exact-match editing and bounded diffs made ambiguous replacements reviewable. Optional native search reduced scan cost. Preflight checks let the registry warn about missing acceleration or withhold an unusable tool before a model selected it.

Current owners · [Authorization and policy](../permissions.md) · [Files, search and mutation](../files.md) · [Tool interfaces and dispatch](../tools.md)

### Operational visibility

Streaming and completed text could repeat the same answer. The presenter kept reasoning and answers separate and suppressed duplicate display. A diagnostic needed to avoid private content while debugging a provider exchange required the precise prepared input. Filtering before transmission preserved that distinction. Independent error logging kept failures visible when telemetry was unavailable. Correlated activity, audit decisions and sensitive traces served different readers.

Current owners · [Disclosure and diagnostics](../privacy.md) · [Usage and exports](../reports.md) · [Agent turns and response events](../generation.md)

### From process settings to profiles

A typed project configuration and live editing replaced scattered startup settings. By late August storage and identity were workspace-scoped. A central home was proposed to keep application state separate from individual checkouts. Moving durable state would require a reliable identity across launches and moves.

Current owners · [Settings and live changes](../configuration.md) · [Workspace identity and startup](../workspace.md)

## September 2026

### Identity survives a move

Central storage moved durable state out of individual checkouts. Separate root overrides allowed both platform directories and a common home. Per-checkout identity markers were dropped. The workspace catalog became independent of telemetry. Attach, forget and rekey distinguished relocation, removing a mapping and giving a copy its own identity. The move hint did not solve reuse of an already registered path by a different checkout.

Stable references allowed retargeting a path without replacing every consumer. Changing a holder could not move an open database connection. Durable storage paths therefore stayed fixed for the lifetime of those consumers. A proposal to proxy arbitrary path methods was narrowed to explicit path operations and snapshots.

Current owners · [Workspace identity and startup](../workspace.md) · [Shared values and paths](../values.md) · [Settings and live changes](../configuration.md)

### Transactions and legacy data

Concurrent writers and execution required different protections. Revisions guarded stale saves and independent ownership serialized active work. Workspace switching rebuilt the bound services. A failed transition could restore the previous runtime without reversing a catalog change. Startup cleanup released partially built services and protected unrelated logging state.

A generalized migration registry was rejected. A completion marker let later startups skip the legacy import while retaining originals. Interrupted imports could commit some stores before others. Snapshot interpretation stayed separate from physical storage upgrades.

Current owners · [Sessions and recovery](../sessions.md) · [Workspace identity and startup](../workspace.md)

### Snapshot integrity and cache handles

Repeated file attachments could duplicate large content and later reads could drift from the version considered by the model. Immutable snapshot bytes, digest deduplication, opaque access handles and bounded previews separated identity from authority. August’s cached text cursors already avoided conflicting byte and line coordinates within a long line. Web reload retained the original URL for renewed authorization through redirects.

Version 11 had been in use. An intermediate artifact schema had not. Version 12 moved even small embedded attachments to a separate store. A clipped preview alone could no longer reconstruct the reference. Migration on load checked byte counts and the complete prefix before committing content and associations with the new snapshot. A missing original or a competing session save could prevent the upgrade without silently changing the evidence.

Current owners · [Files, search and mutation](../files.md) · [Sessions and recovery](../sessions.md) · [Bounded evidence and continuations](../results.md) · [Instructions, mentions and skills](../instructions.md) · [Network authority and transfer](../network.md)

### Explicit scope and independent recovery

An assumed global write default did not give enough control over local settings. Interactive scope selection and workspace defaults for direct manager calls diverged deliberately. A workspace reset removed the override so the user value could surface. Locks protected concurrent edits. November added recovery choices for invalid files, including temporary defaults and archived replacement. Resetting configuration could not repair a mandatory policy.

Current owners · [Settings and live changes](../configuration.md) · [Authorization and policy](../permissions.md)

### Disclosure and schema literals

Unfiltered credentials could be repeated through tool schemas, model input and remote token counts. Early caution about changing constrained values gave way to filtering descriptive fields including schema literals. Reversible handles risked expanding echoed values in the wrong field and retaining the mapping in saved state. One-way substitution replaced that approach. Narrower recognition preserved ordinary prose but could miss credentials.

An auxiliary operation could displace the request under inspection, so the mutable last-request view was dropped. Provider retention became a separate choice because compatible endpoints differed in their support for `store=false`. Requesting no storage still transmitted the input and left the disclosure of ignored files unresolved.

Current owners · [Disclosure and diagnostics](../privacy.md) · [Model access and wire protocols](../providers.md)

### Inferred skills and mandatory context

Treating a skill reference as automatic activation proved ambiguous for comparisons and negations. A dedicated activation tool reduced friction while a prioritized catalog supported inference. Activation became an authorized session change. Mandatory instructions that could not fit produced a failure instead of silent truncation. Captured text and workspace-relative provenance preserved what a request used across edits and moves.

Current owners · [Instructions, mentions and skills](../instructions.md) · [Tool interfaces and dispatch](../tools.md)

### Slow generation and model limits

Long productive local responses made blanket wall-clock and character ceilings unsuitable. Transport inactivity, optional total limits and repetition policy became independent. A proposal for separately timed semantic events did not establish a general generation timeout. Stream completion also needed positive evidence. An exhausted stream could have lost its final event. Preserving separate summary, reasoning and continuation data let a later request replay more than the displayed answer.

Current owners · [Model access and wire protocols](../providers.md) · [Agent turns and response events](../generation.md)

### Native confinement direction

A managed container prototype ran commands through a virtual machine on macOS. An on-demand build was proposed to avoid distributing a matrix of images. Startup cost, incompatible project binaries and divergent Git behavior remained. Native confinement replaced the prototype so commands could use the checkout’s actual tools. Publishing a private copy overwrote an intervening user edit. Live checkout writes removed that publication step while leaving a concurrent-writer risk.

September brought macOS enforcement and shell inspection. Early Linux namespace restrictions prevented setup on some hosts. An additive Landlock grant on a writable parent could not subtract protected nested files.

Current owners · [Native confinement](../isolation.md) · [Command scope and host access](../scope.md) · [Launchers and filesystem admission](../discovery.md)

### Testing the actual boundary

Mocked policy tests could not establish native enforcement. Portable unit tests and native integration probes were separated. Platform prerequisites and negative controls made the difference between unavailable and passing visible. Later launcher isolation kept caches and generated files out of the checkout.

Current owners · [Development](../development.md) · [Native confinement](../isolation.md)

## October 2026

### Linux admission and retirement

Broad writable trees could expose protected descendants. A qualified Linux receiver, protected setup and separate lifecycle enabled selective access. Later attempts to use a single mount-based profile missed private names created after launch. Remapping every workspace to one stable path also broke absolute links back to the checkout. Per-request profiles preserved path-aware rules. Point-in-time process lists missed forks. Protected groups instead tracked admitted work across descendant creation.

Independent profile users outside that authority still limited retirement. Retained policy complexity could be bounded without kernel tracing for exact memory accounting. A teardown journal and code archive were dropped in favor of checked retries. Routine status became short with an explicit detailed inventory. Reinstallation was intended to tolerate incomplete removal of owned state. Failed removal still stops reinstall. Unproven ownership and live descendants remained reasons to refuse cleanup.

Current owners · [Native confinement](../isolation.md) · [Installation and recovery](../maintenance.md)

### Independent review of commands

A known-command allowlist could miss effects inside a launcher or arguments and was withdrawn. Prepared scope and policy became decisive. Generic discovery later gained bounded recognition of common launch patterns where indirect tools needed extra access. Ordinary failures could follow partial effects, so a nonzero exit could not justify automatic replay on the host.

Current owners · [Command scope and host access](../scope.md) · [Authorization and policy](../permissions.md) · [Launchers and filesystem admission](../discovery.md)

### Observed content before editing

An approval-time digest missed edits made while the model was still generating. A digest alone could also authorize replacing unseen content or changing unseen occurrences. The decision kept visible anchors and full-coverage checks where needed. Trusted evidence of absence delivered to a later generation allowed intentional recreation without a redundant read.

Current owners · [Files, search and mutation](../files.md)

### Responsive control and ownership

Input during generation exposed competing reads, blocked prompts and cancellation races. A plan to queue unavailable commands gave way to capability-based dispatch and local rejection. Busy completion kept safe command suggestions. A serialized conversation owner, UI mailbox and separate reply channels replaced competing terminal reads. Queuing and steering separated later work from immediate corrections. Core sync and async paths kept equivalent outcomes while callbacks could implement one mode.

An inline imitation of blocking questions hid choices and lost completion. Reusing the console prompt immediately fixed the interaction for both turn limits and command prompts. For that rollout, class-owned copying with explicit overrides was preferred to shallow copies followed by private repairs or callable rebinding. It kept mutable state separate and avoided closing a borrowed service.

Current owners · [Interactive control](../conversation.md) · [Commands and completion](../commands.md) · [Agent turns and response events](../generation.md)

### Cancellation and cold recovery

Pause parked the live owner. Stop settled it for later recovery. New input could resume either. The requested removal of `/interrupt` in favor of `/stop` did not survive in the registered command set. Keeping the owner during pause also left idle-only commands such as export unavailable despite a request for full access. Later recovery of cancelled work settled neither question.

Cancellation could arrive while an extension awaited another task. October separated borrowed and owned work. A later requirement for an explicitly declared final result avoided treating an intermediate completion as a settled tool effect.

Current owners · [Interactive control](../conversation.md) · [Sessions and recovery](../sessions.md) · [Tool interfaces and dispatch](../tools.md)

### Rewind and version boundaries

October added ordered exports and durable input admissions. Version 15 recorded recall and editing of queued messages. The version 16 reader for state-driven controls excluded 15. Distribution and the reason for that exclusion remain unknown. Rewinding an input that had already started arrived [in November](#recover-every-incomplete-turn).

Current owners · [Sessions and recovery](../sessions.md) · [Usage and exports](../reports.md) · [Interactive control](../conversation.md)

### Working files across runs

Per-attempt temporary state was insufficient for follow-up tools and resumed work. Fresh storage on restart would lose useful files. Live checkpoint copies could include inconsistent bytes because detached writers survived completion and memory-mapped edits escaped simple metadata checks. Reopening session-owned directories with generation identity retained ordinary files across turns. Logical paths reduced incidental location disclosure. Preserving tool output meant that arbitrary command text could still reveal physical paths.

Current owners · [Command execution and lifecycle](../jobs.md) · [Native confinement](../isolation.md) · [Workspace identity and startup](../workspace.md) · [Sessions and recovery](../sessions.md)

## November 2026

### Deployment and administration

Mandatory administrator restrictions gained independent protected expectations so losing the policy could not silently disable enforcement. Unattended ordinary use favored a shared Linux installation over repeated setup. One installation could still serve multiple request-specific profiles. A verified managed helper replaced the expectation that every administrator could supply a suitable distribution build. Installing, replacing and removing protected components remained distinct human operations.

After a reboot, recreated service units could have different inode identities. A protected boot record bound them to the original generation, exact bytes and current boot. The installed receiver could also outlive a client update. Declared feature versions distinguished a receiver that recognized a request field from one capable of enforcing its meaning.

The Linux mount plan kept separate descriptors for repeated sources. A successful reuse probe could not establish source identity, so dense plans could fail before entry. Removing unused shell alias substitution left path bindings, executable aliases and the separate search execution source intact.

Current owners · [Native confinement](../isolation.md) · [Authorization and policy](../permissions.md) · [Installation and recovery](../maintenance.md)

### Command authority and service choices

A proposal for prompt-free routine work did not eliminate supervised approval of read-only commands. Reviewing one prepared scope was preferred to constructing arbitrary extra rights at a prompt. Broader macOS account lookup and same-user semaphore access carried host exposure, so they became separate default-off choices. Raw shared temporary storage and unrestricted host fallback were rejected.

Older policies recorded read roots without explaining whether a user had selected a hard limit. Recognizing unchanged defaults restored ordinary scoped review. Preserving the source of customized limits allowed a trusted migration choice without silently widening saved access. Accepting that change left the particular operation undecided.

An attempt to remove unrestricted host execution was reversed. A single trusted setting restored explicit host requests and defaulted to off. Older policy values could not switch it on. A proposal for one-time consent only gave way to optional remembered exact grants. A matching sandbox approval still conveyed no host authority.

Renaming the application settings group exposed a trust problem. A child process could inherit settings supplied by an agent. The proposal to enable YOLO through an environment variable was withdrawn. Generic environment names could also collide with unrelated applications. The unsupervised preset changed policy defaults. YOLO separately answered eligible prompts without saving grants. Neither enabled the host boundary.

Current owners · [Authorization and policy](../permissions.md) · [Command scope and host access](../scope.md) · [Native confinement](../isolation.md) · [Settings and live changes](../configuration.md)

### Wait without replay

Long commands and incomplete output made repeating a timed-out request unsafe. Supervised jobs separated initial wait, poll wait and execution lifetime without a separate background mode. Polling, terminal control and per-stream reads continued the same owned job. Loss reporting distinguished missing bytes from content still available on another page. Session files could survive restart while a live job handle could not.

A shell status could hide an earlier pipeline failure. A nearby sandbox denial could be incidental. Reporting status, observations and cleanup separately preserved that uncertainty. Saved verification commands kept narrower declared scopes even when ordinary checkout write preferences changed.

Current owners · [Command execution and lifecycle](../jobs.md) · [Bounded evidence and continuations](../results.md) · [Command scope and host access](../scope.md)

### Recover every incomplete turn

Treating cancellation as final lost useful work. Recovery was widened to cancelled and failed sessions, including earlier indistinguishable stops. Completed tool effects stayed settled. Unknown effects required a decision. Viewing a conversation ceased changing its activity date.

Editing a queued input could race its delivery. Recall withdrew the message immediately when still waiting. Opening an edit left work intact until submission. Once the target had started, a rewind removed the selected turn and its dependent history, closed consumed admissions and preserved unrelated waiting work. Rewriting the conversation could not undo external effects.

Current owners · [Sessions and recovery](../sessions.md) · [Interactive control](../conversation.md) · [Tool interfaces and dispatch](../tools.md)

### Prefix stability and context

Changing leading instructions on every turn disrupted replay. A stable baseline and positioned revisions separated effective settings from window-bound settings. Provider counts and request-aware budgets displaced reliance on a transcript total. Rebuilding could drop older turns from the request while keeping them in the transcript.

Automatic environment disclosure became configurable by scope. Moving the date to a supported request suffix avoided invalidating a saved prefix at midnight. The clock tool replaced a formatted string with structured local and UTC values, offset and weekday. Ambiguous timezone abbreviations were rejected. A caller could still request the time when automatic disclosure was off.

Current owners · [Context admission and compaction](../context.md) · [Instructions, mentions and skills](../instructions.md) · [Settings and live changes](../configuration.md) · [Tool interfaces and dispatch](../tools.md)

### Receipts and interactive history

Per-request metrics made interrupted work attributable. Restoring saved user input improved editor navigation without persisting command history or masked answers. Narrow terminals needed clipped labels and full selectable values. Marker customization required submission, dispatch and completion to agree.

A tool result alone could not explain a user decision. Recording the question, selected nonsecret option and outcome supported reconstruction without retaining a full list of alternatives or arbitrary answers.

Current owners · [Usage and exports](../reports.md) · [Interactive control](../conversation.md) · [Commands and completion](../commands.md)

## December 2026

### Launch cost and changing checkouts

Repeated full-tree scans and hardlink verification increased latency. Reusing verified subtrees, rechecking changed names and peers, and binding recipe discovery to the selected launcher addressed repeated work. Replacing hardlinks to meet timing was rejected. The earlier prototype had a percentile target for warmed runs. The later goal covered every measured native attempt, including churn and fallback. Meeting it on both platforms remains unverified.

Generated directories could contain files resembling nested skills. A broad ignore exception would have weakened discovery and protection. Link and mount experiments interfered with directory removal. A whole-checkout overlay obscured live changes. Qualified Linux instead isolated eligible generated directories before publication, preserving other live writes. macOS used scoped cleanup.

Keeping ordinary backing files preserved shared mappings and lock ownership. Published trees also needed protection from writers that had opened the workspace earlier. A common inventory and writer checks addressed that race. Exclusive per-root publication preserved competitors but introduced the possibility of a partial result across roots.

Current owners · [Launchers and filesystem admission](../discovery.md) · [Command scope and host access](../scope.md) · [Native confinement](../isolation.md)

### Private connectivity and downloads

Staging dependencies individually impeded ordinary project tools. Mediated HTTP, live origin review and platform-specific trust handling let a waiting process continue. Private synchronization, host publication and broad access remained distinct because they expose different services. Existing broad grants could not silently acquire the expanded authority. A reviewed connection did not authorize replaying an installation.

Current owners · [Network authority and transfer](../network.md) · [Native confinement](../isolation.md) · [Authorization and policy](../permissions.md)

### Following guidance across files

Links in project instructions and skills could identify a single heading. A shared section parser let mentions and authorized reads select that section and its children. The source file anchored relative links even when the working directory changed. Preserving literal filenames containing `#` avoided redirecting an existing target to a different file.

Tool-specific instructions moved to the offered definitions so general policy could apply across catalogs. The agent was encouraged to propose independent calls together. Execution stayed ordered. A valid request to activate a new skill deferred other effects in that batch so the next reply could use the guidance. A refusal did not release the deferred calls.

Current owners · [Instructions, mentions and skills](../instructions.md) · [Files, search and mutation](../files.md) · [Tool interfaces and dispatch](../tools.md) · [Agent turns and response events](../generation.md)

### Read and write evidence

Search fallback risked repeating completed work and changing match semantics. Reuse was limited to compatible batches, with one dialect, ordering and byte budget. Bounded previews evolved from a leading slice to both edges and authorized retained search. A query could search a pair of captured streams even after activating a skill. Appending new evidence kept earlier request bytes stable. Fixed diagnosis patterns and hardcoded search queries were rejected in favor of evidence available to arbitrary projects.

Current owners · [Files, search and mutation](../files.md) · [Bounded evidence and continuations](../results.md) · [Context admission and compaction](../context.md)

### Direct command output and model access

The proposed `/local` command would have given users a second way to run commands whose immediate results already stayed in the terminal. The shared job listing could still reveal handles for later reads. Separating user jobs and their retained output from agent access addressed that problem without a new command. This left a distinct issue when the agent itself obtained ignored file content through an authorized tool.

Current owners · [Commands and completion](../commands.md) · [Command execution and lifecycle](../jobs.md) · [Disclosure and diagnostics](../privacy.md)

### One backend and measured capacity

Deployments supported different protocols, counting surfaces and model controls. A single backend negotiated Responses or Chat Completions and used the smaller applicable context ceiling. A fixed list of reasoning levels could offer choices the selected model never supported. Discovery tied choices to the model. Strict sampling could preserve a temperature error. Reasoning fallback warned and kept the configured preference for later requests.

Saving effort with the model allowed a resumed session to retain its choice when the workspace default changed. Model switches could carry over a supported level. Reports distinguished the configured and submitted values so a fallback was visible after the fact.

Current owners · [Model access and wire protocols](../providers.md) · [Context admission and compaction](../context.md) · [Sessions and recovery](../sessions.md) · [Settings and live changes](../configuration.md) · [Usage and exports](../reports.md)

### Fit before sending

A fixed percentage of last usage could miss oversized requests. A fixed large reserve could trigger unnecessary compaction. Scheduling moved to prepared generation and summary budgets. Append sought eligible prefix reuse while prepend used a standalone summary. Keyed checkpoint records replaced an ambiguous array proposal. Switching or reopening left the checkpoint in place until request admission. A smaller window could require rolling summaries of completed rounds. An indivisible active round could still prevent progress, and a summary could omit a correction.

Current owners · [Context admission and compaction](../context.md) · [Sessions and recovery](../sessions.md)

### Operational maintenance

Startup diagnostics exposed provider, sandbox and policy failures before a long task. Ordinary model selection deferred discovery until needed so a failed lookup need not prevent local work. Stale scratch identities after reboot and interrupted cleanup required inspection, progress and an approved copy-based recovery path. CLI commands and the interactive application group shared maintenance planning. A shorter recover command replaced a scratch-specific name. Reset preserved sessions by default. Package removal remained with the original installer.

Current owners · [Installation and recovery](../maintenance.md) · [Workspace identity and startup](../workspace.md) · [Model access and wire protocols](../providers.md)

### Evidence based assessment

One frozen diagnostic matrix was replaced by editable provider-neutral cases, repeated isolated trials, weighted scoring and separate critical outcomes. Aggregate task metrics distinguished thinking from other output. Common prompt bytes and provider cache observations answered different questions. A working-directory Markdown report replaced private default JSON output, while detailed JSON remained selectable.

Current owners · [Model assessment](../assessment.md) · [Usage and exports](../reports.md) · [Disclosure and diagnostics](../privacy.md)

### Timing and titles

One throughput value mixed startup and generation costs. First arrival, prefill estimates, decode and end-to-end output became separate measures. Session and workspace totals combined receipts with usable older records while avoiding overlap. Mirroring receipts to audit preserved a separate accounting trail. Time spent waiting for a user could explain long elapsed times without increasing active work.

Local naming had been retained as an option alongside model-assisted titles. Scoped observers of durable responses replaced a single naming callback that another consumer could overwrite. Replaying full history for title reuse would add tokens and tool context. An isolated request kept both ends of long messages and limited automatic title generation while preserving the usual retry policy for an explicit rename.

Current owners · [Usage and exports](../reports.md) · [Sessions and recovery](../sessions.md)

### Interaction at the point of action

Verbose start and finish messages included calls still awaiting consent. Live indicators moved to actual execution with lasting duration and failure output. Compact choices gained shorter labels before shortcut fallback. A correction at a permission prompt became literal steering input without granting consent. Shared destination review replaced binary overwrite prompts across user reports.

A saved edit could appear to do nothing under a session override. Interactive edits began reconciling masked values immediately, and reload cleared temporary overrides. This changed the effective settings without rewriting fields pinned to an existing model window.

Tying activity to coroutine creation could show work that never entered the callable. Checking at task entry and using the editor’s own terminal capabilities covered failed starts and redirected output. Finishing a request before persistence also made a later save failure distinguishable from a failed model call. Relaying only selected command events avoided duplicating the host boundary’s durable outcome.

Current owners · [Interactive control](../conversation.md) · [Settings and live changes](../configuration.md) · [Usage and exports](../reports.md) · [Disclosure and diagnostics](../privacy.md)

### Runtime and development boundaries

Python 3.14 replaced the earlier 3.12 application floor and became common to setup and the retained runtime. Dependency-only testing and an isolated launcher protected prepared environments. Controlled scheduling and parallel checks addressed suite cost. A hosted merge workflow was declined at the pre-release stage. Verification stayed with the local and native targets. The engineering knowledge model then moved from mixed guides and a central decision list to scoped contracts with separate user tasks and history.

Current owners · [Development](../development.md) · [Native confinement](../isolation.md)

### Linux search in private workers

The benchmark gave its worker a private temporary root. Linux search relied on the client and installed receiver sharing a default root, so the receiver rejected valid search copies even after the sandbox probe passed. Search adopted the probe’s explicit directory binding. This preserved worker isolation, receiver checks and the rule against retrying a search with uncertain authority.

Current owners · [Files, search and mutation](../files.md) · [Native confinement](../isolation.md) · [Model assessment](../assessment.md)

### Stable instruction labels across trials

Each assessment copied its fixture to a random directory. Hashing the copy’s absolute path changed the model’s instruction label on every repeat. Even with identical guidance, that change could affect whether the model proposed a tool. The worker adopted the fixture’s corpus-relative path for labels while retaining private copies, ordinary instruction discovery and the same grading rules.

Current owners · [Model assessment](../assessment.md) · [Instructions, mentions and skills](../instructions.md)

### Repeatable assessment inputs

Stable instruction labels left a second source of variation. Replaying a recorded command or attaching an identical snapshot still changed opaque identifiers and continuation cursors. The assessment began giving the model stable references with a fresh mapping to each trial's actual targets. This retained independent storage, policy checks and original receipts. A split preview could generate a new cursor after projection. Job listings and two-stream poll offers also carried references outside the single-cursor fields. Binding these at presentation and dispatch preserved the original byte boundaries without sharing a cache across trials. Automatic context also stopped disclosing disposable paths and adopted a common start instant so a calendar boundary could not change a repeat. Provider replies and explicit observations remained live.

Current owners · [Model assessment](../assessment.md) · [Bounded evidence and continuations](../results.md) · [Configuration](../configuration.md)

### Silent secret entry

The terminal editor’s limited display mode wrote inserted characters directly even when password masking was requested and terminal echo was disabled. Checking the masking flag missed that path. Secret prompts moved to an isolated editor with no display output, while the console retained the question and scope choices. This removed length feedback on full terminals and kept one privacy rule for all terminal types. Regression checks compare the rendered transcript on submission and cancellation.

Current owners · [Interactive control](../conversation.md) · [Settings and live changes](../configuration.md) · [Disclosure and diagnostics](../privacy.md)

### Observed models in benchmark reports

The benchmark initially labelled progress and exports using a saved model ID that could differ from the current deployment. Startup adopted the provider catalog for implicit choices and uses the sole advertised model when an implicit preference is stale. An explicit ID is announced immediately and sent to the worker as supplied. The score and filename use identities from committed benchmark responses. Mixed results receive a shared label and results without a verified provider ID identify the model as unreported.

Current owners · [Model assessment](../assessment.md)

### Small context window advisory

The model selector already resolved deployment capacity for budgeting. Small windows now get a human-facing advisory when selected or first resolved. Capacity learned from a completed reply uses the same notice. Reusing the existing metadata keeps the warning independent of provider operations and request budgeting.

Current owners · [Model access and wire protocols](../providers.md)

### Readable report quantities

Elapsed time, storage and token measurements were formatted separately in each report. A shared formatter introduced decimal scaling and time units at presentation, kept exact measurements in structured records, and carried rounding across unit boundaries. Incomplete storage totals gained a partial marker so rounding a displayed measurement cannot imply a guaranteed lower bound.

Current owners · [Usage and exports](../reports.md) · [Installation and recovery](../maintenance.md) · [Model assessment](../assessment.md)

### Less work in isolated unit runs

The macOS account temporary path repeated long ancestor walks for disposable files. Full unit runs gained a shorter private root for the system default. The launcher checks the short parent for extended access lists before creating scratch. Explicit path selections and per-case guards kept their authority. Linux generation inventory validation began collecting each expected parent once before verifying the same live tree.

Current owners · [Development](../development.md) · [Native confinement](../isolation.md)

### Host review for integration checks

Integration fixtures on macOS and Linux needed system temporary directories even without native opt-in. macOS native qualification also needed its own sandbox and disposable volume. The launcher checks the temporary-directory prerequisite once before starting pytest. The first workflow used a separate host tool and a trusted opt-in. Direct calls share the agent's host policy precheck, and the macOS backend explains an OS refusal to initialize Seatbelt.

Ordinary project checks began using the sandbox command path. A foreground failure with corroborating evidence could ask for fresh host consent within the same invocation. The host offer preserves user and administrator policy, and the initial waiter owns the review. The opt-in still controls the model-visible direct-host tool. An unconditional retry would make incidental failures eligible and repeat effects without a separate human decision.

Current owners · [Command scope and host access](../scope.md) · [Command execution and lifecycle](../jobs.md) · [Commands and completion](../commands.md) · [Native confinement](../isolation.md) · [Development](../development.md)

### Foreground review after job handoff

The initial wait can expire before an eligible denial arrives. The owning foreground poll now claims the same offer using its own interaction. The offer retains no expired input authority, and observing a completed attempt does not authorize a retry. The Linux integration launcher also checks the root descriptor needed by its host mount-inventory fixture before starting the suite.

Current owners · [Command execution and lifecycle](../jobs.md) · [Command scope and host access](../scope.md) · [Development](../development.md)

### Volatile Linux command runtime

The host unit launcher could place disposable databases on a private RAM-backed runtime directory. The Linux sandbox kept them on persistent session scratch, where SQLite commits waited on disk. A bounded private tmpfs supplies an attempt-local runtime directory. Full unit runs also avoid repeating the per-worker scratch ancestry beneath the launcher root.

Current owners · [Native confinement](../isolation.md) · [Development](../development.md)

### Host review in YOLO

The harness used to suppress an eligible host offer when YOLO was active. It now presents the offer at the owning foreground call or poll. Each launch requires a fresh human decision bound to the reviewed command and directory.

Current owners · [Command scope and host access](../scope.md) · [Command execution and lifecycle](../jobs.md) · [Settings and live changes](../configuration.md)

### Native cleanup after a missed acknowledgement

A Linux client used to close its socket on a missed mediated heartbeat acknowledgement, discarding cleanup evidence the receiver could still supply. The client now stops renewal, sends the existing cancellation frame, and reads the original socket within the cleanup budget. The receiver still enforces its own lease deadline.

Current owners · [Native confinement](../isolation.md)

### macOS test output path checks

The output guard walked the same temporary directory ancestors for each mutation. On macOS, one kernel lookup can confirm an exact parent path. The guard checks a followed leaf separately and resolves aliases through the usual canonicalization path.

Current owners · [Development](../development.md)

### Trusted opt-in for automatic host fallback

YOLO kept the one-time host prompt for eligible sandbox failures. A separate trusted setting now lets the foreground job owner settle an eligible fallback automatically while YOLO is active. The setting starts off, and policy and job ownership still govern each retry.

Current owners · [Command scope and host access](../scope.md) · [Command execution and lifecycle](../jobs.md) · [Settings and live changes](../configuration.md)

### Independent harness fallback switch

Ordinary command failures used to suggest a separate host request when that tool was available. Loop now keeps the retry decision with the harness and returns sandbox evidence when a fallback cannot proceed. The trusted fallback switch starts on and can disable this path independently of the explicit host tool.

Current owners · [Command scope and host access](../scope.md) · [Command execution and lifecycle](../jobs.md) · [Settings and live changes](../configuration.md)

### Linux denial timestamps

The Linux client compared the kernel log's source timestamp with the command's monotonic clock. Different clock offsets could hide a fresh denial or admit a stale record received after command start. The client now checks the kernel audit event and journal receipt against their respective clocks before associating the denial with the live receiver.

Current owner · [Command execution and lifecycle](../jobs.md)

### Linux audit journal delivery

The kernel's rate-limited log can omit AppArmor denials that still reach the audit multicast stream. Loop reads both transports when the host journal provides them. Duplicate records and activity from other attempts no longer displace the bound attempt's distinct observations.

Current owner · [Command execution and lifecycle](../jobs.md)

### Attempt-local Linux kernel audit

The host journal can miss AppArmor denials when the audit socket is inactive and printk suppresses records. The installed Loop dispatcher now binds a per-attempt multicast subscriber, which sends only that receiver's bounded path denial candidates after discarding its privileges. It preserves journal observation for receivers without this evidence and uses the existing host approval gate.

The dispatcher revokes audit-read authority before it starts any children. The subscriber stays open after local queue loss so later denials can still be collected. An unavailable mailbox or a compatible receiver replacement leaves ordinary execution available and journal evidence is still checked independently.

Current owners · [Native confinement](../isolation.md#linux-attempt-audit) · [Command execution and lifecycle](../jobs.md)

## January 2027

### Compaction completion timing

Loop reported rebuilt context size for each completed checkpoint and compaction time as a stage within an agent run. Timing each rebuild where it commits gives manual and automatic compaction the same elapsed-time report. The completion activity also carries the measured duration.

Current owner · [Context admission and compaction](../context.md)
