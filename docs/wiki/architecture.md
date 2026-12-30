# System view

[Wiki](README.md) · [User guide](../user/README.md) · [Development](development.md)

The person at the terminal directs the work. The endpoint generates text and proposes calls. Loop decides what to send, which effects may run, what to persist and how to resume. The central constraint is controllability through long work, changed files, failed operations and restarts. A useful answer must not require surrendering control of the checkout.

## Boundaries and deployment

```text
person ⇄ terminal (editor, approval, display)
             │ input admissions        ↑ acknowledged presentation
             ▼                         │
         conversation owner ⇄ session store + immutable reference bytes
             │                     │
             ▼                     └── derived model window
         agent turn ⇄ prepared model request ⇄ local or remote endpoint
             │ proposed calls
             ▼
         tool registry → effect plan → policy + live human review
             ├── files, search, clock, web and skill operations
             └── command coordinator → native supervisor → process tree
                          └── separately authorized host request

         activity and decisions → operational records
         prepared content       → sensitive traces
```

The CLI assembles a runtime per [workspace](workspace.md). Its user profile may serve multiple checkouts. Sessions and workspace policy belong to the registered workspace ID. Startup can reuse that ID for a different checkout at the same active path. See [identity limits](workspace.md#catalog-resolution). The interactive application supplies persistence, permissions, tools, instructions, command providers and the UI. A Python caller can use an isolated backend without granting tool execution. There is no requirement for a background model service managed by Loop.

The provider boundary can cross a machine or organization even for counts and naming. Ordinary file access, network transfer and process launch have different enforcement points. On Linux the installed receiver has a separate trusted runtime and lifecycle. macOS uses the platform sandbox and qualified helper facilities. [Native confinement](isolation.md) owns platform differences. The explicitly enabled host operation does not inherit sandbox protections.

## Reconstruct a request

| Step | Owner and inputs | Durable or observable output |
| --- | --- | --- |
| 1. Interpret | [Commands](commands.md) resolve the current marker and capabilities. [Conversation](conversation.md) separates ordinary text, steering, answers and shutdown. | Local result or identified admission. Keep errors from command dispatch local. Explicitly literal input can start with the same marker. |
| 2. Consume | [Sessions](sessions.md) own revision, execution and recovery. [Instructions](instructions.md) resolve references and applicable guidance at the selected scope. | User message, consumed admission, immutable references and active skill identities. |
| 3. Prepare | [Providers](providers.md) resolve target and wire. [Disclosure](privacy.md) filters input. [Context](context.md) verifies capacity. | Window, dispatch and optional compatible checkpoint, or refusal before generation. A remote count can already have received the prepared content. |
| 4. Collect | [Generation](generation.md) validates terminal events and records metrics. | Answer or proposed calls. A streamed fragment is neither completion nor permission. |
| 5. Act | [Tools](tools.md) validate, [permissions](permissions.md) decide and the effect owner rechecks. | Ordered results or explicit interruption and uncertainty. A skill activation can defer dependent actions. |
| 6. Continue | [Results](results.md) supply bounded evidence. [Sessions](sessions.md#replay-rules) settle or recover. | A new generation with a reused or rebuilt window, a completed run, or an incomplete boundary. [Reports](reports.md) reconcile receipts. |

### Units of work

The workspace identifies the checkout and its storage. A saved session carries ordered messages and events across process lifetimes. An admission tracks one accepted input through delivery and consumption. An editor draft can change without consuming an admission. [Session events](sessions.md#event-dictionary) distinguish these transitions.

A run can span execution segments. One agent turn can need several provider attempts before producing one response. A response can propose several calls. A call can involve several permission decisions, and an approved command can leave a job alive beyond its first wait. Never infer the number of effects, billable requests or settled results from the number of displayed answers. Compare [turns](generation.md#agent-runs), [usage](reports.md#usage-and-coverage) and [jobs](jobs.md#job-retention) at their own boundaries.

## Comparing implementations

Use the same starting files, saved records, effective settings, provider replies, user choices and ordering of competing events. Hold the platform and available capabilities fixed. Compare the following observations at each boundary, including the point where work refuses, stops or resumes.

| Observable | What must agree |
| --- | --- |
| Person and endpoint | Commands available, prompts and defaults, ownership of input, ordered visible output, prepared wire data, omissions and retry conditions. |
| Effects | Requested authority, decision scope and lifetime, effect count, files and bytes changed, job ownership, partial effects and cleanup. Denial can follow an already saved [approval](permissions.md#concurrent-policy-edits). |
| Recovery | Supported record shapes, revision conflicts, replayed and withheld information, uncertainty after a crash, receipts and identity relationships. Fresh identifiers can differ while retaining the same links and uniqueness. |
| Resources | Limits in their documented units, truncation and continuation, deadline behavior and bounded cleanup. Record native qualification and latency measurements separately. |

Internal module layout, helper names and choice of data structures can differ. Preserve the supported [Python interfaces](../user/extensions.md), persisted data, provider and native wire formats, security boundaries and observable ordering. For a divergence, record the required outcome and the observed result separately. Resolve product intent with the owning contract before approving a behavior change.

## Verify across boundaries

- **Control during work.** Queue an ordinary follow-up, submit a correction while an approval is pending and crash after delivery. Expect no grant, priority redelivery and one consumption. Exercise `conversation.consent` and `sessions.restart` together.
- **Freshness under concurrency.** Attach a file, change it during inference, then request replacement. Require stale-write protection independently of policy. Compare `files.edit` with `permissions.precedence`. A shell write has a different boundary.
- **Repeat safety.** Lose a stream, a command wait or a job owner at different stages. Require no call from partial arguments, one continuing job after a wait expiry and uncertainty after lost execution evidence. Compare `generation.stream`, `jobs.wait` and `sessions.effects`.
- **Confidentiality.** Review the same input at discovery, explicit read, remote count, generation, replay, traces and export. Use `privacy.visibility`, `privacy.redact` and `privacy.decision`. A successful direct user invocation is insufficient evidence of agent authority.
- **Portability and speed.** Distinguish application behavior from platform qualification, provider performance and test execution. Use [native measurement](discovery.md#implementation-and-limits), [assessment](assessment.md) and the [unit budget](../../tests/README.md#unit-performance-budget) independently.

## Investigation routes

These links identify opportunities to improve evidence or resolve an open question. They confer no product approval.

| Investigate | Decision or experiment needed |
| --- | --- |
| [Permission audit](privacy.md#implementation-and-limits) | Define the minimum decision fields to retain. Verify independent markers in allowed and denied file changes and process arguments across the audit database, exports and traces. |
| [Ignored material](privacy.md#implementation-and-limits) | Define local-use boundaries and exercise every outbound route against a recording transport. |
| [Checkout replacement](workspace.md#catalog-resolution) | Decide how startup should treat a reused path when the stored filesystem identity differs. Compare reopening, relocation and offline cleanup before changing the lookup. |
| [Interrupted migration](workspace.md#import-recovery) | Check an incomplete policy copy and an already marked checkout in a fresh profile. Determine how to recover without overwriting an independent policy or reusing retired identity data. |
| [Inconsistent receipts](sessions.md#replay-rules) | Check replay of an unpresented call with completion but no result. Decide which inconsistent timelines must be refused before retrying an external effect. |
| [Logical compatibility](sessions.md#implementation-and-limits) | Determine whether unsupported historical snapshots must open using a genuine fixture. |
| [Run controls](conversation.md#implementation-and-limits) | Resolve public command intent separately from the durable cancellation and recovery semantics. |
| [Native reliability](isolation.md#implementation-and-limits) | Verify safe recovery across installation changes, live descendants and independent native writers. |
| [Long-context recall](context.md#implementation-and-limits) | Evaluate corrected facts and pending calls across repeated rebuilds independently of prompt size and measured cache use. |
| [Latency](discovery.md#implementation-and-limits) | Establish reproducible per-attempt overhead on qualified hosts without changing protection. |
