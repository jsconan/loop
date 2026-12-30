# Loop engineering wiki

Loop is an experimental conversation application for learning how people can direct models and local tools over sustained work. The CLI is the product. A user can choose an endpoint, inspect proposed effects, redirect work and resume a saved session. The [user guide](../user/README.md) covers operation and supported Python entry points.

Start at the closest capability below. Read its contract, acceptance cases and limits, then follow only the relevant headings and neighbors. Use the [system view](architecture.md) for cross-domain changes and [development workflow](development.md) for checks.

## Reading a contract

The filename is the stable capability ID. A scenario such as `sessions.effects` belongs to `sessions.md`. Use the heading fragment for a specific feature. Keep IDs stable across edits. A link from another page delegates that question to the owner.

**Contract** describes the required behavior and reasons. The detailed sections specify formats, algorithms and edge cases. **Implementation and limits** distinguishes mechanisms, supported compatibility and known disagreements. When rebuilding the current revision, predict the observed outcome even where a requirement remains unmet. Keep such a failure visible and seek a decision before changing behavior. Only explicitly supported legacy inputs carry a compatibility guarantee.

**Acceptance** connects each scenario to its enforcement and checks. The first check’s link title names a representative test. Read the observation together with the owner's limits. A regression described in a case remains a gap. A passing example may exercise only part of the observation or require a qualified deployment. See [what to compare](architecture.md#comparing-implementations) for independent reconstruction.

To trace a change backwards, search these pages for the repository-relative module path. Only representative test functions are named. For example, `tests/unit/session/test_session_manager.py` leads to recovery, title generation and other affected scenarios. Start with the matching row, then check callers and shared effects. [Editing rules](development.md#editing-rules) describe what the index covers.

For an offline reconstruction, take the user guide and current wiki together, including the [ordered tool definitions](tool-definitions.json). Include the [default policy template](../../src/loop/agent/instructions.md) as Markdown data for [exact prompt rendering](generation.md#agent-instructions). To repeat the bundled assessment, include the [workload directory](../../src/loop/benchmark/assets/README.md) with its manifest and fixtures intact. Treat both as product inputs. Source and test links support verification in a checkout. The history is optional.

## Capabilities

### Application and storage

- [Workspace identity and startup](workspace.md) — Boot, [catalog and location reuse](workspace.md#catalog-resolution), [moves](workspace.md#location-controls), [imports](workspace.md#rekey-and-legacy-import) and [retry](workspace.md#import-recovery).
- [Settings and live changes](configuration.md) — [TOML defaults](configuration.md#see-all-settings), [environment overrides](configuration.md#environment-variables), trust, masking, [reload](configuration.md#edit-settings-while-loop-is-running) and reset.
- [Installation and recovery](maintenance.md) — Diagnosis, [clean](maintenance.md#offline-actions), reset, uninstall and [scratch salvage](maintenance.md#recover-retained-scratch).
- [Shared values and paths](values.md) — Atomic replacements, snapshots and [public path operations](values.md#example).

### Human interaction

- [Commands and completion](commands.md) — [Names, arguments and availability](commands.md#interactive-registry), [parsing](commands.md#registration-and-arguments), [suggestions](commands.md#suggestions) and [direct calls](commands.md#direct-tools).
- [Interactive control](conversation.md) — Queue, [steer](conversation.md#permission-prompts-and-redirection), [edit](conversation.md#atomic-rewind), recall, [progress](conversation.md#live-activity), [pause](conversation.md#pause-and-interruption), stop and shutdown.
- [Sessions and recovery](sessions.md) — [Snapshot](sessions.md#snapshot-example), [versions](sessions.md#compatibility-rules), [admissions](sessions.md#event-dictionary), [timeline](sessions.md#timeline-validation), [titles](sessions.md#titles-and-workspace-binding), rewind and [interrupted calls](sessions.md#replay-rules).
- [Instructions, mentions and skills](instructions.md) — Project scope, [runtime text](instructions.md#runtime-block), [attached files](instructions.md#file-mentions), [links](instructions.md#project-instructions), catalog, [activation](instructions.md#activation-and-dependent-calls), [restoration](instructions.md#restoring-activations) and [resources](instructions.md#authoring-skills-and-loading-resources).

### Model execution

- [Agent turns and response events](generation.md) — Turn budget, [response collection](generation.md#input-presentation-and-response-collection), [event fields](generation.md#normalized-events), tool batches and cancellation.
- [Model access and wire protocols](providers.md) — Discovery, [selection](providers.md#model-and-effort-commands), sampling, [retention](providers.md#openai-compatible-endpoints), [fallback](providers.md#route-selection), [tool replay](providers.md#tool-exchanges-across-protocols), [streams](providers.md#receiving-a-generation), [structured replies](providers.md#structured-output-and-correction) and [retries](providers.md#hyperparameters-and-retries).
- [Context admission and compaction](context.md) — [Stable prefixes](context.md#model-request-history), [limits](context.md#sizing-and-retention), [checkpoint coverage](context.md#checkpoint-coverage-and-replay), [example](context.md#checkpoint-example), append and prepend.
- [Disclosure and diagnostics](privacy.md) — [Credentials](privacy.md#recognition-rules), trace boundaries, [audit](privacy.md#activities-and-audit), logging and model input.

### Tools and effects

- [Tool interfaces and dispatch](tools.md) — [Catalog](tools.md#built-in-interface), [model definitions](tools.md#model-definitions), [preflight](tools.md#preflight-and-planning), validation, [admission](tools.md#before-callable-entry), ownership, [cancellation](tools.md#extension-cancellation) and time.
- [Authorization and policy](permissions.md) — Effect decisions, precedence, [durable policies](permissions.md#policy-shape), [limits](permissions.md#boundaries), presets and [revocation](permissions.md#review-and-revoke-approvals).
- [Files, search and mutation](files.md) — Snapshot visibility, stale writes, [exact edits](files.md#diff-and-fallback-rules), delete and [search](files.md#search-files).
- [Bounded evidence and continuations](results.md) — [Previews](results.md#read-bounded-text), cursors, retained search, [cache lifetime](results.md#reload-and-evidence-selection) and stream loss.

### Command environment

- [Command scope and host access](scope.md) — Scratch, [write sets](scope.md#root-and-file-arguments), review, [Git metadata](scope.md#git-and-side-effects), [host grants](scope.md#direct-host-authorization) and revocation.
- [Command execution and lifecycle](jobs.md) — Sandbox dispatch, [terminals](jobs.md#interactive-terminals), wait limits, [jobs](jobs.md#job-retention), diagnostics and [saved checks](jobs.md#saved-verification-tasks).
- [Launchers and filesystem admission](discovery.md) — Executable discovery, [recipes](discovery.md#make-and-child-commands), aliases, [hardlinks](discovery.md#hardlinks-and-concurrent-changes) and preparation cost.
- [Native confinement](isolation.md) — Platform selection, [Linux installation](isolation.md#manage-the-linux-sandbox), [installation records](isolation.md#installation-records), [receiver protocol](isolation.md#installed-receiver-protocol), [generated directories](isolation.md#linux-workspace-view), [admission cases](isolation.md#admission-and-framing), [installation cases](isolation.md#installation-and-lifetime), [filesystem cases](isolation.md#native-files-and-services), [macOS restrictions](isolation.md#macos-shell-and-account-limits), scratch and [IPC](isolation.md#attempt-local-synchronization).
- [Network authority and transfer](network.md) — Local transport, [ingress](network.md#host-loopback-service-publication), egress, [live origin review](network.md#live-review-races) and [web downloads](network.md#web-text-and-downloads).

### Measurement and output

- [Usage and exports](reports.md) — Accounting, [request timing](reports.md#timing), [archive contents](reports.md#zip-layout), [log and audit filters](reports.md#operational-exports) and destination collisions.
- [Model assessment](assessment.md) — Workload isolation, pass criteria, [scoring](assessment.md#trial-acceptance), [request comparison](assessment.md#comparing-requests), [evidence](assessment.md#evidence-format) and reports.

## Change and investigate

Use the [maintenance rules](development.md#maintaining-contracts) for any contract impact. [Open questions](architecture.md#investigation-routes) lead to the relevant owners. [Evolution and decisions](history/README.md) are non-normative background only. No history is required for ordinary work.
