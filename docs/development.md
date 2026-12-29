# Development

Use Python 3.14 or later to develop Loop and run its tests. Install the locked dependencies in a [dependency-only test environment](../tests/README.md#running-tests).

```bash
uv sync --locked --no-install-project
```

Run the test suites:

```bash
make test
make test-integration
make test-native
```

`make test` runs architecture checks and the portable unit suite. `make test-unit` runs the unit suite on its own. Both require 100% unit statement and branch coverage. Ordinary integration skips cases when their platform or optional prerequisites are unavailable. `make test-native` requires the selected native workflows to run and pass on a prepared host. `make test-all` runs the strict portable checks and ordinary integration. Use the isolated launcher for focused runs and pass pytest options as command-line arguments. See [test organization, execution and isolation](../tests/README.md#running-tests).

## Assess a model

Run the opt-in evidence assessment on a host with a working native command backend. It exercises Loop outside the test suites using editable project snapshots, prompts, and transcripts in the [benchmark assets](../src/loop/benchmark/assets/README.md). See [running the model benchmark](using-loop.md#model-benchmark) for both entry points.

```sh
uv run loop benchmark --repeats 1 --format json --output /tmp/loop-model-assessment.json
```

The default Markdown report summarizes case results and metrics across repeats. The JSON export includes a trace for every trial. Traces associate exact generation request and response bodies with the proposed and dispatched calls. The generated inputs and retained output are stored by digest. The prefix comparison includes cache-relevant request fields and ordered history. It measures common bytes of the earlier eligible prefix and separately records cached input tokens reported by the provider.

## Formatting and linting

Use the prepared test environment to format and check the checkout:

```bash
UV_NO_SYNC=1 make format
UV_NO_SYNC=1 make check
```

`make format` applies Ruff's trailing-comma fixes between formatting passes so multiline Python signatures and calls use the configured layout in source and tests. `make check` runs Ruff lint and formatting checks and checks diff whitespace.

## macOS native integration

Run the macOS native checks from a terminal whose parent process permits Seatbelt initialization. For focused checks in `tests/integration/macos/`, use the isolated launcher with `LOOP_NATIVE_MACOS_TEST=owned-volume`. Public native-search checks also need a trusted ripgrep installation on `PATH` before pytest starts. Verified Homebrew installations are supported. Missing prerequisites produce skips, which leave native enforcement unverified. Separate cases exercise the Python search fallback.

## Linux native integration

Provision the Linux sandbox through the main app before running installed execution checks. The installed receiver runs its own protected copy of the sandbox code. Use `/sandbox refresh` from the updated Loop after changing the retained runtime files. `make test-native` requires an authenticated receiver that matches the checkout. Ordinary integration can exercise unavailable behavior without a working installation. Sandbox installation, refresh, and removal are exercised in the separate disposable lifecycle test.

Linux setup selects a compatible protected system Python 3.14 or newer before considering a managed build. The reviewed installer sends bounded data over a preopened stream and verifies the interpreter, library, and setup snapshot before importing privileged Python code. The receiver starts directly under the selected Python with its ordinary identity and inherited descriptors. Boot recovery and payload setup use the same protected interpreter. Unprivileged preparation compiles the managed standard library once and retains both its source and checked bytecode in the authenticated archive. The native smoke suite observes the installed executable while it serves an admitted command.

Ruff uses Python 3.14 from the application metadata. The architecture suite checks Python 3.14 syntax across the actual receiver catalog, including shared modules outside the Linux sandbox package. Setup derives checked bytecode with the selected interpreter and records the immutable cache files with the rest of the runtime. Partial cleanup uses the protected cache record to recover the original bytes independently of the current interpreter's cache tag. For large linked trees, the installed Linux receiver can batch the same no-follow inode checks under the original preparation deadline. An inconclusive batch goes through the ordinary verification and repair path.

Linux policy attestation requires the compiled policy bytes to match the kernel export. Loop requests raw policy with `--zstd-compress-level=0`. A legacy parser that explicitly rejects this option retries with its defaults under the original deadline. Either path must produce attestable uncompressed policy. The receiver can overlap its generation revalidation with compilation and mount planning. It requires the revalidation to succeed before launch.

Mediated HTTP(S) egress uses the installed receiver and an attempt-private proxy bridge. The payload's isolated network namespace exposes only its own loopback proxy listener; connected client sockets are passed to the trusted receiver over a private sequenced-packet channel. The receiver checks the active policy revision, resolves and filters destinations, and owns pinned upstream sockets. Heartbeat loss, policy activation, supervisor loss, attempt termination, and command deadlines close the bridge and covered transports. This is distinct from the general network grant, which remains subject to the private-network hard limit.

Put the test virtual environment and `uv` on `PATH`, with pytest, pytest-cov and Ruff installed, to exercise the development-tool workflows. Some checks also require explicitly provisioned fake runtime data or a directory on the sandbox listener’s filesystem. See [native Linux test setup](../tests/README.md#native-linux-test-setup) for the environment variables and fixture requirements.

Capacity and management lifecycle checks are opt-in and require a disposable Linux host. The capacity checks exercise repeated policy reclamation and concurrent live requests. The lifecycle check installs and removes the sandbox, requires a real terminal with administrator authentication, and must run separately. Do not raise limits, broaden permissions, or omit assertions to make native checks pass.

The installed inner-seccomp case runs its useful child and outer-boundary controls on any qualified Linux host. Set `LOOP_NATIVE_INNER_ADVERSARIAL_TEST=disposable-linux-host` only on a disposable VM to also probe namespace and mount administration, nested Bubblewrap, profile and cgroup controls, and detached-child cleanup. The test copies the host's Bubblewrap executable into its owned synthetic workspace; it never changes the installed Loop helper.

## Source organization

Backends expose `prepare_context` so generation and file observations share the same prepared source text. The default preserves context items. Adapters that transform source text must preserve immutable source metadata and mark transformed reference or read-result payloads with `payload_redacted` and transformed tool arguments with `arguments_redacted`. These flags are transient; canonical session history remains unchanged. Interrupted-batch recovery prepares only the preceding generation context and replays completed own mutations using their original arguments.

The package uses a `src` layout. Its main components are:

```text
src/loop/agent/         Agent identity, instructions, and execution
src/loop/application/   Application composition, immutable storage paths, and commands
src/loop/backend/       Backend contract and OpenAI-compatible adapter
src/loop/cli/           Host maintenance dispatch and terminal diagnostics
src/loop/commands/      User-command definitions and dispatch
src/loop/compaction/    Context compaction
src/loop/completion/    Declarative completion models, adapters, and aggregation
src/loop/configuration/ Configuration management, models, and commands
src/loop/control.py     Cooperative stop checkpoints and retry waits
src/loop/conversation/  Serialized execution owner, input mailbox, and UI dispatch
src/loop/constants.py   Shared application constants
src/loop/errors.py      Application-wide problem reporting
src/loop/interaction/   Input/output interfaces, console input, and response presentation
src/loop/loop.py        Interactive conversation loop and streaming configuration
src/loop/main.py        Application entry point and composition root
src/loop/mentions/      User-mention resolution
src/loop/model_selection/ Active model selection and model commands
src/loop/models.py      Conversation and response models
src/loop/permissions/   Permission capabilities, requests, and policy management
src/loop/response.py    UI-independent normalized response collection and validation
src/loop/session/       Session persistence contracts and implementations
src/loop/telemetry/     Telemetry and operational logging
src/loop/instructions/  Base agent policy, Agent Skills, catalog, and instruction management
src/loop/tooling/       Tool context, registration, definitions, and dispatch
src/loop/tools/         Built-in tool implementations
src/loop/utils/         Common utilities
src/loop/workspace/     Workspace discovery, identity, catalog, and commands
```

The installed `loop` entry point and `python -m loop.main` share the same application launcher. The launcher delegates explicit host arguments to `loop.cli`. Application status and diagnostics are shared by the host CLI and `/app`. The launcher hands off approved requests for offline maintenance after the runtime closes and releases its shared lease. The CLI then takes its own lease and reviews operations against the active workspace and profile. Loop owns storage planning and scratch recovery, the host backend owns native setup, and the original installer owns the package. Recursive cleanup asks the selected host backend to inspect filesystem mounts without constructing or qualifying a command sandbox.

## Conversation ownership

The responsive runtime has one execution thread for conversation services and one asyncio UI owner. Acknowledged calls keep presentation on the UI thread, and a bounded mailbox applies backpressure to output producers. Conversation inputs share a bounded priority queue; accepted steering retains FIFO ahead of ordinary follow-ups; questions and approvals use their own result futures and never read that queue. A terminal scope suspends the ordinary editor before direct administrator authentication.

Completion providers share an ownership gate with execution and only inspect live state while the execution owner is waiting for input. Application shutdown closes the current mailbox, prevents new model and tool boundaries, revokes pending interactions, closes response streams, and drains owned work before resources are closed. Inputs already accepted by a durable session remain pending until consumed or rejected and are restored only after the session's recovery gate clears. Tool results that have already completed are persisted before the next safe run checkpoint. Native command supervisors retain their existing deadlines and descendant cleanup. Arbitrary synchronous tools must provide their own bounded execution; Python threads are not forcibly terminated.

Scoped interruption, pause, cold stop, and application shutdown have separate state transitions. An interrupt cancels the active run and records a cancelled result; pause parks the same owner at a safe checkpoint; cold stop settles the run and leaves an incomplete durable boundary; shutdown remains sticky and closes owned resources. Continue and retry are derived from session events and are available for incomplete runs. The runner retains settled tool results and preserves unknown outcomes. Corrections use ordinary message preparation and telemetry correlation. Conversation input and approval responses use separate channels.

Recall withdraws a waiting admission under the mailbox lock. Opening an edit captures the admission or canonical user message identity without changing the conversation. Submitting the draft updates a still-waiting admission in place. Recall and submitted edits resolve an exact started message and fence the owner at an idle boundary. Shutdown can abandon a deferred rewind while it waits for the mailbox lock. Once the rewind starts writing, the writer settles its outcome before shutdown completes. The session writer removes the history from that message onward, closes every removed consumed admission, and accepts an edited replacement in the same transaction ahead of other queued work. The rewind retains waiting admissions, compatible earlier checkpoints, recorded results of earlier calls, and settlements of earlier interactions.
