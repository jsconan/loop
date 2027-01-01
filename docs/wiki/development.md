# Development

[Wiki](README.md) · [Engineering rules](../../AGENTS.md) · [Test guide](../../tests/README.md)

## Maintaining contracts

1. **Retrieve.** Use the [capability index](README.md#capabilities) to find the affected outcome. Read its contract, relevant acceptance rows, limits and affected details. Use a focused heading or search by scenario ID for a large table. Follow neighbors only for crossed boundaries. Starting with a module or test, search for its relative path in the wiki and trace callers to the owning effect. Read history only for an explicit historical question.
2. **Specify.** State the observable success and failure cases before implementation. Identify changed interfaces, persistence, activation timing, permissions, recovery, diagnostics, user tasks and quality constraints. Check current decisions and explicit corrections by scope. Keep unrelated requirements intact. Mark a consequential conflict as unresolved in the owner and seek a decision when evidence cannot resolve it. A proposal, test or implementation alone cannot authorize a change.
3. **Implement and verify.** Follow the [coding](../../.agents/skills/coding/SKILL.md) and [testing](../../.agents/skills/testing/SKILL.md) procedures. Trace each affected scenario forward to its enforcement and checks. Trace changed declarations, branches and checks back to an outcome. Exercise normal, denied and failed behavior, plus interruption and resume for durable work. Keep live qualification separate from portable evidence.
4. **Reconcile before finishing.** Update the owner’s contract, rationale, acceptance rows, state, limits and related links in the same change. Update the [user task](../user/README.md) for a visible effect. Record a material change once in [non-normative history](history/README.md) with its reason, scope, consequence and any supersession. Replace obsolete active guidance everywhere. For no impact, leave correct pages untouched. Report verification and remaining gaps.

### Editing rules

Use a short durable capability slug, a single H1 matching the index, links to adjacent capabilities, then `Contract`, `Acceptance` and `Implementation and limits`. Put detailed decision tables, formats, units, examples, compatibility and failure rules under descriptive headings. Keep requirements understandable without opening the evidence links. Document the reason a constraint matters, the practical limit of a chosen mechanism and the condition for replacing it.

Use `capability.case` identifiers for independently testable scenarios. Keep the identifier when clarifying the same outcome. Split independently changing outcomes and retire obsolete cases, updating incoming references. Link the enforcing code or data and the closest test modules in each row. Give the first test link the exact top-level test function as its Markdown title. Select a test that demonstrates a material part of the observation, then check what its assertions actually establish. Follow the remaining links for companion cases. Each additional test title must also name an existing top-level test in that module. State any missing evidence or observed violation explicitly at the owner. Never turn a failing requirement into an instruction to reproduce a defect.

Cover each application module, native source, policy, prompt and test module. Include a shared declaration where it constrains an outcome even when it runs only at import. Trace passive package exports, test support, build recipes and workload fixtures through their consumers. Check any active behavior added to an initializer explicitly. These links provide starting points for review. A passing example may exercise only one branch, run in a separate process or require a qualified host.

List each new owner once in the wiki and connect it to related pages. Update incoming links on moves. Keep one current definition of each rule, with short audience-specific instructions and links elsewhere. In the [main README](../../README.md), explain endpoint selection before startup and lead with the shortest install-and-run example. It must open a conversation. Keep status checks optional and separate. Date only historical changes. Keep private evidence, transient plans, generated reports and individual run results out of maintained material. Use relative Markdown links. Keep each prose paragraph on one source line.

### Drift checks

Run `make test-architecture`. It checks local navigation, ownership, acceptance tables, source and test module links, named examples, history destinations and the syntax of Python, TOML, JSON and YAML examples. It compares selected declarations and fixtures with the text, including conversation controls, settings, environment overrides, live edits, policy actions, tool arguments, the ordered model definitions, runtime prompt, response events, native capabilities, request fields, receipt decoding, session events, permission records, legacy attachment migration, snapshot recovery and the standalone summary prompt.

Check the affected contract in both directions. For example, when a command changes, compare the [interactive registry](commands.md#interactive-registry) against the assembled CLI's names, argument models and capabilities. Try help, completion and dispatch with the capability present and absent. The static check covers manager and conversation controls. Other providers, action-specific restrictions and actual terminal behavior still need direct verification. For model-facing changes, compare the rendered request with the [reference definitions](tools.md#model-definitions), [instruction budget](instructions.md#instruction-budget) and [request guidance](results.md#request-guidance). Review differences in field order, text and scope before changing a reference example.

For an important boundary, ask a reader with only the current pages to derive a design and adverse examples. Compare [their predictions](architecture.md#comparing-implementations) against actual behavior and confirmed intent. Correct the owner, repeat the failed scenario and check neighboring claims. A rerun with the same facts should leave the files unchanged. Structural checks cannot establish meaning, product approval or host qualification.

### Checking the engineering boundaries

The source naming check visits every Python function definition under `src/loop`, including nested functions and methods. Every async name ends with `_async`. A synchronous name ends with neither `_async` nor `_sync`. There are no path or method exceptions. The privileged syntax check parses the Python files in the Linux management catalog with the Python 3.14 grammar, including selected shared modules. Passing it alone cannot establish compatibility of every runtime dependency.

The [isolated launcher](../../tests/README.md#running-tests) starts a separate interpreter with `-I -B` and a selected environment. The per-case fixture changes the working directory, home, temporary and cache paths. Python audit hooks guard writes, link destinations, renames and SQLite opens against the allowed output roots. A sibling of the case root is outside it. On macOS, the output guard can use one kernel lookup to verify a parent's exact spelling and check a followed leaf separately. Aliases, symlinks and unverified paths use ordinary canonical resolution. The macOS unit launcher shortens the system-default scratch path only under a verified ACL-free sticky parent. Explicit temporary and case-root selections stay authoritative. Native fixtures can own separately registered locations. The full integration target probes the shared fixture temporary parent before launching pytest on macOS and Linux. The macOS native target checks the same prerequisite. These checks do not confine arbitrary native code. Exercise actual platform boundaries with the corresponding integration checks.

## Acceptance

| Scenario | Required observation | Enforcement | Checks |
| --- | --- | --- | --- |
| `development.boundaries` | Keep asynchronous naming consistent, separate host-specific imports and check retained code against the interpreter floor. | [pyproject.toml](../../pyproject.toml), [native build inputs](#native-build-inputs) | [architecture · import boundaries](../../tests/architecture/test_import_boundaries.py "test_retained_contract_import_avoids_filesystem_ignore_dependency"), [architecture · async naming](../../tests/architecture/test_async_naming.py) |
| `development.isolation` | Reject writes outside owned scratch and unrequested external operations. Resolve aliases and descriptor-relative writes against the same roots. Check private directories, launcher isolation and cleanup independently. | [run checks](../../tests/run_checks.py), [shared fixtures](../../tests/conftest.py), [unit fixtures](../../tests/unit/conftest.py), [integration fixtures](../../tests/integration/conftest.py) | [integration · fixture isolation](../../tests/integration/test_fixture_isolation.py "test_launcher_uses_private_environment_and_report"), [integration · output guard](../../tests/integration/test_fixture_isolation.py "test_output_guard_checks_symlinks_and_descriptor_relative_writes"), [unit · isolation](../../tests/unit/test_isolation.py), [integration · scratch fixture](../../tests/integration/test_scratch_fixture.py) |
| `development.knowledge` | Reject a missing owner, stale evidence link or incompatible interface example before claiming documentation is current. | [AGENTS.md](../../AGENTS.md), [editing rules](#editing-rules) | [architecture · documentation](../../tests/architecture/test_documentation.py "test_capability_index_owns_current_contracts") |

## Working from source

Use Python 3.14 or later. [Project metadata](../../pyproject.toml) defines dependency ranges and entry points. The [lockfile](../../uv.lock) pins resolved versions. For an application checkout use `uv sync` and `uv run loop`. The optional `tools` extra supplies ripgrep. Use `uv sync --extra tools` in an application environment. For testing, use a fresh dependency-only environment and leave existing installations alone.

```bash
uv sync --locked --no-install-project
```

Choose the suite for the affected boundary. Native qualification requires the host setup below.

```bash
make test
make test-integration
make test-native
```

### Supporting programs

The [snapshot benchmark](../../benchmarks/session_persistence.py) times individual full-session saves to disposable SQLite storage at increasing message counts. The rows give message count, serialized bytes and elapsed seconds. It measures persistence independently of generation and the [unit timing budget](../../tests/README.md#unit-performance-budget). Use the [current launcher](workspace.md#implementation-and-limits) for interactive work.

## Assess a model

Run the opt-in evidence assessment on a host with a working native command backend. It exercises Loop outside the test suites using editable project snapshots, prompts, and transcripts in the [benchmark assets](../../src/loop/benchmark/assets/README.md). Use a fresh private destination. The [report and wire artifacts](assessment.md#model-benchmark) can contain the entire exchange.

```sh
report_dir=$(mktemp -d) || exit 1
uv run loop benchmark --repeats 1 --format json --output "$report_dir/assessment.json"
```

### Verify a live deployment

Qualify the selected model, endpoint and settings together. Use a disposable workspace and synthetic inputs. Compare the selected and reported model IDs, the actual route, final event, usage and any tool effects. Keep request bodies and credentials out of maintained documentation. An advertised capability and a passing benchmark each cover only part of the [provider contract](providers.md).

| Exercise | Evidence to check |
| --- | --- |
| Ask for one fixed word with and without streaming. | Both answers reach one completion. Check reasoning separately. Compare the count for the same prepared input against reported input usage when both exist. |
| Supply one typed integer field and require a particular value. | Validate the returned value and inspect the chosen [schema route](providers.md#structured-output-and-correction). Compare the actual `store` field with the selected policy on each generation. |
| Offer a synthetic lookup, verify the arguments and return a unique fact. | The follow-up carries the same call ID and uses the returned fact. Count both requests independently. A missing [tool-aware count](providers.md#counting-prepared-input) can coexist with successful generation. |
| Change only the bytes of a supported attachment. | Use identical prompts and neutral filenames with distinguishable answers. Verify projection and each actual answer separately from text-only success. |
| Compact a history containing a required fact. | Check the retained fact and the operation used. A portable summary does not establish native checkpoint support. |

Repeat the affected exercise after a correction. For analysis of a failed trial, check proposal, dispatch, command result and final answer separately. Report unavailable capabilities and unobserved routes explicitly.

## Formatting and linting

Use the prepared test environment for formatting and verification.

```bash
UV_NO_SYNC=1 make format
UV_NO_SYNC=1 make check
```

`make format` applies Ruff's trailing-comma fixes between formatting passes so multiline Python signatures and calls use the configured layout in source and tests. `make check` runs Ruff lint and formatting checks and checks diff whitespace.

## Native build inputs

Ruff uses Python 3.14 from the application metadata. The architecture suite checks Python 3.14 syntax across the actual receiver catalog, including shared modules outside the Linux sandbox package.

For a helper change, retrieve the [confinement contract](isolation.md) and the affected operation first. The packaged build recipes cover the [Linux helper toolchain](../../src/loop/execution/sandbox/linux/resources/README.md), [workspace view](../../src/loop/execution/sandbox/linux/resources/workspace_view/README.md), [link verifier](../../src/loop/execution/sandbox/linux/resources/link_check/README.md) and [macOS compatibility library](../../src/loop/execution/sandbox/macos/compat/README.md). The [Bubblewrap provenance script](../../scripts/vendor_bubblewrap.py) is a release preparation step on Ubuntu. It verifies signed distribution metadata and package inputs, then replaces the [packaged provenance](../../src/loop/execution/sandbox/linux/resources/bwrap/provenance.json). Review that change separately from installation. Building or verifying an artifact alone does not qualify execution on an installed host.

## macOS native integration

Run the macOS native checks from a terminal whose parent permits Seatbelt initialization and the owned RAM volume. Use the [short private test root](../../tests/README.md#native-macos-writer-prerequisites) for socket and inventory coverage together. Native search also needs trusted ripgrep on `PATH` before pytest starts. Verified Homebrew installations are supported. Use a regex or other input outside the [small literal optimization](files.md#search-files) and verify that the helper ran. A successful literal match alone cannot demonstrate confinement.

## Linux native integration

Provision the Linux sandbox through the main app before running installed execution checks. `make test-native` authenticates the installation and compares each expected receiver artifact digest with the protected catalog for the installed generation and helper. Shared modules such as `loop/constants.py` count even when the changed value is unrelated to command execution. A successful command or healthy status alone cannot qualify the checkout.

On a mismatch, check which source the client loaded and which files differ. When exact qualification requires replacing the shared receiver, arrange an idle window and obtain administrator consent. Use [`/sandbox refresh`](isolation.md#manage-the-linux-sandbox) from the intended client, check status and repeat `make test-native`. Run the affected extended cases separately. Ordinary integration can exercise unavailable behavior without a working installation. The management lifecycle test requires a disposable host.

See [receiver and attestation requirements](isolation.md#receiver-preparation-and-attestation) before qualifying a changed installation.

Put the test virtual environment and `uv` on `PATH`, with pytest, pytest-cov and Ruff installed, to exercise the development-tool workflows. Some checks also require explicitly provisioned fake runtime data or a directory on the sandbox listener’s filesystem. See [native Linux test setup](../../tests/README.md#native-linux-test-setup) for the environment variables and fixture requirements.

Capacity and management lifecycle checks are opt-in and require a disposable Linux host. The capacity checks exercise repeated policy reclamation and concurrent live requests. The lifecycle check installs and removes the sandbox, requires a real terminal with administrator authentication, and must run separately. Do not raise limits, broaden permissions, or omit assertions to make native checks pass.

The installed inner-seccomp case runs its useful child and outer-boundary controls on any qualified Linux host. Set `LOOP_NATIVE_INNER_ADVERSARIAL_TEST=disposable-linux-host` only on a disposable VM to also probe namespace and mount administration, nested Bubblewrap, profile and cgroup controls, and detached-child cleanup. The test copies the host's Bubblewrap executable into its owned synthetic workspace. It never changes the installed Loop helper.
