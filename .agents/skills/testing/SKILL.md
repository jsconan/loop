---
name: testing
description: Run tests and report coverage, or write, update, reorganize and diagnose isolated pytest architecture, unit and integration tests. For a unit test report, activate this skill first to get the complete command and prerequisites. Also use it for changes to tests or fixtures, behavior verification, mocks, edge and error cases, and the repository's 100% statement and branch coverage requirement.
---

# Testing

Follow the [project knowledge rules](../../../AGENTS.md#project-knowledge). When designing or changing checks, verify the affected [capability’s acceptance cases](../../../docs/wiki/README.md#capabilities) against the owning code and observable behavior. Keep the cited checks current when their names, scope or guarantees change. Distinguish passed, skipped and unverified boundaries in the task response.

Preserve 100% statement and branch coverage for active source code. Test supported behavior, edge cases, error paths, and branches. Never lower, bypass, exclude, or weaken coverage requirements to make checks pass. Do not test passive `__init__.py` barrel files unless they contain active behavior.

## Run and report unit tests

For a request just to run the unit suite or report its coverage, run this check once from the workspace root with the checkout explicitly read-only. It runs the strict `make test-unit` check with the prepared interpreter. The isolated launcher loads the checkout and writes only to private scratch. No setup or download is needed.

```shell
.venv/bin/python -I -B tests/run_checks.py tests/unit -n auto --maxprocesses=8 --cov=loop --cov-report=term-missing:skip-covered
```

Honor any command, scope or environment specified by the user. Run the check directly without preliminary probes. Report the test result, coverage gate and any issues, then stop. If execution is denied or a prerequisite fails, report the blocker and stop. Leave setup, repair and performance analysis to tasks that call for them.

## Place tests by ownership

Put repository-wide static naming and import-boundary contracts in `tests/architecture/`. Keep them independent of any one source module; they do not belong in module unit suites.

Mirror the package structure beneath `src/loop/` in `tests/unit/` and keep exactly one unit suite for each active source module:

```text
src/loop/client.py          -> tests/unit/test_client.py
src/loop/loop.py            -> tests/unit/test_loop.py
src/loop/tools/files.py     -> tests/unit/tools/test_files.py
src/loop/types/tooling.py   -> tests/unit/types/test_tooling.py
src/loop/utils/tooling.py   -> tests/unit/utils/test_tooling.py
```

Place unit behavior in the suite belonging to the module that owns it. Do not split one module's unit tests across suites or mix unrelated source modules in one suite. Order cases by the source module's declaration order and keep cases for the same declaration together. Use empty `__init__.py` files only when mirrored test directories must be importable; do not place tests or active code in them.

Put native or dependency integration and end-to-end checks under `tests/integration/`, grouped by feature, module or package. Mark platform-specific integration cases and skip unsupported platforms before native fixture setup. Keep architecture and unit tests portable and free of platform skips.

All three suites must run from a source checkout on every supported platform without installing Loop. Check optional integration prerequisites before the affected imports or fixture setup. Skip only the cases that need the missing tool, library, or native capability, and give the reason. Surface missing required dependencies and unexpected failures.

Test filenames, names, docstrings, fixtures and documentation must describe durable behavior. Do not reference transient plans, milestones, review history or the origin of a test. Preserve out-of-scope unversioned scripts and their tests; do not move or collect them without authorization.

## Test observable behavior

Use **Arrange, Act, Assert (AAA)** in every test. Arrange the inputs and collaborators for one logical behavior, exercise that behavior, and assert its observable outcome. Keep cases easy to read and maintain with descriptive names, focused fixtures, and direct assertions. Use parameterization for inputs that exercise the same behavior.

- Exercise public interfaces; do not import private helpers or inspect private members.
- Build realistic payloads, responses, events, and tool calls that reach behavior naturally.
- Assert public results, emitted output, forwarded requests, filesystem effects, or interactions with injected dependencies.
- Mock external dependencies and collaborators at their public boundary. Test collaborator internals only in their owning suite.
- Test private helpers through the owning module's public behavior in that module's suite; import a helper directly only when it is intentionally part of the supported public API. Do not duplicate implementation tests in every consumer suite.

Fix unexpected warnings and errors at their cause. Capture intended warnings with `pytest.warns`, logged errors with `caplog`, and exceptions with `pytest.raises`; assert the specific diagnostic. Do not add broad warning/error filters, exclusions or permissive assertions to hide failures.

## Document test intent

- Add a concise module docstring describing the suite and a concise docstring to every test, fixture, and test helper.
- Describe the behavior or guarantee being exercised, not the test's implementation steps.
- When changing a test's scope or expected outcome, update its docstring so it still describes the complete behavior covered by the final test.

## Keep tests fast and isolated

Use pytest's `--durations` output to find slow cases and fixture setup. Minimize setup and reuse immutable inputs where useful so each case still owns its mutable state.

Make each test deterministic, idempotent, and repeatable on its own and in any execution order. Create fresh registries, clients, mocks, payloads, and temporary paths per case. Use `tmp_path` for filesystem behavior and `monkeypatch` or scoped mocks for environment variables, user input, SDK clients, and other external boundaries. Restore patched state automatically with fixtures or scoped context managers.

Keep all suites independent of external systems and production resources. Unit tests must replace process, network, and service boundaries with scoped doubles. Integration tests may exercise native or dependency boundaries with owned disposable fixtures, including local endpoints. Close resources and clean up fixture output after success or failure, apart from requested coverage or monitoring output.

Do not use real timers, sleeps, or fixed waiting periods in tests. Use controlled clocks or schedulers for time-dependent behavior and explicit signals or futures for coordination.

## Verify changes in increasing scope

In addition to automated unit and regression checks, perform an ad-hoc smoke test of changed behavior in a realistic application flow. Use the real application composition, supported configuration layout, user interaction, and relevant native or dependency boundaries; isolated mocks and contract assertions alone do not establish that a feature works. Own disposable test data, preserve user configuration, and inspect observable output and effects. Exercise the requested positive behavior and relevant denial or failure behavior. Report the smoke-test evidence separately from automated checks; if the real prerequisite is unavailable, report the behavior as unverified rather than claiming completion.

Reuse prepared Python 3.14 or later test dependencies. When setup is needed for development, use `uv sync --locked --no-install-project` in a fresh environment. Set `UV_PROJECT_ENVIRONMENT` to a separate test environment for setup and subsequent commands if `.venv` already exists. Never sync over an existing app installation. Run the affected module through the isolated launcher first and pass pytest options as arguments.

```shell
uv --no-cache run --no-sync python -I -B tests/run_checks.py tests/path/to/test_module.py
```

For performance work, keep the full unit suite within the [unit performance budget](../../../tests/README.md#unit-performance-budget). Measure wall-clock time including collection in a separate run without coverage.

```shell
/usr/bin/time -p uv --no-cache run --no-sync python -I -B tests/run_checks.py tests/unit -n auto --maxprocesses=8 --durations=10
```

For architecture and unit changes, run `make test` to execute architecture checks and the complete unit suite with strict coverage. Run `make test-architecture` for architecture checks alone. Use `make test-integration` for ordinary integration or `make test-all` for strict portable checks and ordinary integration together. For native sandbox changes, run `make test-native` on prepared hosts for the affected platforms. For additional native cases, consult the relevant [macOS prerequisites](../../../tests/README.md#native-macos-writer-prerequisites) or [Linux setup](../../../tests/README.md#native-linux-test-setup).

Complete the [contract workflow](../../../docs/wiki/development.md#maintaining-contracts) for any observed change in behavior, evidence or limits. After changing tests, run the [project formatting and lint workflow](../../../docs/wiki/development.md#formatting-and-linting).
