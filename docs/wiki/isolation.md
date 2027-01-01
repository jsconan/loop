# Native confinement

[Wiki](README.md) · [Scope](scope.md) · [Network](network.md) · [Maintenance](maintenance.md) · [Discovery](discovery.md)

## Contract

Select a qualified macOS or Linux backend and fail closed on other hosts or failed qualification. Keep setup, admission, payload execution and cleanup separately accountable. Verify the approved path and policy snapshot before launch. Confine descendants and revoke owned capabilities on termination. A diagnostic result is not proof of containment.

Use a compatible protected Linux installation across profiles. Authenticate its retained runtime separately from the calling application. Owners must be able to remove Loop’s installation across application upgrades. Limit removal to authenticated Loop artifacts after covered workloads are gone. Separate unprivileged preparation from reviewed administrator setup and qualify a protected system interpreter before selecting a managed one. On macOS keep the application and policy compiler separate from the confined command. Private synchronization does not imply access to ordinary host services.

## Acceptance

### Admission and framing

| Scenario | Required observation | Enforcement | Checks |
| --- | --- | --- | --- |
| `isolation.selection` | Refuse a missing or unqualified backend. Require an authenticated receiver and valid policy before installed Linux dispatch. | [sandbox selection](../../src/loop/execution/sandbox/selection.py), [sandbox constants](../../src/loop/execution/sandbox/constants.py), [Linux backend](../../src/loop/execution/sandbox/linux/backend.py), [sandbox commands](../../src/loop/execution/sandbox/commands.py) | [unit · sandbox selection](../../tests/unit/execution/sandbox/test_selection.py "test_linux_selection_requires_operational_enforcement"), [unit · Linux backend](../../tests/unit/execution/sandbox/linux/test_backend.py), [unit · sandbox commands](../../tests/unit/execution/sandbox/test_commands.py), [integration · Linux sandbox](../../tests/integration/linux/test_sandbox.py) |
| `isolation.transport` | Replace the listener before send, fragment an output frame, change the attempt ID or truncate the final record. Refuse changed authority and incomplete results. A complete split frame delivers exactly once. | [transport](../../src/loop/execution/sandbox/linux/transport.py), [admission](../../src/loop/execution/sandbox/linux/admission.py), [contracts](../../src/loop/execution/sandbox/contracts.py), [Linux constants](../../src/loop/execution/sandbox/linux/constants.py) | [unit · transport](../../tests/unit/execution/sandbox/linux/test_transport.py "test_transport_delivers_split_native_output_frames_before_one_final_result"), [unit · contracts](../../tests/unit/execution/sandbox/test_contracts.py), [unit · admission](../../tests/unit/execution/sandbox/linux/test_admission.py) |
| `isolation.controls` | Bind the mediated route before the first heartbeat. Reject a repeated origin ticket and a stale heartbeat. Require timely closure confirmation for the new revision. Stop renewal on missing acknowledgements and bound the read for the original receiver's cleanup result. | [transport](../../src/loop/execution/sandbox/linux/transport.py), [supervision](../../src/loop/execution/sandbox/linux/supervision.py), [Linux egress](../../src/loop/execution/sandbox/linux/egress.py) | [unit · revision](../../tests/unit/execution/sandbox/linux/test_transport.py "test_egress_lease_binds_acknowledges_and_revokes_exact_revision"), [unit · missed acknowledgement](../../tests/unit/execution/sandbox/linux/test_transport.py "test_mediated_transport_waits_for_typed_cleanup_after_missing_health_ack"), [unit · supervision](../../tests/unit/execution/sandbox/linux/test_supervision.py), [unit · Linux egress](../../tests/unit/execution/sandbox/linux/test_egress.py) |
| `isolation.encoding` | Reject duplicate object keys before binding execution identity, including duplicates nested within the request. | [contracts](../../src/loop/execution/sandbox/contracts.py), [json](../../src/loop/utils/json.py) | [unit · contracts](../../tests/unit/execution/sandbox/test_contracts.py "test_request_wire_duplicate_keys_refuse"), [unit · json](../../tests/unit/utils/test_json.py) |
| `isolation.audit` | With journal observation unavailable, report only the matching attempt's kernel path denial. With overlapping requests, permission-error text alone cannot borrow a denial from another attempt. Keep execution available when a compatible older receiver or an unavailable audit mailbox cannot supply this evidence. | [audit worker](../../src/loop/execution/sandbox/linux/resources/workspace_view/audit.c), [audit scope](../../src/loop/execution/sandbox/linux/resources/workspace_view/audit.h), [receiver channel](../../src/loop/execution/sandbox/linux/audit.py), [supervision](../../src/loop/execution/sandbox/linux/supervision.py) | [integration · kernel audit](../../tests/integration/linux/test_installed_execution.py "test_receiver_kernel_audit_isolates_overlapping_attempts"), [unit · audit](../../tests/unit/execution/sandbox/linux/test_audit.py), [unit · receiver replacement](../../tests/unit/execution/sandbox/linux/test_backend.py "test_backend_uses_legacy_receipt_after_preflight_refuses_only_audit") |
| `isolation.exact` | Bind an absent or existing exact file and the caller’s mask. Reject a changed leaf or receiver missing the matching declaration before command entry. | [contracts](../../src/loop/execution/sandbox/contracts.py), [facade](../../src/loop/execution/facade.py), [Linux backend](../../src/loop/execution/sandbox/linux/backend.py), [Linux runtime](../../src/loop/execution/sandbox/linux/runtime.py), [bootstrap](../../src/loop/execution/sandbox/linux/bootstrap.py) | [unit · contracts](../../tests/unit/execution/sandbox/test_contracts.py "test_exact_write_file_binds_leaf_state_through_wire"), [unit · backend](../../tests/unit/execution/sandbox/linux/test_backend.py), [unit · runtime](../../tests/unit/execution/sandbox/linux/test_runtime.py) |
| `isolation.entry` | Require authenticated admission before reading input. A stale generation or failed payload transition must prevent command entry. | [receiver](../../src/loop/execution/sandbox/linux/resources/receiver.py), [Linux receiver](../../src/loop/execution/sandbox/linux/runtime.py), [payload](../../src/loop/execution/sandbox/linux/resources/payload.py), [bootstrap](../../src/loop/execution/sandbox/linux/bootstrap.py) | [unit · receiver](../../tests/unit/execution/sandbox/linux/resources/test_receiver.py "test_receiver_invalid_authority_never_reports_admission"), [unit · Linux receiver](../../tests/unit/execution/sandbox/linux/test_runtime.py), [unit · payload](../../tests/unit/execution/sandbox/linux/resources/test_payload.py), [unit · bootstrap](../../tests/unit/execution/sandbox/linux/test_bootstrap.py) |
| `isolation.probe` | Exercise a permitted operation and a protected negative control on the native host. Check descendants and shared workspace writes. | [Linux backend](../../src/loop/execution/sandbox/linux/backend.py), [macOS backend](../../src/loop/execution/sandbox/macos/backend.py) | [integration · macOS sandbox](../../tests/integration/macos/test_sandbox.py "test_native_writes_preserve_control_and_external_files"), [integration · installed execution](../../tests/integration/linux/test_installed_execution.py), [unit · macOS backend](../../tests/unit/execution/sandbox/macos/test_backend.py) |
| `isolation.optional` | Fail the macOS private socket probe after approval. Refuse the requested launch, attempt verified release and keep ordinary offline execution available. | [macOS backend](../../src/loop/execution/sandbox/macos/backend.py), [facade](../../src/loop/execution/facade.py) | [unit · macOS backend](../../tests/unit/execution/sandbox/macos/test_backend.py "test_failed_local_preflight_prevents_payload_and_releases_volume"), [integration · optional ipc](../../tests/integration/execution/test_optional_ipc.py) |
| `isolation.terminal` | Omit the inner PTY marker on macOS and retain ordinary execution without terminal support. On Linux refuse a requested terminal if the receiver lacks the feature, even when the tool is visible. | [macOS backend](../../src/loop/execution/sandbox/macos/backend.py), [Linux backend](../../src/loop/execution/sandbox/linux/backend.py), [receiver negotiation](../../src/loop/execution/sandbox/linux/runtime.py) | [unit · macOS](../../tests/unit/execution/sandbox/macos/test_backend.py "test_terminal_capability_requires_inner_slave_marker"), [unit · Linux](../../tests/unit/execution/sandbox/linux/test_backend.py "test_backend_terminal_requires_owned_input_and_output_channels"), [unit · receiver](../../tests/unit/execution/sandbox/linux/test_runtime.py "test_wire_negotiation_rejects_unsupported_requests_before_transport") |

### Installation and lifetime

| Scenario | Required observation | Enforcement | Checks |
| --- | --- | --- | --- |
| `isolation.catalog` | Load the retained catalog independently of application dependencies. Reject unauthenticated setup inputs and unsafe native tool paths before importing privileged code. | [Linux catalog](../../src/loop/execution/sandbox/linux/catalog.py), [Linux host](../../src/loop/execution/sandbox/linux/host.py), [setup loader](../../src/loop/execution/sandbox/linux/resources/setup_loader.py), [Linux constants](../../src/loop/execution/sandbox/linux/constants.py), [setup_bootstrap.sh](../../src/loop/execution/sandbox/linux/resources/setup_bootstrap.sh) | [unit · Linux catalog](../../tests/unit/execution/sandbox/linux/test_catalog.py "test_setup_snapshot_keeps_privileged_imports_out_of_retained_runtime"), [unit · setup loader](../../tests/unit/execution/sandbox/linux/resources/test_setup_loader.py), [integration · Linux catalog](../../tests/integration/linux/test_catalog.py), [integration · Linux host](../../tests/integration/linux/test_host.py), [unit · Linux host](../../tests/unit/execution/sandbox/linux/test_host.py) |
| `isolation.dependencies` | Prefer a qualified system interpreter. Authenticate both managed interpreter and library. Refuse altered helper bytes instead of executing them. | [managed bubblewrap](../../src/loop/execution/sandbox/linux/managed_bubblewrap.py), [managed python](../../src/loop/execution/sandbox/linux/managed_python.py), [receiver python](../../src/loop/execution/sandbox/linux/receiver_python.py), [receiver library](../../src/loop/execution/sandbox/linux/resources/receiver_library.py), [python_launcher.sh](../../src/loop/execution/sandbox/linux/resources/python_launcher.sh), [provenance.json](../../src/loop/execution/sandbox/linux/resources/bwrap/provenance.json) | [unit · receiver python](../../tests/unit/execution/sandbox/linux/test_receiver_python.py "test_installed_python_authenticates_the_selected_managed_pair"), [unit · managed bubblewrap](../../tests/unit/execution/sandbox/linux/test_managed_bubblewrap.py), [unit · managed python](../../tests/unit/execution/sandbox/linux/test_managed_python.py), [unit · receiver library](../../tests/unit/execution/sandbox/linux/resources/test_receiver_library.py) |
| `isolation.install` | Verify the reviewed setup snapshot and effective service configuration. Alter a bound artifact or service property and refuse admission. | [setup](../../src/loop/execution/sandbox/linux/setup.py), [records](../../src/loop/execution/sandbox/linux/records.py), [preflight](../../src/loop/execution/sandbox/linux/preflight.py) | [unit · setup](../../tests/unit/execution/sandbox/linux/test_setup.py "test_install_reviewed_refuses_changed_fixed_authority"), [unit · records](../../tests/unit/execution/sandbox/linux/test_records.py), [unit · preflight](../../tests/unit/execution/sandbox/linux/test_preflight.py), [unit · management](../../tests/unit/execution/sandbox/linux/test_management.py) |
| `isolation.listener` | Compare the fixed service with and without workspace registration. Keep one protected listener and drop receiver privileges before reading a frame. At boot require active tracking before reopening admission. | [admission](../../src/loop/execution/sandbox/linux/admission.py), [dispatch](../../src/loop/execution/sandbox/linux/resources/workspace_view/dispatch.c), [management](../../src/loop/execution/sandbox/linux/management.py), [installation](../../src/loop/execution/sandbox/linux/installation.py) | [unit · admission](../../tests/unit/execution/sandbox/linux/test_admission.py "test_output_registration_uses_the_same_managed_service"), [unit · management](../../tests/unit/execution/sandbox/linux/test_management.py), [integration · installed execution](../../tests/integration/linux/test_installed_execution.py) |
| `isolation.activation` | Reactivate an idle generation. With an active service refuse after closing admission. If the new listener fails verification, close it while preserving confinement and report any closure failure too. | [activation](../../src/loop/execution/sandbox/linux/installation.py) | [unit · live service](../../tests/unit/execution/sandbox/linux/test_installation.py "test_activation_refuses_active_instances_before_kernel_idle_check"), [unit · listener failure](../../tests/unit/execution/sandbox/linux/test_installation.py "test_activation_failure_closes_only_listener_and_retains_confinement") |
| `isolation.boot` | Recover volatile units only from authenticated generation records. Uninstall through the retained record without downloading a replacement. | [records](../../src/loop/execution/sandbox/linux/records.py), [Linux host](../../src/loop/execution/sandbox/linux/host.py), [boot](../../src/loop/execution/sandbox/linux/resources/boot.py), [uninstall](../../src/loop/execution/sandbox/linux/resources/uninstall.py), [Linux installation](../../src/loop/execution/sandbox/linux/installation.py) | [unit · Linux installation](../../tests/unit/execution/sandbox/linux/test_installation.py "test_boot_unit_recovery_requires_exact_saved_slice"), [unit · records](../../tests/unit/execution/sandbox/linux/test_records.py), [unit · boot](../../tests/unit/execution/sandbox/linux/resources/test_boot.py), [unit · uninstall](../../tests/unit/execution/sandbox/linux/resources/test_uninstall.py) |
| `isolation.refresh` | Decline setup or fail removal during reinstallation. Do not proceed as if removal succeeded. | [Linux commands](../../src/loop/execution/sandbox/linux/commands.py), [management](../../src/loop/execution/sandbox/linux/management.py), [facade](../../src/loop/execution/facade.py) | [unit · Linux commands](../../tests/unit/execution/sandbox/linux/test_commands.py "test_reinstall_stops_after_failed_removal_or_install"), [unit · management](../../tests/unit/execution/sandbox/linux/test_management.py), [unit · facade](../../tests/unit/execution/test_facade.py), [integration · management lifecycle](../../tests/integration/linux/test_management_lifecycle.py) |
| `isolation.lifetime` | Hold a live Linux workload across attempted retirement. Preserve its confinement until the last covered descendant exits. | [Linux installation](../../src/loop/execution/sandbox/linux/installation.py), [supervision](../../src/loop/execution/sandbox/linux/supervision.py) | [unit · Linux installation](../../tests/unit/execution/sandbox/linux/test_installation.py "test_attachment_removal_refuses_live_members_before_helper_withdrawal"), [integration · AppArmor profile lifetime](../../tests/integration/linux/test_apparmor_profile_lifetime.py) |

### Native files and services

| Scenario | Required observation | Enforcement | Checks |
| --- | --- | --- | --- |
| `isolation.policy` | Preserve the preparation deadline during compilation. Refuse unsupported syscall enforcement and verify inherited restrictions in child processes. | [compiler](../../src/loop/execution/sandbox/linux/compiler.py), [Linux policy](../../src/loop/execution/sandbox/linux/policy.py), [seccomp](../../src/loop/execution/sandbox/linux/seccomp.py), [Linux policy.toml](../../src/loop/execution/sandbox/linux/policy.toml), [macOS policy.toml](../../src/loop/execution/sandbox/macos/policy.toml) | [unit · compiler](../../tests/unit/execution/sandbox/linux/test_compiler.py "test_compile_payload_preserves_shorter_request_budget"), [unit · Linux policy](../../tests/unit/execution/sandbox/linux/test_policy.py), [unit · seccomp](../../tests/unit/execution/sandbox/linux/test_seccomp.py), [integration · seccomp](../../tests/integration/linux/test_seccomp.py) |
| `isolation.mounts` | Bind a selected directory, then replace its pathname. Use only its authenticated identity. Refuse a dense mount plan that cannot retain every necessary descriptor. | [mountinfo](../../src/loop/execution/sandbox/linux/mountinfo.py), [namespace](../../src/loop/execution/sandbox/linux/namespace.py), [Linux paths](../../src/loop/execution/sandbox/linux/paths.py), [view.c](../../src/loop/execution/sandbox/linux/resources/workspace_view/view.c), [dispatch.c](../../src/loop/execution/sandbox/linux/resources/workspace_view/dispatch.c), [libfuse-cache-timeout.patch](../../src/loop/execution/sandbox/linux/resources/workspace_view/libfuse-cache-timeout.patch) | [unit · Linux paths](../../tests/unit/execution/sandbox/linux/test_paths.py "test_bind_paths_refuses_source_drift_and_open_errors"), [unit · mountinfo](../../tests/unit/execution/sandbox/linux/test_mountinfo.py), [unit · namespace](../../tests/unit/execution/sandbox/linux/test_namespace.py), [integration · namespace](../../tests/integration/linux/test_namespace.py) |
| `isolation.runtime-scratch` | Give each Linux attempt a private, bounded runtime filesystem. Confirm its files disappear at settlement and session scratch stays available. | [namespace](../../src/loop/execution/sandbox/linux/namespace.py), [bootstrap](../../src/loop/execution/sandbox/linux/bootstrap.py), [policy](../../src/loop/execution/sandbox/linux/policy.py) | [integration · installed receiver](../../tests/integration/linux/test_installed_execution.py "test_public_runtime_directory_is_private_and_retired_with_the_attempt") |
| `isolation.outputs` | Recheck a generated directory before publishing or removing it. Preserve an unexpected replacement and refuse unconfirmed cleanup. | [Linux runtime](../../src/loop/execution/sandbox/linux/runtime.py), [Linux publication](../../src/loop/execution/sandbox/linux/outputs.py), [cleanup](../../src/loop/execution/sandbox/macos/cleanup.py), [cleanup_bridge.c](../../src/loop/execution/sandbox/macos/compat/cleanup_bridge.c) | [unit · cleanup](../../tests/unit/execution/sandbox/macos/test_cleanup.py "test_cleanup_stops_owning_a_removed_or_replaced_output_root"), [unit · Linux publication](../../tests/unit/execution/sandbox/linux/test_outputs.py), [unit · Linux runtime](../../tests/unit/execution/sandbox/linux/test_runtime.py "test_native_output_stage_never_passes_raw_authority_to_ordinary_commands") |
| `isolation.publication` | Stage two eligible directories and race the second rename. Report the first committed root, preserve the competitor and mark possible effects. Do not retry the command. | [Linux publication](../../src/loop/execution/sandbox/linux/outputs.py), [Linux receiver](../../src/loop/execution/sandbox/linux/runtime.py), [view.c](../../src/loop/execution/sandbox/linux/resources/workspace_view/view.c) | [unit · Linux publication](../../tests/unit/execution/sandbox/linux/test_outputs.py "test_multiple_generated_roots_report_partial_publication_only_after_a_late_conflict"), [integration · installed execution](../../tests/integration/linux/test_installed_execution.py) |
| `isolation.counter` | Unlink a named counter while a client holds it. Preserve that handle, reject malformed frames and retire the private service on cancellation. | [library](../../src/loop/execution/sandbox/macos/compat/library.py), [synchronization](../../src/loop/execution/sandbox/macos/synchronization.py), [semaphore_bridge.c](../../src/loop/execution/sandbox/macos/compat/semaphore_bridge.c) | [unit · synchronization](../../tests/unit/execution/sandbox/macos/test_synchronization.py "test_named_counter_handles_and_unlinked_lifetime"), [unit · library](../../tests/unit/execution/sandbox/macos/compat/test_library.py), [integration · optional ipc](../../tests/integration/execution/test_optional_ipc.py) |

## Implementation and limits

Native evidence is platform-specific. A portable policy test cannot qualify a kernel, a retained receiver or the user’s installation. Revocation cannot retract every inherited descriptor and macOS cannot prove every detached descendant exited. The live checkout is shared. Confirm cleanup separately. **Open recovery question.** Complete removal across version changes remains a goal. Recorded installations can use the retained inventory. Unrecorded partial state can require the original package, and current [removal](#boot-recovery-and-removal) leaves some inactive shared infrastructure in place. A failed removal stops reinstall. How to finish cleanup when ownership cannot be established remains unresolved. Preserve refusal in that case.

## Platform probes

| Platform | Enforcement |
| --- | --- |
| macOS | Startup checks that Seatbelt allows a workspace write and blocks a protected read and an outside write. |
| Linux | Requires an authenticated native installation and an enforcement probe. Loop checks the installation before each command. |

Backend selection runs during [runtime assembly](workspace.md#contract), before tools are registered, and again on backend replacement. It is independent of [startup diagnostics](maintenance.md#backend-diagnosis). A missing or unqualified backend leaves the conversation available with sandboxed execution unavailable. Ordinary commands reuse the selected backend. Linux still authenticates the installation on every exchange.

After preflight, give the core probe request a monotonic deadline five seconds ahead. Startup can take longer. Use an owned workspace and scratch with a separate outside file. Require a completed shell command with a nonzero exit from the final forbidden write. Check that the ordinary workspace write succeeded, that reading `.ssh/id_ed25519` could not create the success marker and that the outside file stayed unchanged. Close the backend on probe failure.

A failed core probe leaves a refusal for later command attempts. Linux preserves `unsupported` and otherwise returns `invalid`. macOS preserves `invalid`, `stale` or `unsupported` and otherwise returns `unavailable`. [Doctor](maintenance.md#backend-diagnosis) reports qualification failure separately from any installation repair.

When the trusted macOS launcher reports `sandbox_apply: Operation not permitted`, the backend explains the Seatbelt refusal and directs the user to a host terminal that permits initialization. A [separately approved host command](scope.md#direct-host-authorization) inherits restrictions imposed on Loop by its launcher.

On macOS, a core pass enables exact file writes. Test [interactive terminals](jobs.md#interactive-terminals) separately with a fresh 30-second deadline. Hold a second PTY open. Require terminal stdin and stdout, access to `/dev/tty` and a nested shell under `/usr/bin/script -q /dev/null /bin/sh -c` that verifies its own terminal streams and prints `INNER_PTY_READY`. Require both read and write opens of the other slave to fail. Only completion with exit zero and the marker in stdout enables terminals. Failure leaves ordinary execution available.

Linux advertises terminal, mediated egress, ingress, inner seccomp and local network support after core qualification. It runs no separate terminal probe. Every launch still checks the [receiver declarations](#receiver-capabilities). A terminal needs owned input and output channels and `owned-terminal-v1`. Live output also needs `live-output-beyond-capture-v1`. Refuse missing support before sending the request. Derive exact file writes, shared dependencies and live origin review separately from the retained optional fields and features. Private temporary hardlink accounting also needs shared dependency support. Unreadable declarations enable none of these four options.

## Session directories

Loop creates `$LOOP_OUTPUT_DIR` in private session scratch before each admitted command launches. It is unique to that attempt and stays under `$TMPDIR` for the session's lifetime. For a read-only workspace, direct generated files there using the tool's own output settings. The result reports the corresponding file-tool path in `scratch.output_path`. Tools can use the shared session scratch for reusable caches.

Linux provides an attempt-private, size-bounded `/dev/shm` for POSIX named semaphores and shared memory. Commands and their descendants can share these objects within one attempt. See [macOS synchronization](isolation.md#attempt-local-synchronization) for workloads that depend on named semaphores.

For disposable command-local files, Linux sets `XDG_RUNTIME_DIR` to an owner-only 64 MiB tmpfs in the attempt namespace. It has no host runtime services or file-tool mapping. Its files disappear with the attempt. Use the session temporary directory or the attempt's output directory for data needed after exit.

Use `$WORKSPACE_ROOT/...` for workspace files and `$TMPDIR/...` for the conversation's private working files. For example, run `printf draft > "$TMPDIR/report.txt"`, then call `read_text_file` with `path: "$TMPDIR/report.txt"`. Saved shell scripts use those same quoted variables. Programs read `WORKSPACE_ROOT` and `TMPDIR` from their inherited environment and pass the resulting paths to subprocesses. Standard temporary-file APIs use the same session directory.

Loop passes the supplied command and saved script text through without rewriting it. Declared environment variables are assigned before the command runs. File tools accept the declared prefixes and physical host paths within the configured workspace, session or active skill roots. They perform no general environment expansion, reject traversal outside those roots and apply the same permission and identity checks to either spelling. A Linux sandbox namespace path can differ from the host path.

Use the declared prefix when the two do not match. `/tmp` is an operating-system pathname. The Linux private mapping described below has session retention, while other uses remain outside that guarantee. Files persist across commands, turns, interruptions, and saved-session resumes on the same machine. Starting or switching conversations selects an isolated directory without removing earlier files. New CLI sessions use private working directories outside the checkout, normally under `~/.loop-scratch`.

Loop prefers a path without whitespace when available. Loop keeps those directories across restarts and reopens legacy sessions at their recorded paths. In-memory library stores retain files for the store's lifetime. Session exports do not include working-file contents, but recorded tool results can contain working-file data. Library integrations must keep session storage outside shared workspace or approved read roots to retain isolation between conversations.

Durable generation bindings prevent silent recreation when bound data is missing or unsafe. Such sessions fail with an explicit recovery error. Valid existing directories are adopted in place without copying. Fresh agent-data generations allow ordinary basenames such as `.loop`, `.ssh`, and `Library`. Existing restricted generations keep their private-name restrictions until explicitly discarded. Native link checks, workspace controls, and outside-root protections remain active. Copy deliverables into the workspace.

On Linux, eligible fresh session scratch has a separate private `/tmp` subtree. A file written as `/tmp/report.txt` is available to later commands at that path and to file tools as `$TMPDIR/loop-conventional-tmp/report.txt`. The subtree shares the session's retention, discard and filesystem storage limits. Loop does not impose a separate quota. The private mapping is unavailable for restricted or unbound scratch and when it would overlap an approved workspace, tool or runtime path.

An existing unsafe or shared backing directory is refused. On macOS, literal `/tmp` does not refer to the private session directory, and sandboxed access to the host's shared temporary files is denied by default. Commands can follow the system `/tmp` symlink to already authorized paths under `/private/tmp`. Use `"$TMPDIR/..."` for portable temporary files.

The command environment sets `HOME`, `TMPDIR` and `XDG_CACHE_HOME` to session-private scratch paths. Preserve these values when constructing a subprocess environment, and quote paths passed as shell text. Tools can open their private paths directly, including build tools that read input from a temporary file. Tools invoked by a build may still need their own executable grants. [Application data locations](configuration.md#config-files-and-scope).

## macOS shell and account limits

Loop runs top-level POSIX command text with the system's bundled Dash shell, which supports here-documents from a read-only working directory. Executable scripts keep their shebang interpreters, and explicit shell invocations run the selected executable. Apple's Bash 3.2 ignores `TMPDIR` for here-documents and here-strings. Its temporary-file fallback can fail in a read-only working directory. Supply data to legacy Bash through standard input or a file under `$TMPDIR`.

If a script requires a compatible installed Bash, invoke it explicitly or use the declared `PATH` for calls that already select Bash by name. An absolute `/bin/bash` shebang selects Apple's Bash regardless of `PATH`. [Apple Bash redirection](https://github.com/apple-oss-distributions/bash/blob/main/bash-3.2/redir.c#L345-L381), [Apple Bash temporary directory selection](https://github.com/apple-oss-distributions/bash/blob/main/bash-3.2/lib/sh/tmpfile.c#L54-L89).

On macOS, a command that clears its private `HOME` can fail to find its login home through stock account lookup. The agent can request `account_lookup` in `runtime_services` for a command that needs the host Open Directory account service. The approval explains the service’s scope. It may return account and group records including directory-supplied password fields, and it may contact a network directory even when the command has no direct networking. Inherited `HOME` stays private. General network approval alone allows native DNS and grants no account-service access. [Workspace permissions](scope.md#optional-sandbox-capabilities).

Tests that intentionally clear their environment can supply a synthetic `HOME` from the test’s temporary fixture. Process pools using compatible POSIX named semaphore calls work in the default Linux and macOS sandboxes. [Attempt-local synchronization](isolation.md#attempt-local-synchronization).

Loop can recognize a system-protected loader directory from a bounded native probe during macOS backend qualification. When startup evidence is unavailable, a later command can retry calibration within its preparation deadline. If the operating system does not provide a usable observation or its directory cannot be independently verified, the command remains sandboxed and the diagnostic result remains uncertain. Linux can receive [attempt-local audit evidence](#linux-attempt-audit) and can also observe AppArmor records through a protected journal reader when the ordinary user can associate the live receiver with the request. Loop can wait briefly for late records when a completed failure reports a permission error eligible for host review. Missing, delayed, or inaccessible records leave the cause unknown. Hidden mount paths and seccomp failures can lack a path denial record.

## Manage the Linux sandbox

The interactive Linux app provides `/sandbox` commands. Check the installation status before using native execution.

```text
/sandbox status
/sandbox status details=true
```

The first command gives a short installed, not installed, or needs attention result. The detailed form inventories managed paths, systemd units, and loaded AppArmor profiles. It is read-only and does not authorize removal. If Loop cannot safely inspect part of the installation, it reports that part as unknown. A healthy installation can serve a compatible client whose source differs from the protected runtime. [Qualifying an exact checkout](development.md#linux-native-integration) requires a separate catalog comparison.

| Command | Effect |
| --- | --- |
| `/sandbox install` | Set up a fresh installation, cleaning authenticated partial state first. |
| `/sandbox refresh` | Alias for reinstall. Reviews removal and installation separately. |
| `/sandbox uninstall` | Remove an authenticated, idle installation. |
| `/sandbox reinstall` | Request removal first. Only successful removal reaches a separate install review in the current implementation. |

For refresh or reinstall, the main app verifies the replacement helper and selects the receiver interpreter before requesting removal. Failure at this stage leaves the old installation in place. Once removal succeeds there is no rollback to the old generation. Declining the second review or failing installation leaves sandboxed execution unavailable. Check status and complete installation before retrying commands.

The application reselects its live backend after each approved management step, even if the operation fails. Serialize replacement against admission. Refuse it while closing or while a job or another operation still uses the current backend. Once a replacement is ready, swap it in, clear the prior executable grants and close the old resources. New capability queries see the replacement. The [model window](context.md#context-window-settings) can still retain an earlier, narrower tool definition.

### Installation and upgrades

The installer automatically checks `/usr/bin/python3.14` then `/usr/bin/python3`. Require a protected target in `/usr/bin` or `/bin`, Python 3.14 or later, the required isolated imports and `os.memfd_create`. Otherwise prefer a complete authenticated managed pair already recorded. On a clean compatible glibc-based Linux `x86_64` or `aarch64` host without a suitable system interpreter, prepare the [pinned distribution](#managed-inputs) before setup. This keeps the interpreter floor through administrator setup, receiver startup, boot recovery and payload setup without requiring a system upgrade or an interpreter choice from the user.

A generation without the protected Python launcher requires `/sandbox refresh` before boot recovery. A changed or missing managed runtime stops admission until repair. A complete managed installation can be removed offline. Recovering a partial install may require its original reviewed archive.

These management commands require fresh consent, a real terminal, and administrator authentication. The responsive UI reserves the terminal automatically after flushing pending output. `/respond` cannot answer a terminal reservation or an administrator prompt. The normal editor stays suspended until the management operation settles, and the operation still requires its own fresh consent. Library and headless calls cannot elevate, and setup does not install OS packages. Refresh verifies its replacement helper before removing the current generation and stops if removal fails.

You can retry after a failure. Loop verifies the current installation before proceeding. Recorded uninstall uses the authenticated unit fragments saved at installation, so later template changes do not prevent removal. It does not need a helper download. Recovery of a partial installation without a management record checks any protected staged helper and the remaining files against the package being reviewed. If other files belong to another package version, retry with the original package before updating.

Loop refuses removal when descendants are running, native state is ambiguous, files have changed, or private inventory cannot be verified. An incomplete operation is reported as a management failure with attempted steps, a short reason, and current status. Native execution remains unavailable until setup is healthy.

The Linux runtime needs a fixed Bubblewrap 0.12.0 or newer, enforcing AppArmor, libapparmor, libseccomp, and systemd/cgroup v2, together with the host's policy parser and management tools. On compatible Linux `x86_64` and `aarch64` hosts with `dpkg-deb`, `/sandbox install` can download the reviewed Debian Bubblewrap 0.13.1 package before asking for consent or administrator authentication. Managed helper selection uses the machine architecture and checks whether the exact verified binary runs with the host's system libraries.

Preparing a downloaded helper requires `os.memfd_create` in the application's Python build and Linux support for sealing those file descriptors. Loop checks the downloaded package and extracted executable against the exact digests recorded from the signed Debian archive review, checks ELF architecture and host compatibility, and passes only the verified executable to protected setup. On Linux 5.12 or newer, the managed helper can apply read-only mounts without repeatedly walking the mount table.

The download needs access to the official Debian archive and fails closed when unavailable. Privileged setup does not fetch code or install system packages. A root-protected host helper at least as recent as the reviewed managed version takes precedence. An older supported host helper remains usable when the managed package or compatible build is unavailable. Loop copies the selected helper into its own root-owned installation and leaves `/usr/bin/bwrap` and the distribution package untouched.

The installation restores volatile policy and service state after reboot. Ordinary compatible Loop updates do not require another installation. Loop distributors maintain the managed helper manifest and must ship a reviewed update when its source becomes unsuitable. Applying a new managed helper or repairing invalidated native authority requires the normal confirmed `/sandbox refresh`. Uninstall removes only the authenticated Loop generation and preserves the distribution package.

Recorded uninstall works without archive access. An unrecorded partial installation is removed only when its protected files match the reviewed catalog. Otherwise Loop leaves them for administrator inspection. Loop uses separate file descriptors for repeated mount sources. Workspaces with many protected or private entries may exceed the operating system's open-file limit. Loop refuses mount preparation before starting the command when that limit is exceeded.

Loop does not automatically run the command on the host. Offline commands use a separate network namespace. The receiver exposes selected authenticated system files, including resolver data, public CA bundles and the distribution’s `/etc/mime.types` when present. A runtime that enumerates the public CA directory can request that directory as an explicit read root. This does not grant network access. Refresh an older receiver to use the updated system-file list.

### Managed inputs

The current release uses the [Astral standalone release](https://github.com/astral-sh/python-build-standalone/releases/tag/20261201) asset `cpython-3.14.10+20261201-<machine>-unknown-linux-gnu-install_only_stripped.tar.gz` and the [Debian archive](https://deb.debian.org/debian/) path `pool/main/b/bubblewrap/bubblewrap_0.13.1-1_<arch>.deb`. Use the machine name for Python and the Debian architecture for Bubblewrap. These release pins apply when selecting a new managed input. Require both the exact byte count and the SHA-256 digest.

| Machine | Input | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `aarch64` | Python archive | 30,820,528 | `c621a9b25eeca6cd6f5d0d7c5b555c3a5d6035703986b0e14625cc181e83a34c` |
| `aarch64` | `arm64` package | 53,024 | `8fb89c2cc941e88349c23748b87acaff32a43fe1b308380a7bcc77309bd1ffe8` |
| `aarch64` | ELF machine 183 | 133,552 | `b4d224e59b242f9f638631cd61a07c95d9465aeaef1ddc25e540e22d2ea35dee` |
| `x86_64` | Python archive | 36,872,459 | `5fb0ad8fb10728de5e0edc7d70b816263cbeed6760cea9d0bcd9846fd2039589` |
| `x86_64` | `amd64` package | 56,008 | `e02257507a93bbf4efc682873378967de1692e8794c09a04be801f4001d9cb58` |
| `x86_64` | ELF machine 62 | 84,352 | `263a40b4dca7b24d47c05bf2f64d05093dbefa8577c556c9a185040a173bf7b8` |

Check the package against the [reviewed manifest](../../src/loop/execution/sandbox/linux/resources/bwrap/provenance.json) and refuse a redirected archive response. Extract exactly one root-owned regular `./usr/bin/bwrap` with group zero and mode `0755`. Verify its bytes independently, including against the host adapter's compiled-in architecture selection. Retain the selected binary as `helper`. A previously reviewed managed digest can remain eligible on the same architecture after a manifest update. A copied system helper must still match the selected protected host binary.

### Packaged helpers

The application ships four Linux binaries and two macOS libraries. Installation uses the packaged bytes without a compiler. Bubblewrap is a [separately selected input](#managed-inputs).

| Packaged paths | Build and use |
| --- | --- |
| `linux/resources/workspace_view/view-{amd64,arm64}` | Install the matching executable as `workspace-view`. Link `view.c` and `dispatch.c` statically with musl and libfuse. Check the bundled libfuse 3.18.3 archive digest, apply `libfuse-cache-timeout.patch` and build with Meson and Ninja. |
| `linux/resources/link_check/link-check-{amd64,arm64}.so` | Install the matching `link-check.so`. Build `check.c` as a shared library targeting glibc 2.28. |
| `macos/compat/proxy_bridge.dylib` | Combine the proxy, trust, semaphore and cleanup bridge sources for compatible sandbox processes. |
| `macos/compat/census.dylib` | Build `census.c` separately for host directory inventory checks. |

From the repository root run `make -C src/loop/execution/sandbox/linux/resources verify-source` to compare all four Linux artifacts byte for byte with scratch builds using Zig 0.15.2. The [Linux recipe](../../src/loop/execution/sandbox/linux/resources/Makefile) also provides `verify` for packaged ELF checks and digests, and `rebuild` for intentional replacement.

Run `make -C src/loop/execution/sandbox/macos/compat verify-source` with SDK 27.2, Apple Clang `clang-2100.4.1.1` and linker `27106.1`. The [macOS recipe](../../src/loop/execution/sandbox/macos/compat/Makefile) compares both ad hoc signed universal libraries (arm64 and x86_64) byte for byte. For intentional changes use `rebuild` for the bridge or `rebuild-census` for the inventory library. Review the digest in [library.py](../../src/loop/execution/sandbox/macos/compat/library.py) for each changed library. See [native build inputs](development.md#native-build-inputs) for release and host checks.

### Linux syscall boundaries

On qualified Linux, an ordinary offline command can use IPv4 and IPv6 TCP and UDP loopback with its own descendants in one private network namespace. Start the server and client in the same command attempt. A later command gets another namespace. That namespace has no host or external network interface, route, bridge, forwarding path, or host proxy. When local network access is allowed, proxy-aware clients keep private loopback traffic inside that namespace while eligible external requests still use origin mediation.

A user `local-network deny` limit or administrator `deny_local_networks` restriction prevents the payload from creating IPv4 or IPv6 sockets. If exact HTTP(S) mediated egress is approved at the same time, the payload may create only IPv4 stream clients for its trusted attempt-bound loopback proxy. `bind`, `listen`, IPv6, and UDP remain denied. The proxy checks approved destinations independently and does not grant access to host-local services. A general network grant is unavailable while local networking is denied because it would expose host loopback. These local controls require an installed receiver with the matching native filter. Refresh an older installation before using a local deny.

Linux sandboxed commands can use `NETLINK_ROUTE` for interface discovery. Other socket families and netlink protocols are unavailable, including VSOCK and userspace netlink, even when network access is approved. Pathname and abstract Unix-domain socket creation and datagram socket pairs are unavailable. Ordinary pipes and connected Unix stream and sequenced-packet socket pairs remain available. The private network namespace isolates abstract Unix names.

Filesystem and socket-family controls deny access to host Unix sockets. An installation without these socket-family restrictions refuses sandboxed execution and requires a checked `/sandbox refresh` to install the protected enforcement update.

### macOS local sockets

On qualified macOS, `local_ipc: true` requests pathname Unix stream and datagram sockets beneath `LOOP_LOCAL_SOCKET_DIR`. The `network.local` decision defaults to `allow` and applies before setup. Loop refuses a combined `local_ipc: true` and `network: true` request before approval.

Backend selection and ordinary offline commands create no attachment. Loop creates that private directory on an owned 8 MiB RAM filesystem separate from the workspace and scratch, so an agent cannot relocate a host socket into the allowed path. Configure tools to place their sockets there. Ordinary `$TMPDIR` remains session scratch and is not a socket endpoint. Unix socket paths retain macOS's length limit, so tools using long socket names may need a shorter name.

The directory is removed after the attempt, and a later attempt cannot connect to it. Overlapping local-IPC and ingress attempts share one checked attachment with separate directories. The final lease attempts checked eject. A failed eject reports uncertainty and prevents reuse until recovery. The path rule denies agent-origin connections to host Unix sockets, host IP loopback and external IP destinations. A user or managed local-network deny removes the local socket grant.

A host process that learns the private path may connect inbound to a sandbox listener. This does not grant the sandbox access to host services and does not authenticate the peer for any protocol that needs peer identity. An unsandboxed host peer that knows the private path can deliberately pass a file descriptor to the sandbox. That host-origin delegation is outside the agent-origin isolation guarantee. Applications requiring peer identity must authenticate it themselves.

Loop can advertise local IPC before mounting the volume. A failed mount or native Unix exchange blocks the requested launch during preparation. Ordinary offline commands remain available. When a failed attachment reports no device, the running Loop instance retains its unique marker and attempts checked cleanup on close. Cleanup requires the exact marked RAM image and verified whole-disk identity. An abrupt Loop termination can leave a mounted or unmounted RAM image until checked manual recovery or reboot.

The current macOS backend does not offer scoped TCP or UDP loopback, since a general loopback grant can reach host services. An explicitly authorized general network grant has that broader reach.

### Additional process restrictions

On installed Linux, an unprivileged single-threaded command can apply an additional seccomp filter before creating threads or children through the ordinary `run_command` path. The backend declares this narrow `inner_seccomp` platform capability. It does not expose a separate model argument or grant. A filter applies to its installing thread and subsequently created children. A multithreaded runtime must synchronize existing threads and verify that synchronization succeeded before claiming a process-wide inner restriction.

The filter can remove syscall access but cannot replace Loop's outer AppArmor profile, filesystem mounts, effective network scope, descriptor filter, or cgroup supervision. A nested Bubblewrap or user-namespace runtime cannot create another user namespace or mount inside this backend, so Loop does not advertise general nested-container support. On macOS, Apple's `sandbox_init` contract refuses a new profile after a process is sandboxed, and children inherit the outer Seatbelt profile.

Both permissive and narrower second profiles fail in the current native backend. An independently sandboxed XPC service would require a separately packaged and qualified execution backend. A different inner runtime requires a separately provisioned isolated environment or host execution under [separate authorization](scope.md#direct-host-authorization). A parent sandbox can still prevent nested initialization after approval.

If the Linux receiver observes control input while spawn is stalled, it exits after a brief grace period, including when the client has half-closed its write side. An empty write half-close is not cancellation. The client reports an uncertain outcome because the receiver cannot confirm cleanup.

## Receiver preparation and attestation

Keep one protected installation at `/usr/local/libexec/loop/native`. The managed build places the archive’s `python/bin/python3.14` under `receiver-python/bin/python3.14`, the standard library at `receiver-python/lib/python314.zip` and an empty landmark at `receiver-python/lib/python3.14/lib-dynload/.loop-stdlib`. Build the ZIP once without privilege from regular `.py` files and `LICENSE.txt` under `python/lib/python3.14/`. Exclude `__pycache__`, `ensurepip`, `idlelib`, `pydoc_data`, `site-packages`, `test`, `tests`, `tkinter` and `turtledemo`. Deflate each source followed by its checked-hash, optimization-zero `.pyc` where applicable. Verify the isolated interpreter version, imports, prefix and search path after relocation.

Both choices retain the `loop-python` launcher and `python-path` containing the selected absolute executable path and LF in ASCII. Managed installations also retain `python.sha256`, one lowercase SHA-256 digest, two spaces, relative name and LF per installed file in executable then ZIP order. These digests bind the prepared files separately from the upstream archive digest.

Only after human review does privileged setup read the preopened stream. In managed mode read the executable and ZIP first, limited to 32 and 12 MiB respectively. System mode verifies the selected executable in place. Next read the ASCII JSON snapshot up to 34 MiB, require EOF and check the reviewed lengths and digests before privileged Python imports. The snapshot contains `runtime` (sorted retained names) and `contents` (relative names to hex bytes, using SHA-256 hex instead for the managed pair). Keep setup-only modules out of the retained runtime. The launcher checks managed checksums before starting the selected interpreter with `-I -S -B`.

Setup derives checked bytecode for the retained Loop modules with the selected interpreter and publishes `python-bytecode.json` before the cache files. It holds the interpreter `tag`, `sources` mapping relative source names to SHA-256 hex and `bytecode` mapping those same names to hex bytes. Partial cleanup can recover the original bytes independently of the current interpreter's cache tag. For large linked trees, the installed Linux receiver can batch the same no-follow inode checks under the original preparation deadline. An inconclusive batch goes through the ordinary verification and repair path.

Linux policy attestation requires the compiled policy bytes to match the kernel export. Loop requests raw policy with `--zstd-compress-level=0`. A legacy parser that explicitly rejects this option retries with its defaults under the original deadline. Either path must produce attestable uncompressed policy. The receiver can overlap its generation revalidation with compilation and mount planning. It requires the revalidation to succeed before launch.

### Installed receiver protocol

The following describes the installed Linux interface. Protocol compatibility matters across independently updated clients and retained receivers. An implementation with a different process layout must still preserve the [scope](scope.md), approval, enforcement and [job](jobs.md) guarantees.

Authenticate the retained generation, caller’s real and effective UID and GID, protected parent, ordinary listener ownership and mode `0600`. Require a positive peer PID with UID and GID zero on the connected Unix stream. Recheck socket identity and installation before sending content and after receiving the result. Check retained request fields, feature declarations and possible result versions before launch. Refuse missing enforcement rather than discarding an unsupported field.

Send ASCII `LOOP`, byte 1, an unsigned four-byte big-endian payload length and 1–65,536 bytes of UTF-8 JSON. Use compact separators, sorted keys, ASCII escaping, no nonfinite numbers and no duplicate keys. The only envelope keys are integer `schema` and object `request`. Start at schema 1. Only when identical source strings make that encoding too large can the sender omit `execution_source` and use schema 2. Restore the omitted field from `source`. Never truncate an oversized plan.

#### Receiver capabilities

Policy capabilities are `linux-native-v1` and `unix-host-isolation-v1`. A capability states what the receiver can enforce. Approval still comes from the current policy and bound request.

| Request feature | Required support |
| --- | --- |
| `workspace-executable-identities-v1` | Bind workspace executable identities. |
| `system-executable-alias-v1` | Bind system executable paths that differ from their targets. |
| `mediated-egress-v1` | Mediate approved origins. |
| `live-origin-review-v1` | Offer live review with mediation and the optional review field. |
| `owned-terminal-v1` | Transfer terminal ownership. |
| `sandbox-local-network-v1` | Enforce a local-network denial. |
| `live-output-beyond-capture-v1` | Continue streaming beyond the capture limit. |
| `native-hard-policy-v1` | Enforce hard resource policy on every request. |
| `protected-host-scratch-v1` | Separate protected host roots from scratch data. |
| `attempt-ingress-v1` | Publish an attempt-bound port. |
| `sandbox-exact-write-files-v1` | Support both optional exact write paths and their identities. |
| `hardlink-sources-v2` | Verify shared dependencies with the optional hardlink source identities. |
| `private-temporary-hardlink-sources-v1` | Support private temporary hardlink sources. |
| `filesystem-hardlink-sources-v1` | Verify matching hardlink names outside the account and private temporary directories using approved metadata-only sources. |
| `receiver-kernel-denials-v1` | Offer attempt-local kernel audit evidence with an authenticated cleanup verdict. |

Check supported schemas, required and optional keys and the corresponding features together. Refuse an incompatible plan before launch. A receiver accepting an optional key without its enforcing feature cannot satisfy the request.

Read declarations from the authenticated installation’s `loop/execution/sandbox/contracts.py`. Parse the Python syntax without importing it. Require a single top-level literal tuple assignment and no other stores to each name below. Permit up to 64 distinct values per tuple. Use integer versions 1–65,535 (exclude Booleans) and ASCII names of 1–100 characters. Only the features, optional fields and schema 2 omissions may be empty.

| Declaration | Current retained value |
| --- | --- |
| `NATIVE_REQUEST_SCHEMAS` | `(1, 2)`. Require baseline 1 and the selected version. |
| `NATIVE_RESULT_SCHEMAS` | `(1, 2)`. Every possible result must be understood by the client. |
| `NATIVE_POLICY_CAPABILITIES` | Both policy names above. |
| `NATIVE_REQUEST_FEATURES` | The feature names above. |
| `NATIVE_REQUEST_FIELDS` | All keys in the request dictionary. |
| `NATIVE_REQUEST_OPTIONAL_FIELDS` | Keys marked optional. |
| `NATIVE_REQUEST_SCHEMA2_ABSENT_FIELDS` | `("execution_source",)`. |

Check the sibling `linux/constants.py` against the exact client source digest. In `linux/seccomp.py` require unique literal `True` declarations for `NATIVE_UNIX_HOST_SOCKET_ISOLATION_V1` and `NATIVE_SCOPED_SOCKET_FAMILIES_V1`. Limit each inspected source to 1,600,000 bytes. Capability negotiation lets compatible application updates reuse an installation while rejecting a changed native interface or missing enforcement.

#### Request dictionary

A trailing question mark indicates an optional key in schema 1. Reject unknown keys. Represent paths as strings, rows as arrays and directory identities as objects with `path`, `device` and `inode`. Rebuild the selection and verify current identities before entry. The transmitted snapshot cannot grant access on its own.

| Group | Fields | Meaning |
| --- | --- | --- |
| Attempt | `source execution_source cwd workspace workspace_id attempt_id policy_version deadline runtime_timeout?` | Reviewed and executed text, directories, workspace key, canonical UUID, `linux-native-v1`, finite monotonic deadline and optional runtime bound. |
| Files | `read_roots write_roots read_context read_aliases _read_alias_identities automatic_tool_reads _identities path_roots git_create file_creation_mask` | Path arrays, nullable read context, alias rows of path, device, inode and target, directory identities, paired search roots, Git creation flag and permission bits. |
| Launch | `environment executable_identities workspace_executable_identities? generated_environment protected_instruction_names scratch_root scratch_data` | Key and value pairs, executable rows of name, two paths, device and inode, name lists, nullable scratch path and data flag. |
| Restrictions | `hardlink_source_identities? hard_denied_paths? protected_host_roots? permission_revision? write_files? _write_file_identities?` | Metadata-only directory identities, denied and protected paths, policy revision, exact write paths and corresponding path plus device/inode pair or null. |
| Connectivity | `network local_network? egress_origins? review_egress? ingress_port?` | Broad and local flags, approved origins, review flag and optional published port. |
| Delivery | `stream_output? cleanup_proof? kernel_denials? terminal?` | Request incremental output, a cleanup verdict, receiver audit evidence with cleanup proof, or terminal handling. |

Omit empty optional collections, default flags and absent runtime limits, revisions or ports. Omitted `local_network` is true. Other optional flags default false. Keep required empty arrays and nullable fields. Reconstruct the request against the live filesystem, restore the original attempt ID and require the serialized result to equal the canonicalized input. Even an explicit optional default that would serialize away fails this comparison.

If the request supplies `TMPDIR`, require an absolute canonical directory owned by the account with mode `0700`. Check it at creation and again when the installed receiver restores the request. An explicit `scratch_root` must equal `TMPDIR`. This binds the directory independently of each process’s temporary root. Without that binding, require a direct child of the validating process’s resolved temporary directory. Reject a changed directory identity even when the replacement has the same owner and mode.

The qualification probe and [Linux file search](files.md#search-files) bind their own short-lived directories with `scratch_data=false`. Binding alone neither relaxes private-name protections nor enables a private `/tmp` mapping. A request rejected before a result is returned gives the client no proof of safe completion.

For ordinary `run_command`, `workspace_id` on this private channel is the workspace path string. Use `read_context` for the plain-language scope explanation, or null without one. Keep policy-approved paths in `read_roots` and omit the client-only `policy_read_roots` classification. Sort environment pairs by name. Build `_identities` in first-occurrence order from cwd, workspace, read roots, write roots, exact write parents, alias parents, alias targets, resolved search directories and TMPDIR. Include scratch here even though its identity is excluded from [remembered consent](scope.md#saved-sandbox-signature).

For example, the following fields show an absent `report.json` in `/work`, with `PATH=/work` and no other selected directories except session scratch. The device and inode numbers are illustrative. With process umask `0022`, the wire integer is 18. Read exactly one octal `Umask` entry from `/proc/self/status`, require 0–511 and apply it before the payload runs.

```json
{
  "workspace": "/work", "workspace_id": "/work", "cwd": "/work",
  "write_roots": [], "write_files": ["/work/report.json"],
  "_write_file_identities": [["/work/report.json", null]],
  "_identities": [
    {"path": "/work", "device": 8, "inode": 101},
    {"path": "/scratch", "device": 8, "inode": 102}
  ],
  "scratch_root": "/scratch", "read_context": null,
  "file_creation_mask": 18, "git_create": false
}
```

For an existing eligible file use `["/work/report.json", [8, 103]]` as its row. With a normal existing repository, `git_write: false` keeps the example’s write roots. True changes them to `["/work/.git"]` and inserts that directory’s identity before scratch. Both cases retain `git_create: false`. There is no wire `git_write` flag. See [linked worktrees and creation](scope.md#git-and-side-effects).

#### Delivery and receipt

With no cancellation, mediation or terminal channel, close only the write half after sending the request. A half-close is not cancellation. A cancel byte of zero requests settlement. Await the outcome even if cancellation raced with exit. Use the original deadline plus a fixed five seconds for delivery and cleanup. Partial output does not extend it.

Before the result, handle only negotiated controls. `T` opens terminal input. `E` opens [mediated egress](network.md#live-review-races) after binding the approved revision. An `O` frame has ASCII `1` for stdout or `2` for stderr, a four-byte big-endian length and 1–32,768 bytes of valid UTF-8. Reassemble split frames before delivery. A partial control, unknown marker or missing receipt fails the exchange.

Control markers are single ASCII bytes. Encode the following integers unsigned, most significant byte first. Send each complete frame without interleaving. The first `{` at a frame boundary begins the final JSON receipt, which runs to EOF without a length prefix.

| Channel | Frame after readiness | Response or effect |
| --- | --- | --- |
| Terminal | `I`, two-byte length, 1–4,096 bytes of UTF-8 input | Write input to the owned terminal. |
| Terminal | `Z`, two-byte rows, two-byte columns | Require each dimension in 1–500. |
| Terminal | `F` or `X` | Write byte 4 for EOF or 3 for interrupt. |
| Mediation | `H`, `P` or `U` followed by the eight-byte approved revision | Heartbeat, pause new connections or resume. Echo the revision after `h`, `p` or `u` respectively. |
| Mediation | `R` followed by a newer eight-byte revision | Revoke the bridge and cancel the attempt. Reply with `A`, that revision and ASCII `1` for confirmed closure or `0` for unconfirmed closure. |
| Live review | Receiver sends `Q`, one-byte ticket (1–32), one-byte length (1–255), canonical ASCII origin | Refuse duplicate tickets or origins. Reply on the live lease with `D`, the same ticket and a binary byte, 1 for allow or 0 for deny. |

Bind the policy lease before the first heartbeat and send subsequent heartbeats every half second. A two-second lapse in acknowledgements stops renewal and requests cancellation. The receiver independently enforces heartbeat expiry. The client can read the original receiver's cleanup result for up to five seconds after detecting the lapse, within the original delivery deadline. A missing or invalid result leaves cleanup unconfirmed. An origin review can wait independently. Heartbeats cannot extend the separate two-second deadline for a matching revocation acknowledgement.

A final JSON object of at most 24,131,072 bytes carries exactly `schema`, the original `attempt_id` and `result`. The receiver emits version 1 unless a request opts into receiver audit evidence and the completed result carries an observed denial with verified cleanup. Only `completed` has a signed 32-bit exit code. The other wire outcomes are `unavailable`, `denied`, `timed_out`, `cancelled`, `stale` and `invalid`. The `unsupported` outcome is local.

The following version 1 `result` has all required keys. A nonzero process exit still means the supervisor observed completion.

```json
{
  "outcome": "completed", "exit_code": 1,
  "stdout": "", "stderr": "Missing input\n",
  "stdout_discarded": 0, "stderr_discarded": 0,
  "detail": "", "observed_denial": "", "possible_effects": true, "failure_context": ""
}
```

Limit each stream to one million characters, diagnostic strings to 2,000 characters each and discard counts to nonnegative signed 64-bit values or null for unknown. `possible_effects` is Boolean. Negotiated `cleanup_verified` is Boolean or null. A receipt with the wrong identity or shape cannot establish success, cleanup or permission to replay.

Version 2 adds `diagnostic_status` (`unknown`, `available` or `unavailable`) and `diagnostic_source` (`unknown`, `macos-kernel-log`, `linux-kernel-journal` or `linux-kernel-audit`). Omit both in version 1 and interpret them as unknown. Reject an observed denial with unavailable diagnostics. A known source requires both available diagnostics and an observed denial. On the installed Linux channel, accept receiver audit evidence only on its opted-in, completed result with a concrete cleanup verdict. Journal evidence originates in the ordinary client.

#### Linux attempt audit

The fixed Linux dispatcher can subscribe to kernel audit multicast before starting the ordinary receiver. Its capability bound includes `CAP_AUDIT_READ` for this subscription. It revokes that capability from the bounding, permitted, effective and inheritable sets before starting the audit worker, registrar or ordinary receiver. A non-dumpable worker with empty capabilities and a syscall allowlist owns the raw socket. It verifies the kernel sender and the AppArmor namespace, service cgroup hash and timestamp. Only bounded path denial candidates reach the ordinary receiver, through a private descriptor excluded from the payload. The worker exits before the receiver proves cgroup cleanup.

The subscription needs the Linux audit multicast and kernel SHA-256 interfaces. It works with the host audit journal socket disabled. Refresh Loop’s protected installation to add the dispatcher capability. If qualification advertised audit evidence and a compatible earlier receiver is now installed, preflight can drop the audit request field before sending the command. The ordinary request still has to pass the receiver’s enforcement and capability checks. A client that predates the new service attestation needs the matching Loop update before using the refreshed receiver. A local multicast queue overflow can drop individual records while the subscription continues to accept later records. An unavailable mailbox, lost records, unavailable clocks or denials without a representable target can leave no receiver evidence. Journal observation remains available independently. The reported records corroborate failure output under [host fallback rules](scope.md#harness-owned-host-fallback).

## Attempt-local synchronization

On macOS, the native socket qualification runs with the system runtime in a private temporary workspace. It shares the command’s preparation deadline. The payload is launched with its own reviewed paths and alias checks.

An approved macOS local-IPC attempt without host publication supplies `LOOP_SYNC_SOCKET` alongside the local socket directory. A workload can explicitly select a client that uses this separate Unix stream endpoint for named counters. Loop protects the endpoint and its directory from sandboxed writes and permits outbound connections only to the exact path. Separate attempts with scoped local IPC receive their own endpoint and cannot connect through that grant. The host-side broker handles synchronization data in memory. It offers no file access, process operations, or external network forwarding. Workloads select their own client integration. Local IPC alone keeps raw POSIX named semaphores denied.

On Linux, ordinary named POSIX semaphores use the attempt’s private `/dev/shm`. On macOS, Loop provides the POSIX named semaphore API through its compatibility library to executables that load it. Processes in the same attempt share a private namespace that Loop removes at cleanup. On macOS 14.4 and later, waiting uses the kernel’s shared address wait. Supported systems before 14.4 use short sleep intervals while a counter is unavailable. The raw host semaphore API remains restricted by default.

Executables that refuse loader injection or bypass the library need the reviewed `process_pools` service if they require the raw API, and a protected administrator policy can disable both choices. [Workspace permissions](scope.md#optional-sandbox-capabilities).

### Process pool service

The optional macOS `process_pools` service permits the host semaphore API with Seatbelt’s same-sandbox owner filter. Host processes and attempts share names and capacity. A command can observe name collisions and may access or unlink another same-user attempt’s object when its owner is gone. The backend leaves objects in place after forced termination because it cannot safely identify abandoned host names. [Apple XNU semaphore implementation](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/kern/posix_sem.c).

### Private counter protocol

The following protocol belongs to the attempt-local `LOOP_SYNC_SOCKET` broker. The optional raw host service has a separate namespace and lifetime.

Send one ASCII JSON array per request, followed by a newline, and read its response before sending another. Each request is at most 512 bytes including the newline. A response is `[0, result]` on success or `[errno, null]` on failure. Each of the seven commands uses a case-sensitive name or a connection-owned opaque handle.

| Request | Result on success |
| --- | --- |
| `["create", name, value, maximum]` | Create a named counter and obtain a handle. |
| `["open", name]` | Obtain or retain a handle for an existing name. |
| `["unlink", name]` | Remove the name and return `null`. Existing handles stay valid. |
| `["acquire", handle]` | Decrease the counter and return `true`, or return `false` if empty. |
| `["release", handle]` | Increase the counter and return `true`. A release above the maximum fails. |
| `["value", handle]` | Return the current count. |
| `["detach", handle]` | Drop one reference and return `true`. |

Names contain 1 to 128 ASCII letters, digits, underscores, or hyphens, with an optional leading slash. Counter limits are integers from zero to 2,147,483,647, and the initial value must fit the requested limit. Each attempt supports up to 512 counters and 64 simultaneous client connections, and each connection can retain up to 4,096 references to a counter. Disconnect drops all of that connection's references. An unlinked counter is released when its final reference closes.

Command completion or cancellation retires the broker and every reference even if a detached descendant survives. A controller death closes the socket descriptors and loses the in-memory namespace. A restarted Loop creates a fresh endpoint and namespace. The existing macOS RAM attachment can require separate checked cleanup after abrupt controller termination.

Linux sandboxed commands cannot use `recvmsg` or `recvmmsg` because those calls can receive file descriptors with host authority. Some programs use them for ordinary network data. For example, `dig` over UDP fails inside the sandbox, while `dig +tcp` works when network access is approved.

## Linux mounts and retirement

Linux preserves a selected, authenticated system executable's `/etc/alternatives` link without exposing the rest of that directory. A selected system link that needs another unmounted path cannot be prepared. Requesting an authorized scope that contains the required path may make it available.

Linux TLS clients can list the sandbox's `/etc/ssl/certs` directory offline. In the default scope it contains only the authenticated public CA bundle when installed. Individual host certificates and private keys stay outside this mount. Hard path denials also apply to the bundle and its directory.

### Linux workspace view

The view keeps ordinary checkout changes live while separating newly generated directory trees that can contain names such as `.agents/skills`. It requires workspace write scope, a working directory under the workspace, disjoint scratch, access to the root `.agentignore`, a usable FUSE device, advertised kernel passthrough and suitable mount topology. A descendant mount or missing support leaves ordinary native protections in force. Exact file grants, additional nested write roots, exposed scratch ancestry or lack of private same-device backing can prevent separate output staging even when a view is available.

For routing, read the root manifest without following a link. Require a stable, single-link regular file owned by root or the account, at most 65,536 bytes, with no world writes or group writes outside the primary group. Invalid UTF-8 or any line beginning with `!` disables routing. Accept only whole lines like `products/` or `/products/` with one component of ASCII letters, digits, dot, underscore or hyphen. Exclude dot and parent, private names, protected file or directory prefixes and denied targets. This narrow grammar is independent of [discovery matching](files.md#search-files).

Creating a matching directory can use the private backing tree. A regular file of the same spelling stays ordinary. Keep shared verified inodes read-only while allowing authorized name replacement. Ordinary files retain their native backing for shared mappings and locks. A confined registrar binds backing descriptors to this FUSE connection. Record locks retain distinct owners until close. The current view permits 14 concurrent blocking record-lock waits, returning `ENOLCK` for another contended wait so two handlers remain free to release locks. Increasing that bound requires preserving progress for release operations.

The internal payload entry marker is ASCII `LOOP_PAYLOAD_` followed by the attempt ID and a single LF at the beginning of stdout. Accumulate the complete prefix before forwarding output, then strip it. A missing marker on ordinary completion invalidates entry. Cancellation and timeout remain distinct.

Publish a nonempty stage only after verified cleanup and successful mediator closure where applicable, with the marker present and native capture status `COMPLETED`. A nonzero shell exit can still publish. A `CANCELLED` or `TIMED_OUT` capture skips publication even if every byte drained and cleanup was verified. A cancellation signal arriving after capture can leave `COMPLETED` intact. Check the actual outcome and inspect ordinary live writes separately.

Under the publication and writer locks, reject unsafe overlap or ambiguous competing authority. Recheck the physical workspace, all staged names and types, current manifest authority, absent destinations and space in the bounded identity inventory. Inspect staged roots and destination names without following links. Even a dangling destination symlink occupies the name. Record device and inode for live views. Rename roots in name order without replacement. A late failure can leave earlier roots committed. Return an invalid outcome with possible effects and cleanup verified. The detail names the committed roots after `Generated output was partially published. Committed roots: `. Keep competing entries intact and never infer rollback from a failed result.

The publication inventory holds at most 65,536 bytes. Each 16-byte record contains the device and inode in that order as unsigned 64-bit integers in native byte order. Reject a partial record or an overfull inventory.

### Installation records

For a fresh setup choose `native_` followed by the 32 lowercase hex digits of a UUIDv4. Reserve the full available generation budget before publishing policy. The protected `reservations/<generation>` contains the name, `30` and `14680064` as three LF-terminated ASCII lines. One profile serves the namespace bootstrap. A second generation cannot take capacity while the first remains reserved, including after interrupted setup.

Stage immutable runtime files, load and attest policy, retain the compiled exports and publish the fixed units. Write `receipt.json` then `management.json` before activation. Both use sorted-key ASCII JSON. The receipt contains integer `schema` 1 and `files`, mapping each of `helper`, `parser`, `limiter`, `apparmor`, `bootstrap`, `receiver`, `compiler_lock`, `cache_lock`, `socket_unit` and `service_unit` to an absolute `path` and lowercase hex `sha256`. The management record binds that receipt and keeps the original identities for checked removal. Neither record proves that the listener works.

The retained Linux generation uses a protected, nonwritable `management.json` of at most 65,536 bytes. Read unique JSON keys, integer schema 1 and the exact fields below. Reject Booleans in integer positions. A file binding has exactly `path` (string), `identity` (seven nonnegative integers in order of device, inode, mode, link count, size, modification and change time in nanoseconds) and `sha256` (64 lowercase hexadecimal digits). Verify the protected ancestry, identity and bytes against the original binding before trusting a file.

| Key | Value |
| --- | --- |
| `schema` | 1 |
| `config` | Generation name in `generation`, integer `uid` and `gid`, bindings for `receiver`, `slice` and `reservation`. |
| `files` | Bindings for `receiver`, `socket_unit` and `service_unit`. |
| `lock`, `compiler_lock`, `helper` | One binding each. |
| `artifacts` | 1–256 relative names mapped to their bindings under the record’s parent. Reject parent traversal, absolute names, the management filename and mismatched paths. |
| `namespace` | Positive device and inode pair for the kernel policy namespace. |
| `policies` | Namespace to profile to artifact name. |
| `compiled`, `source` | Names in the bound artifact inventory. |

Keep the receiver beside the record. Check the directory tree against the record, artifacts, local lock and reservation paths and their parent directories. Build the expected parent set once and check the deadline during the live walk. Reject unknown entries or more than 256 entries. Partial reads for checked retirement can retain original identities of missing owned files. Require the exact shared locks even then. Never admit a launch from a partial inventory.

### Listener and services

Let `P` stand for `loopgen_<generation>`. Publish `P.slice`, `P.socket` and `P@.service` as fixed UTF-8 fragments with LF endings and mode `0444` under `/run/systemd/system`. Bind their exact bytes and check effective systemd properties. Listen on the Unix stream `/run/P.socket` with the installing user’s UID and GID, mode `0600`, backlog 16, up to 32 connections, `Accept=yes` and `RemoveOnStop=yes`. Each connection starts its own service. Closing the listener must leave accepted workloads confined.

The current service uses `Type=exec`, `ExitType=main` and `ExecStart=/usr/local/libexec/loop/native/workspace-view dispatch <uid> <gid>`. Start the fixed dispatcher as root with a bounding set of `CAP_SETUID`, `CAP_SETGID`, `CAP_SETPCAP` and `CAP_SYS_ADMIN`. Keep ambient capabilities empty and `NoNewPrivileges=yes`. A separate registrar drops to the ordinary IDs, retaining only `CAP_SYS_ADMIN` under a dedicated syscall filter for backing registration. The receiver path uses `setpriv` to drop to the ordinary IDs and clear supplementary groups and capabilities before `loop-python receiver` starts `loop_receiver.py`. Without the view the template uses `setpriv` directly and omits `CAP_SYS_ADMIN`.

Use the connected socket for stdin and stdout and the journal for stderr. Start in `/` with umask `0077`. Keep services in `P.slice` with protected, nondelegated cgroups and memory pressure watching off. Kill remaining members with SIGKILL on receiver exit. Verify emptiness before policy retirement.

### Activation checks

Under the management lock, cap activation at five seconds. Recompile the named attachment under the compiler lock and verify the loaded policy tree and attachment. Publish the exact units and reload systemd. Require matching loaded IDs and fragment paths, no drop-ins, no pending reload and no transient units.

1. Check the socket settings, stop `P.socket` and require `inactive/dead`, no control group and no listener path, even a dangling link. Require `systemctl cat` of the service template to equal its absolute path prefixed by `# `, LF and the exact fragment.
2. Accept at most 32 distinct instance records. Each must match the template, slice, delegation and exit settings, be `inactive` or `failed`, have zero main and control PIDs and no control group. Require no queued generation jobs. A live instance blocks reopening. Leave its confinement and capacity intact.
3. Start an inactive slice only after proving its group absent. Require an active, nondelegated slice tracked at `/P.slice`. Verify recursive emptiness from the protected cgroup v2 domain’s `populated 0` event. Recheck policy and pinned files.
4. Start the socket. Require `active/listening`, the exact socket type, owner, group and mode above, and either no control group with proven absence or an empty `/system.slice/P.socket`. Recheck bindings and deadline. If start or verification fails, allow up to five additional seconds to stop just the listener and verify closure. Report both failures if closure also fails.

### Boot recovery and removal

After checked activation install `/etc/systemd/system/loop-native-boot.service` and a relative link to it from `multi-user.target.wants`. Reload systemd. The oneshot runs `/usr/local/libexec/loop/native/loop-python boot` after `apparmor.service`, remains active on success and retries failures after five seconds with a three-start limit in ten minutes.

Hold the management lock while checking durable inventory, recreating missing volatile fragments and restoring policy without replacing an enforcing profile. Publish and revalidate the boot binding, then reload systemd. For an inactive, dead slice without a control group, stop the socket, verify listener closure and check jobs, instances and recursive idleness around starting the slice. Require the active slice and matching cgroup before starting the socket. Ambiguous tracking stops recovery.

An optional current-boot record at `/run/loopgen_<generation>.boot` binds recreated volatile units. Use a protected file of mode `0444` up to 4,096 bytes. Require exactly `schema` (integer 1), `generation` (matching name, ASCII letter followed by up to 127 letters, digits or underscores), `record` (management file digest), `boot` (current kernel boot ID), `namespace` (current device and inode) and `files` (bindings for `slice_unit`, `socket_unit`, `service_unit`). Rebinding preserves each original path, digest, mode and link count. Only initial-host root can perform boot recovery. Invalid boot evidence stops admission.

Automatic boot recovery requires the `/run` filesystem to support unnamed temporary files and atomic `linkat` publication. If those facilities are unavailable, Loop cannot restore the installation and refuses sandboxed execution.

Clients with an older snapshot-matching rule can reject the new installation even when their command protocol is unchanged. Use an updated Loop client with the new installation. Refreshing the healthy installation solely for an older client would replace the new architecture.

Removal refuses while sandboxed commands or their descendants are live. An attempted removal can still block new commands and invalidate results from commands already running. After commands finish, retry removal or refresh in the main app. Loop keeps those commands confined and does not retry them automatically. Even successful removal retains protected inactive lock and capacity directories for subsequent setup. See [maintenance scope](maintenance.md#offline-actions).

Linux creates request-specific sandbox profiles and automatically reclaims them after their owning Loop service and its descendants have exited. Completed requests do not accumulate toward the profile limit. When all slots are occupied by live commands, a new request waits within its existing deadline for capacity. Temporary contents remain isolated and search copies remain read-only. Loop protects its own workloads during profile retirement. Another application must not transition its processes into Loop's managed profiles, because removing such a profile can leave those processes unconfined.
