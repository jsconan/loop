"""Coordinate sandbox execution and separately approved host retries."""

from __future__ import annotations

import asyncio
import json
import math
import os
import subprocess
import threading
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import partial
from pathlib import Path
from time import get_clock_info, perf_counter
from typing import Protocol
from uuid import uuid4

from .. import constants
from ..configuration import CONFIG_YOLO_HOST_FALLBACK_PATH
from ..interaction import ActivityCompletion, Interaction, notify_activity, prompt_with_context
from ..permissions import (
    Action,
    ApprovalChoice,
    Decision,
    Operation,
    PermissionManager,
    ProcessBoundary,
    ProcessTarget,
)
from ..sandbox_catalog import SANDBOX_OPTIONS
from ..telemetry import telemetry_audit
from ..utils import (
    ProcessCaptureStatus,
    kill_process_group,
    open_selected_parent,
    read_bounded_stream,
    sha256_digest,
    supervise_process,
)
from ..utils.process import is_finite_deadline
from .sandbox import CommandProcessResult, SandboxBackend, SandboxOutcome, SandboxRequest
from .sandbox.constants import (
    HOME_ENVIRONMENT_VARIABLE,
    LANG_ENVIRONMENT_VARIABLE,
    MINIMAL_SYSTEM_PATH,
    OUTPUT_DIRECTORY_ENVIRONMENT_VARIABLE,
    PATH_ENVIRONMENT_VARIABLE,
    SYSTEM_LOCALE,
    TEMP_ENVIRONMENT_VARIABLE,
    TMP_ENVIRONMENT_VARIABLE,
    TMPDIR_ENVIRONMENT_VARIABLE,
    WORKSPACE_ROOT_ENVIRONMENT_VARIABLE,
    XDG_CACHE_HOME_ENVIRONMENT_VARIABLE,
)


class CommandActivityEvent(StrEnum):
    """Name command telemetry events copied to the application audit.

    The permission manager persists host completion and failure directly.
    """

    SANDBOX_STARTED = "sandbox.started"
    SANDBOX_ABORTED = "sandbox.aborted"
    SANDBOX_COMPLETED = "sandbox.completed"
    HOST_STARTED = "host_command.started"
    HOST_ABORTED = "host_command.aborted"


def _prepare_command_output(request: SandboxRequest) -> None:
    """Create a fresh private output directory under the admitted scratch identity."""
    scratch = request.scratch_root
    if scratch is None:
        return
    output = request.output_directory(scratch)
    if request.denies_path(output):
        raise ValueError("Command output storage is denied by policy.")
    with open_selected_parent(output) as parent:
        if not request.directory_matches_descriptor(scratch, parent):
            raise ValueError("Command scratch changed before output directory creation.")
        os.mkdir(output.name, constants.PRIVATE_DIRECTORY_MODE, dir_fd=parent)


def _check_command_deadlines(request: SandboxRequest, timeout: float | None) -> None:
    """Reject invalid request deadlines or optional execution budgets before authorization."""
    if not is_finite_deadline(request.deadline) or (
        timeout is not None and (not is_finite_deadline(timeout) or timeout <= 0)
    ):
        raise ValueError("Command deadline must be finite and execution timeout positive.")


def command_deadline(timeout: float, preparation_seconds: float = 0) -> float:
    """Calculate a runtime deadline while retaining the native preparation budget.

    Args:
        timeout (float): Positive finite runtime budget in seconds.
        preparation_seconds (float): Separate preparation budget, or zero for none.

    Returns:
        float: Absolute monotonic deadline for the combined budgets.

    Raises:
        ValueError: The deadline is not finite or loses the preparation budget to rounding.
    """
    preparation_deadline = time.monotonic() + preparation_seconds
    deadline = preparation_deadline + timeout
    if not is_finite_deadline(deadline):
        raise ValueError("Renewed command deadline must be finite.")
    if preparation_seconds and abs((deadline - timeout) - preparation_deadline) > max(
        math.ulp(preparation_deadline),
        get_clock_info("monotonic").resolution,
    ):
        raise ValueError("Renewed command deadline cannot represent the preparation budget.")
    return deadline


def _renew_command_deadline(
    request: SandboxRequest,
    timeout: float | None,
    *,
    preparation_seconds: float = 0,
) -> SandboxRequest:
    """Renew an approved request's budget without admitting an overflowed deadline."""
    if timeout is None:
        return request
    deadline = command_deadline(timeout, preparation_seconds)
    return replace(
        request,
        deadline=deadline,
        runtime_timeout=timeout if preparation_seconds else request.runtime_timeout,
    )


class HostCommandExecutor(Protocol):
    """Run an explicitly approved host command through the host process supervisor."""

    def run_host_command(
        self,
        request: HostCommandRequest,
        *,
        cancellation_event: threading.Event | None = None,
        output_observer: Callable[[str, str], None] | None = None,
    ) -> CommandProcessResult:
        """Run one exact, separately approved host request.

        Args:
            request (HostCommandRequest): Exact approved command and effective environment.
            cancellation_event (threading.Event | None): Optional signal requesting child cleanup.
            output_observer (Callable[[str, str], None] | None): Optional complete-output sink.

        Returns:
            CommandProcessResult: Bounded host process result.
        """


class LocalHostCommandExecutor:
    """Supervise only a separately approved, unrestricted host shell request."""

    def run_host_command(
        self,
        request: HostCommandRequest,
        *,
        cancellation_event: threading.Event | None = None,
        output_observer: Callable[[str, str], None] | None = None,
    ) -> CommandProcessResult:
        """Capture one approved host process within its bound deadline.

        Args:
            request (HostCommandRequest): Exact host command approved by the user.
            cancellation_event (threading.Event | None): Optional signal requesting child cleanup.
            output_observer (Callable[[str, str], None] | None): Optional complete-output sink.

        Returns:
            CommandProcessResult: Bounded process output and exit or timeout outcome.

        Raises:
            ValueError: The command deadline is not finite.
        """
        if not is_finite_deadline(request.deadline):
            raise ValueError("Command deadline must be finite.")
        if time.monotonic() >= request.deadline:
            return CommandProcessResult(SandboxOutcome.TIMED_OUT)
        if cancellation_event is not None and cancellation_event.is_set():
            return CommandProcessResult(SandboxOutcome.CANCELLED)
        process = subprocess.Popen(
            [constants.SHELL_COMMAND_PATH, constants.SHELL_COMMAND_OPTION, request.source],
            cwd=request.cwd,
            env=dict(request.environment),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            close_fds=True,
            start_new_session=True,
        )
        capture = supervise_process(
            process,
            request.deadline,
            terminate=kill_process_group,
            reader=read_bounded_stream,
            thread_factory=threading.Thread,
            cancel_event=cancellation_event,
            preserve_newlines=True,
            output_observer=output_observer,
        )
        if capture.status is ProcessCaptureStatus.UNAVAILABLE:
            incomplete = capture.stdout_discarded is None or capture.stderr_discarded is None
            return CommandProcessResult(
                SandboxOutcome.UNAVAILABLE,
                stdout=capture.stdout,
                stderr=capture.stderr,
                stdout_discarded=capture.stdout_discarded,
                stderr_discarded=capture.stderr_discarded,
                detail="Host output capture failed."
                if incomplete
                else "Host child pipes unavailable.",
                possible_effects=True,
            )
        return CommandProcessResult(
            SandboxOutcome(capture.status.value),
            exit_code=capture.exit_code,
            stdout=capture.stdout,
            stderr=capture.stderr,
            stdout_discarded=capture.stdout_discarded,
            stderr_discarded=capture.stderr_discarded,
            possible_effects=capture.status is not ProcessCaptureStatus.COMPLETED,
        )


@dataclass(frozen=True)
class HostCommandRequest:
    """Carry only the separately authorized unrestricted process context.

    Args:
        source (str): Exact translated POSIX shell source bound to the host warning.
        cwd (Path): Exact bound working directory.
        workspace (Path): Exact bound workspace root.
        workspace_id (str): Exact selected workspace identity.
        environment (tuple[tuple[str, str], ...]): Exact effective environment bound to approval.
        deadline (float): Fresh monotonic host execution deadline.
    """

    source: str
    cwd: Path
    workspace: Path
    workspace_id: str
    environment: tuple[tuple[str, str], ...]
    deadline: float

    @staticmethod
    def shell_environment(workspace: Path, scratch: Path, path: str | None) -> dict[str, str]:
        """Build the minimal environment shared by reviewed host commands.

        Args:
            workspace (Path): Bound project directory.
            scratch (Path): Bound private temporary directory.
            path (str | None): The current host PATH, or None for the system default.

        Returns:
            dict[str, str]: Explicit environment for the host child.
        """
        return {
            PATH_ENVIRONMENT_VARIABLE: MINIMAL_SYSTEM_PATH if path is None else path,
            LANG_ENVIRONMENT_VARIABLE: SYSTEM_LOCALE,
            WORKSPACE_ROOT_ENVIRONMENT_VARIABLE: str(workspace),
            TMPDIR_ENVIRONMENT_VARIABLE: str(scratch),
            TMP_ENVIRONMENT_VARIABLE: str(scratch),
            TEMP_ENVIRONMENT_VARIABLE: str(scratch),
            XDG_CACHE_HOME_ENVIRONMENT_VARIABLE: str(scratch / "cache"),
        }

    @classmethod
    def from_sandbox(cls, request: SandboxRequest) -> HostCommandRequest:
        """Create a separate host request from freshly checked retry context.

        Args:
            request (SandboxRequest): Fresh retry context matching the issued offer.

        Returns:
            HostCommandRequest: Minimal exact host process request.
        """
        return cls(
            request.execution_source,
            request.cwd,
            request.workspace,
            request.workspace_id,
            request.environment,
            request.deadline,
        )


@dataclass(frozen=True)
class HostCommandOffer:
    """Present a single-use opportunity to request unrestricted execution.

    Args:
        token (str): Unpredictable identifier for this offer.
        request (SandboxRequest): Exact command context offered for retry.
        failure (CommandProcessResult | None): Sandbox failure behind the offer, or None for an
            explicitly requested host command.
        warning (str): Full user-facing host execution warning.
        tool_id (str): Original execution tool identity used for policy checks. Defaults to
            ``run_command`` for callers constructing an offer directly.
        policy_revision (int | None): Authority at offer creation; absent offers cannot launch.
        harness_review (bool): Use the owning foreground call's fallback approval path
            independently of direct tool eligibility.
    """

    token: str
    request: SandboxRequest
    failure: CommandProcessResult | None
    warning: str
    tool_id: str = "run_command"
    policy_revision: int | None = None
    harness_review: bool = False


@dataclass(frozen=True)
class CommandAttempt:
    """Return an authorized sandbox result and any reviewable host offer.

    Args:
        result (CommandProcessResult | None): Sandboxed attempt, or None when permission was denied.
        offer (HostCommandOffer | None): Single-use offer after an eligible sandbox failure.
    """

    result: CommandProcessResult | None
    offer: HostCommandOffer | None


class CommandExecutionCoordinator:
    """Enforce distinct sandbox and host approval paths for one application session.

    Args:
        backend (SandboxBackend): Native sandbox implementation selected by the application.
        host_executor (HostCommandExecutor): Host supervisor used after explicit approval.
        permissions (PermissionManager): Dedicated sandbox command permission authority.
        interaction (Interaction | None): Actual user prompt surface, or None in headless mode.
        auto_approval (bool): Whether ordinary prompts use automatic input. This does not
            authorize host execution; trusted YOLO is a distinct permission-manager decision.
        host_recovery_revision (Callable[[], int | None] | None): Independent hint eligibility
            reader, or None to use the permission manager.
        host_audit (Callable[..., None] | None): Thread-safe host audit callback, or None to use
            the permission manager.
        host_fallback_revision (Callable[[], int | None] | None): Thread-safe reader of the
            trusted harness fallback revision. Defaults to the permission manager's reader.
        start_activity (Callable[[], ActivityCompletion | None] | None): Optional thread-safe
            terminal activity factory for admitted command execution.
    """

    _backend: SandboxBackend
    _host_executor: HostCommandExecutor
    _permissions: PermissionManager
    _interaction: Interaction | None
    _auto_approval: bool
    _offers: dict[str, HostCommandOffer]
    _host_audit: Callable[..., None]
    _host_recovery_revision: Callable[[], int | None]
    _host_fallback_revision: Callable[[], int | None]
    _start_activity: Callable[[], ActivityCompletion | None] | None

    def __init__(
        self,
        backend: SandboxBackend,
        host_executor: HostCommandExecutor,
        permissions: PermissionManager,
        interaction: Interaction | None,
        *,
        auto_approval: bool = False,
        host_audit: Callable[..., None] | None = None,
        host_recovery_revision: Callable[[], int | None] | None = None,
        host_fallback_revision: Callable[[], int | None] | None = None,
        start_activity: Callable[[], ActivityCompletion | None] | None = None,
    ) -> None:
        self._backend = backend
        self._host_executor = host_executor
        self._permissions = permissions
        self._interaction = interaction
        self._auto_approval = auto_approval
        self._offers = {}
        self._host_audit = host_audit or permissions.record_host_boundary
        self._host_recovery_revision = host_recovery_revision or permissions.host_recovery_revision
        self._host_fallback_revision = host_fallback_revision or permissions.host_fallback_revision
        self._start_activity = start_activity

    def _execute_with_activity(
        self,
        request: SandboxRequest,
        tool_id: str,
        run: Callable[[], CommandProcessResult],
        *,
        started_event: CommandActivityEvent,
        aborted_event: CommandActivityEvent,
        offer_id: str | None = None,
    ) -> tuple[CommandProcessResult, float]:
        """Observe an admitted command only while the execution backend owns it."""
        audit_fields = {
            "workspace_id": request.workspace_id,
            "attempt_id": request.attempt_id,
            "tool_name": tool_id,
        }
        if offer_id is not None:
            audit_fields["offer_id"] = offer_id
        telemetry_audit(started_event.value, **audit_fields)
        complete = notify_activity(self._start_activity)
        started = perf_counter()
        try:
            result = run()
        except BaseException as error:
            duration = perf_counter() - started
            telemetry_audit(
                aborted_event.value,
                duration_seconds=duration,
                **audit_fields,
            )
            failure = (
                "interrupted"
                if isinstance(error, (KeyboardInterrupt, asyncio.CancelledError))
                else "failed"
            )
            notify_activity(complete, duration, failure)
            raise
        duration = perf_counter() - started
        failure = None
        if isinstance(result, CommandProcessResult):
            match result.outcome:
                case SandboxOutcome.COMPLETED:
                    if result.exit_code != 0:
                        failure = f"failed (exit {result.exit_code})"
                case SandboxOutcome.TIMED_OUT:
                    failure = "timed out"
                case SandboxOutcome.CANCELLED:
                    failure = "cancelled"
                case outcome:
                    failure = f"failed ({outcome.value})"
        notify_activity(complete, duration, failure)
        return result, duration

    def run_sandboxed(
        self,
        request: SandboxRequest,
        tool_id: str,
        *,
        prelaunch_failure: CommandProcessResult | None = None,
        reason: str | None = None,
        prepared_access: bool = False,
        execution_timeout: float | None = None,
        cancellation_event: threading.Event | None = None,
        admission_cancellation_event: threading.Event | None = None,
        on_admitted: Callable[[], bool | str | None] | None = None,
        output_observer: Callable[[str, str], None] | None = None,
        terminal_input: Callable[[], bytes | None] | None = None,
        egress_authority: object | None = None,
        review_origin: Callable[[str, int, threading.Event], bool] | None = None,
        sandbox_admission: (
            Callable[..., AbstractContextManager[SandboxRequest | None]] | None
        ) = None,
        host_fallback: Callable[[SandboxRequest, CommandProcessResult], str | None] | None = None,
    ) -> CommandAttempt:
        """Run the sandbox attempt and bind any eligible host review to its approval.

        Args:
            request (SandboxRequest): Exact approved command, policy, and path identities.
            tool_id (str): Registered execution tool identity used for permission evaluation.
            prelaunch_failure (CommandProcessResult | None): Typed startup capability failure to
                return without invoking the backend. Integrity or support failures require no
                command approval and have no host recovery offer.
            prepared_access (bool): Require an exact approval for automatically prepared access.
            reason (str | None): Explanation for additional sandbox authority.
            execution_timeout (float | None): Runtime seconds starting at native launch, with a
                separate 60-second preparation ceiling after approval. None preserves the
                caller's absolute deadline.
            cancellation_event (threading.Event | None): Optional run cancellation signal.
            admission_cancellation_event (threading.Event | None): Original run stop signal
                checked until a detached job is admitted; later signals do not cancel that job.
            on_admitted (Callable[[], bool | str | None] | None): Callback after approval and
                prelaunch validation. False or a refusal detail blocks native admission.
            output_observer (Callable[[str, str], None] | None): Bounded native output sink.
            terminal_input (Callable[[], bytes | None] | None): Transient control frames for an
                approved receiver-owned terminal.
            egress_authority (object | None): Thread-safe restricted egress authority, or None
                to use the permission manager.
            review_origin (Callable[[str, int, threading.Event], bool] | None): Request owner
                review of a new destination while the command call and mediator remain active.
            sandbox_admission (Callable[..., AbstractContextManager[SandboxRequest | None]] |
                None): Thread-safe native admission retained across owner-loop handoff, or None
                to use the manager. Accepts request, revision and cancellation event.
            host_fallback (Callable[[SandboxRequest, CommandProcessResult], str | None] | None):
                Trusted fallback evidence selector using the admitted native request, or None for
                the legacy offer path.

        Returns:
            CommandAttempt: Sandboxed result and optional unexecuted host offer.

        Raises:
            ValueError: A deadline is not finite or cannot preserve the preparation budget.
        """
        _check_command_deadlines(request, execution_timeout)
        if admission_cancellation_event is not None and admission_cancellation_event.is_set():
            return CommandAttempt(CommandProcessResult(SandboxOutcome.CANCELLED), None)
        if prelaunch_failure is not None and prelaunch_failure.outcome in {
            SandboxOutcome.INVALID,
            SandboxOutcome.STALE,
            SandboxOutcome.UNSUPPORTED,
        }:
            return CommandAttempt(prelaunch_failure, None)
        reason_argument = {"reason": reason} if reason is not None else {}
        approved_revision: list[int] = []
        duration_seconds = None
        admitted_request = None
        admit = sandbox_admission or self._permissions.sandbox_attempt
        runtime_roots = getattr(self._backend, "system_read_roots", ())
        authorized = self._permissions.authorize_sandboxed_command(
            request,
            tool_id=tool_id,
            interaction=self._interaction,
            approved_revision=approved_revision,
            runtime_read_roots=runtime_roots if isinstance(runtime_roots, tuple) else (),
            **({"prepared_access": True} if prepared_access else {}),
            **reason_argument,
        )
        request = _renew_command_deadline(
            request,
            execution_timeout,
            preparation_seconds=constants.COMMAND_PREPARATION_SECONDS,
        )
        if not request.paths_are_current():
            result = CommandProcessResult(
                SandboxOutcome.STALE,
                detail="Approved path identity changed before launch.",
            )
        elif not authorized:
            return CommandAttempt(None, None)
        elif time.monotonic() >= request.deadline:
            result = CommandProcessResult(
                SandboxOutcome.TIMED_OUT,
                detail="Command deadline expired before launch.",
            )
        elif (
            cancellation_event is not None
            and cancellation_event.is_set()
            or admission_cancellation_event is not None
            and admission_cancellation_event.is_set()
        ):
            result = CommandProcessResult(SandboxOutcome.CANCELLED)
        elif prelaunch_failure is not None:
            result = prelaunch_failure
            if (
                host_fallback is not None
                and not result.possible_effects
                and len(approved_revision) == 1
            ):
                # Even without a native launch, a host retry needs the current hard path policy.
                with admit(
                    request,
                    approved_revision[0],
                    cancellation_event or threading.Event(),
                ) as bound:
                    admitted_request = bound
        elif len(approved_revision) != 1:
            result = CommandProcessResult(
                SandboxOutcome.INVALID,
                detail="Approved policy revision is unavailable.",
            )
        elif not self._permissions.sandbox_policy_revision_current(approved_revision[0]):
            result = CommandProcessResult(
                SandboxOutcome.STALE,
                detail="Permission policy changed before launch.",
            )
        else:
            admission = on_admitted() if on_admitted is not None else None
            if admission is False or isinstance(admission, str):
                result = CommandProcessResult(
                    SandboxOutcome.STALE,
                    detail=admission
                    if isinstance(admission, str)
                    else "Command authority changed before launch.",
                )
            else:
                output_argument = (
                    {"output_observer": output_observer} if output_observer is not None else {}
                )
                if terminal_input is not None:
                    output_argument["terminal_input"] = terminal_input
                cancellation = cancellation_event or threading.Event()
                with admit(request, approved_revision[0], cancellation) as bound:
                    admitted_request = bound
                    if bound is None:
                        result = CommandProcessResult(
                            SandboxOutcome.STALE,
                            detail="Permission policy changed before launch.",
                        )
                    else:
                        try:
                            _prepare_command_output(bound)
                        except OSError, RuntimeError, ValueError:
                            result = CommandProcessResult(
                                SandboxOutcome.INVALID,
                                detail="Private command output directory could not be prepared.",
                            )
                        else:
                            authority = (
                                {
                                    "policy_authority": egress_authority or self._permissions,
                                    "approved_revision": approved_revision[0],
                                }
                                if request.egress_origins
                                or request.ingress_port is not None
                                or review_origin
                                else {}
                            )
                            result, duration_seconds = self._execute_with_activity(
                                bound,
                                tool_id,
                                partial(
                                    self._backend.run,
                                    bound,
                                    cancellation_event=cancellation,
                                    **authority,
                                    **output_argument,
                                    **(
                                        {"review_origin": review_origin}
                                        if review_origin is not None
                                        else {}
                                    ),
                                ),
                                started_event=CommandActivityEvent.SANDBOX_STARTED,
                                aborted_event=CommandActivityEvent.SANDBOX_ABORTED,
                            )
        telemetry_audit(
            CommandActivityEvent.SANDBOX_COMPLETED.value,
            workspace_id=request.workspace_id,
            attempt_id=request.attempt_id,
            tool_name=tool_id,
            outcome=result.outcome.value,
            exit_code=result.exit_code,
            duration_seconds=duration_seconds,
        )
        harness_reason = (
            host_fallback(admitted_request, result)
            if host_fallback is not None
            and admitted_request is not None
            and request.scratch_root is not None
            and request.source == request.execution_source
            and not (request.terminal or request.egress_origins or request.ingress_port is not None)
            and all(
                SANDBOX_OPTIONS.get(name, {}).get("metadata_only")
                for name in request.backend_options
            )
            else None
        )
        if harness_reason is None and (
            result.outcome not in {SandboxOutcome.UNAVAILABLE, SandboxOutcome.DENIED}
            or result.possible_effects
            or request.egress_origins
            or request.ingress_port is not None
        ):
            return CommandAttempt(result, None)
        fallback_revision = self._host_fallback_revision()
        if fallback_revision is None or (
            harness_reason is not None and fallback_revision != approved_revision[0]
        ):
            return CommandAttempt(result, None)
        recovery_revision = (
            fallback_revision if harness_reason is not None else self._host_recovery_revision()
        )
        if recovery_revision is None:
            return CommandAttempt(result, None)
        warning = PermissionManager.host_retry_prompt(
            request.source,
            result.outcome.value,
            result.exit_code,
            result.possible_effects,
            harness_reason if harness_reason is not None else result.failure_context,
        )
        if harness_reason is not None:
            if result.outcome is SandboxOutcome.COMPLETED:
                warning += f"\n{harness_reason}"
            warning += (
                f"\nWorking directory: {json.dumps(str(request.cwd))}"
                "\nThis one-time host run uses the host PATH and "
                "keeps any enclosing OS restrictions."
            )
        elif request.execution_source != request.source:
            warning += f"\nExecuted command: {json.dumps(request.execution_source)}"
        offer = HostCommandOffer(
            str(uuid4()),
            admitted_request if harness_reason is not None else request,
            result,
            warning,
            tool_id,
            recovery_revision,
            harness_review=harness_reason is not None,
        )
        self._offers[offer.token] = offer
        telemetry_audit(
            "host_command.offered",
            workspace_id=request.workspace_id,
            attempt_id=request.attempt_id,
            command_hash=sha256_digest(request.source),
            offer_id=offer.token,
            failure=result.outcome.value,
            harness_review=offer.harness_review,
        )
        self._record_host_boundary(
            "host_command.offered",
            offer,
            outcome=result.outcome.value,
            source="sandbox_fallback" if offer.harness_review else None,
        )
        return CommandAttempt(result, offer)

    def request_host_command(
        self,
        request: SandboxRequest,
        tool_id: str,
        reason: str,
        *,
        execution_timeout: float | None = None,
        cancellation_event: threading.Event | None = None,
        output_observer: Callable[[str, str], None] | None = None,
    ) -> CommandProcessResult | None:
        """Request one explicit host run with fresh consent or an exact trusted grant.

        Args:
            request (SandboxRequest): Exact command and bound process context.
            tool_id (str): Registered tool identity used for host policy evaluation.
            reason (str): Model-supplied explanation for needing unrestricted execution.
            execution_timeout (float | None): Optional execution budget after approval.
            cancellation_event (threading.Event | None): Optional cancellation signal.
            output_observer (Callable[[str, str], None] | None): Optional complete-output sink.

        Returns:
            CommandProcessResult | None: Host result, or None if authorization fails.

        Raises:
            ValueError: If the explanation or deadline is invalid.
        """
        _check_command_deadlines(request, execution_timeout)
        if not reason.strip():
            raise ValueError("An unrestricted host request requires a reason.")
        warning = (
            f"Command: {json.dumps(request.source)}\n"
            f"Executed command: {json.dumps(request.execution_source)}\n"
            f"Working directory: {json.dumps(str(request.cwd))}\n"
            f"Agent-supplied reason: {json.dumps(reason)}\n"
            "The sandbox restrictions do not apply. The command runs with the host user's "
            "authority, subject to independent OS and outer-environment restrictions. It can "
            "read private files, change files outside the workspace, and use the network. "
            "No prior result is bound to this request; prior effects are unknown. "
            "Previous attempts may already have had effects; running again may repeat them. "
            "Remembered grants match source, not script contents or dependencies. "
            "A user grant applies across workspaces with the same relative working directory."
        )
        offer = HostCommandOffer(
            str(uuid4()),
            request,
            None,
            warning,
            tool_id,
            self._permissions.evaluate_with_revision(())[1],
        )
        self._offers[offer.token] = offer
        self._record_host_boundary("host_command.offered", offer)
        return self.retry_host_command(
            offer,
            request,
            execution_timeout=execution_timeout,
            cancellation_event=cancellation_event,
            output_observer=output_observer,
        )

    def handoff_host_offer(
        self,
        offer: HostCommandOffer,
    ) -> Callable[[CommandExecutionCoordinator], None]:
        """Create a single-use handoff that retains the issued offer and no user interaction.

        Args:
            offer (HostCommandOffer): Harness-owned offer to move between tool invocations.

        Returns:
            Callable[[CommandExecutionCoordinator], None]: Transfer to the current reviewer.
        """
        issued_offers = self._offers

        def transfer(reviewer: CommandExecutionCoordinator) -> None:
            """Move only the offer issued for this attempt."""
            issued = issued_offers.pop(offer.token, None)
            if issued == offer and offer.harness_review:
                reviewer._offers[offer.token] = issued

        return transfer

    def retry_host_command(
        self,
        offer: HostCommandOffer,
        current_request: SandboxRequest,
        *,
        execution_timeout: float | None = None,
        cancellation_event: threading.Event | None = None,
        output_observer: Callable[[str, str], None] | None = None,
        on_authorized: Callable[[], bool] | None = None,
        on_admitted: Callable[[], None] | None = None,
    ) -> CommandProcessResult | None:
        """Approve an unchanged offer and launch at most one host process.

        Args:
            offer (HostCommandOffer): Previously issued, unused host retry offer.
            current_request (SandboxRequest): Freshly resolved command context at approval time.
            execution_timeout (float | None): Execution budget in seconds to start after host
                approval. Defaults to preserving the caller's absolute deadline.
            cancellation_event (threading.Event | None): Optional run cancellation signal.
            output_observer (Callable[[str, str], None] | None): Optional complete-output sink.
            on_authorized (Callable[[], bool] | None): Final authority gate before recording
                approval; False refuses the host attempt.
            on_admitted (Callable[[], None] | None): Notify the owner before host execution.

        Returns:
            CommandProcessResult | None: Host result after approval, or None when no launch occurs.

        Raises:
            ValueError: The request deadline or renewed execution deadline is not finite.
        """
        _check_command_deadlines(current_request, execution_timeout)
        issued = self._offers.pop(offer.token, None)
        ambient_path = os.environ.get("PATH")
        if (
            issued != offer
            or offer.policy_revision
            != (
                self._permissions.evaluate_with_revision(())[1]
                if offer.failure is None
                else self._host_fallback_revision()
            )
            or self._host_identity(current_request) != self._host_identity(offer.request)
            or not offer.request.paths_are_current()
            or not current_request.paths_are_current()
        ):
            telemetry_audit(
                "host_command.stale",
                workspace_id=offer.request.workspace_id,
                attempt_id=offer.request.attempt_id,
                offer_id=offer.token,
            )
            self._record_host_boundary("host_command.stale", offer)
            return None
        if cancellation_event is not None and cancellation_event.is_set():
            self._record_host_boundary("host_command.cancelled", offer)
            return None
        host_tools = (
            dict.fromkeys((offer.tool_id, "request_host_command"))
            if offer.harness_review
            else (offer.tool_id,)
        )
        host_operations = tuple(
            Operation(
                tool_id=tool_id,
                action=Action.PROCESS_EXECUTE,
                target=ProcessTarget.shell(
                    source,
                    cwd=str(current_request.cwd),
                    boundary=ProcessBoundary.HOST,
                ),
            )
            for tool_id in host_tools
            for source in dict.fromkeys((current_request.source, current_request.execution_source))
        )
        evaluate = (
            partial(self._permissions.evaluate_with_revision, host_fallback=True)
            if offer.harness_review
            else self._permissions.evaluate_with_revision
        )
        host_policy, policy_revision = evaluate(host_operations)
        if policy_revision != offer.policy_revision:
            self._record_host_boundary("host_command.stale", offer)
            return None
        if offer.failure is not None and not offer.harness_review and self._permissions.yolo:
            telemetry_audit(
                "host_command.denied",
                workspace_id=offer.request.workspace_id,
                attempt_id=offer.request.attempt_id,
                offer_id=offer.token,
                source="yolo_requires_separate_explicit_request",
            )
            self._record_host_boundary(
                "host_command.denied",
                offer,
                source="yolo_requires_separate_explicit_request",
            )
            return None
        if host_policy.decision is Decision.DENY:
            telemetry_audit(
                "host_command.denied",
                workspace_id=offer.request.workspace_id,
                attempt_id=offer.request.attempt_id,
                offer_id=offer.token,
                source="policy",
            )
            self._record_host_boundary("host_command.denied", offer, source="policy")
            return None
        policy_requests_fresh_approval = host_policy.decision is Decision.ASK and any(
            source.startswith(("rule:", "managed:human:")) for source in host_policy.sources
        )
        fresh_approval = offer.harness_review or policy_requests_fresh_approval
        automatic_fallback = (
            offer.harness_review
            and not policy_requests_fresh_approval
            and self._permissions.yolo_auto_approve_host_fallback_enabled
        )
        reusable = (
            offer.failure is not None
            and offer.failure.outcome in {SandboxOutcome.UNAVAILABLE, SandboxOutcome.DENIED}
            and not offer.failure.possible_effects
            and not fresh_approval
        )
        rule = self._permissions.matching_host_command_rule(current_request) if reusable else None
        trusted = (
            self._permissions.matching_trusted_host_command_rule(
                current_request.source,
                current_request.cwd,
                offer.tool_id,
                workspace=current_request.workspace,
                environment=current_request.shell_environment(),
            )
            if offer.failure is None
            and current_request.source == current_request.execution_source
            and not fresh_approval
            else None
        )
        grantable = (
            offer.failure is None
            and not fresh_approval
            and self._permissions.can_remember_host_command(current_request, offer.tool_id)
        )
        if trusted is not None:
            answer = "trusted"
            if self._interaction is not None:
                self._interaction.info(offer.warning)
        elif rule is not None:
            answer = "rule"
        elif self._permissions.yolo and not fresh_approval:
            answer = "yolo"
            if self._interaction is not None:
                self._interaction.warning(offer.warning)
        elif (
            self._auto_approval
            or self._interaction is None
            or getattr(self._interaction, "supports_fresh_host_approval", False) is not True
        ):
            telemetry_audit(
                "host_command.denied",
                workspace_id=offer.request.workspace_id,
                attempt_id=offer.request.attempt_id,
                offer_id=offer.token,
                source="fresh_input_unavailable",
            )
            self._record_host_boundary(
                "host_command.denied",
                offer,
                source="fresh_input_unavailable",
            )
            return None
        elif automatic_fallback:
            answer = "yolo_host_fallback"
            self._interaction.warning(
                f"{offer.warning}\nApproved by trusted {CONFIG_YOLO_HOST_FALLBACK_PATH}.",
            )
        else:
            warning = offer.warning
            if not (reusable or grantable):
                warning += "\nThis host command requires fresh approval each time."
            choices, index = self._permissions.host_retry_choices(reusable, trusted=grantable)
            full = False
            while True:
                answer = prompt_with_context(
                    self._interaction,
                    "Run this exact command without the OS sandbox?",
                    intro=(
                        warning + f"\nWorking directory: {json.dumps(str(current_request.cwd))}"
                        if full
                        else warning
                    ),
                    choices=choices,
                    index=index,
                    expired=cancellation_event.is_set
                    if offer.harness_review and cancellation_event is not None
                    else None,
                    offer_message=True,
                )
                if answer != "details":
                    if answer not in choices:
                        answer = "deny"
                    break
                full = not full
                choices = {
                    **choices,
                    "details": "Show reduced scope" if full else "Show full scope",
                }
                index = {**index, "details": "R" if full else "F"}
        if cancellation_event is not None and cancellation_event.is_set():
            self._record_host_boundary("host_command.cancelled", offer)
            return None
        allowed_answers = {"approve"}
        if reusable:
            allowed_answers.update({"session", "rule"})
        if trusted is not None:
            allowed_answers.add("trusted")
        if self._permissions.yolo and offer.failure is None and not fresh_approval:
            allowed_answers.add("yolo")
        if automatic_fallback:
            allowed_answers.add("yolo_host_fallback")
        if grantable:
            allowed_answers.update({"trust_session", "trust_workspace", "trust_user"})
        if answer not in allowed_answers:
            telemetry_audit(
                "host_command.denied",
                workspace_id=offer.request.workspace_id,
                attempt_id=offer.request.attempt_id,
                offer_id=offer.token,
            )
            self._record_host_boundary("host_command.denied", offer, source="interactive")
            return None
        # A refreshed context still belongs to the attempt that issued this offer.
        if current_request.attempt_id != offer.request.attempt_id:
            current_request = replace(current_request, attempt_id=offer.request.attempt_id)
        current_request = _renew_command_deadline(current_request, execution_timeout)
        authority_current = (
            current_request.paths_are_current()
            and time.monotonic() < current_request.deadline
            and (
                rule is None
                or self._permissions.matching_host_command_rule(current_request) == rule
            )
            and (
                trusted is None
                or self._permissions.matching_trusted_host_command_rule(
                    current_request.source,
                    current_request.cwd,
                    offer.tool_id,
                    workspace=current_request.workspace,
                    environment=current_request.shell_environment(),
                )
                == trusted
            )
        )
        current_policy, current_revision = evaluate(host_operations)
        if (
            not authority_current
            or os.environ.get("PATH") != ambient_path
            or current_policy.decision is Decision.DENY
            or current_revision != policy_revision
        ):
            telemetry_audit(
                "host_command.stale",
                workspace_id=offer.request.workspace_id,
                attempt_id=offer.request.attempt_id,
                offer_id=offer.token,
            )
            self._record_host_boundary("host_command.stale", offer)
            return None
        if on_authorized is not None and not on_authorized():
            telemetry_audit(
                "host_command.stale",
                workspace_id=offer.request.workspace_id,
                attempt_id=offer.request.attempt_id,
                offer_id=offer.token,
            )
            self._record_host_boundary("host_command.stale", offer)
            return None
        if cancellation_event is not None and cancellation_event.is_set():
            self._record_host_boundary("host_command.cancelled", offer)
            return None
        if answer == "session":
            rule = self._permissions.remember_host_command_rule_if_current(
                current_request,
                policy_revision,
            )
            if rule is None:
                telemetry_audit(
                    "host_command.stale",
                    workspace_id=offer.request.workspace_id,
                    attempt_id=offer.request.attempt_id,
                    offer_id=offer.token,
                )
                self._record_host_boundary("host_command.stale", offer)
                return None
        elif answer.startswith("trust_"):
            scope = ApprovalChoice(answer.removeprefix("trust_"))
            installation = self._permissions.remember_trusted_host_command_rule_if_current(
                current_request,
                scope,
                policy_revision,
            )
            if installation is None:
                self._record_host_boundary("host_command.stale", offer)
                return None
            trusted, policy_revision = installation
        final_policy, final_revision = evaluate(host_operations)
        if (
            final_policy.decision is Decision.DENY
            or final_revision != policy_revision
            or not current_request.paths_are_current()
            or (
                trusted is not None
                and self._permissions.matching_trusted_host_command_rule(
                    current_request.source,
                    current_request.cwd,
                    offer.tool_id,
                    workspace=current_request.workspace,
                    environment=current_request.shell_environment(),
                )
                != trusted
            )
        ):
            telemetry_audit(
                "host_command.stale",
                workspace_id=offer.request.workspace_id,
                attempt_id=offer.request.attempt_id,
                offer_id=offer.token,
            )
            self._record_host_boundary("host_command.stale", offer)
            return None
        approval_source = (
            answer if answer in {"rule", "trusted", "yolo", "yolo_host_fallback"} else "interactive"
        )
        telemetry_audit(
            "host_command.approved",
            workspace_id=offer.request.workspace_id,
            attempt_id=offer.request.attempt_id,
            offer_id=offer.token,
            source=approval_source,
            rule_id=(trusted or rule).id if trusted is not None or rule is not None else None,
        )
        self._record_host_boundary(
            "host_command.approved",
            offer,
            source=approval_source,
            rule_id=(trusted or rule).id if trusted is not None or rule is not None else None,
        )
        try:
            host_request = HostCommandRequest.from_sandbox(current_request)
            if on_admitted is not None:
                on_admitted()
            if cancellation_event is not None and cancellation_event.is_set():
                self._record_host_boundary("host_command.cancelled", offer)
                return None
            if offer.harness_review:
                # The offer validator required a bound scratch root and unmodified shell source.
                scratch = current_request.scratch_root
                host_output = replace(current_request, attempt_id=str(uuid4()))
                try:
                    _prepare_command_output(host_output)
                except OSError, RuntimeError, ValueError:
                    self._record_host_boundary(
                        "host_command.execution_failed",
                        offer,
                        source="output_preparation",
                    )
                    return CommandProcessResult(
                        SandboxOutcome.INVALID,
                        detail="Private host command output directory could not be prepared.",
                    )
                environment = HostCommandRequest.shell_environment(
                    current_request.workspace,
                    scratch,
                    ambient_path,
                )
                environment[HOME_ENVIRONMENT_VARIABLE] = str(scratch)
                environment[OUTPUT_DIRECTORY_ENVIRONMENT_VARIABLE] = str(
                    host_output.output_directory(scratch),
                )
                host_request = replace(host_request, environment=tuple(environment.items()))
            automatic_authority_current = (
                not automatic_fallback or self._permissions.yolo_auto_approve_host_fallback_enabled
            )
            legacy_retry_current = (
                offer.failure is None
                or offer.harness_review
                or self._host_fallback_revision() == final_revision
            )
            admission_policy, admission_revision = evaluate(host_operations)
            if (
                admission_policy.decision is Decision.DENY
                or admission_revision != final_revision
                or os.environ.get("PATH") != ambient_path
                or not current_request.paths_are_current()
                or not automatic_authority_current
                or not legacy_retry_current
            ):
                self._record_host_boundary("host_command.stale", offer)
                return None
            host_arguments = {}
            if cancellation_event is not None:
                host_arguments["cancellation_event"] = cancellation_event
            if output_observer is not None:
                host_arguments["output_observer"] = output_observer
            result, duration_seconds = self._execute_with_activity(
                current_request,
                offer.tool_id,
                partial(self._host_executor.run_host_command, host_request, **host_arguments),
                started_event=CommandActivityEvent.HOST_STARTED,
                aborted_event=CommandActivityEvent.HOST_ABORTED,
                offer_id=offer.token,
            )
        except Exception:
            failed_event = "host_command.execution_failed"
            telemetry_audit(
                failed_event,
                workspace_id=offer.request.workspace_id,
                attempt_id=offer.request.attempt_id,
                offer_id=offer.token,
            )
            self._record_host_boundary(failed_event, offer)
            raise
        executed_event = "host_command.executed"
        outcome = exit_code = None
        if isinstance(result, CommandProcessResult):
            outcome = result.outcome.value
            exit_code = result.exit_code
        telemetry_audit(
            executed_event,
            workspace_id=offer.request.workspace_id,
            attempt_id=offer.request.attempt_id,
            offer_id=offer.token,
            tool_name=offer.tool_id,
            outcome=outcome,
            exit_code=exit_code,
            duration_seconds=duration_seconds,
        )
        self._record_host_boundary(
            executed_event,
            offer,
            outcome=outcome,
            exit_code=exit_code,
            duration_seconds=duration_seconds,
        )
        return result

    def _record_host_boundary(
        self,
        event_name: str,
        offer: HostCommandOffer,
        *,
        source: str | None = None,
        rule_id: str | None = None,
        outcome: str | None = None,
        exit_code: int | None = None,
        duration_seconds: float | None = None,
    ) -> None:
        """Write a minimized durable record for one host offer or execution boundary."""
        self._host_audit(
            event_name,
            offer.request.execution_source,
            attempt_id=offer.request.attempt_id,
            offer_id=offer.token,
            source=source,
            rule_id=rule_id,
            outcome=outcome,
            tool_name=offer.tool_id if duration_seconds is not None else None,
            exit_code=exit_code,
            duration_seconds=duration_seconds,
        )

    @staticmethod
    def _host_identity(request: SandboxRequest) -> SandboxRequest:
        """Bind the complete reviewed context except its renewable deadline and attempt ID."""
        return replace(request, deadline=0.0, attempt_id="", runtime_timeout=None)
