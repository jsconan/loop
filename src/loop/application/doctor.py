"""Diagnose application readiness without starting model work."""

import asyncio
import logging
import signal
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from ..backend import BackendConnectionError, BackendError, OpenAIBackend
from ..configuration import ConfigurationManager
from ..errors import Problem, ProblemException, log_problem
from ..execution.sandbox import SandboxCommands, SandboxHealth
from ..interaction import Interaction
from ..permissions import PermissionPolicyStatus
from ..telemetry import telemetry_span
from ..utils import ShutdownRequested, run_in_worker_async

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Diagnostic:
    """Describe one local or provider diagnostic.

    Args:
        check (str): Stable name of the checked component.
        state (str): Ready, warning, error, or skipped.
        detail (str): Sanitized observation and suggested next action when applicable.
    """

    check: str
    state: Literal["ready", "warning", "error", "skipped"]
    detail: str


def permission_diagnostic(status: PermissionPolicyStatus) -> Diagnostic:
    """Summarize live policy readiness without disclosing rules or approvals.

    Args:
        status (PermissionPolicyStatus): Policy owner's detached status.

    Returns:
        Diagnostic: Readiness and relevant permission inspection guidance.
    """
    if not status.ready:
        return Diagnostic(
            "Permissions",
            "error",
            "Permission policy needs recovery. Inspect /permissions show for the affected scope.",
        )
    details = []
    if status.temporary_default_scopes:
        scopes = " and ".join(status.temporary_default_scopes)
        details.append(
            f"Using temporary defaults for {scopes} permissions. "
            "Repair the saved policy, then run /permissions reload.",
        )
    if status.sandbox_option_blocks:
        details.append("Some saved sandbox capabilities are blocked. Inspect /permissions show.")
    state = "warning" if details else "ready"
    if not details:
        details.append("Policy is ready.")
    if status.managed is not None:
        details.append("Administrator policy is active.")
    if status.yolo:
        details.append("Automatic approvals are active.")
    if status.host_eligible:
        details.append("Separately approved direct host execution is enabled.")
    return Diagnostic("Permissions", state, " ".join(details))


class Doctor:
    """Check readiness and offer native repair through the existing management owner.

    Args:
        configuration (ConfigurationManager | None): Loaded configuration, or None if invalid.
        sandbox (SandboxCommands): Host sandbox inspection and reviewed management.
        permissions (Callable[[], Diagnostic]): Read-only permission check for this entry point.
        qualified (Callable[[], bool] | None): Live sandbox qualification, if a runtime owns one.
    """

    _configuration: ConfigurationManager | None
    _sandbox: SandboxCommands
    _permissions: Callable[[], Diagnostic]
    _qualified: Callable[[], bool] | None

    def __init__(
        self,
        configuration: ConfigurationManager | None,
        sandbox: SandboxCommands,
        permissions: Callable[[], Diagnostic],
        *,
        qualified: Callable[[], bool] | None = None,
    ) -> None:
        self._configuration = configuration
        self._sandbox = sandbox
        self._permissions = permissions
        self._qualified = qualified

    async def inspect_async(
        self,
        *,
        startup: bool = False,
        offline: bool = False,
    ) -> tuple[tuple[Diagnostic, ...], SandboxHealth]:
        """Check readiness without mutating configuration or asking for confirmation.

        Args:
            startup (bool): Limit checks to backend and sandbox readiness already needed at launch.
            offline (bool): Leave the backend network probe disabled.

        Returns:
            tuple[tuple[Diagnostic, ...], SandboxHealth]: Ordered findings and native repair state.
        """
        with telemetry_span(metadata={"operation": "application.doctor", "startup": startup}):
            backend, sandbox = await asyncio.gather(
                self._backend_async(offline),
                run_in_worker_async(self._sandbox_health, not startup),
            )
            diagnostics = [_sandbox_diagnostic(sandbox), backend]
            if not startup:
                diagnostics[:0] = (
                    self._configuration_diagnostic(),
                    await run_in_worker_async(self._permissions),
                )
            return tuple(diagnostics), sandbox

    def _configuration_diagnostic(self) -> Diagnostic:
        """Describe the active settings and any remaining recovery action."""
        if self._configuration is None:
            return Diagnostic(
                "Configuration",
                "error",
                "Settings could not load. Check the user and workspace TOML files.",
            )
        if self._configuration.using_recovery_defaults:
            return Diagnostic(
                "Configuration",
                "warning",
                "Using temporary settings. Repair the saved configuration, "
                "then run /config reload.",
            )
        return Diagnostic("Configuration", "ready", "Effective settings are valid.")

    async def show_async(
        self,
        interaction: Interaction,
        *,
        startup: bool = False,
        fix: bool = False,
        offline: bool = False,
    ) -> bool:
        """Present findings and optionally offer one reviewed native repair.

        Args:
            interaction (Interaction): Human-facing interaction.
            startup (bool): Show only actionable startup findings.
            fix (bool): Offer a native repair if the current check identifies one.
            offline (bool): Leave the backend network probe disabled.

        Returns:
            bool: Whether the checks report a usable environment after any accepted repair.
        """
        findings, sandbox = await self.inspect_async(startup=startup, offline=offline)
        can_repair = (
            fix and sandbox.repair is not None and interaction.supports_fresh_host_approval is True
        )
        for finding in findings:
            detail = sandbox.detail if can_repair and finding.check == "Sandbox" else finding.detail
            message = f"{finding.check} [{finding.state}] {detail}"
            if finding.state in {"warning", "error"}:
                interaction.warning(message)
            elif not startup:
                interaction.info(message)
        if not can_repair:
            healthy = sandbox.state == "ready"
        elif startup:
            # Startup owns the terminal on this thread. Interrupt the blocking review
            # directly instead of asking the event loop to cancel a waiting task.
            previous = signal.signal(signal.SIGINT, signal.default_int_handler)
            try:
                healthy = self.repair(sandbox, interaction)
            finally:
                signal.signal(signal.SIGINT, previous)
        else:
            healthy = await run_in_worker_async(self.repair, sandbox, interaction)
        return healthy and all(
            finding.state != "error" for finding in findings if finding.check != "Sandbox"
        )

    async def startup_async(self, interaction: Interaction) -> None:
        """Offer startup repairs while keeping the session available on diagnostic failure.

        Args:
            interaction (Interaction): Direct application interaction before conversation input.

        Raises:
            KeyboardInterrupt: The user interrupted the direct terminal review.
            ShutdownRequested: The application received a termination signal.
        """
        try:
            await self.show_async(interaction, startup=True, fix=True)
        except ShutdownRequested:
            raise
        except Exception as error:  # noqa: BLE001 - diagnostics must not hold up the conversation.
            problem = Problem(
                code="diagnostic.startup_incomplete",
                title="Startup diagnostics incomplete",
                detail="Continuing with the capabilities Loop can verify. Retry with /app doctor.",
                severity="warning",
                operation="application.doctor",
            )
            log_problem(_LOGGER, problem, error)
            interaction.report(problem)

    def repair(self, health: SandboxHealth, interaction: Interaction) -> bool:
        """Offer the observed native repair synchronously and recheck readiness afterward.

        Args:
            health (SandboxHealth): Observed native health with an applicable repair.
            interaction (Interaction): Direct human interface used for native review.

        Returns:
            bool: Whether reviewed management completed and the sandbox is ready.
        """
        if health.repair is None:
            return health.state == "ready"
        interaction.info(
            "Preparing sandbox setup for your review. Decline the repair to continue.",
        )
        try:
            completed = self._sandbox.manage(health.repair, interaction)
        except ProblemException as error:
            log_problem(_LOGGER, error.problem, error)
            interaction.report(error.problem)
            return False
        if not completed:
            interaction.info("Continuing with the current sandbox availability.")
            return False
        after = self._sandbox_health(True)
        if after.state != "ready":
            interaction.warning(_sandbox_diagnostic(after).detail)
        return after.state == "ready"

    def _sandbox_health(self, qualify: bool) -> SandboxHealth:
        """Read installation state and reuse an already qualified runtime when present."""
        return self._sandbox.health(
            qualified=self._qualified() if self._qualified is not None else None,
            qualify=qualify,
        )

    async def _backend_async(self, offline: bool) -> Diagnostic:
        """Check the current endpoint with no agent input or provider response disclosure."""
        if offline or self._configuration is None:
            return Diagnostic("Backend", "skipped", "No endpoint probe requested or configured.")
        if not self._configuration.backend_probe_allowed():
            return Diagnostic(
                "Backend",
                "warning",
                "Backend routing needs review. Use owner-private user configuration or export "
                "trusted routing settings before running doctor.",
            )
        settings = self._configuration.effective.backend
        backend = OpenAIBackend(
            base_url=settings.base_url,
            api_key=settings.api_key.get_secret_value(),
        )
        try:
            await backend.probe_health_async()
        except (BackendError, TimeoutError, ValueError) as error:
            finding = _backend_failure(error)
            if finding.state == "error":
                log_problem(
                    _LOGGER,
                    Problem(
                        code="diagnostic.backend_failed",
                        title="Backend health check failed",
                        detail=finding.detail,
                        severity="warning",
                        operation="application.doctor",
                    ),
                    error,
                )
            return finding
        finally:
            await backend.close_async()
        return Diagnostic("Backend", "ready", "The configured model catalog is reachable.")


def _sandbox_diagnostic(health: SandboxHealth) -> Diagnostic:
    """Turn native state into a display finding with the observed remedy."""
    detail = health.detail
    if health.repair is not None:
        detail += f" Run /sandbox {health.repair} or loop doctor --fix."
    return Diagnostic("Sandbox", "ready" if health.state == "ready" else "error", detail)


def _backend_failure(error: BackendError | TimeoutError | ValueError) -> Diagnostic:
    """Map known failures to fixed, actionable messages without provider-supplied text."""
    if isinstance(error, (BackendConnectionError, TimeoutError)):
        detail = (
            "Endpoint unreachable or timed out. Check the server, backend.base_url, "
            "and proxy or TLS settings."
        )
    elif isinstance(error, ValueError):
        detail = "Backend URL is invalid. Check backend.base_url."
    elif error.status_code in {401, 403}:
        detail = "Endpoint rejected authentication or access. Check backend.api_key and grants."
    elif error.status_code in {404, 405, 501}:
        return Diagnostic(
            "Backend",
            "warning",
            "Endpoint responded but model discovery is unavailable. Check the API base path "
            "and the provider's /models support.",
        )
    else:
        detail = "The endpoint did not return a usable model catalog. Check the provider status."
    return Diagnostic("Backend", "error", detail + " Recheck with /app doctor.")
