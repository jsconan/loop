"""Register management commands offered by the selected native backend."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from ...commands import CommandRegistration
from ...interaction import Interaction
from .selection import UnavailableSandboxBackend, select_sandbox_backend, selected_backend_module


@dataclass(frozen=True, slots=True)
class SandboxHealth:
    """Describe observed installation state and the native repair that can be reviewed.

    Args:
        state (str): Ready, missing, stale, unavailable, or unsupported.
        detail (str): Human-readable observation and guidance.
        repair (str | None): The native install or refresh operation, when applicable.
        removable (bool): Whether the backend offers checked native removal.
    """

    state: Literal["ready", "missing", "stale", "unavailable", "unsupported"]
    detail: str
    repair: Literal["install", "refresh"] | None = None
    removable: bool = False


class SandboxCommands:
    """Expose the host backend's management commands without owning their workflow.

    Args:
        main_app (bool): Whether this is the direct interactive application.
        refresh_backend (Callable[[], None] | None): Reselect native execution authority after
            an approved management change, or None when no execution service is composed.
    """

    _main_app: bool
    _refresh_backend: Callable[[], None] | None

    def __init__(
        self,
        *,
        main_app: bool = False,
        refresh_backend: Callable[[], None] | None = None,
    ) -> None:
        self._main_app = main_app
        self._refresh_backend = refresh_backend

    def get_commands(self) -> tuple[CommandRegistration, ...]:
        """Return the selected host backend's management command registrations.

        Returns:
            tuple[CommandRegistration, ...]: Commands supported by this host backend.
        """
        backend_module = selected_backend_module()
        management = (
            backend_module.management(self._main_app, self._refresh_backend)
            if backend_module is not None
            else None
        )
        return management.get_commands() if management is not None else ()

    @staticmethod
    def health(*, qualified: bool | None = None, qualify: bool = False) -> SandboxHealth:
        """Inspect the installation and optionally verify native enforcement.

        Args:
            qualified (bool | None): Result of the live service's qualification, if known.
            qualify (bool): Run the standard isolated qualification if no result is available.

        Returns:
            SandboxHealth: Installation state, qualification result, and applicable repair.
        """
        module = selected_backend_module()
        if module is None:
            return SandboxHealth("unsupported", "No native command sandbox supports this host.")
        health = module.installation_health()
        if health.state != "ready":
            return health
        if qualified is None and qualify:
            backend = select_sandbox_backend()
            try:
                qualified = not isinstance(backend, UnavailableSandboxBackend)
            finally:
                backend.close()
        if qualified is False:
            return SandboxHealth(
                "unavailable",
                "Native sandbox qualification failed. Retry in a normal terminal.",
                removable=health.removable,
            )
        return health

    def manage(self, action: str, interaction: Interaction) -> bool:
        """Run the selected backend's existing reviewed management operation.

        Args:
            action (str): Native install, refresh, or uninstall operation.
            interaction (Interaction): Direct human interface for review and progress.

        Returns:
            bool: Whether management completed.

        Raises:
            ProblemException: If native management starts and cannot complete.
        """
        module = selected_backend_module()
        management = (
            module.management(self._main_app, self._refresh_backend) if module is not None else None
        )
        return management is not None and management.manage(action, interaction)
