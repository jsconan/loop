"""Provide utilities for handling process signals."""

import asyncio
import signal
from collections.abc import Generator
from contextlib import contextmanager
from threading import current_thread, main_thread
from typing import Any


class ShutdownRequested(Exception):
    """Indicate that the process received a termination signal."""


class TerminalInterrupted(KeyboardInterrupt):
    """Indicate that Ctrl+C cancelled a foreground operation."""


@contextmanager
def interrupt_task_on_sigint(task: asyncio.Task[Any]) -> Generator[None]:
    """Route Ctrl+C to a foreground task until it settles.

    The caller must own the foreground terminal and wait for the task inside the
    scope. The previous signal handler is restored on exit. A background thread,
    ignored SIGINT, or a native handler Python cannot restore keeps its signal policy.

    Args:
        task (asyncio.Task[Any]): Foreground operation that owns cancellation cleanup.

    Yields:
        None: Control while the terminal borrows this signal handler.

    Raises:
        TerminalInterrupted: After cancellation from this signal handler settles.
    """
    if current_thread() is not main_thread() or signal.getsignal(signal.SIGINT) in (
        None,
        signal.SIG_IGN,
    ):
        yield
        return

    loop = task.get_loop()
    reason = object()
    requested = False

    def interrupt(_signum: int, _frame: object) -> None:
        """Request cancellation once so repeated presses cannot preempt cleanup."""
        nonlocal requested
        if not requested:
            requested = True
            loop.call_soon_threadsafe(task.cancel, reason)

    previous = signal.signal(signal.SIGINT, interrupt)
    try:
        yield
    except asyncio.CancelledError as error:
        if error.args and error.args[0] is reason:
            raise TerminalInterrupted from None
        raise
    finally:
        signal.signal(signal.SIGINT, previous)


def register_shutdown_signals() -> None:
    """Register controlled shutdown handling for supported termination signals."""

    def _request_shutdown(_signum: int, _frame: object | None) -> None:

        raise ShutdownRequested()

    for signal_name in ("SIGTERM", "SIGHUP", "SIGQUIT"):
        if shutdown_signal := getattr(signal, signal_name, None):
            signal.signal(shutdown_signal, _request_shutdown)
