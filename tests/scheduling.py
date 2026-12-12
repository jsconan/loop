"""Provide event-loop and process synchronization without elapsed-time delays."""

import asyncio
import os
from types import SimpleNamespace


def controlled_async_sleeps(monkeypatch, module, *, interval):
    """Expose a module's async retry waits as futures the test can settle explicitly."""
    waits = asyncio.Queue()

    async def sleep(seconds):
        """Pause at a retry boundary until the test resumes or cancels the caller."""
        assert seconds == interval
        pending = asyncio.get_running_loop().create_future()
        waits.put_nowait(pending)
        await pending

    monkeypatch.setattr(
        module,
        "asyncio",
        SimpleNamespace(**(vars(module.asyncio) | {"sleep": sleep})),
    )
    return waits


def await_condition(condition):
    """Wait for a scheduling event with a bounded number of non-timed yields."""
    for _ in range(1_000_000):
        if condition():
            return
        os.sched_yield()
    raise AssertionError("The expected scheduling event was not observed.")


def receive_fifo_byte(path):
    """Read one FIFO byte without waiting for elapsed time or an absent writer."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    received = []

    def available():
        """Capture data if a writer has reached the FIFO."""
        try:
            value = os.read(descriptor, 1)
        except BlockingIOError:
            return False
        if value:
            received.append(value)
            return True
        return False

    try:
        await_condition(available)
        return received[0]
    finally:
        os.close(descriptor)


async def deliver_callbacks():
    """Deliver callbacks already queued on the active loop without scheduling a timer."""
    loop = asyncio.get_running_loop()
    delivered = loop.create_future()
    loop.call_soon(delivered.set_result, None)
    await delivered
