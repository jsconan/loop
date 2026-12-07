"""Verify Linux inode evidence using a protected, bounded native batch reader."""

import ctypes
import os
import struct
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

from ....permissions.protection import LinkBatchVerifier, LinkWitnessBatch
from .host import HostFile

LINK_CHECK_FILENAME = "link-check.so"
_PATH_STATE = struct.Struct("=9Q")
_U64_MASK = (1 << 64) - 1
_NANOSECONDS = 1_000_000_000
_MAX_WORKERS = 4


@contextmanager
def link_batch_verifier(
    authority: HostFile | None,
    deadline: float,
) -> Generator[LinkBatchVerifier | None, None, None]:
    """Keep the original installed verifier bound through its last exact metadata batch.

    Args:
        authority (HostFile | None): The immutable verifier from the authenticated generation.
            None uses the scalar verifier for installations without a native helper.
        deadline (float): Original preparation deadline for binding the installed artifact.

    Yields:
        LinkBatchVerifier | None: Exact no-follow state verification, or None when the platform
            cannot load the protected helper. A failed batch uses the scalar repair path.

    Raises:
        ValueError: The original installed helper authority changed.
        TimeoutError: The preparation deadline expired while binding the artifact.
        OSError: The original artifact could not be pinned.
    """
    if authority is None:
        yield None
        return
    with authority.open_verified(deadline=deadline) as descriptor:
        try:
            native = ctypes.CDLL(f"/proc/self/fd/{descriptor}").loop_verify_link_states
        except (AttributeError, OSError):
            yield None
            return
        native.argtypes = (
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_uint64,
        )
        native.restype = ctypes.c_int

        def verify(batch: LinkWitnessBatch, limit: float) -> bool:
            """Close independent names under one deadline and join all verification work."""
            if not batch:
                return True
            expires = int(limit * _NANOSECONDS)

            def close(group: LinkWitnessBatch) -> bool:
                """Check every spelling, including the final name of each inode."""
                states = b"".join(
                    _PATH_STATE.pack(*(value & _U64_MASK for value in state), len(names))
                    for state, names in group
                )
                paths = b"\x00".join(os.fsencode(name) for _, names in group for name in names)
                paths += b"\x00"
                return native(states, len(group), paths, len(paths), expires) == 0

            workers = min(_MAX_WORKERS, len(batch))
            if workers == 1:
                return close(batch)
            try:
                with ThreadPoolExecutor(max_workers=workers - 1) as pool:
                    pending = [
                        pool.submit(close, batch[index::workers]) for index in range(1, workers)
                    ]
                    closed = close(batch[::workers])
                    return all([closed, *(item.result() for item in pending)])
            except RuntimeError:
                return False

        yield verify
