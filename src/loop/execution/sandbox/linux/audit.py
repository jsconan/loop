"""Collect path denial evidence from the protected per-attempt Linux audit channel."""

from __future__ import annotations

import json
import os
import socket
import time

from ....utils.process import ProcessCapture, ProcessCaptureStatus
from ..diagnostics import PERMISSION_FAILURE
from .constants import LINUX_ARTIFACT_DIRECTORY

AUDIT_ARTIFACT = LINUX_ARTIFACT_DIRECTORY + "audit.py"
AUDIT_FEATURE = "receiver-kernel-denials-v1"
DENIAL_RECORDS_PREFIX = "\x1eLOOP_LINUX_DENIALS:"
MAX_CANDIDATES = 4
MAX_DIAGNOSTIC = 500
_AUDIT_FD_ENVIRONMENT_VARIABLE = "LOOP_NATIVE_AUDIT_FD"
_AUDIT_DELIVERY_SECONDS = 0.3


def encode_denials(candidates: tuple[str, ...]) -> str:
    """Encode recent candidate records in the same bounded format for both Linux sources."""
    while len(candidates) > 1:
        encoded = DENIAL_RECORDS_PREFIX + json.dumps(
            candidates, ensure_ascii=False, separators=(",", ":")
        )
        if len(encoded) <= 2000:
            return encoded
        candidates = candidates[1:]
    return candidates[0] if candidates else ""


class AuditDenials:
    """Consume only projected evidence from the native dispatcher's private mailbox."""

    def __init__(self, channel: socket.socket) -> None:
        self._channel = channel
        self.observed = ""

    @classmethod
    def take_channel(cls, *, requested: bool) -> AuditDenials | None:
        """Take the dispatcher mailbox or close it if the attempt did not request evidence.

        Args:
            requested (bool): Whether the admitted attempt negotiated receiver evidence.

        Returns:
            AuditDenials | None: Close-on-exec mailbox, or None without a usable subscription.
        """
        descriptor = os.environ.pop(_AUDIT_FD_ENVIRONMENT_VARIABLE, None)
        if descriptor is None:
            return None
        try:
            fd = int(descriptor)
            if fd < 3:
                return None
            channel = socket.socket(fileno=fd)
        except OSError, ValueError:
            return None
        if channel.family != socket.AF_UNIX or channel.type != socket.SOCK_SEQPACKET:
            # Descriptor reuse leaves the replacement with its existing owner.
            channel.detach()
            return None
        if not requested:
            channel.close()
            return None
        try:
            channel.set_inheritable(False)
        except OSError:
            channel.close()
            return None
        return cls(channel)

    def close(self) -> None:
        """End collection so the audit worker can leave the attempt cgroup."""
        self._channel.close()

    def finish(self, result: ProcessCapture) -> None:
        """Request evidence only for a completed permission failure, then close the channel."""
        with self._channel as channel:
            if (
                result.status is not ProcessCaptureStatus.COMPLETED
                or result.exit_code is None
                or not 0 < result.exit_code < 126
                or not any(
                    PERMISSION_FAILURE.search(stream) for stream in (result.stdout, result.stderr)
                )
            ):
                return
            deadline = time.monotonic() + _AUDIT_DELIVERY_SECONDS
            candidates = []
            try:
                channel.settimeout(_AUDIT_DELIVERY_SECONDS)
                channel.sendall(b"F")
                while len(candidates) < MAX_CANDIDATES:
                    channel.settimeout(max(0, deadline - time.monotonic()))
                    packet = channel.recv(MAX_DIAGNOSTIC + 1)
                    if not packet:
                        break
                    if len(packet) > MAX_DIAGNOSTIC:
                        return
                    candidates.append(packet.decode("ascii"))
            except OSError, UnicodeError:
                return
            self.observed = encode_denials(tuple(candidates))
