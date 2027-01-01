"""Exercise the Linux receiver's bounded attempt-audit mailbox."""

import socket
from unittest.mock import Mock

import pytest

from loop.execution.sandbox.linux.audit import AuditDenials
from loop.utils.process import ProcessCapture, ProcessCaptureStatus


@pytest.mark.parametrize(
    "mode", ["absent", "unused", "requested", "invalidated", "closed", "invalid", "stdio"]
)
def test_take_channel_closes_unused_authority(monkeypatch, mode):
    """The mailbox is receiver-owned and becomes close-on-exec before subprocess setup."""
    name = "LOOP_NATIVE_AUDIT_FD"
    monkeypatch.delenv(name, raising=False)
    channel = Mock(family=socket.AF_UNIX, type=socket.SOCK_SEQPACKET)
    socket_factory = Mock(return_value=channel)
    monkeypatch.setattr(socket, "socket", socket_factory)
    if mode != "absent":
        monkeypatch.setenv(name, {"invalid": "bad", "stdio": "1"}.get(mode, "7"))
    if mode == "invalidated":
        channel.set_inheritable.side_effect = OSError("closed")
    if mode == "closed":
        socket_factory.side_effect = OSError("mailbox is already closed")

    captured = AuditDenials.take_channel(requested=mode != "unused")

    if mode in {"absent", "invalid", "stdio"}:
        socket_factory.assert_not_called()
    else:
        socket_factory.assert_called_once_with(fileno=7)
    if mode == "requested":
        channel.set_inheritable.assert_called_once_with(False)
        assert captured.observed == ""
        captured.close()
        channel.close.assert_called_once_with()
    else:
        assert captured is None
        assert channel.close.called is (mode in {"unused", "invalidated"})


@pytest.mark.parametrize(
    ("family", "kind"),
    [(socket.AF_INET, socket.SOCK_SEQPACKET), (socket.AF_UNIX, socket.SOCK_STREAM)],
)
def test_take_channel_leaves_a_reused_descriptor_with_its_owner(monkeypatch, family, kind):
    """An unrelated socket at the old descriptor never becomes audit evidence or gets closed."""
    monkeypatch.setenv("LOOP_NATIVE_AUDIT_FD", "7")
    channel = Mock(family=family, type=kind)
    monkeypatch.setattr(socket, "socket", Mock(return_value=channel))

    assert AuditDenials.take_channel(requested=True) is None

    channel.detach.assert_called_once_with()
    channel.close.assert_not_called()
    channel.set_inheritable.assert_not_called()


@pytest.mark.parametrize(
    ("status", "exit_code", "error"),
    [
        (ProcessCaptureStatus.CANCELLED, None, "/: Permission denied"),
        (ProcessCaptureStatus.COMPLETED, None, "/: Permission denied"),
        (ProcessCaptureStatus.COMPLETED, 0, "/: Permission denied"),
        (ProcessCaptureStatus.COMPLETED, 126, "/: Permission denied"),
        (ProcessCaptureStatus.COMPLETED, 1, "unrelated"),
    ],
)
def test_audit_channel_closes_without_delivery_for_unqualified_results(status, exit_code, error):
    """Cgroup settlement can proceed immediately for unrelated exits and cancellation."""
    channel, peer = socket.socketpair()
    with channel, peer:
        observer = AuditDenials(channel)
        observer.finish(ProcessCapture(status, exit_code=exit_code, stderr=error))
        assert peer.recv(1) == b""
        assert observer.observed == ""


@pytest.mark.parametrize(
    ("packets", "expected"),
    [
        ([b"apparmor-open /", b""], "apparmor-open /"),
        (
            [b"apparmor-open /"] * 4,
            ':["apparmor-open /","apparmor-open /","apparmor-open /","apparmor-open /"]',
        ),
        ([b"x" * 501], ""),
        ([b"\xff"], ""),
        ([TimeoutError("late")], ""),
        ([b""], ""),
    ],
)
def test_audit_channel_bounds_delivery(packets, expected):
    """Only a complete bounded read from the protected mailbox contributes observations."""
    channel = Mock()
    mailbox = Mock()
    mailbox.__enter__ = Mock(return_value=channel)
    mailbox.__exit__ = Mock(return_value=False)
    channel.recv.side_effect = packets
    observer = AuditDenials(mailbox)

    observer.finish(
        ProcessCapture(ProcessCaptureStatus.COMPLETED, exit_code=1, stderr="/: Permission denied")
    )

    channel.sendall.assert_called_once_with(b"F")
    assert observer.observed.removeprefix("\x1eLOOP_LINUX_DENIALS") == expected
    mailbox.__exit__.assert_called_once()
