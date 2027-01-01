"""Verify bounded ordinary transport and original listener authority before content transmission."""

import json
import socket
import stat
import struct
import threading
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from loop.execution.sandbox.linux import transport as linux_transport
from loop.execution.sandbox.linux.admission import GenerationAdmission
from loop.execution.sandbox.linux.constants import NATIVE_CANCEL_FRAME


@pytest.fixture
def transport(monkeypatch):
    """Isolate native sockets and protected file authority without launching processes."""
    config = GenerationAdmission(
        "test",
        1000,
        1000,
        Path("/native/loop_receiver.py"),
        Mock(),
        Mock(),
    )
    config.slice_unit.path = Path("/run/systemd/system/loopgen_test.slice")
    config.reservation.open_verified.return_value = nullcontext(4)
    config.slice_unit.open_verified.side_effect = lambda **kwargs: nullcontext(1)
    files = {name: Mock() for name in ("receiver", "socket_unit", "service_unit")}
    files["receiver"].path = config.receiver
    for fd, name in enumerate(files, 2):
        files[name].open_verified.side_effect = lambda fd=fd, **kwargs: nullcontext(fd)
    sources = config.unit_sources()
    contents = {
        1: sources["loopgen_test.slice"].encode(),
        3: sources["loopgen_test.socket"].encode(),
        4: sources["loopgen_test@.service"].encode(),
    }
    monkeypatch.setattr(linux_transport, "generation_limits", Mock(return_value=(29, 14680064)))
    monkeypatch.setattr(linux_transport.os, "pread", Mock(side_effect=lambda fd, *_: contents[fd]))
    for name in ("getuid", "geteuid", "getgid", "getegid"):
        monkeypatch.setattr(linux_transport.os, name, lambda: 1000)
    monkeypatch.setattr(linux_transport.time, "monotonic", lambda: 10)
    monkeypatch.setattr(linux_transport, "protected_path", Mock(side_effect=lambda p, **_: p))
    details = SimpleNamespace(
        st_dev=1,
        st_ino=2,
        st_mode=stat.S_IFSOCK | 0o600,
        st_uid=1000,
        st_gid=1000,
        st_nlink=1,
        st_mtime_ns=10,
        st_ctime_ns=10,
        st_atime=10,
        st_atime_ns=10,
    )
    metadata = Mock(return_value=details)
    monkeypatch.setattr(Path, "lstat", metadata)
    connection = Mock()
    connection.getsockopt.return_value = struct.pack("3i", 1, 0, 0)
    connection.recv.side_effect = [b'{"result":', b' "UNAVAILABLE"}\n', b""]
    factory = Mock()
    factory.return_value.__enter__ = Mock(return_value=connection)
    factory.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(linux_transport.socket, "socket", factory)
    return config, files, connection, metadata, details, contents


def test_transport_preserves_frame_halfclose_and_bounded_response(transport):
    """An exact authorized byte frame is sent once only after authenticated installed authority."""
    config, files, connection, *_ = transport
    payload = b"private\x00opaque request"
    assert (
        linux_transport.exchange_request(config, files, payload, 20)
        == b'{"result": "UNAVAILABLE"}\n'
    )
    connection.connect.assert_called_once_with("/run/loopgen_test.socket")
    connection.sendall.assert_called_once_with(
        b"LOOP\x01" + struct.pack("!I", len(payload)) + payload,
    )
    connection.shutdown.assert_called_once_with(socket.SHUT_WR)


def test_transport_starts_observation_only_after_listener_authentication(transport):
    """Optional observation receives the authenticated connected socket and generation."""
    config, files, connection, *_ = transport
    observer = Mock()
    result = linux_transport.exchange_request(config, files, b"request", 20, observer=observer)
    assert result == b'{"result": "UNAVAILABLE"}\n'
    observer.start.assert_called_once_with(connection, "test")
    connection.sendall.assert_called_once()
    assert [call.args for call in connection.settimeout.call_args_list] == [
        (10,),
        (10,),
        (15,),
        (15,),
        (15,),
    ]
    assert connection.recv.call_count == 3


def test_transport_delivers_split_native_output_frames_before_one_final_result(transport):
    """The authenticated receiver's bounded live frames preserve observation order."""
    config, files, connection, *_ = transport
    stdout = b"O1" + (2).to_bytes(4, "big") + b"ok"
    stderr = b"O2" + (3).to_bytes(4, "big") + b"err"
    connection.recv.side_effect = [stdout[:3], stdout[3:] + stderr + b'{"result":1}', b""]
    seen = []

    result = linux_transport.exchange_request(
        config,
        files,
        b"request",
        20,
        output_observer=lambda stream, chunk: seen.append((stream, chunk)),
    )

    assert result == b'{"result":1}'
    assert seen == [("stdout", "ok"), ("stderr", "err")]


def test_transport_sends_terminal_input_only_after_receiver_ready(transport):
    """The authenticated ready byte gates one bounded control frame on the original socket."""
    config, files, connection, *_ = transport
    connection.recv.side_effect = [b"T", TimeoutError(), b'{"result":1}', b""]
    frames = iter((b"I\x00\x02ok", None))

    result = linux_transport.exchange_request(
        config,
        files,
        b"request",
        20,
        terminal_input=lambda: next(frames),
    )

    assert result == b'{"result":1}'
    assert connection.sendall.call_count == 2
    assert connection.sendall.call_args_list[1].args == (b"I\x00\x02ok",)
    connection.shutdown.assert_not_called()


def test_transport_rejects_unexpected_terminal_ready_marker(transport):
    """An unsolicited or duplicate terminal-ready byte cannot alter response framing."""
    config, files, connection, *_ = transport
    connection.recv.side_effect = [b"TT", b""]
    with pytest.raises(ValueError, match="Invalid native control"):
        linux_transport.exchange_request(config, files, b"request", 20, terminal_input=lambda: None)


@pytest.mark.parametrize(
    "frame",
    [
        b"O3" + (1).to_bytes(4, "big") + b"x",
        b"O1" + (0).to_bytes(4, "big"),
        b"O1" + (32769).to_bytes(4, "big"),
        b"O1" + (1).to_bytes(4, "big") + b"\xff",
        b"O1" + (2).to_bytes(4, "big") + b"x",
    ],
)
def test_transport_rejects_invalid_or_incomplete_native_output_frames(transport, frame):
    """Malformed stream records cannot be mistaken for an authenticated final result."""
    config, files, connection, *_ = transport
    connection.recv.side_effect = [frame, b""]

    with pytest.raises(ValueError, match="native output|no response"):
        linux_transport.exchange_request(config, files, b"request", 20, output_observer=Mock())


def test_transport_waits_for_cleanup_ack_after_sending_cancellation(transport):
    """A cancellable client retains the reply channel through server-side process cleanup."""
    config, files, connection, *_ = transport
    cancellation_event = Event()
    blocks = [b"cleanup-confirmed", b""]
    receive_count = 0

    def receive(_size):
        """Request cancellation during the response wait, then return the cleanup result."""
        nonlocal receive_count
        if receive_count == 0:
            receive_count += 1
            raise TimeoutError
        if not cancellation_event.is_set():
            cancellation_event.set()
            raise TimeoutError
        return blocks.pop(0)

    connection.recv.side_effect = receive

    result = linux_transport.exchange_request(
        config,
        files,
        b"private request",
        20,
        cancellation_event=cancellation_event,
    )

    assert result == b"cleanup-confirmed"
    assert connection.sendall.call_args_list[0].args[0].endswith(b"private request")
    assert connection.sendall.call_args_list[1].args == (NATIVE_CANCEL_FRAME,)
    connection.shutdown.assert_not_called()


@pytest.mark.parametrize("cancel_error", [None, BrokenPipeError(), ConnectionResetError()])
def test_transport_sends_cancellation_between_continuous_output_frames(transport, cancel_error):
    """Deliver cancellation once even while the receiver keeps producing output."""
    config, files, connection, *_ = transport
    cancellation = Event()
    observed = Mock(side_effect=lambda *_: cancellation.set())
    frame = b"O1\x00\x00\x00\x02ok"
    blocks = iter((frame, frame, b'{"result":"cancelled"}', b""))
    connection.sendall.side_effect = [None, cancel_error]

    def receive(_size):
        """Require the control frame before processing more live output."""
        if cancellation.is_set():
            assert connection.sendall.call_count == 2
            assert connection.sendall.call_args.args == (NATIVE_CANCEL_FRAME,)
        return next(blocks)

    connection.recv.side_effect = receive
    result = linux_transport.exchange_request(
        config,
        files,
        b"request",
        20,
        cancellation_event=cancellation,
        output_observer=observed,
    )

    assert result == b'{"result":"cancelled"}'
    assert observed.call_count == 2
    connection.shutdown.assert_not_called()


def test_transport_reports_timeout_without_a_cancel_event(transport):
    """A timeout from a non-cancellable transport remains an ordinary typed timeout."""
    config, files, connection, *_ = transport
    connection.recv.side_effect = TimeoutError("transport wait expired")

    with pytest.raises(TimeoutError, match="transport wait expired"):
        linux_transport.exchange_request(config, files, b"request", 20)


def test_transport_keeps_long_deadline_across_representable_socket_waits(transport):
    """A platform-sized receive timeout does not shorten an extended execution deadline."""
    config, files, connection, *_ = transport
    connection.recv.side_effect = [TimeoutError(), b"result", b""]

    result = linux_transport.exchange_request(config, files, b"request", 2 * threading.TIMEOUT_MAX)

    assert result == b"result"
    assert all(
        call.args[0] == threading.TIMEOUT_MAX for call in connection.settimeout.call_args_list
    )
    connection.sendall.assert_called_once()


@pytest.mark.parametrize("payload", [None, "text", b"", b"x" * 65537])
def test_transport_invalid_payload_never_connects(transport, payload):
    """Invalid or oversized content cannot reach the native listener."""
    config, files, connection, *_ = transport
    with pytest.raises(ValueError, match="bounded installed request"):
        linux_transport.exchange_request(config, files, payload, 20)
    connection.connect.assert_not_called()


@pytest.mark.parametrize("name", ["getuid", "geteuid", "getgid", "getegid"])
def test_transport_wrong_identity_never_connects(transport, monkeypatch, name):
    """Every real/effective UID/GID must match the installer-selected ordinary identity."""
    config, files, connection, *_ = transport
    monkeypatch.setattr(linux_transport.os, name, lambda: 0)
    with pytest.raises(ValueError, match="fixed ordinary generation identity"):
        linux_transport.exchange_request(config, files, b"secret", 20)
    connection.connect.assert_not_called()


@pytest.mark.parametrize("change", ["receiver", "slice", "socket", "service", "parent"])
def test_transport_changed_installed_authority_never_connects(transport, change):
    """Changed original receiver, exact unit bytes or canonical parent refuse before connection."""
    config, files, connection, _, _, contents = transport
    if change == "receiver":
        files["receiver"].path = Path("/other")
    elif change == "parent":
        linux_transport.protected_path.return_value = Path("/other")
        linux_transport.protected_path.side_effect = None
    else:
        contents[{"slice": 1, "socket": 3, "service": 4}[change]] = b"changed"
    with pytest.raises(ValueError, match="authority|aliased"):
        linux_transport.exchange_request(config, files, b"secret", 20)
    connection.connect.assert_not_called()


@pytest.mark.parametrize("change", ["type", "uid", "gid", "mode"])
def test_transport_invalid_socket_authority_never_connects(transport, change):
    """Only a fixed owner/group 0600 socket under protected ancestry may receive content."""
    config, files, connection, _, details, _ = transport
    if change == "type":
        details.st_mode = stat.S_IFLNK | 0o600
    elif change == "uid":
        details.st_uid = 0
    elif change == "gid":
        details.st_gid = 0
    else:
        details.st_mode |= 0o020
    with pytest.raises(ValueError, match="listener authority"):
        linux_transport.exchange_request(config, files, b"secret", 20)
    connection.connect.assert_not_called()


@pytest.mark.parametrize("peer", [(0, 0, 0), (2, 1000, 0), (2, 0, 1000)])
def test_transport_unprotected_peer_never_receives_content(transport, peer):
    """An ordinary impostor or invalid peer cannot receive an authorized frame."""
    config, files, connection, *_ = transport
    connection.getsockopt.return_value = struct.pack("3i", *peer)
    with pytest.raises(ValueError, match="protected system listener"):
        linux_transport.exchange_request(config, files, b"secret", 20)
    connection.sendall.assert_not_called()


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize(
    "field",
    ["st_dev", "st_ino", "st_mode", "st_uid", "st_gid", "st_nlink", "st_mtime_ns", "st_ctime_ns"],
)
def test_transport_socket_replacement_refuses_without_retry(transport, late, field):
    """Replacing the original socket inode before send or during exchange prevents success."""
    config, files, connection, metadata, details, _ = transport
    changed = SimpleNamespace(**vars(details))
    setattr(changed, field, getattr(changed, field) + 1)
    metadata.side_effect = [details, details if late else changed, changed]
    with pytest.raises(ValueError, match="socket changed"):
        linux_transport.exchange_request(config, files, b"secret", 20)
    assert connection.sendall.call_count == late
    assert connection.connect.call_count == 1


def test_transport_socket_access_time_changes_preserve_authority(transport):
    """Normal connection and response access-time changes cannot mimic authority replacement."""
    config, files, _, metadata, details, _ = transport
    connected = SimpleNamespace(**vars(details))
    connected.st_atime = 20
    connected.st_atime_ns = 20_000_000_000
    responded = SimpleNamespace(**vars(connected))
    responded.st_atime = 21
    responded.st_atime_ns = 21_000_000_000
    metadata.side_effect = [details, connected, responded]
    assert (
        linux_transport.exchange_request(config, files, b"request", 20)
        == b'{"result": "UNAVAILABLE"}\n'
    )


@pytest.mark.parametrize("blocks", [[b""], [b"x" * 65536, b"y"], [b"x" * 65536, b""]])
def test_transport_response_eof_and_exact_capacity(transport, blocks, monkeypatch):
    """Empty or overflowing responses refuse while an exact bounded response remains accepted."""
    config, files, connection, *_ = transport
    monkeypatch.setattr(linux_transport, "MAX_NATIVE_RESULT_BYTES", 65536)
    connection.recv.side_effect = blocks
    if blocks == [b"x" * 65536, b""]:
        assert linux_transport.exchange_request(config, files, b"request", 20) == b"x" * 65536
    else:
        with pytest.raises(ValueError, match="no response|exceeds"):
            linux_transport.exchange_request(config, files, b"request", 20)
    assert connection.sendall.call_count == 1


@pytest.mark.parametrize("operation", ["connect", "sendall", "shutdown", "recv"])
@pytest.mark.parametrize("category", [OSError, KeyboardInterrupt])
def test_transport_native_failure_closes_without_retry(transport, operation, category):
    """Native I/O failure or cancellation closes without interpreting effects or repeating."""
    config, files, connection, *_ = transport
    getattr(connection, operation).side_effect = category("native transport failed")
    with pytest.raises(category, match="native transport failed"):
        linux_transport.exchange_request(config, files, b"request", 20)
    linux_transport.socket.socket.return_value.__exit__.assert_called_once()
    assert connection.connect.call_count == 1
    assert connection.sendall.call_count <= 1


def test_transport_response_trickle_cannot_reset_deadline(transport, monkeypatch):
    """Each partial response consumes the original budget instead of extending it."""
    config, files, connection, *_ = transport
    clock = [10]
    monkeypatch.setattr(linux_transport.time, "monotonic", lambda: clock[0])

    def receive(size):
        """Return one byte while consuming the remaining original response budget."""
        clock[0] += 5
        return b"x"

    connection.recv.side_effect = receive
    with pytest.raises(TimeoutError, match="transport deadline"):
        linux_transport.exchange_request(config, files, b"request", 20)
    assert connection.recv.call_count == 3


def test_transport_expired_deadline_never_connects(transport):
    """An already expired request cannot start native transport preparation."""
    config, files, connection, *_ = transport
    with pytest.raises(TimeoutError, match="transport deadline"):
        linux_transport.exchange_request(config, files, b"request", 10)
    connection.connect.assert_not_called()


@pytest.mark.parametrize("deadline", [float("inf"), float("-inf"), float("nan")])
def test_transport_nonfinite_deadline_never_connects(transport, deadline):
    """Every exchange requires a finite deadline before native preparation or connection."""
    config, files, connection, *_ = transport
    with pytest.raises(ValueError, match="finite deadline"):
        linux_transport.exchange_request(config, files, b"request", deadline)
    connection.connect.assert_not_called()


def test_transport_late_installed_drift_never_returns_response(transport):
    """Changed installed authority after response EOF prevents a successful transport result."""
    config, files, connection, _, _, contents = transport

    def receive(size):
        """Change unit authority only after the frame was transmitted."""
        contents[1] = b"changed"
        connection.recv.side_effect = None
        connection.recv.return_value = b""
        return b"response"

    connection.recv.side_effect = receive
    with pytest.raises(ValueError, match="unit differs"):
        linux_transport.exchange_request(config, files, b"request", 20)
    connection.sendall.assert_called_once()


@pytest.mark.parametrize("end", [b"", ConnectionResetError()])
def test_transport_restores_large_attempt_bound_result(transport, end):
    """A result larger than its request ceiling passes bounded transport without losing Unicode."""
    from loop.execution.sandbox.contracts import CommandProcessResult, SandboxOutcome

    config, files, connection, *_ = transport
    attempt = "1248c892-42dc-4b68-a3fb-30d2a70a93a7"
    result = CommandProcessResult(
        SandboxOutcome.COMPLETED,
        exit_code=17,
        stdout="😀" * 65536,
        stderr="ordinary failure",
    )
    wire = result.to_wire(attempt)
    connection.recv.side_effect = [*(wire[i : i + 4096] for i in range(0, len(wire), 4096)), end]
    received = linux_transport.exchange_request(config, files, b"request", 20)
    assert CommandProcessResult.from_wire(received, attempt) == result
    assert connection.sendall.call_args.args[0] == b"LOOP\x01" + struct.pack("!I", 7) + b"request"


def test_transport_reset_before_result_preserves_failure(transport):
    """Streaming output alone cannot complete an attempt after the receiver resets."""
    config, files, connection, *_ = transport
    observer = Mock()
    connection.recv.side_effect = [b"O1\x00\x00\x00\x02ok", ConnectionResetError()]
    with pytest.raises(ConnectionResetError):
        linux_transport.exchange_request(config, files, b"request", 20, output_observer=observer)
    observer.assert_called_once_with("stdout", "ok")


def test_truncated_result_at_receiver_reset_cannot_complete_attempt(transport):
    """A reset after a partial terminal record still requires a complete typed result."""
    from loop.execution.sandbox.contracts import CommandProcessResult, SandboxOutcome

    config, files, connection, *_ = transport
    attempt = "1248c892-42dc-4b68-a3fb-30d2a70a93a7"
    wire = CommandProcessResult(SandboxOutcome.COMPLETED, exit_code=0).to_wire(attempt)
    connection.recv.side_effect = [wire[:-1], ConnectionResetError()]
    received = linux_transport.exchange_request(config, files, b"request", 20)
    with pytest.raises(json.JSONDecodeError) as error:
        CommandProcessResult.from_wire(received, attempt)
    assert error.value.pos == len(received)


def test_transport_timeout_capture_uses_fixed_delivery_interval(transport, monkeypatch):
    """An authenticated timeout result can arrive after execution expires within a fixed bound."""
    from loop.execution.sandbox.contracts import CommandProcessResult, SandboxOutcome

    config, files, connection, *_ = transport
    now = [10.0]
    monkeypatch.setattr(linux_transport.time, "monotonic", lambda: now[0])
    attempt = "1248c892-42dc-4b68-a3fb-30d2a70a93a7"
    expected = CommandProcessResult(
        SandboxOutcome.TIMED_OUT,
        stdout="captured-out",
        stderr="captured-err",
        stdout_discarded=None,
        stderr_discarded=None,
        possible_effects=True,
    )

    def receive(_):
        """Consume the original execution deadline before receiving bounded timeout output."""
        now[0] = 21.0
        connection.recv.side_effect = [b""]
        return expected.to_wire(attempt)

    connection.recv.side_effect = receive
    result = linux_transport.exchange_request(config, files, b"request", 20)
    assert CommandProcessResult.from_wire(result, attempt) == expected
    assert connection.settimeout.call_args.args == (4.0,)
    connection.sendall.assert_called_once()


def test_mediated_transport_keeps_control_open_and_demultiplexes_acknowledgements(transport):
    """Route authenticated readiness, lease, pause, resume, and revision frames before JSON."""
    config, files, connection, *_ = transport
    revision = (7).to_bytes(8, "big")
    origin = b"https://packages.example"
    connection.recv.side_effect = [
        b"E",
        b"h" + revision[:3],
        revision[3:] + b"p" + revision + b"u" + revision,
        b"Q\x01",
        bytes((len(origin),)) + origin[:8],
        origin[8:],
        b"A" + revision + b"1" + b'{"result":',
        b' "COMPLETED"}',
        b"",
    ]
    lease = Mock()
    lease.healthy.return_value = True

    result = linux_transport.exchange_request(config, files, b"request", 20, egress_lease=lease)

    assert result == b'{"result": "COMPLETED"}'
    lease.ready.assert_called_once_with(connection)
    lease.heartbeat_ack.assert_called_once_with(7)
    lease.pause_ack.assert_called_once_with(7)
    lease.resume_ack.assert_called_once_with(7)
    lease.request_origin.assert_called_once_with(1, origin.decode("ascii"))
    lease.revision_ack.assert_called_once_with(7, True)
    lease.close.assert_called_once()
    connection.shutdown.assert_not_called()


@pytest.mark.parametrize(
    "control",
    [b"X", b"h", b"A" + b"\0" * 8 + b"x", b"Q\x01\x00", b"Q\x01\x01\xff"],
)
def test_mediated_transport_rejects_invalid_control_and_closes_lease(transport, control):
    """Reject unknown and malformed control frames before accepting a native result."""
    config, files, connection, *_ = transport
    connection.recv.side_effect = [b"E" + control, b""]
    lease = Mock()
    lease.healthy.return_value = True

    with pytest.raises(ValueError, match="control|no response|acknowledgement|origin query"):
        linux_transport.exchange_request(config, files, b"request", 20, egress_lease=lease)
    lease.close.assert_called_once()


@pytest.mark.parametrize("partial", [b"p", b"u", b"A"])
def test_mediated_transport_never_accepts_a_partial_control_ack(transport, partial):
    """Incomplete pause, resume, or revision acknowledgements cannot yield a result."""
    config, files, connection, *_ = transport
    connection.recv.side_effect = [b"E" + partial, b""]
    lease = Mock()
    lease.healthy.return_value = True
    with pytest.raises(ValueError, match="no response"):
        linux_transport.exchange_request(config, files, b"request", 20, egress_lease=lease)
    lease.close.assert_called_once()


@pytest.mark.parametrize("streaming", [False, True])
def test_mediated_transport_waits_for_typed_cleanup_after_missing_health_ack(transport, streaming):
    """Cancel once after a missing heartbeat and accept only the receiver's cleanup result."""
    from loop.execution.sandbox.contracts import CommandProcessResult, SandboxOutcome

    config, files, connection, *_ = transport
    attempt = "1248c892-42dc-4b68-a3fb-30d2a70a93a7"
    expected = CommandProcessResult(SandboxOutcome.CANCELLED, cleanup_verified=True)
    activity = (
        [b"O1\0\0\0\x01x", b"O2\0\0\0\x01y"]
        if streaming
        else [
            TimeoutError(),
            TimeoutError(),
        ]
    )
    connection.recv.side_effect = [
        b"E",
        *activity,
        b"h" + (7).to_bytes(8, "big"),
        expected.to_wire(attempt, include_cleanup_proof=True),
        b"",
    ]
    lease = Mock()
    lease.healthy.side_effect = [True, False]
    output = Mock() if streaming else None

    received = linux_transport.exchange_request(
        config,
        files,
        b"request",
        20,
        egress_lease=lease,
        output_observer=output,
    )

    result = CommandProcessResult.from_wire(received, attempt)
    assert result.outcome is SandboxOutcome.CANCELLED
    assert result.cleanup_verified is True
    lease.cancel.assert_called_once_with(connection)
    lease.close.assert_called_once_with()
    connection.sendall.assert_called_once()
    connection.shutdown.assert_not_called()


@pytest.mark.parametrize(("deadline", "finish"), [(20.0, 17.1), (12.0, 17.0)])
def test_mediated_transport_bounds_cleanup_wait_after_missing_health_ack(
    transport,
    monkeypatch,
    deadline,
    finish,
):
    """A silent receiver cannot keep the client beyond the ordinary or earlier cleanup bound."""
    config, files, connection, *_ = transport
    lease = Mock()
    now = [10.0]
    lease.healthy.side_effect = lambda: now[0] < 12.1
    monkeypatch.setattr(linux_transport.time, "monotonic", lambda: now[0])

    def receive(_size):
        """Reach the first missing acknowledgement, then the earliest delivery deadline."""
        if connection.recv.call_count == 1:
            return b"E"
        now[0] = 12.1 if connection.recv.call_count == 2 else finish
        raise TimeoutError

    connection.recv.side_effect = receive

    with pytest.raises(TimeoutError, match="transport deadline expired"):
        linux_transport.exchange_request(config, files, b"request", deadline, egress_lease=lease)
    lease.cancel.assert_called_once_with(connection)
    lease.close.assert_called_once_with()
    assert connection.recv.call_count == 3


def test_mediated_transport_cancelled_before_readiness_only_awaits_result(transport):
    """Queued readiness frames cannot activate mediation or terminal input after cancellation."""
    config, files, connection, *_ = transport
    cancellation = Event()
    cancellation.set()
    connection.recv.side_effect = [b'ET{"result":"cancelled"}', b""]
    lease, terminal_input = Mock(), Mock()

    received = linux_transport.exchange_request(
        config,
        files,
        b"request",
        20,
        cancellation_event=cancellation,
        egress_lease=lease,
        terminal_input=terminal_input,
    )

    assert received == b'{"result":"cancelled"}'
    lease.cancel.assert_called_once_with(connection)
    lease.ready.assert_not_called()
    terminal_input.assert_not_called()


@pytest.fixture
def mediated_lease(monkeypatch):
    """Provide a lease with a deterministic writable channel and inert heartbeat thread."""
    authority = Mock()
    authority.egress_policy_revision.return_value = 7
    connection = Mock()
    connection.fileno.return_value = 1024
    connection.send.side_effect = lambda frame: len(frame)
    poller = Mock()
    poller.poll.return_value = [(connection.fileno(), linux_transport.select.POLLOUT)]
    monkeypatch.setattr(linux_transport.select, "poll", Mock(return_value=poller))
    worker = Mock()
    monkeypatch.setattr(linux_transport.threading, "Thread", Mock(return_value=worker))
    clock = [10.0]
    monkeypatch.setattr(linux_transport.time, "monotonic", lambda: clock[0])
    lease = linux_transport.EgressLease(authority, 7)
    return lease, authority, connection, clock, worker


@pytest.mark.parametrize("writable", [True, False])
def test_egress_lease_polls_a_high_descriptor_before_sending(mediated_lease, writable):
    """The first heartbeat supports high descriptors and retains the writable deadline."""
    lease, _authority, connection, _clock, _worker = mediated_lease
    poller = linux_transport.select.poll.return_value
    if writable:
        lease.ready(connection)
        connection.send.assert_called_once()
    else:
        poller.poll.return_value = []
        with pytest.raises(TimeoutError, match="control send timed out"):
            lease.ready(connection)
        connection.send.assert_not_called()
    poller.register.assert_called_once_with(connection, linux_transport.select.POLLOUT)
    poller.poll.assert_called_once_with(2000)
    lease.close()


@pytest.mark.parametrize("case", ["allow", "deny", "closed", "send-failed"])
def test_egress_lease_answers_one_query_on_its_own_control_channel(
    mediated_lease,
    monkeypatch,
    case,
):
    """The owner callback can wait independently and cannot outlive its lease authority."""
    _, authority, connection, _, _ = mediated_lease
    origin = "https://packages.example"
    review = Mock(return_value=case != "deny")
    lease = linux_transport.EgressLease(authority, 7, review_origin=review)
    lease.ready(connection)
    worker = Mock()
    factory = Mock(return_value=worker)
    monkeypatch.setattr(linux_transport.threading, "Thread", factory)
    lease.request_origin(1, origin)
    worker.start.assert_called_once()
    review.assert_not_called()
    if case == "closed":
        lease.close()
    elif case == "send-failed":
        connection.send.side_effect = OSError("Closed control connection")
    factory.call_args.kwargs["target"]()
    assert review.call_args.args[:2] == (origin, 7)
    if case in {"allow", "deny"}:
        assert bytes(connection.send.call_args.args[0]) == bytes((ord("D"), 1, case == "allow"))
    elif case == "closed":
        assert connection.send.call_count == 1
    else:
        connection.shutdown.assert_called_once_with(socket.SHUT_RDWR)
    with pytest.raises(ValueError, match="origin review query"):
        lease.request_origin(1, "https://different.example")
    with pytest.raises(ValueError, match="origin review query"):
        lease.request_origin(2, origin)


def test_egress_lease_rejects_unsolicited_and_noncanonical_queries(mediated_lease):
    """An exact-origin lease has no prompt authority and live tickets are bounded and exact."""
    lease, authority, *_ = mediated_lease
    with pytest.raises(ValueError, match="origin review query"):
        lease.request_origin(1, "https://packages.example")
    live = linux_transport.EgressLease(authority, 7, review_origin=Mock())
    with pytest.raises(ValueError, match="origin review query"):
        live.request_origin(0, "https://packages.example")
    with pytest.raises(ValueError, match="origin review query"):
        live.request_origin(1, "https://PACKAGES.example")


@pytest.mark.parametrize("ready", [False, True])
def test_egress_lease_cancellation_stops_authority_before_draining(mediated_lease, ready):
    """Cancel on the same connection and refuse new origin decisions during cleanup."""
    _, authority, connection, _, _ = mediated_lease
    review = Mock()
    lease = linux_transport.EgressLease(authority, 7, review_origin=review)
    if ready:
        lease.ready(connection)

    lease.cancel(connection)
    lease.request_origin(1, "https://packages.example")

    if ready:
        assert [bytes(call.args[0]) for call in connection.send.call_args_list] == [
            b"H" + (7).to_bytes(8, "big"),
            NATIVE_CANCEL_FRAME,
        ]
        connection.sendall.assert_not_called()
    else:
        connection.sendall.assert_called_once_with(NATIVE_CANCEL_FRAME)
        connection.send.assert_not_called()
    assert linux_transport.threading.Thread.call_count == int(ready)
    review.assert_not_called()
    connection.shutdown.assert_not_called()
    lease.close()


def test_egress_lease_binds_acknowledges_and_revokes_exact_revision(mediated_lease):
    """Bind before initial H, keep its approved revision, and settle only exact closure."""
    lease, authority, connection, clock, worker = mediated_lease

    def send(frame):
        """Echo receiver control acknowledgements without waiting on a real socket."""
        frame = bytes(frame)
        if frame.startswith(b"P"):
            lease.pause_ack(7)
        elif frame.startswith(b"U"):
            lease.resume_ack(7)
        return len(frame)

    connection.send.side_effect = send
    lease._acknowledged.wait = Mock(side_effect=lambda _: lease.revision_ack(8, True) or True)
    assert not lease.healthy()
    lease.ready(connection)
    authority.bind_egress.assert_called_once_with(7, lease)
    worker.start.assert_called_once()
    lease.heartbeat_ack(7)
    assert lease.healthy()
    assert lease.pause()
    assert lease.resume()
    assert lease.revoke_revision(8)
    lease.revision_ack(8, False)
    assert lease.revoke_revision(8)
    assert not lease.revoke_revision(9)
    authority.unbind_egress.assert_not_called()
    assert lease.pause() and lease.resume()
    lease.heartbeat_ack(6)
    assert lease.healthy()
    lease.close()
    authority.unbind_egress.assert_called_once_with(lease)
    worker.join.assert_called_once()
    assert [call.args[0][0:1] for call in connection.send.call_args_list] == [
        b"H",
        b"P",
        b"U",
        b"R",
    ]
    clock[0] = 15


def test_egress_lease_refuses_stale_ack_and_expired_heartbeat(mediated_lease):
    """Only an exact heartbeat refreshes the two-second health deadline."""
    lease, _authority, connection, clock, _worker = mediated_lease
    lease.ready(connection)
    with pytest.raises(ValueError, match="heartbeat acknowledgement differs"):
        lease.heartbeat_ack(8)
    lease.heartbeat_ack(7)
    clock[0] = 12.1
    assert not lease.healthy()
    assert not lease.revoke_revision(7)
    lease.close()


def test_egress_control_acknowledgements_ignore_stale_revisions(mediated_lease):
    """Stale and unsolicited acknowledgements never settle a new control transition."""
    lease, _authority, connection, _clock, _worker = mediated_lease
    lease.ready(connection)
    lease.revision_ack(8, True)
    lease.pause_ack(8)
    lease.resume_ack(8)
    assert not lease._acknowledged.is_set()
    assert not lease._paused_ack.is_set()
    assert not lease._resumed_ack.is_set()
    lease.close()


@pytest.mark.parametrize("phase", ["pause", "resume"])
def test_egress_lease_missing_ack_after_successful_send_fails_closed(mediated_lease, phase):
    """An independent barrier timeout closes the original authority channel."""
    lease, _authority, connection, _clock, _worker = mediated_lease
    lease.ready(connection)
    acknowledged = lease._paused_ack if phase == "pause" else lease._resumed_ack
    acknowledged.wait = Mock(return_value=False)
    assert not getattr(lease, phase)()
    connection.shutdown.assert_called_once_with(socket.SHUT_RDWR)
    lease.close()


def test_egress_lease_revocation_send_error_cannot_confirm_closure(mediated_lease):
    """A broken R frame leaves the outcome uncertain and closes the transport."""
    lease, _authority, connection, _clock, _worker = mediated_lease
    lease.ready(connection)
    connection.send.side_effect = OSError("broken control")
    assert not lease.revoke_revision(8)
    connection.shutdown.assert_called_once_with(socket.SHUT_RDWR)
    lease.close()


@pytest.mark.parametrize("late_phase", ["ack", "send"])
def test_egress_lease_rejects_acknowledgement_after_exact_deadline(mediated_lease, late_phase):
    """An event already set after two seconds cannot make a late revision successful."""
    lease, _authority, connection, clock, _worker = mediated_lease
    lease.ready(connection)
    if late_phase == "ack":

        def late_ack(_timeout):
            """Deliver a closure frame after its deadline but before wait returns."""
            clock[0] = 12.01
            lease.revision_ack(8, True)
            return True

        lease._acknowledged.wait = Mock(side_effect=late_ack)
    else:

        def slow_send(frame):
            """Complete the R send only after its independent deadline."""
            clock[0] = 12.01
            return len(frame)

        connection.send.side_effect = slow_send
    assert not lease.revoke_revision(8)
    connection.shutdown.assert_called_once_with(socket.SHUT_RDWR)
    lease.close()


@pytest.mark.parametrize("case", ["current", "busy", "expired", "changed", "stopped", "send-error"])
def test_egress_lease_watch_checks_policy_without_stalling_health(mediated_lease, case):
    """The heartbeat sender keeps bounded freshness or terminates stale authority."""
    lease, authority, connection, clock, _worker = mediated_lease
    lease.ready(connection)
    lease._stopped.wait = Mock(side_effect=[False, True])
    authority.try_egress_policy_revision.return_value = 7
    if case in {"busy", "expired"}:
        authority.try_egress_policy_revision.return_value = None
    if case == "expired":
        clock[0] = 12.1
    if case == "changed":
        authority.try_egress_policy_revision.return_value = 8
    if case == "stopped":
        lease._stopped.is_set = Mock(return_value=True)
    if case == "send-error":
        connection.send.side_effect = OSError("closed")
        connection.shutdown.side_effect = OSError("already closed")
    lease._watch()
    if case in {"expired", "changed", "send-error"}:
        connection.shutdown.assert_called_once_with(socket.SHUT_RDWR)
    if case in {"current", "busy"}:
        assert [bytes(call.args[0])[:1] for call in connection.send.call_args_list] == [b"H", b"H"]
    lease.close()


@pytest.mark.parametrize("failure", ["unbound", "short-send"])
def test_egress_lease_requires_a_writable_bound_control_socket(mediated_lease, failure):
    """A missing or closed authenticated socket cannot carry a heartbeat frame."""
    lease, _authority, connection, _clock, _worker = mediated_lease
    if failure == "short-send":
        lease.ready(connection)
        connection.send.side_effect = None
        connection.send.return_value = 0
    with pytest.raises(OSError, match="unavailable|closed"):
        lease._send(b"H" + (7).to_bytes(8, "big"))
    lease.close()


def test_egress_lease_can_fail_before_receiving_a_control_socket(mediated_lease):
    """An unbound failed attempt stops without touching another connection."""
    lease, _authority, connection, _clock, _worker = mediated_lease
    lease._fail()
    assert lease._stopped.is_set()
    connection.shutdown.assert_not_called()


def test_egress_lease_never_sends_initial_heartbeat_after_prebind_revocation(mediated_lease):
    """A concurrent revision during bind cannot reactivate the stale approved grant."""
    lease, authority, connection, _clock, _worker = mediated_lease

    def send(frame):
        """Confirm only the revocation frame emitted by the race."""
        frame = bytes(frame)
        return len(frame)

    connection.send.side_effect = send
    lease._acknowledged.wait = Mock(side_effect=lambda _: lease.revision_ack(8, True) or True)
    authority.bind_egress.side_effect = lambda _revision, bound: bound.revoke_revision(8)
    with pytest.raises(OSError, match="revoked before activation"):
        lease.ready(connection)
    assert [call.args[0][0:1] for call in connection.send.call_args_list] == [b"R"]
    lease.close()


@pytest.mark.parametrize("phase", ["pause", "resume"])
def test_egress_lease_missing_control_ack_closes_authority(mediated_lease, monkeypatch, phase):
    """A healthy heartbeat cannot extend an independent missing barrier acknowledgement."""
    lease, _authority, connection, _clock, _worker = mediated_lease
    lease.ready(connection)
    monkeypatch.setattr(linux_transport, "_EGRESS_CONTROL_SECONDS", 0)
    assert not getattr(lease, phase)()
    connection.shutdown.assert_called_with(socket.SHUT_RDWR)
    lease.close()


def test_egress_revision_ack_deadline_is_independent_of_healthy_heartbeats(mediated_lease):
    """Withhold only R acknowledgement while H stays healthy; closure remains unconfirmed."""
    lease, authority, connection, _clock, _worker = mediated_lease
    lease.ready(connection)
    authority.try_egress_policy_revision.return_value = 7
    lease._stopped.wait = Mock(side_effect=[False, True])

    def withhold_ack(deadline):
        """Drive one valid health exchange without acknowledging revision closure."""
        assert deadline == 2.0
        lease._watch()
        lease.heartbeat_ack(7)
        assert lease.healthy()
        return False

    lease._acknowledged.wait = Mock(side_effect=withhold_ack)
    assert not lease.revoke_revision(8)
    assert not lease.revoke_revision(8)
    assert [bytes(call.args[0])[:1] for call in connection.send.call_args_list] == [
        b"H",
        b"R",
        b"H",
    ]
    connection.shutdown.assert_called_with(socket.SHUT_RDWR)
    lease.close()


def test_egress_lease_binding_failure_never_sends_a_heartbeat(mediated_lease):
    """A changed manager policy before activation keeps the mediator gate closed."""
    lease, authority, connection, _clock, worker = mediated_lease
    authority.bind_egress.side_effect = OSError("policy changed")
    with pytest.raises(OSError, match="policy changed"):
        lease.ready(connection)
    connection.send.assert_not_called()
    worker.start.assert_not_called()
    lease.close()
