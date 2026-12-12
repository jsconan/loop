"""Mediate scoped network connections for one macOS sandbox attempt."""

from __future__ import annotations

import ipaddress
import os
import select
import socket
import stat
import subprocess
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import TYPE_CHECKING, Self, cast
from urllib.parse import urlsplit

from ....utils.hashing import sha256_digest
from ....utils.network import MAX_ORIGIN_REVIEWS, normalize_egress_origin, reviewable_origin
from ....utils.process import read_ready
from ..contracts import SandboxRequest
from ..http_proxy import ProxyHandler, forward_plaintext, plaintext_request, relay_tunnel
from .compat import HTTP_PROXY_SERVICE
from .ingress import (
    INGRESS_ENDPOINT_NOT_READY,
    INGRESS_PEER_MISMATCH,
    INGRESS_SOCKET_ENVIRONMENT_VARIABLE,
    connector_arguments,
)
from .trust import (
    MAX_TLS_REQUEST_BYTES,
    TLS_CHAIN_REQUEST,
    TLS_REQUESTS,
    TLS_VERIFICATION_REQUEST,
    verify_tls_request,
)

if TYPE_CHECKING:
    from ....permissions.manager import PermissionManager

AUTHORITY_SECONDS = 2.0
POLL_SECONDS = 0.1
MAX_CLIENTS = 64
MAX_PENDING_RESOLUTIONS = 64
_RESOLUTION_SLOTS = threading.BoundedSemaphore(MAX_PENDING_RESOLUTIONS)
_TRUST_SLOTS = threading.BoundedSemaphore(16)
_MAX_RETAINED_TLS_CHAINS = 8
MAX_ROUTE_BYTES = 4096
ROUTE_TOOL = "/sbin/route"
_INGRESS_FAILURE = "The native macOS ingress connector failed."


def _read_exact(connection: socket.socket, size: int) -> bytes:
    """Read a bounded SOCKS frame without accepting a truncated request."""
    result = bytearray()
    while len(result) < size:
        chunk = connection.recv(size - len(result))
        if not chunk:
            raise OSError("Incomplete SOCKS request.")
        result.extend(chunk)
    return bytes(result)


def has_public_route(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Qualify a route reported by the host routing table before opening a socket.

    Args:
        address (ipaddress.IPv4Address | ipaddress.IPv6Address): Already classified public IP.

    Returns:
        bool: Whether the kernel reports a usable route outside host loopback.
    """
    try:
        for path in ("/sbin", ROUTE_TOOL):
            details = os.lstat(path)
            if details.st_uid != 0 or details.st_mode & 0o022 or stat.S_ISLNK(details.st_mode):
                return False
        result = subprocess.run(
            [ROUTE_TOOL, "-n", "get", "-inet" if address.version == 4 else "-inet6", str(address)],
            capture_output=True,
            check=True,
            timeout=1.0,
            env={},
        )
        if len(result.stdout) > MAX_ROUTE_BYTES:
            return False
        fields: dict[str, str] = {}
        for line in result.stdout.decode("ascii").splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                if key.strip() in fields:
                    return False
                fields[key.strip()] = value.strip()
        flags = fields.get("flags", "").strip("<>").split(",")
        interface = fields.get("interface", "")
        return (
            ipaddress.ip_address(fields.get("route to", "")) == address
            and bool(interface)
            and not interface.startswith("lo")
            and "UP" in flags
            and not {"LOCAL", "REJECT", "BLACKHOLE"}.intersection(flags)
        )
    except OSError, UnicodeError, ValueError, subprocess.SubprocessError:
        return False


class MacOSNetworkBroker:
    """Own one approved Unix egress proxy or host-loopback ingress route.

    The broker lives in the application process. If that process exits, it loses every broker
    descriptor, while a runnable but stalled policy authority loses its two-second lease.

    Args:
        request (SandboxRequest): Approved direction, exact endpoint and command deadline.
        path (Path): Fresh sealed egress socket or attempt-private ingress service endpoint.
        authority (PermissionManager): Manager that approved the request.
        revision (int): Active policy revision captured with approval.
    """

    request: SandboxRequest
    path: Path
    authority: PermissionManager
    revision: int
    _listener: socket.socket | None
    _lock: threading.Condition
    _sockets: set[socket.socket]
    _workers: set[threading.Thread]
    _acceptor: threading.Thread | None
    _watcher: threading.Thread | None
    _active: bool
    _closing: bool
    _paused: bool
    _pause_deadline: float | None
    _bound: bool
    _last_heartbeat: float
    _deadline: float
    _closed: threading.Event
    _confirmed: bool
    _revoked_revision: int | None
    _revocation_confirmed: bool
    _interrupted: bool
    _service_id: int | None
    _service_events: object | None
    _connectors: set[subprocess.Popen]
    _origin_cancel: threading.Event | None
    cancellation_event: threading.Event
    failure_detail: str
    _tls_hosts: frozenset[str]
    _tls_chains: dict[tuple[frozenset[str], str], tuple[float, bytes]]
    _origins: set[str]
    _review_origin: Callable[[str, int, threading.Event], bool] | None
    _stopping: threading.Event

    def __init__(
        self,
        request: SandboxRequest,
        path: Path,
        authority: PermissionManager,
        revision: int,
        *,
        review_origin: Callable[[str, int, threading.Event], bool] | None = None,
    ) -> None:
        if (
            (not request.egress_origins and request.ingress_port is None and review_origin is None)
            or request.network
            or revision < 0
        ):
            raise ValueError("The macOS broker requires one mediated-only approved grant.")
        self.request = request
        self._origins = set(request.egress_origins)
        self._review_origin = review_origin
        self._stopping = threading.Event()
        self._tls_hosts = frozenset(
            target.hostname
            for origin in request.egress_origins
            if (target := urlsplit(origin)).scheme == "https" and target.hostname is not None
        )
        self._tls_chains = {}
        self.path = path
        self.authority = authority
        self.revision = revision
        self._listener = None
        self._lock = threading.Condition()
        self._sockets = set()
        self._workers = set()
        self._acceptor = None
        self._watcher = None
        self._active = False
        self._closing = False
        self._paused = False
        self._pause_deadline = None
        self._bound = False
        self._last_heartbeat = 0.0
        self._deadline = request.deadline
        self._closed = threading.Event()
        self._confirmed = False
        self._revoked_revision = None
        self._revocation_confirmed = False
        self._interrupted = False
        self._service_id = None
        self._service_events = None
        self._connectors = set()
        self._origin_cancel = None
        self.cancellation_event = threading.Event()
        self.failure_detail = "Mediated network authority ended during this command."

    def __enter__(self) -> Self:
        parent = self.path.parent.lstat()
        if (
            not stat.S_ISDIR(parent.st_mode)
            or parent.st_uid != os.getuid()
            or stat.S_IMODE(parent.st_mode) != 0o700
            or self.path.exists()
            or self.path.is_symlink()
        ):
            raise OSError("Unsafe macOS mediator socket directory.")
        listener = socket.socket(
            socket.AF_INET if self.request.ingress_port is not None else socket.AF_UNIX,
            socket.SOCK_STREAM,
        )
        try:
            self._listener = listener
            with self._lock:
                self._active = True
                self._last_heartbeat = time.monotonic()
            self.authority.bind_egress(self.revision, self)
            self._bound = True
            with self._lock:
                if not self._active or self._paused:
                    raise OSError("Mediated network authority ended during activation.")
                listener.bind(
                    ("127.0.0.1", self.request.ingress_port)
                    if self.request.ingress_port is not None
                    else str(self.path),
                )
                listener.listen(16)
                listener.setblocking(False)
            self._acceptor = threading.Thread(target=self._accept, daemon=True)
            self._watcher = threading.Thread(target=self._watch, daemon=True)
            self._acceptor.start()
            self._watcher.start()
            return self
        except BaseException:
            self.close()
            if self._bound:
                self.authority.unbind_egress(self)
                self._bound = False
            raise

    def __exit__(self, *_error: object) -> None:
        confirmed = self.close()
        if self._bound:
            self.authority.unbind_egress(self)
            self._bound = False
        if not confirmed:
            raise OSError("MacOS mediated network closure could not be confirmed.")

    @property
    def interrupted(self) -> bool:
        """Report whether policy or mediator health interrupted this attempt.

        Returns:
            bool: True after authority loss or an active policy revision change.
        """
        with self._lock:
            return self._interrupted

    def pause(self) -> bool:
        """Block new connections before policy mutation.

        Returns:
            bool: Whether the admission barrier was installed.
        """
        with self._lock:
            if not self._active:
                return self._confirmed
            if not self._paused:
                self._paused = True
                self._pause_deadline = time.monotonic() + AUTHORITY_SECONDS
            return True

    def resume(self) -> bool:
        """Resume admission only while the original revision remains active.

        Returns:
            bool: Whether the unchanged attempt is again accepting connections.
        """
        with self._lock:
            if not self._active or not self._paused:
                return False
            if self._lease_current():
                self._paused = False
                self._pause_deadline = None
                self._lock.notify_all()
                return True
            self._interrupted = True
        self.close()
        return False

    def bind_runtime_deadline(self, deadline: float) -> bool:
        """Replace a live preparation ceiling with the launched command ceiling.

        Args:
            deadline (float): Bounded command deadline established at launch.

        Returns:
            bool: Whether the original lease remained live while binding.
        """
        with self._lock:
            if not self._active or not self._lease_current() or deadline <= time.monotonic():
                self._interrupted = True
                return False
            self._deadline = deadline
            return True

    def revoke_revision(self, revision: int) -> bool:
        """Close all covered transports and acknowledge one newer revision.

        Args:
            revision (int): Monotonic policy revision published by the manager.

        Returns:
            bool: Whether exact-revision closure completed within two seconds.
        """
        with self._lock:
            if self._revoked_revision is not None:
                return revision == self._revoked_revision and self._revocation_confirmed
            if revision <= self.revision:
                return False
            self._revoked_revision = revision
            self._interrupted = True
        deadline = time.monotonic() + AUTHORITY_SECONDS
        confirmed = self.close() and time.monotonic() <= deadline
        with self._lock:
            self._revocation_confirmed = confirmed
        return confirmed

    def allow_new(self, *, wait: bool = False) -> bool:
        """Check the active admission gate, revision lease, and command deadline.

        Args:
            wait (bool): Wait through a bounded policy pause before checking authorization.

        Returns:
            bool: Whether a fresh client and upstream may be admitted.
        """
        with self._lock:
            if wait and self._pause_deadline is not None:
                self._lock.wait_for(
                    lambda: not self._active or not self._paused,
                    timeout=min(self._pause_deadline, self._deadline) - time.monotonic(),
                )
            return self._active and not self._paused and self._lease_current()

    def active(self) -> bool:
        """Check whether existing transports retain their bounded authority.

        Returns:
            bool: Whether covered forwarding may continue.
        """
        with self._lock:
            if self._active and not self._lease_current():
                self._interrupted = True
                return False
            return self._active

    def bind_service(self, process_id: int, cancellation: threading.Event | None) -> None:
        """Retain the unreaped foreground identity until publication closes before cleanup.

        Args:
            process_id (int): Newly spawned foreground PID, never polled or reaped yet.
            cancellation (threading.Event | None): Original command cancellation signal.

        Raises:
            OSError: The process cannot be observed or publication authority has ended.
        """
        with self._lock:
            if not self._active or self._service_id is not None:
                raise OSError("Ingress foreground identity cannot be rebound.")
            queue = select.kqueue()
            try:
                queue.control(
                    [
                        select.kevent(
                            process_id,
                            filter=select.KQ_FILTER_PROC,
                            flags=select.KQ_EV_ADD | select.KQ_EV_ENABLE,
                            fflags=select.KQ_NOTE_EXIT,
                        ),
                    ],
                    0,
                    0,
                )
            except BaseException:
                queue.close()
                raise
            self._service_events = queue
            self._service_id = process_id
            self._origin_cancel = cancellation

    def _lease_current(self) -> bool:
        """Evaluate a lease while the broker lock is held."""
        return (
            time.monotonic() < self._deadline
            and time.monotonic() - self._last_heartbeat < AUTHORITY_SECONDS
            and (self._pause_deadline is None or time.monotonic() < self._pause_deadline)
        )

    def close(self) -> bool:
        """Stop admission, close all transports, and settle bounded worker cleanup.

        Returns:
            bool: Whether listener and all covered sockets and workers closed.
        """
        with self._lock:
            if self._closing:
                waiting = True
                listener = None
                sockets = ()
                workers = ()
            else:
                waiting = False
                self._closing = True
                self._stopping.set()
                self._active = False
                self._lock.notify_all()
                self._tls_chains.clear()
                listener = self._listener
                sockets = tuple(self._sockets)
                workers = tuple(self._workers)
                self._service_id = None
                if self._service_events is not None:
                    self._service_events.close()
                    self._service_events = None
                for connector in self._connectors:
                    try:
                        connector.kill()
                    except ProcessLookupError:
                        pass
        if waiting:
            return self._closed.wait(AUTHORITY_SECONDS) and self._confirmed
        if listener is not None:
            listener.close()
        for connection in sockets:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            connection.close()
        deadline = time.monotonic() + AUTHORITY_SECONDS
        for worker in workers:
            if worker is not threading.current_thread():
                worker.join(max(0.0, deadline - time.monotonic()))
        confirmed = all(
            worker is threading.current_thread() or not worker.is_alive() for worker in workers
        )
        with self._lock:
            confirmed = confirmed and not self._connectors
            self._confirmed = confirmed
            self._closed.set()
        return confirmed

    def _watch(self) -> None:
        """Renew the exact active revision or independently expire every transport."""
        try:
            while True:
                with self._lock:
                    if not self._active:
                        return
                with self._lock:
                    if self._service_events is not None and self._service_events.control(
                        None,
                        1,
                        0,
                    ):
                        break
                    if self._origin_cancel is not None and self._origin_cancel.is_set():
                        self.cancellation_event.set()
                try:
                    current = self.authority.try_egress_policy_revision(self.revision)
                except OSError:
                    current = -1
                if current is not None:
                    with self._lock:
                        if current != self.revision or not self._lease_current():
                            self._interrupted = True
                            break
                        self._last_heartbeat = time.monotonic()
                if not self.active():
                    with self._lock:
                        self._interrupted = True
                    break
                time.sleep(POLL_SECONDS)
        except BaseException:
            with self._lock:
                self._interrupted = True
            raise
        finally:
            if self.request.ingress_port is not None and self.interrupted:
                self.cancellation_event.set()
            self.close()

    def _accept(self) -> None:
        """Accept only bounded local clients while the attempt lease remains current."""
        listener = self._listener
        if listener is None:
            return
        while self.active():
            worker = None
            client = None
            try:
                if not read_ready((listener,), POLL_SECONDS):
                    continue
                client, _ = listener.accept()
                if not self._track(client, local_proxy=self.request.ingress_port is None):
                    client.close()
                    continue
                with self._lock:
                    if (
                        not self._active
                        or (self._paused and self.request.ingress_port is not None)
                        or not self._lease_current()
                        or len(self._workers) >= MAX_CLIENTS
                    ):
                        self._sockets.discard(client)
                        client.close()
                        continue
                    worker = threading.Thread(
                        target=self._serve_ingress
                        if self.request.ingress_port is not None
                        else self._serve,
                        args=(client,),
                        daemon=True,
                    )
                    self._workers.add(worker)
                    worker.start()
            except OSError, ValueError, RuntimeError:
                with self._lock:
                    if worker is not None:
                        self._workers.discard(worker)
                if client is not None:
                    self.release(client)
                break
        with self._lock:
            if self._active:
                self._interrupted = True
        self.close()

    def _track(self, connection: socket.socket, *, local_proxy: bool = False) -> bool:
        """Retain a bounded descriptor, including local clients waiting for policy."""
        with self._lock:
            if (
                not self._active
                or not self._lease_current()
                or (self._paused and not local_proxy)
                or len(self._sockets) >= MAX_CLIENTS * 2
            ):
                return False
            self._sockets.add(connection)
            return True

    def release(self, connection: socket.socket) -> None:
        """Remove and close one owned connection.

        Args:
            connection (socket.socket): A client or upstream owned by this attempt.
        """
        with self._lock:
            self._sockets.discard(connection)
        connection.close()

    def _origin(self, address_type: int, connection: socket.socket) -> str | None:
        """Match one SOCKS destination to exactly one approved HTTP(S) origin."""
        if address_type == 3:
            length = _read_exact(connection, 1)[0]
            if not 1 <= length <= 253:
                return None
            host = _read_exact(connection, length).decode("ascii").lower()
        elif address_type == 1:
            host = str(ipaddress.IPv4Address(_read_exact(connection, 4)))
        else:
            return None
        port = int.from_bytes(_read_exact(connection, 2), "big")
        matches = []
        for scheme in ("http", "https"):
            candidate = f"{scheme}://{host}"
            if port != (80 if scheme == "http" else 443):
                candidate += f":{port}"
            try:
                candidate = normalize_egress_origin(candidate)
            except ValueError:
                continue
            if candidate in self._origins:
                matches.append(candidate)
        if matches:
            return matches[0] if len(matches) == 1 else None
        if self._review_origin is not None and port in (80, 443):
            try:
                return normalize_egress_origin(f"{'https' if port == 443 else 'http'}://{host}")
            except ValueError:
                pass
        return None

    def _authorize_destination(self, origin: str) -> bool:
        """Check the lease and permit one exact origin before any DNS or socket operation."""
        if not self.allow_new(wait=True):
            return False
        with self._lock:
            if origin in self._origins:
                return True
            if len(self._origins) >= MAX_ORIGIN_REVIEWS:
                return False
        if (
            self._review_origin is None
            or not reviewable_origin(origin)
            or not self._review_origin(origin, self.revision, self._stopping)
            or not self.allow_new(wait=True)
        ):
            return False
        target = urlsplit(origin)
        with self._lock:
            if origin not in self._origins and len(self._origins) >= MAX_ORIGIN_REVIEWS:
                return False
            self._origins.add(origin)
            if target.scheme == "https":
                self._tls_hosts |= {cast(str, target.hostname)}
        return True

    def connect(self, origin: str) -> socket.socket | None:
        """Connect an approved origin through a pinned public IPv4 route.

        Args:
            origin (str): Exact normalized HTTP(S) destination.

        Returns:
            socket.socket | None: Tracked connection, or None if denied or unavailable.
        """
        if not self._authorize_destination(origin):
            return None
        target = urlsplit(origin)
        if not _RESOLUTION_SLOTS.acquire(blocking=False):
            return None
        try:
            answers = socket.getaddrinfo(
                target.hostname,
                target.port or (443 if target.scheme == "https" else 80),
                type=socket.SOCK_STREAM,
            )
        except OSError:
            return None
        finally:
            _RESOLUTION_SLOTS.release()
        for family, kind, protocol, _, address in answers:
            if family != socket.AF_INET:
                continue
            try:
                numeric = ipaddress.IPv4Address(address[0])
            except ipaddress.AddressValueError:
                continue
            if not numeric.is_global or not has_public_route(numeric):
                continue
            with self._lock:
                if not self.allow_new(wait=True):
                    return None
                try:
                    upstream = socket.socket(family, kind, protocol)
                except OSError:
                    continue
                if not self._track(upstream):
                    upstream.close()
                    return None
            try:
                upstream.settimeout(min(1.0, max(0.1, self._deadline - time.monotonic())))
                upstream.connect(address)
                upstream.settimeout(None)
                if not self.allow_new(wait=True):
                    self.release(upstream)
                    return None
                return upstream
            except OSError:
                self.release(upstream)
        return None

    def _fail_ingress(self, detail: str) -> None:
        """Fail live publication without reclassifying shutdown or owner cancellation."""
        with self._lock:
            if self._active and not self.cancellation_event.is_set():
                self.failure_detail = detail
                self._interrupted = True
                self._active = False
                self.cancellation_event.set()

    def _read_ingress_outcome(self, connector: subprocess.Popen) -> None:
        """Distinguish successful and not-yet-ready exchanges from connector failures."""
        try:
            code = connector.wait(timeout=AUTHORITY_SECONDS)
        except OSError, subprocess.SubprocessError:
            self._fail_ingress(_INGRESS_FAILURE)
        else:
            if code == INGRESS_PEER_MISMATCH:
                self._fail_ingress(
                    "macOS ingress requires exec of the live foreground Unix service at "
                    f"{INGRESS_SOCKET_ENVIRONMENT_VARIABLE}; descendant services are unsupported.",
                )
            elif code not in (0, INGRESS_ENDPOINT_NOT_READY):
                self._fail_ingress(_INGRESS_FAILURE)

    def _serve_ingress(self, client: socket.socket) -> None:
        """Exchange client bytes only through a native-confined authenticated connector."""
        connector = None
        try:
            try:
                with self._lock:
                    if not self._active or self._service_id is None or self._paused:
                        return
                    connector = subprocess.Popen(
                        connector_arguments(self.path, self._service_id),
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        close_fds=True,
                        env={"PATH": "/usr/bin:/bin", "LANG": "C"},
                    )
                    self._connectors.add(connector)
            except OSError, ValueError, subprocess.SubprocessError:
                self._fail_ingress(_INGRESS_FAILURE)
                return
            client.settimeout(AUTHORITY_SECONDS)
            reading_client = True
            while self.active():
                sources = (connector.stdout, client) if reading_client else (connector.stdout,)
                ready = read_ready(sources, POLL_SECONDS)
                if connector.stdout in ready:
                    try:
                        data = os.read(connector.stdout.fileno(), 65536)
                    except OSError:
                        self._fail_ingress(_INGRESS_FAILURE)
                        return
                    if not data:
                        self._read_ingress_outcome(connector)
                        return
                    client.sendall(data)
                if client in ready:
                    data = client.recv(65536)
                    try:
                        if not data:
                            connector.stdin.close()
                            reading_client = False
                        else:
                            connector.stdin.write(data)
                            connector.stdin.flush()
                    except BrokenPipeError:
                        self._read_ingress_outcome(connector)
                        return
        except OSError, ValueError:
            pass
        finally:
            if connector is not None:
                try:
                    connector.kill()
                    connector.wait(timeout=AUTHORITY_SECONDS)
                except OSError, subprocess.SubprocessError:
                    with self._lock:
                        self._interrupted = True
                else:
                    with self._lock:
                        self._connectors.discard(connector)
                finally:
                    connector.stdin.close()
                    connector.stdout.close()
            self.release(client)
            with self._lock:
                self._workers.discard(threading.current_thread())

    def _serve(self, client: socket.socket) -> None:
        """Serve the selected proxy protocol using the same scoped Unix listener."""
        upstream = None
        try:
            client.settimeout(AUTHORITY_SECONDS)
            first = client.recv(1, socket.MSG_PEEK)
            if not first:
                return
            if first != b"\x05":
                if HTTP_PROXY_SERVICE not in self.request.forbidden_backend_options:
                    if first in TLS_REQUESTS:
                        self._verify_tls(client)
                    else:
                        ProxyHandler(client, ("localhost", 0), self)
                return
            _, count = _read_exact(client, 2)
            if not 1 <= count <= 16 or 0 not in _read_exact(client, count):
                client.sendall(b"\x05\xff")
                return
            client.sendall(b"\x05\x00")
            version, command, reserved, address_type = _read_exact(client, 4)
            if version != 5 or command != 1 or reserved != 0:
                return
            origin = self._origin(address_type, client)
            if origin is None or (upstream := self.connect(origin)) is None:
                client.sendall(b"\x05\x02\x00\x01\x00\x00\x00\x00\x00\x00")
                return
            client.sendall(b"\x05\x00\x00\x01\x00\x00\x00\x00\x00\x00")
            if urlsplit(origin).scheme == "http":
                SocksHttpHandler(client, ("localhost", 0), self, origin, upstream)
            else:
                client.settimeout(None)
                relay_tunnel(client, upstream, self.active)
        except OSError, UnicodeError, ValueError:
            pass
        finally:
            if upstream is not None:
                self.release(upstream)
            self.release(client)
            with self._lock:
                self._workers.discard(threading.current_thread())

    def _verify_tls(self, client: socket.socket) -> None:
        """Return scoped certificate evidence only while the attempt authorizes it."""
        header = _read_exact(client, 5)
        kind = header[:1]
        length = int.from_bytes(header[1:], "big")
        if not 0 < length <= MAX_TLS_REQUEST_BYTES or not self.allow_new(wait=True):
            return
        data = _read_exact(client, length)
        digest = sha256_digest(data) if kind == TLS_CHAIN_REQUEST else None
        with self._lock:
            if not self.allow_new(wait=True):
                return
            hosts = self._tls_hosts
            chain_key = (hosts, digest) if digest is not None else None
            cached = self._tls_chains.get(chain_key) if chain_key is not None else None
            now = time.monotonic()
            cached_reply = cached[1] if cached is not None and now < cached[0] else None
            if cached_reply is None and not _TRUST_SLOTS.acquire(blocking=False):
                return
        if cached_reply is not None:
            client.sendall(cached_reply)
            return
        deadline = now + AUTHORITY_SECONDS

        def preliminary_current() -> bool:
            """Share one lease and deadline across the preliminary host checks."""
            return time.monotonic() < deadline and self.active()

        try:
            reply = verify_tls_request(
                data,
                hosts,
                preliminary_current=preliminary_current,
                kind=kind,
            )
        finally:
            _TRUST_SLOTS.release()
        if self.active() and (kind == TLS_VERIFICATION_REQUEST or time.monotonic() < deadline):
            if chain_key is not None and len(reply) > 4:
                # Bound retained evidence per attempt. Verdicts and dictionaries stay fresh.
                with self._lock:
                    if self._closing:
                        return
                    self._tls_chains.pop(chain_key, None)
                    if len(self._tls_chains) == _MAX_RETAINED_TLS_CHAINS:
                        del self._tls_chains[next(iter(self._tls_chains))]
                    self._tls_chains[chain_key] = deadline, reply
            client.sendall(reply)


class SocksHttpHandler(BaseHTTPRequestHandler):
    """Parse one plaintext HTTP request on an already checked SOCKS connection.

    Args:
        request (socket.socket): Connected sandbox client.
        client_address (tuple[str, int]): Non-authoritative local display address.
        server (MacOSNetworkBroker): Attempt broker that owns the pinned upstream.
        origin (str): Exact approved HTTP origin.
        upstream (socket.socket): Already checked numeric transport.
    """

    protocol_version = "HTTP/1.1"
    server: MacOSNetworkBroker
    origin: str
    upstream: socket.socket

    def __init__(
        self,
        request: socket.socket,
        client_address: tuple[str, int],
        server: MacOSNetworkBroker,
        origin: str,
        upstream: socket.socket,
    ) -> None:
        self.origin = origin
        self.upstream = upstream
        super().__init__(request, client_address, server)

    def log_message(self, format: str, *args: object) -> None:
        """Discard request paths and destinations from routine broker output.

        Args:
            format (str): Standard-library log template, intentionally ignored.
            *args (object): Standard-library arguments, intentionally ignored.
        """
        del format, args

    def do_GET(self) -> None:
        """Forward one checked plaintext GET request."""
        self._forward()

    def do_HEAD(self) -> None:
        """Forward one checked plaintext HEAD request."""
        self._forward()

    def do_POST(self) -> None:
        """Forward one checked plaintext POST request with a bounded body."""
        self._forward()

    def _forward(self) -> None:
        """Validate visible authority and headers before forwarding one request."""
        self.close_connection = True
        target = urlsplit(self.origin)
        try:
            if not self.path.startswith("/") or self.path.startswith("//") or "#" in self.path:
                raise ValueError("Unsupported or ambiguous plaintext request.")
            request = plaintext_request(self.command, self.headers, target.netloc, self.path)
        except TypeError, ValueError:
            self.send_error(403)
            return
        forward_plaintext(
            self.upstream,
            self.connection,
            request,
            reader=self.rfile,
            active=self.server.active,
        )
