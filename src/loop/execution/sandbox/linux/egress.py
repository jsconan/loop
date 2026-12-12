"""Broker scoped network connections in the trusted Linux receiver."""

from __future__ import annotations

import array
import ctypes
import ipaddress
import json
import os
import socket
import stat
import subprocess
import threading
import time
from collections.abc import Callable
from urllib.parse import urlsplit

from ....utils.network import MAX_ORIGIN_REVIEWS, reviewable_origin
from ....utils.process import read_ready
from ..contracts import SandboxRequest

MAX_CLIENTS = 64
AUTHORITY_SECONDS = 2.0
POLL_SECONDS = 0.1
ROUTE_TOOL = "/usr/bin/ip"
MAX_ROUTE_BYTES = 4096


def start_namespace_proxy(descriptor: int) -> int:
    """Start an attempt-private loopback FD handoff before replacing payload setup.

    Args:
        descriptor (int): One inherited connected Unix sequenced-packet socket endpoint.

    Returns:
        int: TCP port used only inside this attempt's private network namespace.

    Raises:
        OSError: The listener, fork, or inherited handoff cannot be established.
    """
    channel = socket.socket(fileno=descriptor)
    try:
        channel.settimeout(AUTHORITY_SECONDS)
        if channel.recv(1) != b"G":
            raise OSError("Mediated egress authority did not activate.")
        # Seal the trusted process before fork. The proxy child inherits nondumpability,
        # while execve may reset it only for the future untrusted shell in the parent.
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl.argtypes = [ctypes.c_int, *([ctypes.c_ulong] * 4)]
        libc.prctl.restype = ctypes.c_int
        if libc.prctl(4, 0, 0, 0, 0) != 0 or libc.prctl(3, 0, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "Mediated egress proxy identity could not be sealed.")
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            listener.bind(("127.0.0.1", 0))
            listener.listen(16)
            port = listener.getsockname()[1]
            child = os.fork()
            if child == 0:
                try:
                    with open(os.devnull, "wb", buffering=0) as sink:
                        os.dup2(sink.fileno(), 1)
                        os.dup2(sink.fileno(), 2)
                    while True:
                        client, _ = listener.accept()
                        with client:
                            payload = array.array("i", [client.fileno()])
                            channel.sendmsg(
                                [b"C"],
                                [(socket.SOL_SOCKET, socket.SCM_RIGHTS, payload)],
                            )
                except OSError, ValueError:
                    pass
                finally:
                    os._exit(0)
            return port
        finally:
            listener.close()
    finally:
        channel.close()


def has_public_route(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Qualify a route reported by the host routing table before opening a socket.

    Args:
        address (ipaddress.IPv4Address | ipaddress.IPv6Address): Already classified public IP.

    Returns:
        bool: Whether the kernel reports a usable route outside host loopback.
    """
    try:
        for path in ("/usr", "/usr/bin", ROUTE_TOOL):
            details = os.lstat(path)
            if details.st_uid != 0 or details.st_mode & 0o022 or stat.S_ISLNK(details.st_mode):
                return False
        result = subprocess.run(
            [
                ROUTE_TOOL,
                "-j",
                "route",
                "get",
                str(address),
            ],
            capture_output=True,
            check=True,
            timeout=1.0,
            env={},
        )
        if len(result.stdout) > MAX_ROUTE_BYTES:
            return False
        routes = json.loads(result.stdout)
        return (
            isinstance(routes, list)
            and len(routes) == 1
            and isinstance(routes[0], dict)
            and routes[0].get("type", "unicast") == "unicast"
            and routes[0].get("dev") != "lo"
            and "encap" not in routes[0]
            and isinstance(routes[0].get("dev"), str)
        )
    except OSError, ValueError, subprocess.SubprocessError:
        return False


class NetworkBroker:
    """Own checked host transports for one isolated sandbox attempt.

    Args:
        request (SandboxRequest): Approved network direction, endpoint and command deadline.
        channel (socket.socket): Inherited private Unix handoff endpoint from this attempt.
    """

    request: SandboxRequest
    channel: socket.socket
    _lock: threading.Condition
    _sockets: set[socket.socket]
    _workers: set[threading.Thread]
    _reader: threading.Thread
    _active: bool
    _last_heartbeat: float
    _revision: int | None
    _lease_started: bool
    _deadline: float
    _gate_open: bool
    _paused: bool
    _closed: threading.Event
    _uncertain: bool
    _listener: socket.socket | None
    _ingress_clients: dict[int, socket.socket]
    _next_client: int
    _origins: set[str]
    _origin_reviews: dict[str, tuple[int, threading.Event]]
    _send_query: Callable[[bytes], None] | None

    def __init__(
        self,
        request: SandboxRequest,
        channel: socket.socket,
        *,
        send_query: Callable[[bytes], None] | None = None,
    ) -> None:
        if (
            not request.egress_origins and request.ingress_port is None and send_query is None
        ) or request.network:
            raise ValueError("The broker requires one isolated mediated network grant.")
        self.request = request
        self.channel = channel
        self._lock = threading.Condition()
        self._sockets = set()
        self._workers = set()
        self._active = True
        self._last_heartbeat = 0.0
        self._revision = None
        self._lease_started = False
        self._deadline = request.deadline
        self._gate_open = False
        self._paused = False
        self._closed = threading.Event()
        self._uncertain = False
        self._listener = None
        self._ingress_clients = {}
        self._next_client = 0
        self._origins = set(request.egress_origins)
        self._origin_reviews = {}
        self._send_query = send_query
        self._reader = threading.Thread(target=self._receive, daemon=True)
        self._reader.start()

    def heartbeat(self, revision: int) -> bool:
        """Renew only the initially bound revision over the authenticated control socket.

        Args:
            revision (int): Monotonic approved policy revision from the application authority.

        Returns:
            bool: Whether this heartbeat matches the attempt's active revision.
        """
        with self._lock:
            if not self._active or revision < 0:
                return False
            if self._revision is None:
                self._revision = revision
            if revision != self._revision:
                return False
            self._last_heartbeat = time.monotonic()
            if not self._gate_open:
                try:
                    if self.request.ingress_port is not None:
                        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                        self._listener.bind(("127.0.0.1", self.request.ingress_port))
                        self._listener.listen(16)
                        self._listener.setblocking(False)
                    if self.channel.send(b"G") != 1:
                        return False
                except OSError:
                    return False
                self._gate_open = True
            return True

    def start_lease(self, deadline: float) -> None:
        """Bind the command deadline and start the first-heartbeat budget at native spawn.

        Args:
            deadline (float): Absolute execution deadline used by the native supervisor.
        """
        with self._lock:
            self._deadline = deadline
            self._lease_started = True
            self._last_heartbeat = time.monotonic()

    def lease_expired(self) -> bool:
        """Report a missed independent authority deadline.

        Returns:
            bool: Whether two seconds passed without a valid heartbeat after launch.
        """
        with self._lock:
            return (
                self._lease_started and time.monotonic() - self._last_heartbeat >= AUTHORITY_SECONDS
            )

    def accept_revision(self, revision: int) -> bool:
        """Reject stale revision frames and close every covered route before acknowledgement.

        Args:
            revision (int): Exact new policy revision delivered by the active authority.

        Returns:
            bool: Whether the revision advanced and closure was confirmed.
        """
        with self._lock:
            current = self._revision
        if current is None or revision <= current:
            self.close()
            return False
        return self.close()

    def pause(self, revision: int) -> bool:
        """Block new connections while the approving policy is being updated.

        Args:
            revision (int): Exact currently approved revision.

        Returns:
            bool: Whether the admission barrier applies to this active attempt.
        """
        with self._lock:
            if not self._active or self._revision != revision:
                return False
            self._paused = True
            return True

    def resume(self, revision: int) -> bool:
        """Reopen admission only when the same active policy revision remains approved.

        Args:
            revision (int): Exact unchanged policy revision.

        Returns:
            bool: Whether new connections may resume.
        """
        with self._lock:
            if not self._active or self._revision != revision or not self._paused:
                return False
            self._paused = False
            self._lock.notify_all()
            return True

    def allow_new(self, *, wait: bool = False) -> bool:
        """Report whether this lease permits a new destination connection.

        Args:
            wait (bool): Wait through a bounded policy pause before checking authorization.

        Returns:
            bool: Active, unpaused admission before the command deadline.
        """
        with self._lock:
            if wait and self._paused:
                self._lock.wait_for(
                    lambda: not self._active or not self._paused,
                    timeout=min(self._deadline - time.monotonic(), AUTHORITY_SECONDS),
                )
            return not self._paused and self._lease_current()

    def active(self) -> bool:
        """Check the bound deadline and independent two-second authority lease.

        Returns:
            bool: Whether new or continuing transports still have authority.
        """
        with self._lock:
            return self._lease_current()

    def _lease_current(self) -> bool:
        """Check the bound process and heartbeat while the caller owns the lock."""
        now = time.monotonic()
        return (
            self._active
            and self._gate_open
            and self._revision is not None
            and now < self._deadline
            and now - self._last_heartbeat < AUTHORITY_SECONDS
        )

    def close(self) -> bool:
        """Stop new handoffs and close every tracked client and upstream socket.

        Returns:
            bool: Whether all covered sockets and worker threads closed within two seconds.
        """
        with self._lock:
            if not self._active:
                already_closing = True
                sockets = ()
                workers = ()
            else:
                already_closing = False
                self._active = False
                self._lock.notify_all()
                for _, decision in self._origin_reviews.values():
                    decision.set()
                sockets = tuple(self._sockets)
                workers = tuple(self._workers)
        if already_closing:
            return self._closed.wait(AUTHORITY_SECONDS) and not self._uncertain
        if self._listener is not None:
            self._listener.close()
        for connection in sockets:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            connection.close()
        try:
            self.channel.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.channel.close()
        deadline = time.monotonic() + AUTHORITY_SECONDS
        for worker in workers:
            if worker is not threading.current_thread():
                worker.join(max(0.0, deadline - time.monotonic()))
        with self._lock:
            self._uncertain = self._uncertain or any(worker.is_alive() for worker in workers)
            result = not self._uncertain
        self._closed.set()
        return result

    def origin_decision(self, ticket: int, approved: bool) -> bool:
        """Settle a pending exact decision from the authenticated application control channel.

        Args:
            ticket (int): Attempt-local ticket supplied by the receiver.
            approved (bool): Whether the owner granted the exact requested origin.

        Returns:
            bool: Whether this message settled an active original query.
        """
        with self._lock:
            if self._active:
                for origin, (identity, settled) in self._origin_reviews.items():
                    if ticket == identity and not settled.is_set():
                        if approved:
                            self._origins.add(origin)
                        settled.set()
                        return True
        return False

    def _authorize_destination(self, origin: str) -> bool:
        """Reuse a scoped grant or get one shared decision before performing DNS."""
        if not self.allow_new(wait=True):
            return False
        with self._lock:
            if origin in self._origins:
                return True
            if self._send_query is None or not reviewable_origin(origin):
                return False
            pending = self._origin_reviews.get(origin)
            if pending is None:
                if len(self._origin_reviews) >= MAX_ORIGIN_REVIEWS:
                    return False
                pending = len(self._origin_reviews) + 1, threading.Event()
                self._origin_reviews[origin] = pending
                first = True
            else:
                first = False
            ticket, settled = pending
        if first:
            name = origin.encode("ascii")
            try:
                self._send_query(bytes((ord("Q"), ticket, len(name))) + name)
            except OSError:
                settled.set()
                return False
        if not settled.wait(max(0.0, self._deadline - time.monotonic())) or not self.allow_new(
            wait=True,
        ):
            return False
        with self._lock:
            return origin in self._origins

    def connect(self, origin: str) -> socket.socket | None:
        """Resolve once, filter every address, and connect only to a selected numeric peer.

        Args:
            origin (str): Canonical approved destination authority.

        Returns:
            socket.socket | None: Tracked pinned upstream socket, or None on denial/failure.
        """
        if not self._authorize_destination(origin):
            return None
        target = urlsplit(origin)
        if target.hostname is None:
            return None
        port = target.port or (443 if target.scheme == "https" else 80)
        try:
            answers = socket.getaddrinfo(target.hostname, port, type=socket.SOCK_STREAM)
        except OSError:
            return None
        for family, kind, protocol, _, address in answers:
            # IPv6 transition mechanisms can carry private IPv4 destinations through a
            # globally routed address. Qualify IPv4 mediation first; fail closed for AAAA.
            if family != socket.AF_INET:
                continue
            try:
                numeric = ipaddress.ip_address(address[0])
            except ValueError:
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

    def release(self, connection: socket.socket) -> None:
        """Remove and close one owned transport after forwarding settles.

        Args:
            connection (socket.socket): Tracked client or upstream socket.
        """
        with self._lock:
            self._sockets.discard(connection)
        connection.close()

    def _track(self, connection: socket.socket, *, local_proxy: bool = False) -> bool:
        """Retain a bounded descriptor, including local clients waiting for policy."""
        with self._lock:
            if (
                not self._lease_current()
                or (self._paused and not local_proxy)
                or len(self._sockets) >= MAX_CLIENTS * 2
            ):
                return False
            self._sockets.add(connection)
            return True

    def _receive(self) -> None:
        """Receive only connected TCP descriptors from the attempt-private bridge."""
        if self.request.ingress_port is not None:
            self._receive_ingress()
            return
        while True:
            with self._lock:
                if not self._active:
                    break
            try:
                if not read_ready((self.channel,), POLL_SECONDS):
                    continue
                data, controls, flags, _ = self.channel.recvmsg(
                    1,
                    socket.CMSG_SPACE(array.array("i", [0]).itemsize),
                    socket.MSG_CMSG_CLOEXEC,
                )
            except OSError, ValueError:
                break
            descriptors = array.array("i")
            for level, kind, payload in controls:
                if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                    descriptors.frombytes(
                        payload[: len(payload) - len(payload) % descriptors.itemsize],
                    )
            if (
                data != b"C"
                or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC)
                or len(descriptors) != 1
            ):
                for descriptor in descriptors:
                    os.close(descriptor)
                break
            try:
                client = socket.socket(fileno=descriptors[0])
            except OSError:
                try:
                    os.close(descriptors[0])
                except OSError:
                    pass
                break
            try:
                if (
                    client.family != socket.AF_INET
                    or client.type != socket.SOCK_STREAM
                    or client.getsockname()[0] != "127.0.0.1"
                    or client.getpeername()[0] != "127.0.0.1"
                    or not self._track(client, local_proxy=True)
                ):
                    client.close()
                    continue
                with self._lock:
                    if not self._active:
                        break
                    if len(self._workers) >= MAX_CLIENTS:
                        self._sockets.discard(client)
                        client.close()
                        continue
                    worker = threading.Thread(target=self._serve, args=(client,), daemon=True)
                    # Closure must only see workers that can be joined.
                    worker.start()
                    self._workers.add(worker)
            except OSError, RuntimeError:
                self.release(client)
                break
        self.close()

    def _receive_ingress(self) -> None:
        """Keep host duplicates for revocation and pass only accepted loopback clients."""
        try:
            while True:
                with self._lock:
                    if not self._active:
                        return
                    listener = self._listener
                sockets = [self.channel, *([listener] if listener is not None else [])]
                ready = read_ready(sockets, POLL_SECONDS)
                if self.channel in ready:
                    message = self.channel.recv(6)
                    if len(message) != 5 or message[:1] != b"D":
                        return
                    client = self._ingress_clients.pop(int.from_bytes(message[1:]), None)
                    if client is None:
                        return
                    self.release(client)
                if listener is not None and listener in ready:
                    client, _ = listener.accept()
                    with self._lock:
                        admitted = (
                            self.allow_new()
                            and len(self._sockets) < MAX_CLIENTS
                            and self._track(client)
                        )
                    if not admitted:
                        client.close()
                        continue
                    self._next_client += 1
                    identifier = self._next_client.to_bytes(4)
                    self._ingress_clients[self._next_client] = client
                    handles = array.array("i", [client.fileno()])
                    if (
                        self.channel.sendmsg(
                            [b"C" + identifier],
                            [(socket.SOL_SOCKET, socket.SCM_RIGHTS, handles)],
                        )
                        != 5
                    ):
                        return
        except OSError, ValueError, OverflowError:
            return
        finally:
            self.close()

    def _serve(self, client: socket.socket) -> None:
        """Run one bounded proxy parser and release its client even on failure."""
        try:
            # Only proxy connections need the HTTP stack. Namespace setup also imports this module.
            from ..http_proxy import ProxyHandler

            client.settimeout(2.0)
            ProxyHandler(client, client.getpeername(), self)
        except OSError, ValueError:
            pass
        finally:
            self.release(client)
            with self._lock:
                self._workers.discard(threading.current_thread())
