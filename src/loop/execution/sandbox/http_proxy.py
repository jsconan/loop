"""Parse standard HTTP proxy requests independently of the attempt transport."""

from __future__ import annotations

import socket
from collections.abc import Callable
from http.client import HTTPMessage
from http.server import BaseHTTPRequestHandler
from typing import BinaryIO, Protocol
from urllib.parse import urlsplit

from ...utils.network import normalize_egress_origin
from ...utils.process import read_ready

POLL_SECONDS = 0.1
MAX_BODY_BYTES = 16 * 1024 * 1024
_FORWARDED_METHODS = frozenset({"GET", "HEAD", "POST"})
_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    },
)


class ProxyConnections(Protocol):
    """Use the attempt owner's address checks, connection lifetime and revocation gate."""

    def connect(self, origin: str) -> socket.socket | None:
        """Check and connect to one authorized destination.

        Args:
            origin (str): Exact normalized HTTP(S) destination.

        Returns:
            socket.socket | None: Owned upstream connection, or None when refused.
        """

    def release(self, connection: socket.socket) -> None:
        """Close a connection registered with the owning lease.

        Args:
            connection (socket.socket): Tracked upstream connection.
        """

    def active(self) -> bool:
        """Check whether the existing exchange can continue.

        Returns:
            bool: Whether the attempt's lease remains active.
        """


def plaintext_request(
    method: str,
    headers: HTTPMessage,
    authority: str,
    path: str,
) -> tuple[bytes, int]:
    """Validate visible HTTP framing and prepare one request for a pinned upstream.

    Args:
        method (str): Parsed HTTP request method.
        headers (HTTPMessage): Parsed client headers.
        authority (str): Expected Host from the transport-specific authority check.
        path (str): Validated origin-form path and optional query.

    Returns:
        tuple[bytes, int]: Rewritten request head and required body length.

    Raises:
        ValueError: Request framing or headers are unsupported or ambiguous.
    """
    lengths = headers.get_all("Content-Length", [])
    if (
        method not in _FORWARDED_METHODS
        or not path.isascii()
        or not authority.isascii()
        or [host.casefold() for host in headers.get_all("Host", [])] != [authority.casefold()]
        or len(lengths) > 1
        or any(headers.get(name) is not None for name in ("Transfer-Encoding", "Upgrade", "Expect"))
        or any("\r" in value or "\n" in value for value in headers.values())
        or lengths
        and (not lengths[0].isascii() or not lengths[0].isdecimal())
    ):
        raise ValueError("Unsupported or ambiguous HTTP request.")
    length = int(lengths[0]) if lengths else 0
    if length > MAX_BODY_BYTES or (method == "POST" and not lengths):
        raise ValueError("Unsupported HTTP request body length.")
    connection_tokens = {
        token.strip().lower()
        for field in headers.get_all("Connection", ())
        for token in field.split(",")
    }
    excluded = _HOP_HEADERS | connection_tokens | {"host", "content-length"}
    lines = [
        f"{method} {path} HTTP/1.1\r\n",
        *(
            f"{name}: {value}\r\n"
            for name, value in headers.items()
            if name.lower() not in excluded
        ),
        f"Host: {authority}\r\n",
    ]
    if lengths:
        lines.append(f"Content-Length: {length}\r\n")
    lines.append("Connection: close\r\n\r\n")
    return "".join(lines).encode("latin-1"), length


def forward_plaintext(
    upstream: socket.socket,
    client: socket.socket,
    request: tuple[bytes, int],
    *,
    reader: BinaryIO,
    active: Callable[[], bool],
) -> None:
    """Relay one validated HTTP exchange within its attempt's lease.

    Args:
        upstream (socket.socket): Pinned connection owned by the caller.
        client (socket.socket): Authorized attempt's downstream connection.
        request (tuple[bytes, int]): Prepared request head and body length.
        reader (BinaryIO): Downstream body stream, including buffered input.
        active (Callable[[], bool]): Whether the lease still allows the exchange.
    """
    head, remaining = request
    try:
        upstream.sendall(head)
        while remaining and active():
            data = reader.read(min(65536, remaining))
            if not data:
                return
            upstream.sendall(data)
            remaining -= len(data)
        if remaining:
            return
        while active():
            if read_ready((upstream,), POLL_SECONDS):
                data = upstream.recv(65536)
                if not data:
                    return
                client.sendall(data)
    except (
        OSError,
        ValueError,
    ):
        return


def relay_tunnel(
    client: socket.socket,
    upstream: socket.socket,
    active: Callable[[], bool],
) -> None:
    """Relay opaque bytes until the lease or either end closes.

    Args:
        client (socket.socket): Attempt-owned downstream connection.
        upstream (socket.socket): Pinned, approved upstream connection.
        active (Callable[[], bool]): Whether the lease still allows the exchange.
    """
    while active():
        try:
            for source in read_ready((upstream, client), POLL_SECONDS):
                data = source.recv(65536)
                if not data:
                    return
                (client if source is upstream else upstream).sendall(data)
        except (
            OSError,
            ValueError,
        ):
            return


class ProxyHandler(BaseHTTPRequestHandler):
    """Forward only visible HTTP requests or an explicitly approved opaque HTTPS tunnel."""

    protocol_version = "HTTP/1.1"
    server: ProxyConnections

    def log_message(self, format: str, *args: object) -> None:
        """Discard request paths and destination names from routine receiver logs.

        Args:
            format (str): Standard-library log template, intentionally ignored.
            *args (object): Standard-library log arguments, intentionally ignored.
        """
        del format, args

    def do_CONNECT(self) -> None:
        """Connect one approved HTTPS origin and relay its opaque bytes."""
        self.close_connection = True
        try:
            target = urlsplit("https://" + self.path)
            host = self.path.rsplit(":", 1)[0]
            hosts = [host.casefold() for host in self.headers.get_all("Host", [])]
            # HTTP/1.0 clients may send only the CONNECT authority from the request line.
            authority_matches = hosts in ([self.path.casefold()], [host.casefold()]) or (
                not hosts and self.request_version == "HTTP/1.0"
            )
            if (
                target.port is None
                or target.path
                or target.query
                or target.fragment
                or target.username is not None
                or target.password is not None
                or not authority_matches
                or self.headers.get("Content-Length") is not None
                or self.headers.get("Transfer-Encoding") is not None
                or self.headers.get("Upgrade") is not None
                or self.headers.get("Expect") is not None
            ):
                raise ValueError("CONNECT requires an explicit TCP port.")
            authority = host if target.port == 443 else self.path
            origin = normalize_egress_origin("https://" + authority)
        except ValueError:
            self.send_error(403)
            return
        upstream = self.server.connect(origin)
        if upstream is None:
            self.send_error(403)
            return
        try:
            self.send_response(200, "Connection Established")
            self.end_headers()
            # Setup timeouts protect request parsing. The owning lease closes active tunnels.
            self.connection.settimeout(None)
            relay_tunnel(self.connection, upstream, self.server.active)
        finally:
            self.server.release(upstream)

    def do_GET(self) -> None:
        """Forward an approved plaintext HTTP GET."""
        self._forward_http()

    def do_HEAD(self) -> None:
        """Forward an approved plaintext HTTP HEAD."""
        self._forward_http()

    def do_POST(self) -> None:
        """Forward an approved plaintext HTTP POST with a bounded body."""
        self._forward_http()

    def _forward_http(self) -> None:
        """Validate every visible request before opening an upstream connection."""
        self.close_connection = True
        try:
            target = urlsplit(self.path)
            authority = target.netloc
            if target.port == 80:
                authority = target.netloc.rsplit(":", 1)[0]
            origin = normalize_egress_origin(f"{target.scheme}://{authority}")
            if target.scheme != "http" or target.fragment:
                raise ValueError("Unsupported or ambiguous HTTP request.")
            path = target.path or "/"
            if target.query:
                path += "?" + target.query
            request = plaintext_request(self.command, self.headers, target.netloc, path)
        except (
            ValueError,
            TypeError,
        ):
            self.send_error(403)
            return
        upstream = self.server.connect(origin)
        if upstream is None:
            self.send_error(403)
            return
        try:
            forward_plaintext(
                upstream,
                self.connection,
                request,
                reader=self.rfile,
                active=self.server.active,
            )
        finally:
            self.server.release(upstream)
