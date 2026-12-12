"""Exercise the shared proxy's connection lifetime on owned socket pairs."""

import fcntl
import resource
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from unittest.mock import Mock

import pytest

from loop.execution.sandbox.http_proxy import ProxyHandler

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("minimum_fd", [0, 1024])
def test_connect_closes_client_after_upstream_eof(minimum_fd):
    """Deliver opaque bytes and EOF without waiting for another HTTP request on the tunnel."""
    limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if limit != resource.RLIM_INFINITY and limit <= minimum_fd:
        pytest.skip("The process descriptor limit does not permit the high descriptor case")
    with ThreadPoolExecutor(max_workers=1) as worker, ExitStack() as owner:
        downstream, client = socket.socketpair()
        upstream, server = socket.socketpair()
        downstream, client, upstream, server = map(
            owner.enter_context,
            (downstream, client, upstream, server),
        )
        if minimum_fd:
            high_fd = fcntl.fcntl(upstream, fcntl.F_DUPFD_CLOEXEC, minimum_fd)
            upstream = owner.enter_context(socket.socket(fileno=high_fd))
        connections = Mock()
        connections.connect.return_value = upstream
        connections.active.return_value = True
        connections.release.side_effect = lambda connection: connection.close()

        def serve() -> None:
            """Use the production handler lifecycle and the broker's socket ownership."""
            with downstream:
                ProxyHandler(downstream, ("localhost", 0), connections)

        task = worker.submit(serve)
        client.settimeout(2.0)
        client.sendall(b"CONNECT example.com:443 HTTP/1.1\r\nHost: example.com:443\r\n\r\n")
        with client.makefile("rb") as response:
            assert response.readline() == b"HTTP/1.1 200 Connection Established\r\n"
            while response.readline().strip():
                pass
            server.sendall(b"opaque reply")
            server.shutdown(socket.SHUT_WR)
            assert response.read() == b"opaque reply"
        task.result(timeout=2.0)
        connections.connect.assert_called_once_with("https://example.com")
        connections.release.assert_called_once_with(upstream)
