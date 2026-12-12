"""Verify standard HTTP proxy framing and scoped upstream requests."""

from email.message import Message
from io import BytesIO
from unittest.mock import Mock

import pytest

from loop.execution.sandbox import http_proxy

ORIGIN = "http://example.com"


def _handler(method="GET", path=ORIGIN + "/", headers=None, body=b""):
    """Build a parser instance around byte streams without constructing a network service."""
    handler = object.__new__(http_proxy.ProxyHandler)
    handler.command = method
    handler.path = path
    handler.request_version = "HTTP/1.1"
    handler.headers = Message()
    for name, value in [("Host", "example.com")] if headers is None else headers:
        handler.headers.add_header(name, value)
    handler.rfile = BytesIO(body)
    handler.wfile = BytesIO()
    handler.connection = Mock()
    handler.server = Mock()
    handler.send_error = Mock()
    handler.send_response = Mock()
    handler.end_headers = Mock()
    return handler


def test_visible_http_request_regenerates_authority_and_framing(monkeypatch):
    """Preserve validated framing and close after a response delimited by upstream EOF."""
    upstream = Mock()
    upstream.recv.side_effect = [b"HTTP/1.1 200 OK\r\n\r\nbody", b""]
    handler = _handler(
        "POST",
        ORIGIN + "/submit?x=1",
        [
            ("Host", "example.com"),
            ("Connection", "Host, Content-Length"),
            ("Connection", "X-Hop-Preference"),
            ("X-Hop-Preference", "fixture"),
            ("Content-Length", "3"),
        ],
        b"abc",
    )
    handler.server.connect.return_value = upstream
    handler.server.active.return_value = True
    monkeypatch.setattr(http_proxy, "read_ready", lambda *_: [upstream])

    handler.do_POST()

    sent = b"".join(call.args[0] for call in upstream.sendall.call_args_list)
    assert sent.startswith(b"POST /submit?x=1 HTTP/1.1\r\n")
    assert sent.count(b"Host: example.com\r\n") == 1
    assert sent.count(b"Content-Length: 3\r\n") == 1
    assert b"X-Hop-Preference:" not in sent
    assert sent.endswith(b"\r\n\r\nabc")
    handler.connection.sendall.assert_called_once_with(b"HTTP/1.1 200 OK\r\n\r\nbody")
    handler.server.release.assert_called_once_with(upstream)
    assert handler.close_connection is True
    handler.send_error.assert_not_called()


def test_visible_head_and_default_port_forward_only_checked_headers(monkeypatch):
    """HEAD on port 80 preserves the path and safe headers without a request body."""
    handler = _handler(
        "HEAD",
        "http://example.com:80/a?x=1",
        [("Host", "example.com:80"), ("X-Fixture", "safe"), ("Proxy-Authorization", "secret")],
    )
    upstream = Mock()
    upstream.recv.return_value = b""
    handler.server.connect.return_value = upstream
    handler.server.active.return_value = True
    monkeypatch.setattr(http_proxy, "read_ready", lambda *_: [upstream])
    handler.do_HEAD()
    sent = b"".join(call.args[0] for call in upstream.sendall.call_args_list)
    assert b"HEAD /a?x=1 HTTP/1.1\r\n" in sent
    assert b"X-Fixture: safe\r\n" in sent
    assert b"Proxy-Authorization" not in sent
    handler.server.connect.assert_called_once_with(ORIGIN)


@pytest.mark.parametrize(
    ("method", "headers", "body", "fault"),
    [
        ("GET", [("Host", "example.com")], b"", "unapproved"),
        ("GET", [("Host", "example.com"), ("Content-Length", "1")], b"", "short-body"),
        ("POST", [("Host", "example.com"), ("Content-Length", "2")], b"x", "partial-body"),
        ("GET", [("Host", "example.com")], b"", "upstream-error"),
        ("GET", [("Host", "example.com")], b"", "idle-upstream"),
    ],
)
def test_visible_http_fails_closed_when_transport_or_body_is_incomplete(
    monkeypatch,
    method,
    headers,
    body,
    fault,
):
    """No denied or incomplete HTTP request can continue forwarding another response."""
    handler = _handler(method, ORIGIN + "/", headers, body)
    if fault == "unapproved":
        handler.server.connect.return_value = None
        getattr(handler, "do_" + method)()
        handler.send_error.assert_called_once_with(403)
        return
    upstream = Mock()
    handler.server.connect.return_value = upstream
    if fault == "partial-body":
        handler.server.active.side_effect = [True, False]
    elif fault == "idle-upstream":
        handler.server.active.side_effect = [True, False]
        monkeypatch.setattr(http_proxy, "read_ready", lambda *_: [])
    else:
        handler.server.active.return_value = True
        monkeypatch.setattr(http_proxy, "read_ready", lambda *_: [upstream])
    if fault == "upstream-error":
        upstream.sendall.side_effect = OSError("route closed")
    getattr(handler, "do_" + method)()
    handler.server.release.assert_called_once_with(upstream)
    handler.connection.sendall.assert_not_called()


def test_https_connect_denies_unapproved_origin_after_validating_authority():
    """A well-formed CONNECT still needs its exact approved destination."""
    handler = _handler("CONNECT", "example.com:8443", [("Host", "example.com:8443")])
    handler.server.connect.return_value = None
    handler.do_CONNECT()
    handler.server.connect.assert_called_once_with("https://example.com:8443")
    handler.send_error.assert_called_once_with(403)


def test_opaque_tunnel_relays_only_while_lease_is_active(monkeypatch):
    """Forward one opaque chunk and stop on EOF without inspecting TLS contents."""
    handler = _handler()
    upstream = Mock()
    handler.server.active.side_effect = [True, True]
    polls = iter([[upstream], [handler.connection]])
    monkeypatch.setattr(http_proxy, "read_ready", lambda *_: next(polls))
    upstream.recv.return_value = b"tls-data"
    handler.connection.recv.return_value = b""
    http_proxy.relay_tunnel(handler.connection, upstream, handler.server.active)
    handler.connection.sendall.assert_called_once_with(b"tls-data")
    upstream.sendall.assert_not_called()


def test_opaque_tunnel_stops_on_transport_failure(monkeypatch):
    """A closed source or write error never keeps the CONNECT tunnel alive."""
    handler = _handler()
    upstream = Mock()
    handler.server.active.return_value = True
    monkeypatch.setattr(http_proxy, "read_ready", lambda *_: [handler.connection])
    handler.connection.recv.return_value = b"tls-data"
    upstream.sendall.side_effect = OSError("closed")
    http_proxy.relay_tunnel(handler.connection, upstream, handler.server.active)
    upstream.sendall.assert_called_once_with(b"tls-data")


def test_opaque_tunnel_stops_when_a_ready_socket_has_closed(monkeypatch):
    """A descriptor already closed by the owner terminates the relay."""
    handler = _handler()
    handler.server.active.return_value = True
    upstream = Mock()
    readiness = Mock(side_effect=ValueError("closed source"))
    monkeypatch.setattr(http_proxy, "read_ready", readiness)
    http_proxy.relay_tunnel(handler.connection, upstream, handler.server.active)
    readiness.assert_called_once()
    upstream.sendall.assert_not_called()


def test_opaque_tunnel_does_not_poll_after_lease_expiry(monkeypatch):
    """An expired attempt cannot forward even a queued TLS chunk."""
    handler = _handler()
    handler.server.active.return_value = False
    polling = Mock()
    monkeypatch.setattr(http_proxy, "read_ready", polling)
    http_proxy.relay_tunnel(handler.connection, Mock(), handler.server.active)
    polling.assert_not_called()


@pytest.mark.parametrize(
    ("method", "path", "headers"),
    [
        ("GET", "ftp://example.com/", [("Host", "example.com")]),
        ("GET", ORIGIN + "/#fragment", [("Host", "example.com")]),
        ("GET", ORIGIN + "/", []),
        ("GET", ORIGIN + "/", [("Host", "other.example")]),
        ("GET", ORIGIN + "/", [("Host", "example.com"), ("Host", "example.com")]),
        ("GET", ORIGIN + "/", [("Host", "example.com"), ("Transfer-Encoding", "chunked")]),
        ("GET", ORIGIN + "/", [("Host", "example.com"), ("Upgrade", "websocket")]),
        ("GET", ORIGIN + "/", [("Host", "example.com"), ("Expect", "100-continue")]),
        ("GET", ORIGIN + "/", [("Host", "example.com"), ("Content-Length", "-1")]),
        ("GET", ORIGIN + "/", [("Host", "example.com"), ("Content-Length", "1,2")]),
        ("POST", ORIGIN + "/", [("Host", "example.com")]),
    ],
)
def test_visible_http_rejects_ambiguous_or_unsupported_requests(method, path, headers):
    """Malformed authority, framing, and unsupported schemes never reach an upstream socket."""
    handler = _handler(method, path, headers)
    getattr(handler, "do_" + method)()
    handler.send_error.assert_called_once_with(403)
    handler.server.connect.assert_not_called()


@pytest.mark.parametrize("authority", ["example.com", "example.com:443/path", "other:443"])
def test_https_connect_requires_an_exact_approved_authority(authority):
    """Reject malformed CONNECT targets and other destinations before tunnel creation."""
    handler = _handler("CONNECT", authority)
    handler.server.connect.return_value = None
    handler.do_CONNECT()
    handler.send_error.assert_called_once_with(403)


@pytest.mark.parametrize(
    ("authority", "host", "origin"),
    [
        ("example.com:443", "example.com:443", "https://example.com"),
        ("example.com:443", "Example.COM", "https://example.com"),
        ("example.com:8443", "example.com", "https://example.com:8443"),
    ],
)
def test_https_connect_uses_the_port_in_the_request_target(monkeypatch, authority, host, origin):
    """Keep the request target authoritative and release the pinned tunnel after relay."""
    handler = _handler("CONNECT", authority, [("Host", host)])
    upstream = Mock()
    handler.server.connect.return_value = upstream
    monkeypatch.setattr(http_proxy, "relay_tunnel", Mock())
    handler.close_connection = False
    handler.do_CONNECT()
    handler.server.connect.assert_called_once_with(origin)
    handler.send_response.assert_called_once_with(200, "Connection Established")
    assert handler.close_connection is True
    handler.connection.settimeout.assert_called_once_with(None)
    handler.server.release.assert_called_once_with(upstream)


@pytest.mark.parametrize(
    ("version", "headers", "accepted"),
    [
        ("HTTP/1.0", [], True),
        ("HTTP/1.1", [], False),
        ("HTTP/1.1", [("Host", "example.com:8443")], False),
        ("HTTP/1.1", [("Host", "example.com"), ("Host", "example.com:443")], False),
        ("HTTP/1.0", [("Host", "other.example:443")], False),
    ],
)
def test_https_connect_accepts_legacy_authority_only_on_http_1_0(version, headers, accepted):
    """An omitted Host is valid only on HTTP/1.0 with a complete CONNECT authority."""
    handler = _handler("CONNECT", "example.com:443", headers)
    handler.request_version = version
    handler.server.connect.return_value = None

    handler.do_CONNECT()

    if accepted:
        handler.server.connect.assert_called_once_with("https://example.com")
    else:
        handler.server.connect.assert_not_called()
    handler.send_error.assert_called_once_with(403)


def test_proxy_log_omits_request_data(capsys):
    """The HTTP parser never discloses paths or request data in its routine log."""
    _handler().log_message("%s", "private-path")
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""
