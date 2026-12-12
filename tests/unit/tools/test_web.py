"""Tests for the built-in web access tools."""

import json
from contextlib import closing
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import httpcore
import httpx
import pytest

from loop import (
    BUILTIN_TOOLS,
    Action,
    ConsoleInteraction,
    Decision,
    FileTarget,
    InstructionsManager,
    NetworkTarget,
    Operation,
    OperationPlan,
    PermissionManager,
    PermissionRule,
    PolicyScope,
    RuntimeEnvironment,
    ToolContext,
    ToolRegistry,
    constants,
)
from loop.tools import web as web_module
from loop.utils import (
    PathHolder,
    encode_content_cursor,
    register_cached_metadata,
    sha256_digest,
    store_content,
)
from loop.utils import cached_path as resolve_cached_path

tool_registry: ToolRegistry


@pytest.fixture(autouse=True)
def fresh_tool_registry(monkeypatch):
    """Provide isolated tools and deterministic public DNS for each web-tool case."""
    global tool_registry  # pylint: disable=global-statement
    tool_registry = ToolRegistry(BUILTIN_TOOLS)
    monkeypatch.setattr(
        "loop.tools.web.socket.getaddrinfo",
        lambda *_args, **_kwargs: [(None, None, None, None, ("93.184.216.34", 0))],
    )


def stream_response(content, *, content_type="text/plain", status=200):
    """Return a context-managed streaming HTTP response double."""
    response = MagicMock()
    response.__enter__.return_value = response
    response.__exit__.return_value = False
    response.is_redirect = False
    response.next_request = None
    response.status_code = status
    response.headers = {"content-type": content_type}
    response.iter_bytes.return_value = iter([content])
    response.iter_raw.return_value = iter([content])
    return response


def redirect_response(url):
    """Return a redirect response whose next request is already resolved by HTTPX."""
    response = stream_response(b"")
    response.is_redirect = True
    response.next_request = httpx.Request("GET", url)
    response.headers["location"] = url
    return response


def fetch_content(url):
    """Dispatch the context-aware content-fetching tool."""
    output = tool_registry.call(
        "fetch_content",
        json.dumps({"url": url}),
        interaction=ConsoleInteraction(),
    )
    payload = json.loads(output)
    return json.dumps(payload["result"]) if payload["ok"] else output


def read_cached_content(handle, **ranges):
    """Dispatch a cached-content continuation read."""
    output = tool_registry.call(
        "read_cached_content",
        json.dumps({"handle": handle, **ranges}),
        interaction=ConsoleInteraction(),
    )
    payload = json.loads(output)
    return json.dumps(payload["result"]) if payload["ok"] else output


def problem(output: str):
    """Return the problem from a failed tool result envelope."""
    return json.loads(output)["problem"]


def test_fetch_content_requires_confirmation_before_fetching(monkeypatch):
    """Fetching only starts after an affirmative confirmation."""
    monkeypatch.delenv("USER_AGENT", raising=False)
    confirm = MagicMock(side_effect=[False, True])
    response = stream_response(b"<html>fetched content</html>", content_type="text/html")
    stream = MagicMock(return_value=response)
    transport = MagicMock(wraps=web_module.PinnedAddressTransport)
    resolve = MagicMock(wraps=web_module.socket.getaddrinfo)
    monkeypatch.setattr(PermissionManager, "request_permission", confirm)
    monkeypatch.setattr("loop.tools.web.httpx.Client.stream", stream)
    monkeypatch.setattr(web_module, "PinnedAddressTransport", transport)
    monkeypatch.setattr(web_module.socket, "getaddrinfo", resolve)

    assert problem(fetch_content("https://my-host.local/file.txt"))["code"] == "tool.denied"
    stream.assert_not_called()
    resolve.assert_not_called()

    result = json.loads(fetch_content("https://my-host.local/file.txt"))
    assert result["content"] == "<html>fetched content</html>"
    assert result["truncated"] is False
    assert stream.call_args.args == ("GET", "https://my-host.local/file.txt")
    assert stream.call_args.kwargs["headers"] == {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:153.0) Gecko/20100101 Firefox/153.0"
        ),
    }
    assert stream.call_args.kwargs["follow_redirects"] is False
    assert stream.call_args.kwargs["timeout"] == 30.0
    transport.assert_called_once_with(("93.184.216.34",), None, public_only=True)
    response.raise_for_status.assert_called_once_with()
    assert confirm.call_count == 2
    assert all("network.request" in item.args[0] for item in confirm.call_args_list)
    assert all("https://my-host.local/file.txt" in item.args[0] for item in confirm.call_args_list)


def test_fetch_content_uses_default_user_agent(monkeypatch):
    """The standalone declaration uses its stable built-in user agent."""
    response = stream_response(b"fetched content")
    stream = MagicMock(return_value=response)
    monkeypatch.setattr(PermissionManager, "request_permission", MagicMock(return_value=True))
    monkeypatch.setattr("loop.tools.web.httpx.Client.stream", stream)

    assert json.loads(fetch_content("https://my-host.local"))["content"] == "fetched content"
    assert stream.call_args.kwargs["headers"] == {"User-Agent": constants.DEFAULT_USER_AGENT}


def test_fetch_content_reports_failures(monkeypatch):
    """Fetch failures become readable tool results."""
    monkeypatch.setattr(PermissionManager, "request_permission", MagicMock(return_value=True))
    monkeypatch.setattr(
        "loop.tools.web.httpx.Client.stream",
        MagicMock(side_effect=OSError("network unavailable")),
    )

    assert problem(fetch_content("https://my-host.local/file.txt"))["detail"] == (
        "network unavailable"
    )


@pytest.mark.parametrize("failure", ["status", "transport", "reload"])
def test_web_response_errors_do_not_echo_the_exact_redirect(monkeypatch, failure):
    """A redirect may contain private URL data even when the new request fails."""
    initial = "https://files.example/source"
    target = "https://mirror.example/redirect?signature=test-secret"
    confirm = MagicMock(return_value=True)
    monkeypatch.setattr(PermissionManager, "request_permission", confirm)
    if failure == "status":
        request = httpx.Request("GET", target)
        response = stream_response(b"denied", status=403)
        response.raise_for_status.side_effect = httpx.HTTPStatusError(
            target,
            request=request,
            response=httpx.Response(403, request=request),
        )
    else:
        response = httpx.ReadError(target)
    stream = MagicMock(side_effect=[redirect_response(target), response])
    monkeypatch.setattr(web_module.httpx.Client, "stream", stream)
    if failure == "reload":
        monkeypatch.setattr(web_module, "cached_path", lambda _handle, *, user_command=False: None)
        monkeypatch.setattr(
            web_module,
            "cached_metadata",
            lambda _handle, *, user_command=False: {"source": initial, "reloadable": True},
        )
        result = problem(read_cached_content("expired"))
        assert result["code"] == "content.read_failed"
    else:
        result = problem(fetch_content(initial))
        assert result["code"] == "network.fetch_failed"
    assert "test-secret" not in result["detail"]
    assert ("status 403" in result["detail"]) is (failure == "status")
    assert confirm.call_count == 2 and stream.call_count == 2


def test_fetch_content_requires_a_live_policy_owner(monkeypatch):
    """A planned URL alone cannot cause a network effect without a policy owner."""
    url = "https://files.example/source"
    operation = Operation(
        tool_id="fetch_content",
        action=Action.NETWORK_REQUEST,
        target=NetworkTarget(url=url, origin="https://files.example"),
    )
    context = ToolContext(ConsoleInteraction(), "fetch_content", operations=(operation,))
    stream = MagicMock()
    monkeypatch.setattr(web_module.httpx.Client, "stream", stream)

    assert web_module.fetch_content(context, url).detail == "An authorized web request is required."
    stream.assert_not_called()


def test_fetch_content_authorizes_and_pins_each_redirect_target(monkeypatch):
    """Each redirect is separately planned, approved, and connected through new pinned DNS."""
    target = "https://other.example/private-redirect-path?signature=test-secret"
    redirected = redirect_response(target)
    content = stream_response(b"moved content")
    stream = MagicMock(side_effect=[redirected, content])
    confirm = MagicMock(return_value=True)
    transport = MagicMock(wraps=web_module.PinnedAddressTransport)

    def resolve(hostname, *_args, **_kwargs):
        """Resolve each approved host to a distinct public address."""
        address = "93.184.216.34" if hostname == "my-host.local" else "93.184.216.35"
        return [(None, None, None, None, (address, 0))]

    monkeypatch.setattr("loop.tools.web.socket.getaddrinfo", resolve)
    monkeypatch.setattr(PermissionManager, "request_permission", confirm)
    monkeypatch.setattr("loop.tools.web.httpx.Client.stream", stream)
    monkeypatch.setattr(web_module, "PinnedAddressTransport", transport)

    result = json.loads(fetch_content("https://my-host.local/redirect"))

    assert result["content"] == "moved content"
    assert result["source"] == "https://my-host.local/redirect"
    assert [call.args[1] for call in stream.call_args_list] == [
        "https://my-host.local/redirect",
        target,
    ]
    assert [call.args[0] for call in transport.call_args_list] == [
        ("93.184.216.34",),
        ("93.184.216.35",),
    ]
    assert confirm.call_count == 2
    assert "https://my-host.local/redirect" in confirm.call_args_list[0].args[0]
    redirected_prompt = confirm.call_args_list[1].args[0]
    assert "https://other.example (exact redirected URL)" in redirected_prompt
    assert (
        "test-secret" not in redirected_prompt and "private-redirect-path" not in redirected_prompt
    )
    redirected.__exit__.assert_called_once_with(None, None, None)
    redirected.iter_bytes.assert_not_called()
    assert stream.call_args_list[1].kwargs["headers"] == stream.call_args_list[0].kwargs["headers"]


def test_fetch_content_stops_when_redirect_authorization_is_denied(monkeypatch):
    """A denied redirected URL is reported without connecting to the new destination."""
    redirected = redirect_response("https://other.example/target")
    stream = MagicMock(return_value=redirected)
    confirm = MagicMock(side_effect=[True, False])
    resolve = MagicMock(wraps=web_module.socket.getaddrinfo)
    monkeypatch.setattr(PermissionManager, "request_permission", confirm)
    monkeypatch.setattr("loop.tools.web.httpx.Client.stream", stream)
    monkeypatch.setattr(web_module.socket, "getaddrinfo", resolve)

    result = problem(fetch_content("https://my-host.local/redirect"))

    assert result["code"] == "tool.denied"
    assert result["title"] == "Additional operation denied"
    assert stream.call_count == 1
    assert [call.args[0] for call in resolve.call_args_list] == ["my-host.local"]


def test_fetch_content_denies_redirects_to_private_addresses(monkeypatch):
    """A redirect cannot use a public entry URL to reach a private network address."""
    redirected = redirect_response("http://localhost/private")
    stream = MagicMock(return_value=redirected)
    confirm = MagicMock(return_value=True)

    def resolve(hostname, *_args, **_kwargs):
        """Resolve the entry host publicly and the redirect host privately."""
        address = "93.184.216.34" if hostname == "my-host.local" else "127.0.0.1"
        return [(None, None, None, None, (address, 0))]

    monkeypatch.setattr("loop.tools.web.socket.getaddrinfo", resolve)
    monkeypatch.setattr(PermissionManager, "request_permission", confirm)
    monkeypatch.setattr("loop.tools.web.httpx.Client.stream", stream)

    result = problem(fetch_content("https://my-host.local/redirect"))

    assert result["code"] == "tool.denied"
    assert stream.call_count == 1
    assert confirm.call_count == 1


def test_fetch_content_rejects_redirect_loops_and_excessive_chains(monkeypatch):
    """Redirect loops and chains beyond the fixed hop ceiling stop without another request."""
    loop = redirect_response("https://my-host.local/start#section")
    redirects = [redirect_response(f"https://my-host.local/hop-{index}") for index in range(1, 7)]
    stream = MagicMock(side_effect=[loop, *redirects])
    monkeypatch.setattr(PermissionManager, "request_permission", MagicMock(return_value=True))
    monkeypatch.setattr("loop.tools.web.httpx.Client.stream", stream)

    assert "redirect loop" in fetch_content("https://my-host.local/start")
    assert "redirect limit" in fetch_content("https://my-host.local/chain")
    assert stream.call_count == 7


@pytest.mark.parametrize("mode", ["missing", "wrong_type"])
def test_fetch_content_requires_an_authorized_network_target_for_each_redirect(monkeypatch, mode):
    """A malformed runtime authorization plan cannot reach a redirected destination."""
    response = redirect_response("https://other.example/target")
    target = NetworkTarget(
        url="https://my-host.local/start",
        origin="https://my-host.local",
        addresses=("93.184.216.34",),
    )
    context = ToolContext(
        ConsoleInteraction(),
        "fetch_content",
        operations=(
            Operation(tool_id="fetch_content", action=Action.NETWORK_REQUEST, target=target),
        ),
        additional_authorizer=lambda arguments, _review_time_left: OperationPlan(
            arguments=arguments,
            operations=()
            if mode == "missing"
            else (
                Operation(
                    tool_id="",
                    action=Action.FILESYSTEM_READ,
                    target=FileTarget(path="/file"),
                ),
            ),
        ),
        permission_manager=PermissionManager(),
    )
    monkeypatch.setattr("loop.tools.web.httpx.Client.stream", MagicMock(return_value=response))

    result = web_module.fetch_content(context, "https://my-host.local/start")

    assert "Authorized redirect network target is missing" in result.detail


def test_fetch_content_rejects_unsupported_redirect_schemes(monkeypatch):
    """A redirect to a non-HTTP scheme fails validation before another connection."""
    response = redirect_response("file:///etc/passwd")
    stream = MagicMock(return_value=response)
    monkeypatch.setattr(PermissionManager, "request_permission", MagicMock(return_value=True))
    monkeypatch.setattr("loop.tools.web.httpx.Client.stream", stream)

    result = problem(fetch_content("https://my-host.local/start"))

    assert result["code"] == "network.fetch_failed"
    assert stream.call_count == 1


def test_fetch_content_commands_fail_closed_when_a_redirect_needs_authorization(monkeypatch):
    """Direct command execution retains redirect rejection without a permission checkpoint."""
    response = redirect_response("https://other.example/target")
    stream = MagicMock(return_value=response)
    monkeypatch.setattr("loop.tools.web.httpx.Client.stream", stream)

    output = tool_registry.command(
        "fetch_content",
        ("https://my-host.local/start",),
        interaction=ConsoleInteraction(),
    ).output

    assert problem(output)["code"] == "tool.authorization_unavailable"
    assert stream.call_count == 1


def test_fetch_content_plans_origins_with_explicit_ports(monkeypatch):
    """Network plans retain a non-default port in the approval target."""
    response = stream_response(b"content")
    confirm = MagicMock(return_value=True)
    monkeypatch.setattr(PermissionManager, "request_permission", confirm)
    monkeypatch.setattr("loop.tools.web.httpx.Client.stream", MagicMock(return_value=response))

    assert json.loads(fetch_content("https://my-host.local:8443/file"))["content"] == "content"
    assert "https://my-host.local:8443/file" in confirm.call_args.args[0]


def test_fetch_content_denies_private_addresses_resolved_after_approval(monkeypatch):
    """A hostname resolving to a private address is denied before the request starts."""
    stream = MagicMock()
    monkeypatch.setattr(
        "loop.tools.web.socket.getaddrinfo",
        lambda *_args, **_kwargs: [(None, None, None, None, ("127.0.0.1", 0))],
    )
    monkeypatch.setattr("loop.tools.web.httpx.Client.stream", stream)
    monkeypatch.setattr(PermissionManager, "request_permission", MagicMock(return_value=True))

    result = fetch_content("https://service.test/private")

    assert problem(result)["code"] == "tool.denied"
    stream.assert_not_called()


@pytest.mark.parametrize(
    "resolver",
    [
        lambda *_args, **_kwargs: [],
        lambda *_args, **_kwargs: [(None, None, None, None, ("not-an-address", 0))],
    ],
)
def test_fetch_content_fails_closed_when_resolution_returns_no_usable_addresses(
    monkeypatch,
    resolver,
):
    """An approved hostname must still resolve to a usable address before connecting."""
    confirm = MagicMock(return_value=True)
    stream = MagicMock()
    monkeypatch.setattr("loop.tools.web.socket.getaddrinfo", resolver)
    monkeypatch.setattr(PermissionManager, "request_permission", confirm)
    monkeypatch.setattr("loop.tools.web.httpx.Client.stream", stream)

    result = fetch_content("https://service.test/content")

    assert problem(result)["code"] == "network.fetch_failed"
    confirm.assert_called_once()
    stream.assert_not_called()


def test_fetch_content_fails_closed_when_resolution_raises(monkeypatch):
    """A DNS failure stops an approved hostname before a connection can begin."""

    def unresolved(*_args, **_kwargs):
        """Simulate a resolver unable to locate the requested hostname."""
        raise __import__("socket").gaierror

    monkeypatch.setattr("loop.tools.web.socket.getaddrinfo", unresolved)
    monkeypatch.setattr(PermissionManager, "request_permission", MagicMock(return_value=True))

    assert problem(fetch_content("https://service.test/content"))["code"] == (
        "network.fetch_failed"
    )


def test_pinned_address_backend_connects_only_to_its_authorised_address():
    """The connection backend substitutes the planned address while retaining the request port."""
    backend = web_module.PinnedAddressBackend(("93.184.216.34",))
    backend._backend = MagicMock()  # pylint: disable=protected-access
    stream = object()
    backend._backend.connect_tcp.return_value = stream  # pylint: disable=protected-access

    assert backend.connect_tcp("my-host.local", 443, timeout=2) is stream
    backend._backend.connect_tcp.assert_called_once_with(  # pylint: disable=protected-access
        host="93.184.216.34",
        port=443,
        timeout=2,
        local_address=None,
        socket_options=None,
    )


def test_pinned_address_backend_rejects_missing_or_non_tcp_connections():
    """The connection backend refuses unplanned addresses and Unix sockets."""
    backend = web_module.PinnedAddressBackend(())

    with pytest.raises(httpcore.ConnectError, match="No authorized"):
        backend.connect_tcp("my-host.local", 443)
    with pytest.raises(httpcore.ConnectError, match="Unix-socket"):
        backend.connect_unix_socket("/tmp/socket")


def test_pinned_socket_operations_share_one_absolute_transfer_budget(monkeypatch):
    """TLS and successive reads can use only the time left in the original transfer."""
    raw = MagicMock(spec=httpcore.NetworkStream)
    tls = MagicMock(spec=httpcore.NetworkStream)
    raw.start_tls.return_value = tls
    native = MagicMock()
    native.connect_tcp.return_value = raw
    monkeypatch.setattr(web_module.httpcore, "SyncBackend", lambda: native)
    remaining = MagicMock(side_effect=[10.0, 8.0, 5.0, 0.5, TimeoutError("Transfer expired")])
    backend = web_module.PinnedAddressBackend(("93.184.216.34",), remaining)

    stream = backend.connect_tcp("packages.example", 443)
    encrypted = stream.start_tls(None, server_hostname="packages.example", timeout=12.0)
    encrypted.write(b"GET body", timeout=3.0)
    encrypted.read(9, timeout=30.0)
    with pytest.raises(TimeoutError, match="Transfer expired"):
        encrypted.read(9, timeout=30.0)
    encrypted.get_extra_info("ssl_object")
    encrypted.close()

    assert native.connect_tcp.call_args.kwargs["timeout"] == 10.0
    raw.start_tls.assert_called_once_with(None, server_hostname="packages.example", timeout=8.0)
    tls.write.assert_called_once_with(b"GET body", timeout=3.0)
    tls.read.assert_called_once_with(9, timeout=0.5)
    tls.get_extra_info.assert_called_once_with("ssl_object")
    tls.close.assert_called_once()


@pytest.mark.parametrize("qualified", [True, False])
def test_pinned_web_connection_qualifies_destination_before_opening_socket(monkeypatch, qualified):
    """A globally numbered local route cannot be opened, while another public route can."""
    local, remote = "11.0.0.2", "93.184.216.34"
    native = MagicMock()
    routes = MagicMock(side_effect=[False, qualified])
    monkeypatch.setattr(web_module.httpcore, "SyncBackend", lambda: native)
    monkeypatch.setattr(web_module, "public_network_route", routes)
    remaining = MagicMock(return_value=4.0) if qualified else None
    backend = web_module.PinnedAddressBackend((local, remote), remaining, public_only=True)

    if qualified:
        backend.connect_tcp("packages.example", 443).close()
        assert native.connect_tcp.call_args.kwargs["host"] == remote
        assert native.connect_tcp.call_args.kwargs["timeout"] == 4.0
        native.connect_tcp.return_value.close.assert_called_once()
    else:
        with pytest.raises(httpcore.ConnectError, match="No authorized network addresses"):
            backend.connect_tcp("packages.example", 443)
        native.connect_tcp.assert_not_called()
    assert [call.args[0] for call in routes.call_args_list] == [local, remote]


def test_pinned_address_backend_delegates_retry_sleep():
    """The connection backend preserves HTTP Core retry timing behavior."""
    backend = web_module.PinnedAddressBackend(("93.184.216.34",))
    backend._backend = MagicMock()  # pylint: disable=protected-access

    backend.sleep(0.1)

    backend._backend.sleep.assert_called_once_with(0.1)  # pylint: disable=protected-access


def test_web_tools_fail_closed_without_an_authorized_network_operation(monkeypatch):
    """Direct execution cannot fetch or reload content without a planned network target."""
    context = ToolContext(ConsoleInteraction(), "fetch_content")
    monkeypatch.setattr("loop.tools.web.cached_path", lambda _handle, *, user_command=False: None)
    monkeypatch.setattr(
        "loop.tools.web.cached_metadata",
        lambda _handle, *, user_command=False: {
            "source": "https://my-host.local",
            "reloadable": True,
        },
    )

    assert (
        "Authorized network target is missing"
        in web_module.fetch_content(context, "https://my-host.local").detail
    )
    assert (
        "Authorized network target is missing"
        in web_module.read_cached_content(context, "handle").detail
    )


def test_fetch_content_rejects_binary_content(monkeypatch):
    """Binary response content is not returned to the agent."""
    response = stream_response(b"binary\0content")
    monkeypatch.setattr(PermissionManager, "request_permission", MagicMock(return_value=True))
    monkeypatch.setattr("loop.tools.web.httpx.Client.stream", MagicMock(return_value=response))

    assert problem(fetch_content("https://my-host.local/file.bin"))["detail"] == (
        "Content at 'https://my-host.local/file.bin' appears to be binary."
    )
    response.raise_for_status.assert_called_once_with()


def test_fetch_content_is_bounded_and_cached_for_continuation(monkeypatch):
    """Large web text returns bounded parts and schema guidance for cursor continuation."""
    content = ("line\n" * 5_000).encode()
    response = stream_response(content)
    monkeypatch.setattr(PermissionManager, "request_permission", MagicMock(return_value=True))
    monkeypatch.setattr("loop.tools.web.httpx.Client.stream", MagicMock(return_value=response))

    first = json.loads(fetch_content("https://my-host.local/large.txt"))
    next_call = first["next_tool_call"]
    assert next_call["name"] == "read_cached_content"
    second = json.loads(read_cached_content(**next_call["arguments"]))

    assert first["included_bytes"] <= 16 * 1024
    assert first["truncated"] is True
    assert second["start_byte"] == first["end_byte"]
    assert second["source"] == "https://my-host.local/large.txt"
    assert "next_tool_call" not in second
    assert "next_start_byte" not in first
    fields = next(
        definition
        for definition in tool_registry.definitions()
        if definition.name == "read_cached_content"
    ).parameters["properties"]
    assert "start_byte" not in fields
    assert "set start_line to JSON null" in fields["cursor"]["description"]
    assert "JSON null (unquoted) when using a cursor" in fields["start_line"]["description"]


def test_fetch_content_rejects_unsupported_or_excessive_responses(monkeypatch):
    """Streaming rejects non-text media and bodies above the download cache ceiling."""
    binary = stream_response(b"image", content_type="image/png")
    excessive = stream_response(b"x" * (10 * 1024 * 1024 + 1))
    stream = MagicMock(side_effect=[binary, excessive])
    monkeypatch.setattr(PermissionManager, "request_permission", MagicMock(return_value=True))
    monkeypatch.setattr("loop.tools.web.httpx.Client.stream", stream)

    assert "not a supported text response" in fetch_content("https://my-host.local/image.png")
    assert "download limit" in fetch_content("https://my-host.local/large.txt")


def test_fetch_content_rejects_invalid_utf8(monkeypatch):
    """Streaming rejects text responses that are not valid UTF-8."""
    response = stream_response(b"\xff")
    monkeypatch.setattr(PermissionManager, "request_permission", MagicMock(return_value=True))
    monkeypatch.setattr("loop.tools.web.httpx.Client.stream", MagicMock(return_value=response))

    assert "utf-8" in fetch_content("https://my-host.local/invalid.txt")


@pytest.fixture
def file_download(tmp_path, monkeypatch):
    """Provide a registered HTTPS download tool with owned scratch and explicit approvals."""
    confirmation = MagicMock(return_value=True)
    monkeypatch.setattr(PermissionManager, "request_permission", confirmation)
    with closing(PermissionManager(tmp_path)) as permissions:
        scratch = permissions.temporary_directory
        instructions = InstructionsManager(
            runtime_environment=RuntimeEnvironment(tmp_path, scratch),
        )

        def download(url="https://files.example/package", path="$TMPDIR/package", **arguments):
            """Download through the registry and return its complete tool result."""
            event = arguments.pop("cancellation_event", None)
            return json.loads(
                tool_registry.call(
                    "fetch_file",
                    json.dumps({"url": url, "path": path, **arguments}),
                    interaction=ConsoleInteraction(),
                    instructions_manager=instructions,
                    permission_manager=permissions,
                    cancellation_event=event,
                ),
            )

        yield download, permissions, confirmation


def test_web_requests_use_the_httpx_client_transport(file_download, monkeypatch):
    """Both web tools stream through the real HTTPX client using the selected transport."""
    download, permissions, _ = file_download
    handler = MagicMock(
        side_effect=lambda request: httpx.Response(
            200,
            headers={"Content-Type": "text/plain"},
            stream=httpx.ByteStream(b"checked data"),
        ),
    )
    factory = MagicMock(side_effect=lambda *_, **_options: httpx.MockTransport(handler))
    monkeypatch.setattr(web_module, "PinnedAddressTransport", factory)

    assert json.loads(fetch_content("https://files.example/text"))["content"] == "checked data"
    assert download()["result"]["sha256"] == sha256_digest(b"checked data")
    assert (permissions.temporary_directory / "package").read_bytes() == b"checked data"
    assert [str(call.args[0].url) for call in handler.call_args_list] == [
        "https://files.example/text",
        "https://files.example/package",
    ]
    assert [call.args[0] for call in factory.call_args_list] == [("93.184.216.34",)] * 2


@pytest.mark.parametrize("checksum", ["", "None", "nUlL", "0" * 63, "g" * 64])
def test_fetch_file_rejects_malformed_checksum_before_approval(
    file_download,
    monkeypatch,
    checksum,
):
    """An invalid checksum string cannot start an unverified download."""
    download, permissions, confirmation = file_download
    stream = MagicMock(return_value=stream_response(b"artifact"))
    monkeypatch.setattr(web_module.httpx.Client, "stream", stream)

    result = download(sha256=checksum)

    assert result["ok"] is False, result
    assert result["problem"]["code"] == "tool.invalid_arguments"
    assert result["problem"]["metadata"]["fields"][0]["loc"] == ["sha256"]
    confirmation.assert_not_called()
    stream.assert_not_called()
    assert list(permissions.temporary_directory.iterdir()) == []


def test_fetch_file_stages_exact_bytes_with_independent_redirect_approval(
    file_download,
    monkeypatch,
):
    """Binary bytes, digest and path match the committed file after approved HTTPS redirection."""
    download, permissions, confirmation = file_download
    body = b"\x00\xffcomplete artifact"
    sha256 = sha256_digest(body)
    redirected = redirect_response("https://mirror.example/package")
    complete = stream_response(body, content_type="application/octet-stream")
    stream = MagicMock(side_effect=[redirected, complete])
    monkeypatch.setattr(web_module.httpx.Client, "stream", stream)

    result = download(sha256=sha256.upper())

    assert result["ok"]
    assert result["result"] == {
        "path": "$TMPDIR/package",
        "sha256": sha256,
        "size_bytes": len(body),
    }
    assert result["file_versions"] == {"$TMPDIR/package": f"sha256:{sha256}"}
    artifact = permissions.temporary_directory / "package"
    assert artifact.read_bytes() == body
    assert artifact.stat().st_mode & 0o777 == 0o600
    assert [call.args[1] for call in stream.call_args_list] == [
        "https://files.example/package",
        "https://mirror.example/package",
    ]
    assert all(
        call.kwargs["headers"]["Accept-Encoding"] == "identity" for call in stream.call_args_list
    )
    prompts = [call.args[0] for call in confirmation.call_args_list]
    assert any("filesystem.create" in prompt for prompt in prompts)
    assert any("https://mirror.example (exact redirected URL)" in prompt for prompt in prompts)


def test_fetch_file_checks_time_spent_approving_redirect_before_reconnecting(
    file_download,
    monkeypatch,
):
    """A redirect approved after the transfer deadline sends no request to its destination."""
    download, permissions, confirmation = file_download
    now = [0.0]
    monkeypatch.setattr(web_module, "monotonic", lambda: now[0])

    def approve(description, *_args, **_kwargs):
        """Answer the independent redirect review after its deadline."""
        if "mirror.example" in description:
            now[0] = 121.0
        return True

    confirmation.side_effect = approve
    stream = MagicMock(return_value=redirect_response("https://mirror.example/package"))
    monkeypatch.setattr(web_module.httpx.Client, "stream", stream)
    result = download()
    assert result["problem"]["detail"] == "File download exceeded its transfer deadline."
    assert stream.call_count == 1
    assert not (permissions.temporary_directory / "package").exists()


def test_fetch_file_refuses_unavailable_protected_storage_before_opening_response(
    file_download,
    monkeypatch,
):
    """A destination on an unsupported filesystem cannot consume a network transfer."""
    download, permissions, _ = file_download
    staging = Mock(side_effect=OSError("No protected artifact storage on this filesystem."))
    monkeypatch.setattr(permissions, "artifact_staging_directory", staging)
    stream = Mock()
    monkeypatch.setattr(web_module.httpx.Client, "stream", stream)

    result = download()

    assert result["problem"]["detail"] == "No protected artifact storage on this filesystem."
    staging.assert_called_once_with(permissions.temporary_directory.stat().st_dev)
    stream.assert_not_called()
    assert not (permissions.temporary_directory / "package").exists()


@pytest.mark.parametrize(
    "stage",
    ["first", "redirect", "cancelled", "saturated", "start_error", "resolver_error"],
)
def test_fetch_file_bounds_outstanding_dns_work(file_download, monkeypatch, stage):
    """A stopped lookup cannot open an HTTP stream or free a still-occupied resolver slot."""
    download, permissions, _ = file_download
    resolved_dns = web_module.socket.getaddrinfo
    now = [0.0]
    cancelled = Event()
    slots = Mock()
    slots.acquire.return_value = stage != "saturated"
    stream = MagicMock(return_value=redirect_response("https://mirror.example/package"))
    workers = []

    def start(*, target, daemon):
        """Run the first authorized lookup for redirect tests and retain the stalled one."""
        assert daemon

        def launch():
            """Settle an ordinary lookup inline and record worker ownership."""
            if stage == "start_error":
                raise RuntimeError("Resolver worker could not start.")
            if stage == "resolver_error":
                target()
                return
            workers.append(target)
            if stage == "redirect" and len(workers) == 1:
                target()

        return Mock(start=launch)

    def stall(_resolved, *, timeout):
        """Advance the clock or cancel without making the unit test wait."""
        assert 0 < timeout <= web_module._DNS_POLL_SECONDS
        if stage == "cancelled":
            cancelled.set()
        else:
            now[0] = 121.0

    monkeypatch.setattr(web_module, "monotonic", lambda: now[0])
    monkeypatch.setattr(web_module, "wait", stall)
    monkeypatch.setattr(web_module, "_DNS_SLOTS", slots)
    monkeypatch.setattr(web_module, "threading", SimpleNamespace(Thread=start))
    monkeypatch.setattr(web_module.httpx.Client, "stream", stream)
    if stage == "resolver_error":
        monkeypatch.setattr(
            web_module.socket,
            "getaddrinfo",
            Mock(side_effect=web_module.socket.gaierror),
        )
    result = download(cancellation_event=cancelled)
    assert result["problem"]["code"] == "network.file_download_failed"
    expected = {
        "cancelled": "cancelled",
        "saturated": "lookups are still in progress",
        "start_error": "Resolver worker could not start",
        "resolver_error": "Could not resolve network host",
    }.get(stage, "transfer deadline")
    assert expected in result["problem"]["detail"]
    assert stream.call_count == (stage == "redirect")
    assert slots.release.call_count == (stage in {"redirect", "start_error", "resolver_error"})
    assert not (permissions.temporary_directory / "package").exists()
    if workers:
        assert web_module.socket.getaddrinfo is resolved_dns
        workers[-1]()
        assert slots.release.call_count == (2 if stage == "redirect" else 1)


@pytest.mark.parametrize("mode", ["denied", "downgrade", "private", "hard_limit"])
def test_fetch_file_rechecks_redirect_boundaries_before_connecting(
    file_download,
    monkeypatch,
    mode,
):
    """Refused or unsafe HTTPS redirects never connect or publish an artifact."""
    download, permissions, confirmation = file_download
    url = {
        "downgrade": "http://mirror.example/package",
        "private": "https://127.0.0.1/package",
    }.get(mode, "https://mirror.example/package")
    if mode == "denied":
        confirmation.side_effect = lambda description, *_args, **_kwargs: (
            "https://mirror.example" not in description
        )
    elif mode == "hard_limit":
        permissions.update_limit_values("network_origins", "https://files.example", add=True)
    elif mode == "private":
        monkeypatch.setattr(
            web_module.socket,
            "getaddrinfo",
            lambda host, *_args, **_kwargs: [
                (
                    None,
                    None,
                    None,
                    None,
                    ("127.0.0.1" if host == "127.0.0.1" else "93.184.216.34", 0),
                ),
            ],
        )
    stream = MagicMock(return_value=redirect_response(url))
    monkeypatch.setattr(web_module.httpx.Client, "stream", stream)

    result = download()

    assert not result["ok"]
    assert "file_versions" not in result
    assert list(permissions.temporary_directory.iterdir()) == []
    stream.assert_called_once()


@pytest.mark.parametrize(
    "url",
    [
        "https://files.example/package#fragment",
        "http://files.example/package",
        "https://user@files.example/package",
    ],
)
def test_fetch_file_accepts_only_exact_credential_free_https(file_download, monkeypatch, url):
    """URL planning rejects insecure transport, credentials and fragments before fetching."""
    download, permissions, _ = file_download
    stream = MagicMock()
    monkeypatch.setattr(web_module.httpx.Client, "stream", stream)

    assert download(url=url)["problem"]["code"] == "tool.planning_failed"
    assert list(permissions.temporary_directory.iterdir()) == []
    stream.assert_not_called()


def test_fetch_file_preserves_existing_and_out_of_scope_paths(file_download, tmp_path, monkeypatch):
    """An occupied destination and a workspace destination remain unchanged."""
    download, permissions, _ = file_download
    existing = permissions.temporary_directory / "package"
    existing.write_bytes(b"existing bytes")
    workspace_file = tmp_path / "download"
    stream = MagicMock(return_value=stream_response(b"unwanted bytes"))
    monkeypatch.setattr(web_module.httpx.Client, "stream", stream)

    assert not download(path=str(workspace_file))["ok"]
    stream.assert_not_called()
    assert not download()["ok"]
    stream.assert_not_called()
    assert existing.read_bytes() == b"existing bytes"
    assert not workspace_file.exists()
    assert list(permissions.temporary_directory.iterdir()) == [existing]


@pytest.mark.parametrize("mode", ["network", "file", "url", "path", "manager"])
def test_fetch_file_requires_exact_network_and_file_authority(file_download, monkeypatch, mode):
    """The download executor needs the bound origin, destination, and policy owner."""
    _, manager, _ = file_download
    origin = "https://files.example"
    url = f"{origin}/package"
    path = str(manager.temporary_directory / "package")
    request = Operation(
        tool_id="fetch_file",
        action=Action.NETWORK_REQUEST,
        target=NetworkTarget(url=url, origin=origin, addresses=("93.184.216.34",)),
    )
    create = Operation(
        tool_id="fetch_file",
        action=Action.FILESYSTEM_CREATE,
        target=FileTarget(path=path, expected_exists=False),
    )
    operations = (create if mode == "network" else request, request if mode == "file" else create)
    context = ToolContext(
        ConsoleInteraction(),
        "fetch_file",
        operations=operations,
        permission_manager=None if mode == "manager" else manager,
    )
    stream = MagicMock()
    monkeypatch.setattr(web_module.httpx.Client, "stream", stream)

    result = web_module.fetch_file(
        context,
        f"{origin}/other" if mode == "url" else url,
        f"{path}.other" if mode == "path" else path,
    )

    assert result.code == "network.file_download_failed"
    stream.assert_not_called()


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("partial", "complete, unencoded"),
        ("compressed", "complete, unencoded"),
        ("interrupted", "response was interrupted"),
        ("oversized", "64 MiB limit"),
        ("digest", "expected SHA-256"),
        ("cancelled", "cancelled"),
        ("deadline", "transfer deadline"),
        ("copy", "did not match the downloaded bytes"),
    ],
)
def test_fetch_file_discards_incomplete_or_unverified_data(
    file_download,
    monkeypatch,
    mode,
    message,
):
    """Failed downloads leave no target, provisional data, or file version in scratch."""
    download, permissions, _ = file_download
    response = stream_response(b"data", status=206 if mode == "partial" else 200)
    if mode == "compressed":
        response.headers["content-encoding"] = "gzip"
    elif mode == "interrupted":
        response.iter_raw.side_effect = httpx.ReadError("connection closed")
    elif mode == "oversized":
        monkeypatch.setattr(web_module, "_MAX_ARTIFACT_BYTES", 3)
    elif mode == "deadline":
        monkeypatch.setattr(web_module, "monotonic", MagicMock(side_effect=[1.0, 1.0, 121.0]))
    elif mode == "copy":
        monkeypatch.setattr(
            web_module.shutil,
            "copyfileobj",
            lambda _source, destination, **_: destination.write(b"different"),
        )
    event = Event()

    def interrupt_stream():
        """Interrupt after sending the first bytes of a stream."""
        yield b"data"
        event.set()
        yield b"unexpected"

    if mode == "cancelled":
        response.iter_raw.return_value = interrupt_stream()
    monkeypatch.setattr(web_module.httpx.Client, "stream", MagicMock(return_value=response))
    result = download(
        sha256="0" * 64 if mode == "digest" else None,
        cancellation_event=event if mode == "cancelled" else None,
    )

    assert result["problem"]["code"] == "network.file_download_failed"
    assert message in result["problem"]["detail"]
    assert "file_versions" not in result
    assert list(permissions.temporary_directory.iterdir()) == []


@pytest.mark.parametrize("redirect", [False, True])
def test_fetch_file_honors_hard_policy_changed_during_the_response(
    file_download,
    monkeypatch,
    redirect,
):
    """Tightening the exact-origin policy while reading stops file publication."""
    download, permissions, _ = file_download
    response = stream_response(b"artifact")

    def tighten_stream():
        """Tighten the origin ceiling after sending permitted bytes."""
        yield b"artifact"
        origin = "https://files.example" if redirect else "https://other.example"
        permissions.update_limit_values("network_origins", origin, add=True)

    response.iter_raw.return_value = tighten_stream()
    responses = (
        [redirect_response("https://mirror.example/package"), response] if redirect else [response]
    )
    monkeypatch.setattr(web_module.httpx.Client, "stream", MagicMock(side_effect=responses))

    assert download()["problem"]["code"] == "tool.denied"
    assert list(permissions.temporary_directory.iterdir()) == []


def test_fetch_file_cannot_publish_into_a_retired_scratch_directory(
    file_download,
    tmp_path,
    monkeypatch,
):
    """A session change during a response invalidates the previous destination."""
    download, permissions, _ = file_download
    original = permissions.temporary_directory
    replacement = tmp_path / "new-scratch"
    replacement.mkdir(mode=0o700)
    response = stream_response(b"artifact")

    def switch_session():
        """Change the active temporary directory after the response starts."""
        yield b"artifact"
        permissions.bind_temporary_directory(PathHolder(replacement))

    response.iter_raw.return_value = switch_session()
    monkeypatch.setattr(web_module.httpx.Client, "stream", MagicMock(return_value=response))

    assert "Session scratch changed" in download()["problem"]["detail"]
    assert list(original.iterdir()) == list(replacement.iterdir()) == []


@pytest.mark.parametrize("revoked", ["file", "initial", "redirect"])
def test_fetch_file_honors_new_ordinary_denials_at_publication(file_download, monkeypatch, revoked):
    """A denial during the final copy prevents publication after prior approval."""
    download, permissions, confirmation = file_download
    initial = "https://files.example/package"
    redirected = "https://mirror.example/package?signature=test-secret"
    stream = MagicMock(side_effect=[redirect_response(redirected), stream_response(b"artifact")])
    monkeypatch.setattr(web_module.httpx.Client, "stream", stream)
    copy = web_module.shutil.copyfileobj

    def deny_after_copy(source, output, length):
        """Update the active policy after the provisional file was copied."""
        copy(source, output, length)
        target = {
            "file": str(permissions.temporary_directory / "package"),
            "initial": initial,
            "redirect": redirected,
        }[revoked]
        permissions.add_rule(
            PermissionRule(
                tool="fetch_file",
                action=Action.FILESYSTEM_CREATE if revoked == "file" else Action.NETWORK_REQUEST,
                resource=target,
                decision=Decision.DENY,
            ),
            scope=PolicyScope.SESSION,
        )

    monkeypatch.setattr(web_module.shutil, "copyfileobj", deny_after_copy)

    result = download()

    assert result["problem"]["code"] == "tool.denied"
    assert "test-secret" not in result["problem"]["detail"]
    assert "file_versions" not in result
    assert list(permissions.temporary_directory.iterdir()) == []
    assert confirmation.call_count == 2


def test_read_cached_content_reports_unknown_handles(monkeypatch):
    """Cached reads report expired or unknown artifact handles."""
    monkeypatch.setattr(PermissionManager, "request_permission", MagicMock(return_value=True))
    assert "Unknown or expired" in read_cached_content("missing")


def test_read_cached_content_reloads_an_expired_web_artifact_with_authorization(monkeypatch):
    """An expired web handle re-fetches its persisted source without another model argument."""
    initial = stream_response(b"initial")
    reloaded = stream_response(b"reloaded")
    stream = MagicMock(side_effect=[initial, reloaded])
    confirm = MagicMock(return_value=True)
    monkeypatch.setattr(PermissionManager, "request_permission", confirm)
    monkeypatch.setattr("loop.tools.web.httpx.Client.stream", stream)
    fetched = json.loads(fetch_content("https://my-host.local/source.txt"))
    lookups = 0

    def expired_then_repopulated(handle, *, user_command=False):
        """Hide the old artifact until the reload writes the same handle."""
        nonlocal lookups
        lookups += 1
        return None if lookups <= 2 else resolve_cached_path(handle, user_command=user_command)

    monkeypatch.setattr("loop.tools.web.cached_path", expired_then_repopulated)

    result = json.loads(read_cached_content(fetched["handle"]))

    assert result["content"] == "reloaded"
    assert result["source"] == "https://my-host.local/source.txt"
    assert result["handle"] == fetched["handle"]
    assert "network.request" in confirm.call_args.args[0]
    assert "https://my-host.local/source.txt" in confirm.call_args.args[0]
    assert stream.call_count == 2


def test_read_cached_content_reports_a_denied_redirect_during_reload(monkeypatch):
    """An expired artifact reload stops when its persisted source redirects without approval."""
    redirected = redirect_response("https://other.example/target")
    confirm = MagicMock(side_effect=[True, False])
    monkeypatch.setattr(PermissionManager, "request_permission", confirm)
    monkeypatch.setattr("loop.tools.web.cached_path", lambda _handle, *, user_command=False: None)
    monkeypatch.setattr(
        "loop.tools.web.cached_metadata",
        lambda _handle, *, user_command=False: {
            "source": "https://my-host.local/source.txt",
            "reloadable": True,
        },
    )
    monkeypatch.setattr("loop.tools.web.httpx.Client.stream", MagicMock(return_value=redirected))

    result = problem(read_cached_content("expired"))

    assert result["code"] == "tool.denied"
    assert result["title"] == "Additional operation denied"


def test_read_cached_content_reports_invalid_cursors_and_selectors(monkeypatch):
    """Cached reads reject malformed cursors and conflicting selectors."""
    monkeypatch.setattr(PermissionManager, "request_permission", MagicMock(return_value=True))
    response = stream_response(b"cached")
    monkeypatch.setattr("loop.tools.web.httpx.Client.stream", MagicMock(return_value=response))
    fetched = json.loads(fetch_content("https://my-host.local/content.txt"))

    malformed = read_cached_content(fetched["handle"], cursor="invalid")
    conflicting = read_cached_content(
        fetched["handle"],
        cursor=fetched.get("next_cursor", "invalid"),
        start_line=1,
    )
    beyond_end = read_cached_content(
        fetched["handle"],
        cursor=encode_content_cursor(fetched["handle"], 7),
    )

    assert "Invalid cached content cursor" in malformed
    assert "either cursor or start_line" in conflicting
    assert "beyond the end" in beyond_end


def test_read_cached_content_accepts_optional_null_spellings_and_keeps_real_cursors():
    """Nullable selectors preserve bounded continuation and reject other malformed cursors."""
    handle = store_content("first\nsecond\n", "fixture")
    spelled = json.loads(
        read_cached_content(handle, cursor="None", start_line="None", max_lines="None"),
    )
    actual = json.loads(read_cached_content(handle, cursor=None, start_line=None, max_lines=None))
    assert spelled == actual
    cursor = encode_content_cursor(handle, 6)
    continued = json.loads(read_cached_content(handle, cursor=cursor, start_line="None"))
    assert continued["content"] == "second\n"
    assert "Invalid cached content cursor" in read_cached_content(handle, cursor=" None ")


def test_read_cached_content_accepts_a_cursor_without_repeating_its_handle():
    """The continuation still refers to exactly one cached source and byte offset."""
    handle = store_content("first\nsecond\n", "fixture")
    cursor = encode_content_cursor(handle, 6)
    continued = json.loads(
        tool_registry.call("read_cached_content", json.dumps({"cursor": cursor})),
    )
    assert continued["ok"]
    assert continued["result"]["content"] == "second\n"
    assert continued["result"]["handle"] == handle
    assert "Provide a cached content handle" in tool_registry.call("read_cached_content", "{}")
    other = store_content("another\n", "fixture")
    assert "Invalid cached content cursor" in read_cached_content(other, cursor=cursor)


def test_read_cached_content_automatically_completes_small_utf8_page(monkeypatch):
    """Small byte limits make progress without splitting characters or repeating offsets."""
    monkeypatch.setattr(PermissionManager, "request_permission", MagicMock(return_value=True))
    handle = store_content("a€z", "synthetic")
    first = json.loads(read_cached_content(handle, max_bytes=1))
    cursor = first["next_cursor"]
    resumed = json.loads(read_cached_content(handle, cursor=cursor, max_bytes=1))
    final = json.loads(read_cached_content(handle, cursor=resumed["next_cursor"], max_bytes=1))

    assert first["content"] == "a"
    assert resumed["content"] == "€"
    assert resumed["requested_max_bytes"] == 1
    assert resumed["effective_max_bytes"] == len("€".encode())
    assert final["content"] == "z"
    assert resumed["start_byte"] == first["end_byte"]


def test_read_cached_command_output_accepts_nul_and_resumes_at_byte_cursor():
    """Command artifacts preserve NUL text through the same cached-content cursor API."""
    handle = store_content("before\0after", "command stdout")
    register_cached_metadata(handle, "command stdout", False, allow_nul=True)

    first = json.loads(read_cached_content(handle, max_bytes=6))
    second = json.loads(read_cached_content(handle, cursor=first["next_cursor"]))

    assert first["content"] == "before"
    assert second["content"] == "\0after"
    assert second["start_byte"] == first["end_byte"]


def test_fetch_content_rejects_non_http_urls(monkeypatch):
    """Non-HTTP URL schemes are rejected before confirmation or network access."""
    confirm = MagicMock(return_value=True)
    stream = MagicMock()
    monkeypatch.setattr(PermissionManager, "request_permission", confirm)
    monkeypatch.setattr("loop.tools.web.httpx.Client.stream", stream)

    result = fetch_content("file:///etc/passwd")

    assert "Invalid arguments for tool 'fetch_content'" in result
    confirm.assert_not_called()
    stream.assert_not_called()


def test_fetch_content_rejects_malformed_urls(monkeypatch):
    """Malformed HTTP URLs are rejected before confirmation or network access."""
    confirm = MagicMock(return_value=True)
    stream = MagicMock()
    monkeypatch.setattr(PermissionManager, "request_permission", confirm)
    monkeypatch.setattr("loop.tools.web.httpx.Client.stream", stream)

    result = fetch_content("https://")

    assert "Invalid arguments for tool 'fetch_content'" in result
    confirm.assert_not_called()
    stream.assert_not_called()


def test_cached_content_rejects_unknown_restored_file_authority():
    """A legacy nonreloadable artifact without provenance cannot bypass current policy."""
    handle = store_content("old secret", "old file result")
    register_cached_metadata(handle, "old file result", False, file_sources=None)
    result = problem(read_cached_content(handle))
    assert result["code"] == "tool.planning_failed"
    assert "authority is unknown" in result["detail"]


def test_cached_content_rechecks_hard_policy_at_execution(tmp_path, monkeypatch, caplog):
    """Cached reads fail without an owner and on policy tightening before or during reading."""
    source = tmp_path / ".env"
    source.write_text("secret", encoding="utf-8")
    handle = store_content("secret", "file result")
    register_cached_metadata(handle, "file result", False, file_sources=(str(source),))
    missing = web_module.read_cached_content(ToolContext(None, "read_cached_content"), handle)
    assert missing.code == "content.read_failed"
    assert "permission authority is unavailable" in missing.detail
    assert "Could not read cached content" in caplog.text
    context = ToolContext(
        None,
        "read_cached_content",
        permission_manager=PermissionManager(tmp_path),
    )
    assert web_module.read_cached_content(context, handle).code == "tool.denied"
    public = tmp_path / "public"
    public.write_text("public", encoding="utf-8")
    register_cached_metadata(handle, "file result", False, file_sources=(str(public),))
    original_read = web_module.read_bounded_text_stream

    def tighten_during_read(stream, **kwargs):
        """Rebind the source to a protected resource before returning the cached bytes."""
        result = original_read(stream, **kwargs)
        public.unlink()
        public.symlink_to(source)
        return result

    monkeypatch.setattr(web_module, "read_bounded_text_stream", tighten_during_read)
    assert web_module.read_cached_content(context, handle).code == "tool.denied"
