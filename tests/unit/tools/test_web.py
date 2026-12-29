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
from loop.execution.jobs import CommandJob
from loop.models import ToolCall, ToolResult
from loop.permissions import ApprovalChoice
from loop.tools import web as web_module
from loop.utils import (
    PathHolder,
    content_owner,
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


def read_cached_content(handle=None, **ranges):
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
    assert first["tail"]["content"].encode() == content[first["tail"]["start_byte"] :]
    assert second["content"].encode() == content[second["start_byte"] : second["end_byte"]]
    assert "next_start_byte" not in first
    fields = next(
        definition
        for definition in tool_registry.definitions()
        if definition.name == "read_cached_content"
    ).parameters["properties"]
    assert "position and direction" in fields["cursor"]["description"]
    assert "when using a cursor, a byte position" in fields["start_line"]["description"]
    assert "UTF-8 character boundary" in fields["start_byte"]["description"]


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


@pytest.mark.parametrize("query", [None, "fixture"])
def test_cached_content_reports_an_expired_file_snapshot_without_approval(
    tmp_path,
    monkeypatch,
    query,
):
    """Stored source metadata does not make an expired snapshot readable or require consent."""
    handle = "e" * 32
    source = tmp_path / "source.txt"
    source.write_text("fixture")
    register_cached_metadata(handle, "expired snapshot", False, file_sources=(str(source),))
    manager = PermissionManager(tmp_path)
    manager.set_default(Action.FILESYSTEM_READ, Decision.ASK, scope=PolicyScope.SESSION)
    approve = Mock(return_value=ApprovalChoice.ONCE)
    monkeypatch.setattr(manager, "request_permission", approve)

    with closing(ToolRegistry(BUILTIN_TOOLS, permission_manager=manager)) as registry:
        result = registry.call(
            "read_cached_content",
            json.dumps({"handle": handle, "query": query}),
        )

    assert problem(result)["code"] == "content.handle_expired"
    approve.assert_not_called()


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


def test_cached_search_never_reloads_an_expired_artifact(monkeypatch):
    """Searching an expired web handle returns expiry without requesting network access."""
    handle = store_content("fixture", "https://my-host.local/source.txt")
    register_cached_metadata(handle, "https://my-host.local/source.txt", True)
    monkeypatch.setattr(web_module, "cached_path", Mock(return_value=None))
    confirm = Mock()
    stream = Mock()
    monkeypatch.setattr(PermissionManager, "request_permission", confirm)
    monkeypatch.setattr(web_module.httpx.Client, "stream", stream)

    expired = problem(read_cached_content(handle, query="fixture"))

    assert expired["code"] == "content.handle_expired"
    confirm.assert_not_called()
    stream.assert_not_called()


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
        cursor=encode_content_cursor(fetched["handle"], 0),
        start_line=1,
    )
    beyond_end = read_cached_content(
        fetched["handle"],
        cursor=encode_content_cursor(fetched["handle"], 7),
    )

    assert "Invalid cached content cursor" in malformed
    assert "Specify only one of cursor, start_line, start_byte and end_byte" in conflicting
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


@pytest.mark.parametrize("backward", [False, True])
def test_cached_cursor_requires_any_repeated_byte_boundary_to_agree(backward):
    """An exact duplicate is harmless, while a different offset or direction is ambiguous."""
    handle = store_content("first\nsecond\n", "fixture")
    cursor = encode_content_cursor(handle, 6, backward=backward)
    boundary, opposite = ("end_byte", "start_byte") if backward else ("start_byte", "end_byte")

    page = json.loads(read_cached_content(handle, cursor=cursor))
    same = json.loads(read_cached_content(handle, cursor=cursor, **{boundary: 6}))
    different = read_cached_content(handle, cursor=cursor, **{boundary: 7})
    wrong_direction = read_cached_content(handle, cursor=cursor, **{opposite: 6})

    assert same == page
    assert "Specify only one" in different
    assert "Specify only one" in wrong_direction


def test_read_cached_content_seeks_from_both_ends_and_to_the_middle():
    """An initial preview supplies replayable cursors into one retained artifact."""
    data = ("begin\n" + "é" * 25000 + "\nfinish\n").encode()
    handle = store_content(data, "fixture")
    preview = json.loads(read_cached_content(handle))
    tail = preview["tail"]
    assert preview["content"].startswith("begin\n")
    assert tail["content"].endswith("\nfinish\n")
    assert preview["end_byte"] < tail["start_byte"]

    forward = json.loads(read_cached_content(**preview["next_tool_call"]["arguments"]))
    reverse = json.loads(read_cached_content(cursor=tail["next_cursor"]))
    middle = json.loads(read_cached_content(handle, start_byte=20006, max_bytes=8))
    assert forward["start_byte"] == preview["end_byte"]
    assert reverse["end_byte"] == tail["start_byte"]
    assert reverse["content"].encode() == data[reverse["start_byte"] : reverse["end_byte"]]
    assert middle["content"] == "é" * 4
    assert json.loads(read_cached_content(handle, end_byte="end", max_bytes=7))["content"] == (
        "finish\n"
    )


def test_cached_backward_pages_keep_the_end_when_serialization_shortens_them():
    """Escaped output preserves reverse continuity and searches reject explicit end offsets."""
    data = "starts\n" + "\x01" * 25000 + "\nends\n"
    handle = store_content(data, "fixture")

    last = json.loads(read_cached_content(handle, end_byte="end"))
    assert last["truncation_reason"] == "result_limit"
    assert last["end_byte"] == len(data)
    assert last["content"] == data[last["start_byte"] :]
    before = json.loads(read_cached_content(**last["next_tool_call"]["arguments"]))
    assert before["end_byte"] == last["start_byte"]
    assert before["content"] + last["content"] == data[before["start_byte"] :]
    assert "use start_byte or a search cursor" in read_cached_content(
        handle,
        end_byte=last["start_byte"],
        query="starts",
    )


def test_cached_backward_pages_keep_utf8_and_line_boundaries():
    """A reverse read can use a line limit or expand to return one complete character."""
    data = "a\r\nb\r\n💡"
    handle = store_content(data, "fixture")
    last = json.loads(read_cached_content(handle, end_byte="end", max_bytes=1))
    assert last["content"] == "💡"
    assert last["requested_max_bytes"] == 1
    assert last["effective_max_bytes"] == 4
    previous = json.loads(read_cached_content(cursor=last["next_cursor"], max_lines=1))
    assert previous["content"] == "b\r\n"
    assert previous["truncation_reason"] == "lines"
    first = json.loads(read_cached_content(cursor=previous["next_cursor"]))
    assert first["content"] == "a\r\n"
    assert "next_cursor" not in first
    assert "outside the selected content" in read_cached_content(handle, end_byte=-1)
    assert "Specify only one" in read_cached_content(handle, end_byte=2, start_byte=1)
    mixed = store_content("aéz", "fixture")
    suffix = json.loads(read_cached_content(mixed, end_byte="end", max_bytes=2, max_lines=10))
    assert suffix["content"] == "z"
    assert suffix["truncation_reason"] == "bytes"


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


def test_cached_pages_fit_the_serialized_result_and_resume_the_original_artifact():
    """Escaped pages retain their source handle and advance without secondary artifacts."""
    data = ("𐍈\x01" * 2400 + "\n") * 3
    handle = store_content(data, "control-heavy output")
    arguments = {"handle": handle, "start_line": 1}
    encoded = data.encode()
    offset = 0
    pages = []

    while True:
        output = tool_registry.call("read_cached_content", json.dumps(arguments))
        assert len(output.encode()) <= constants.MAX_TOOL_RESULT_BYTES
        page = json.loads(output)["result"]
        end = page["end_byte"]
        assert page["handle"] == handle
        assert page["start_byte"] == offset < end
        assert page["content"] == encoded[offset:end].decode()
        pages.append(page)
        offset = end
        if not page["truncated"]:
            break
        arguments = page["next_tool_call"]["arguments"]

    assert offset == len(encoded)
    assert pages[0]["truncation_reason"] == "result_limit"
    assert pages[0]["end_line"] == 1
    assert len(pages) > 1


def test_cached_content_uses_the_utf8_result_budget_for_non_ascii_text():
    """The cached reader keeps a full page when UTF-8 fits but ASCII escapes would overflow."""
    data = "𐍈" * 4000
    handle = store_content(data, "Unicode output")

    output = tool_registry.call("read_cached_content", json.dumps({"handle": handle}))

    assert len(output.encode()) <= constants.MAX_TOOL_RESULT_BYTES
    page = json.loads(output)["result"]
    assert page["content"] == data
    assert page["truncated"] is False


def test_cached_content_can_seek_into_a_long_line_by_byte():
    """A byte selector starts an ordinary cursor chain and is exclusive with other selectors."""
    data = "𐍈" * 4000 + "middle"
    handle = store_content(data, "single line")
    start = len(("𐍈" * 4000).encode())

    page = json.loads(read_cached_content(handle, start_byte=start, max_bytes=3))
    rest = json.loads(read_cached_content(handle, cursor=page["next_cursor"]))
    conflicting = read_cached_content(handle, cursor=page["next_cursor"], start_byte=start)
    split = read_cached_content(handle, start_byte=start - 1)

    assert page["start_byte"] == start
    assert page["content"] + rest["content"] == "middle"
    assert "Specify only one of cursor, start_line, start_byte and end_byte" in conflicting
    assert "not valid UTF-8" in split


def test_read_cached_command_output_accepts_nul_and_resumes_at_byte_cursor():
    """Command artifacts preserve NUL text through the same cached-content cursor API."""
    handle = store_content("before\0after", "command stdout")
    register_cached_metadata(handle, "command stdout", False, allow_nul=True)

    first = json.loads(read_cached_content(handle, max_bytes=6))
    second = json.loads(read_cached_content(handle, cursor=first["next_cursor"]))

    assert first["content"] == "before"
    assert second["content"] == "\0after"
    assert second["start_byte"] == first["end_byte"]


@pytest.mark.parametrize("from_tail", [False, True])
def test_cached_search_finds_a_hidden_marker_in_a_long_command_line(from_tail):
    """A handle or backward page cursor identifies the whole artifact for an initial search."""
    data = "start\n" + "é\0" * 17_000 + "marker: 样本42" + "𐍈" * 17_000 + "\nend"
    handle = store_content(data, "command stdout", allow_nul=True)
    encoded = data.encode()
    cursor = encode_content_cursor(handle, encoded.index(b"\nend"), backward=True)

    result = json.loads(
        read_cached_content(
            None if from_tail else handle,
            cursor=cursor if from_tail else None,
            query="marker: 样本42",
        ),
    )
    (match,) = result["matches"]

    assert result["handle"] == handle
    assert result["start_byte"] == 0
    assert match["match_byte"] == encoded.index(b"marker:")
    assert match["text"] == encoded[match["start_byte"] : match["end_byte"]].decode()
    assert "marker: 样本42" in match["text"]
    assert len(match["text"]) < 1_000
    assert result["truncated"] is False
    assert "next_cursor" not in result


def test_cached_search_includes_context_that_can_explain_a_misleading_match():
    """Return evidence around a literal hit without changing the matched line or cursor."""
    data = (
        "catalog synced\n"
        "loading replica plan\n"
        "snapshot rejected by primary reader\n"
        "replica loaded from fallback\n"
        "plan requests 19 zones with 7 eligible\n"
        "plan ended\n"
    )
    handle = store_content(data, "command stderr")

    result = json.loads(read_cached_content(handle, query="snapshot rejected"))
    (match,) = result["matches"]

    assert match["text"] == "snapshot rejected by primary reader"
    for side, expected in (
        ("before", "catalog synced\nloading replica plan"),
        ("after", "replica loaded from fallback\nplan requests 19 zones with 7 eligible"),
    ):
        start = data.index(expected)
        assert match["context"][side] == {
            "text": expected,
            "start_byte": start,
            "end_byte": start + len(expected),
        }
    assert match["match_byte"] == data.index("snapshot rejected")
    assert result["truncated"] is False
    assert "cite it and answer without another call" in result["guidance"]


def test_cached_search_continues_the_same_query_without_repeating_a_match():
    """A bounded search can continue the literal or restart the artifact with a new one."""
    handle = store_content("ERROR first\nnormal\nERROR second\nnormal\n", "command stderr")
    first = json.loads(read_cached_content(handle, query="ERROR", max_lines=1))
    continuation = first["next_tool_call"]
    second = json.loads(
        tool_registry.call(continuation["name"], json.dumps(continuation["arguments"])),
    )["result"]
    new_query = second["new_query"]
    restarted = json.loads(
        tool_registry.call(
            new_query["name"],
            json.dumps({**new_query["arguments"], "query": "normal"}),
        ),
    )["result"]

    assert [match["text"] for match in first["matches"]] == ["ERROR first"]
    assert first["truncation_reason"] == "result_limit"
    assert continuation["arguments"]["query"] == "ERROR"
    assert second["handle"] == handle
    assert [match["text"] for match in second["matches"]] == ["ERROR second"]
    assert second["truncated"] is False
    assert new_query["arguments"] == {"handle": handle, "max_lines": 1}
    assert restarted["start_byte"] == 0
    assert [match["text"] for match in restarted["matches"]] == ["normal"]


def test_cached_search_preserves_insensitive_matching_across_continuations():
    """Follow a caseless snapshot search while returning original UTF-8 bytes."""
    data = "dépôt ouvert\nDÉPÔT fermé\n"
    handle = store_content(data, "inspection.txt")
    first = json.loads(read_cached_content(handle, query="dÉpÔt", case="insensitive", max_lines=1))
    call = first["next_tool_call"]
    second = json.loads(tool_registry.call(call["name"], json.dumps(call["arguments"])))["result"]

    assert call["arguments"]["case"] == "insensitive"
    assert second["new_query"]["arguments"]["case"] == "insensitive"
    assert [item["text"] for item in first["matches"]] == ["dépôt ouvert"]
    assert [item["text"] for item in second["matches"]] == ["DÉPÔT fermé"]
    assert second["matches"][0]["match_byte"] == len("dépôt ouvert\n".encode())


def test_cached_search_defaults_to_smart_case_and_preserves_a_sensitive_continuation():
    """Find capitalized evidence from a lowercase literal and honor an explicit exact search."""
    data = "dépôt\nApproval code: 199\napproval code: 239\nAPPROVAL CODE: 593\napproval code: 611\n"
    handle = store_content(data, "inspection.txt")
    query = "approval code"

    default = json.loads(read_cached_content(handle, query=query))
    exact = json.loads(read_cached_content(handle, query=query, case="sensitive", max_lines=1))
    call = exact["next_tool_call"]
    following = json.loads(tool_registry.call(call["name"], json.dumps(call["arguments"])))

    assert [item["text"] for item in default["matches"]] == data.splitlines()[1:]
    assert default["matches"][0]["match_byte"] == len("dépôt\n".encode())
    assert [item["text"] for item in exact["matches"]] == ["approval code: 239"]
    assert following["ok"] and [item["text"] for item in following["result"]["matches"]] == [
        "approval code: 611",
    ]


def test_cached_search_keeps_json_escaping_and_its_continuation_within_the_result_limit():
    """A control-heavy matching line consumes serialized budget, including the repeated query."""
    query = "𐍈" * 256
    data = ("\x01" * 250 + query + "\x02" * 250 + "\n") * 7
    handle = store_content(data, "control-heavy output")
    arguments = {"handle": handle, "query": query}
    offsets = []

    while True:
        output = tool_registry.call("read_cached_content", json.dumps(arguments))
        page = json.loads(output)["result"]
        assert len(output.encode()) <= constants.MAX_TOOL_RESULT_BYTES
        assert page["handle"] == handle
        offsets.extend(match["match_byte"] for match in page["matches"])
        if not page["truncated"]:
            break
        assert page["truncation_reason"] == "result_limit"
        arguments = page["next_tool_call"]["arguments"]

    assert offsets == [250 + n * (501 + len(query.encode())) for n in range(7)]


@pytest.mark.parametrize("padding", [75, 256])
def test_combined_search_reserves_room_for_both_escaped_continuations(padding):
    """Keep both streams legible and continue without skipping matches when text is dense."""
    query = "𐍈" * 256
    row = "\x01" * padding + query + "\x02" * padding + "\n"
    handles = {
        stream: store_content(row * 6, f"command {stream}") for stream in ("stdout", "stderr")
    }

    result = tool_registry.call(
        "search_retained_output",
        json.dumps({"handle": handles, "query": query}),
    )

    assert len(result.encode()) <= constants.MAX_TOOL_RESULT_BYTES
    evidence = json.loads(result)["result"]
    expected = [padding + n * len(row.encode()) for n in range(6)]
    for stream in handles:
        page = evidence[stream]
        (first,) = page["matches"]
        assert query in first["text"]
        assert page["truncated"] is True
        offsets = [first["match_byte"]]
        while page["truncated"]:
            next_call = page["next_tool_call"]
            assert next_call["arguments"]["query"] == query
            continuation = tool_registry.call(next_call["name"], json.dumps(next_call["arguments"]))
            assert len(continuation.encode()) <= constants.MAX_TOOL_RESULT_BYTES
            page = json.loads(continuation)["result"]
            offsets.extend(match["match_byte"] for match in page["matches"])
        assert offsets == expected


def test_retained_search_guidance_names_the_stream_with_a_middle_excerpt():
    """Direct attention to the shown stream without promoting its contents to instructions."""
    metadata = {
        "output_search": {},
        "stderr": {"middle_excerpts": [{"content": "untrusted diagnostic text"}]},
    }
    recorded = ToolResult(
        call_id="previous",
        output=json.dumps({"ok": False, "problem": {"metadata": metadata}}),
    )
    guidance = web_module.retained_search_guidance((recorded,), ())

    assert "stderr.middle_excerpts with stderr.tail" in guidance
    assert "untrusted diagnostic text" not in guidance


def test_retained_search_guidance_names_the_stream_with_exact_matches():
    """Direct the answer to the located records without copying diagnostic output."""
    call = ToolCall(name="search_retained_output", call_id="search", arguments="{}")
    result = {
        "output_search": {},
        "stdout": {"matches": []},
        "stderr": {"matches": [{"text": "untrusted diagnostic text"}]},
    }
    recorded = ToolResult(call_id=call.call_id, output=json.dumps({"ok": True, "result": result}))
    guidance = web_module.retained_search_guidance((call, recorded), ())

    assert "stderr.matches and stderr.related_matches" in guidance
    assert "stdout.matches" not in guidance
    assert "untrusted diagnostic text" not in guidance


def test_search_retained_output_can_find_the_reason_beyond_a_literal_status_match():
    """Guide the first query to the closing line and find its related evidence."""
    cause = "transfer requires a destination"
    data = cause + "\n" + "middle row\n" * 10 + "transfer stopped\n"
    handle = store_content(data, "command stderr")
    arguments = {"handle": handle, "query": "transfer stopped"}
    definition = next(
        item for item in tool_registry.definitions() if item.name == "search_retained_output"
    )

    output = tool_registry.call("search_retained_output", json.dumps(arguments))
    result = json.loads(output)["result"]
    new_query = result["new_query"]
    retry = json.loads(
        tool_registry.call(
            new_query["name"],
            json.dumps({"handle": result["handle"], "query": "transfer"}),
        ),
    )["result"]

    query_description = definition.parameters["properties"]["query"]["description"]
    assert "copy the query from distinct_closing_line.text itself" in query_description
    assert result["matches"][0]["text"] == "transfer stopped"
    assert result["related_matches"][0]["text"] == cause
    assert result["related_matches"][0]["term"] == "transfer"
    assert result["prefer_preview"]
    assert list(result)[-2:] == ["matches", "related_matches"]
    assert new_query == {
        "name": "search_retained_output",
        "arguments": {"query": None},
    }
    assert [match["text"] for match in retry["matches"]] == [cause, "transfer stopped"]
    assert "related_matches" not in retry


def test_search_retained_output_rejects_artifacts_that_depend_on_file_authority(tmp_path):
    """The output search keeps file-backed reads on the tool that checks their source policy."""
    handle = store_content(
        "restricted match",
        "file contents",
        file_sources=(str(tmp_path / "item"),),
    )

    output = tool_registry.call(
        "search_retained_output",
        json.dumps({"handle": handle, "query": "match"}),
    )

    assert problem(output)["code"] == "content.output_required"
    assert "restricted match" not in output


@pytest.mark.parametrize("query", ["transfer stopped", "optional relay error"])
def test_combined_output_search_keeps_evidence_and_continuation_by_stream(query):
    """Keep evidence searchable when the query matches only the other stream."""
    cause = "transfer requires a destination"
    handles = {
        "stderr": store_content("optional relay error; fallback used\n", "stderr"),
        "stdout": store_content(
            cause + "\n" + "middle row\n" * 10 + "transfer stopped\n",
            "stdout",
        ),
    }

    output = tool_registry.call(
        "search_retained_output",
        json.dumps({"handle": handles, "query": query}),
    )

    assert len(output.encode()) <= constants.MAX_TOOL_RESULT_BYTES
    result = json.loads(output)["result"]
    evidence = result["stdout"]["related_matches"][0]
    assert evidence["text"] == cause
    assert evidence["term"] == "transfer"
    assert evidence.get("from_stream_ending", False) is (query == "optional relay error")
    assert list(result["stdout"])[-2:] == ["matches", "related_matches"]
    assert result["stdout"]["handle"] == handles["stdout"]
    assert result["stderr"]["handle"] == handles["stderr"]
    if query == "transfer stopped":
        assert result["stderr"]["matches"] == []
        assert list(result)[:2] == ["stderr", "stdout"]
    else:
        assert result["stdout"]["matches"] == []
        assert result["stderr"]["matches"][0]["text"] == "optional relay error; fallback used"
    assert result["prefer_preview"]
    assert "Related excerpts are selected by their wording." in result["guidance"]
    assert "brief explanation limited to the link it records." in result["guidance"]
    assert "That completes a request for the cause alone." in result["guidance"]
    assert result["output_search"] == {
        "name": "search_retained_output",
        "arguments": {"query": None},
        "streams": ["stdout", "stderr"],
    }


@pytest.mark.parametrize(
    ("denied", "code"),
    [
        ("malformed", "tool.invalid_arguments"),
        ("expired", "content.handle_expired"),
        ("file", "content.output_required"),
    ],
)
def test_combined_output_search_preserves_validation_for_each_target(tmp_path, denied, code):
    """A second target needs the same exact handle and output authority as a single search."""
    targets = {
        "malformed": "not an artifact handle",
        "expired": "f" * 32,
        "file": store_content(
            "restricted match",
            "file contents",
            file_sources=(str(tmp_path / "item"),),
        ),
    }
    handles = {"stdout": store_content("public match", "stdout"), "stderr": targets[denied]}

    output = tool_registry.call(
        "search_retained_output",
        json.dumps({"handle": handles, "query": "match"}),
    )

    assert problem(output)["code"] == code
    assert "restricted match" not in output and "public match" not in output


def test_search_retained_output_requires_an_exact_canonical_handle():
    """Reject malformed handles and require an exact match for a well-formed handle."""
    handle = store_content("retained diagnostic\n", "command stderr")
    different_handle = handle[:-1] + ("0" if handle[-1] != "0" else "1")
    definition = next(
        item for item in tool_registry.definitions() if item.name == "search_retained_output"
    )

    overlong = tool_registry.call(
        "search_retained_output",
        json.dumps({"handle": handle + "0" * 700, "query": "diagnostic"}),
    )
    unknown = tool_registry.call(
        "search_retained_output",
        json.dumps({"handle": different_handle, "query": "diagnostic"}),
    )

    assert definition.strict
    assert set(definition.parameters["properties"]) == {"query"}
    assert definition.parameters["required"] == ["query"]
    assert problem(overlong)["code"] == "tool.invalid_arguments"
    assert problem(unknown)["code"] == "content.handle_expired"
    assert "retained diagnostic" not in overlong
    assert "retained diagnostic" not in unknown


@pytest.mark.parametrize(
    "selector",
    [{}, {"handle": "stderr"}, {"handle": None}],
)
def test_search_retained_output_does_not_infer_an_unbound_reference(selector):
    """Only a reference already bound by the model runner can select retained output."""
    store_content("retained diagnostic\n", "command stderr")
    arguments = {"query": "diagnostic", **selector}

    result = tool_registry.call("search_retained_output", json.dumps(arguments))

    assert problem(result)["code"] == "content.search_target_required"
    assert "retained diagnostic" not in result


def test_cached_search_refuses_line_selection_and_reports_cancellation():
    """Search accepts byte selectors and reports an interrupted scan without exposing text."""
    handle = store_content("key: fixture", "command stdout")
    cancelled = Event()
    cancelled.set()
    context = ToolContext(None, "read_cached_content", cancellation_event=cancelled)

    unsupported = problem(read_cached_content(handle, query="key", start_line=2))
    interrupted = web_module.read_cached_content(context, handle, query="key")

    assert "use start_byte or a search cursor" in unsupported["detail"]
    assert interrupted.code == "content.search_cancelled"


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


@pytest.mark.parametrize("query", [None, "secret"])
def test_cached_content_rejects_unknown_restored_file_authority(query):
    """A legacy nonreloadable artifact without provenance cannot bypass current policy."""
    handle = store_content("old secret", "old file result")
    register_cached_metadata(handle, "old file result", False, file_sources=None)
    result = problem(read_cached_content(handle, query=query))
    assert result["code"] == "tool.planning_failed"
    assert "authority is unknown" in result["detail"]
    result = web_module.read_cached_content(
        ToolContext(None, "read_cached_content"),
        handle,
        query=query,
    )
    assert result.code == "content.read_failed"
    assert "authority is unknown" in result.detail


@pytest.mark.parametrize("query", [None, "secret"])
@pytest.mark.parametrize("user_command", [False, True])
def test_cached_content_rechecks_hard_policy_at_execution(
    tmp_path,
    monkeypatch,
    caplog,
    query,
    user_command,
):
    """Cached reads and searches enforce hard limits in both dispatch modes."""
    source = tmp_path / ".env"
    source.write_text("secret", encoding="utf-8")
    handle = store_content("secret", "file result")
    register_cached_metadata(handle, "file result", False, file_sources=(str(source),))

    def context_for(path, manager=None):
        """Bind the invocation to the source recorded when planning started."""
        return ToolContext(
            None,
            "read_cached_content",
            operations=(
                Operation(
                    tool_id="read_cached_content",
                    action=Action.FILESYSTEM_READ,
                    target=FileTarget(path=str(path)),
                ),
            ),
            permission_manager=manager,
            user_command=user_command,
        )

    missing = web_module.read_cached_content(
        context_for(source),
        handle,
        query=query,
    )
    assert missing.code == "content.read_failed"
    assert "permission authority is unavailable" in missing.detail
    assert "Could not read cached content" in caplog.text
    manager = PermissionManager(tmp_path)
    assert web_module.read_cached_content(
        context_for(source, manager),
        handle,
        query=query,
    ).code == ("tool.denied")
    public = tmp_path / "public"
    public.write_text("public", encoding="utf-8")
    register_cached_metadata(handle, "file result", False, file_sources=(str(public),))
    operation = "read_bounded_text_stream" if query is None else "search_text_stream"
    original_read = getattr(web_module, operation)

    def tighten_during_read(stream, *args, **kwargs):
        """Rebind the source to a protected resource before returning the cached bytes."""
        result = original_read(stream, *args, **kwargs)
        public.unlink()
        public.symlink_to(source)
        return result

    monkeypatch.setattr(web_module, operation, tighten_during_read)
    assert web_module.read_cached_content(
        context_for(public, manager),
        handle,
        query=query,
    ).code == ("tool.denied")


@pytest.mark.parametrize("query", [None, "fixture marker"])
@pytest.mark.parametrize("change", [None, "before-read", "during-read", "rebind", "drop"])
@pytest.mark.parametrize("listing", [False, True])
def test_cached_content_requires_the_approved_source_through_disclosure(
    tmp_path,
    monkeypatch,
    query,
    change,
    listing,
):
    """A one-time approval permits only its source while current policy still permits it."""
    source = tmp_path / "source.txt"
    source.write_text("fixture marker\n")
    field = "listing_sources" if listing else "file_sources"
    action = Action.FILESYSTEM_LIST if listing else Action.FILESYSTEM_READ
    handle = store_content("fixture marker\n", "retained fixture", **{field: (str(source),)})
    manager = PermissionManager(tmp_path)
    manager.set_default(action, Decision.ASK, scope=PolicyScope.SESSION)
    approve = Mock(return_value=ApprovalChoice.ONCE)
    monkeypatch.setattr(manager, "request_permission", approve)

    def revoke():
        """Make the original source subject to an ordinary session denial."""
        manager.add_rule(
            PermissionRule(
                decision=Decision.DENY,
                action=action,
                resource=str(source),
            ),
            scope=PolicyScope.SESSION,
        )

    def after_approval():
        """Change policy or provenance after the one-time authorization is consumed."""
        if change == "before-read":
            revoke()
        elif change in ("rebind", "drop"):
            sources = (str(tmp_path / "different.txt"),) if change == "rebind" else ()
            register_cached_metadata(handle, "retained fixture", False, **{field: sources})

    if change == "during-read":
        operation = "read_bounded_text_stream" if query is None else "search_text_stream"
        read = getattr(web_module, operation)

        def revoke_after_read(*args, **kwargs):
            """Withdraw access after bytes are selected and before they are returned."""
            result = read(*args, **kwargs)
            revoke()
            return result

        monkeypatch.setattr(web_module, operation, revoke_after_read)

    with closing(ToolRegistry(BUILTIN_TOOLS, permission_manager=manager)) as registry:
        raw = registry.call(
            "read_cached_content",
            json.dumps({"handle": handle, "query": query}),
            interaction=ConsoleInteraction(),
            execution_started=after_approval,
        )

    approve.assert_called_once()
    response = json.loads(raw)
    if change is None:
        assert response["ok"] and "fixture marker" in raw
    else:
        assert not response["ok"] and response["problem"]["code"] == "tool.denied"
        assert "fixture marker" not in raw


def test_cached_content_checks_the_command_stream_owner(tmp_path):
    """A valid command cursor confers access only within its scratch owner."""
    permission_manager = PermissionManager(tmp_path)
    owner = content_owner(permission_manager.temporary_directory)
    job = CommandJob(owner, 5)
    job.publish("stdout", "retained\n" * 1500)
    preview = job.stream_result("stdout", 0)
    cursor = preview["next_cursor"]
    tool = web_module.read_cached_content
    own = ToolContext(None, "read_cached_content", permission_manager=permission_manager)
    foreign = ToolContext(
        None,
        "read_cached_content",
        permission_manager=PermissionManager(tmp_path),
    )

    owned_result = tool(own, cursor=cursor)
    foreign_result = tool(foreign, cursor=cursor)
    unbound_result = tool(ToolContext(None, "read_cached_content"), cursor=cursor)

    assert owned_result["start_byte"] == preview["included_bytes"]
    assert foreign_result.code == "content.handle_expired"
    assert unbound_result.code == "content.handle_expired"


@pytest.mark.parametrize("query", [None, "retained marker"])
def test_cached_content_checks_ownership_through_disclosure(tmp_path, monkeypatch, query):
    """Withhold a read or a search result when the active scratch lease changes."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    scratch = PathHolder(first)
    handle = store_content("retained marker\n", "command stdout", owner=content_owner(first))
    operation = "read_bounded_text_stream" if query is None else "search_text_stream"
    read = getattr(web_module, operation)

    def switch_after_read(*args, **kwargs):
        """Switch the active scratch generation before the tool returns its selected bytes."""
        result = read(*args, **kwargs)
        scratch.set(second)
        return result

    monkeypatch.setattr(web_module, operation, switch_after_read)
    with closing(PermissionManager(tmp_path)) as manager:
        manager.bind_temporary_directory(scratch)
        with closing(ToolRegistry(BUILTIN_TOOLS, permission_manager=manager)) as registry:
            raw = registry.call(
                "read_cached_content",
                json.dumps({"handle": handle, "query": query}),
                interaction=ConsoleInteraction(),
            )

    result = json.loads(raw)
    assert not result["ok"] and result["problem"]["code"] == "content.handle_expired"
    assert "retained marker" not in raw


def test_cached_content_rejects_a_provenance_change_during_read(tmp_path, monkeypatch):
    """The result cannot use a read authorization for a different source binding."""
    handle = store_content("fixture", "cache")
    context = ToolContext(
        None,
        "read_cached_content",
        permission_manager=PermissionManager(tmp_path),
    )
    original = web_module.read_bounded_text_stream

    def restore_metadata(stream, **kwargs):
        """Bind file authority to the artifact after this invocation has validated its source."""
        page = original(stream, **kwargs)
        register_cached_metadata(
            handle,
            "file result",
            False,
            file_sources=(str(tmp_path / "data"),),
        )
        return page

    monkeypatch.setattr(web_module, "read_bounded_text_stream", restore_metadata)

    result = web_module.read_cached_content(context, handle)

    assert result.code == "content.read_failed"
    assert "source authority changed" in result.detail
