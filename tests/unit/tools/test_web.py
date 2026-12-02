"""Tests for the built-in web access tools."""

import json
from unittest.mock import MagicMock

import httpcore
import httpx
import pytest

from loop import (
    BUILTIN_TOOLS,
    Action,
    ConsoleInteraction,
    NetworkTarget,
    Operation,
    OperationPlan,
    PermissionManager,
    ToolContext,
    ToolRegistry,
    constants,
)
from loop.tools import web as web_module
from loop.utils import cached_path as resolve_cached_path
from loop.utils import encode_content_cursor, register_cached_metadata, store_content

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


def stream_response(content, *, content_type="text/plain"):
    """Return a context-managed streaming HTTP response double."""
    response = MagicMock()
    response.__enter__.return_value = response
    response.__exit__.return_value = False
    response.is_redirect = False
    response.next_request = None
    response.headers = {"content-type": content_type}
    response.iter_bytes.return_value = iter([content])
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
    monkeypatch.setattr(PermissionManager, "request_permission", confirm)
    monkeypatch.setattr("loop.tools.web.httpx.stream", stream)

    assert problem(fetch_content("https://my-host.local/file.txt"))["code"] == "tool.denied"
    stream.assert_not_called()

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
    assert type(stream.call_args.kwargs["transport"]).__name__ == "PinnedAddressTransport"
    response.raise_for_status.assert_called_once_with()
    assert confirm.call_count == 2
    assert all("network.request" in item.args[0] for item in confirm.call_args_list)
    assert all("https://my-host.local/file.txt" in item.args[0] for item in confirm.call_args_list)


def test_fetch_content_uses_default_user_agent(monkeypatch):
    """The standalone declaration uses its stable built-in user agent."""
    response = stream_response(b"fetched content")
    stream = MagicMock(return_value=response)
    monkeypatch.setattr(PermissionManager, "request_permission", MagicMock(return_value=True))
    monkeypatch.setattr("loop.tools.web.httpx.stream", stream)

    assert json.loads(fetch_content("https://my-host.local"))["content"] == "fetched content"
    assert stream.call_args.kwargs["headers"] == {"User-Agent": constants.DEFAULT_USER_AGENT}


def test_fetch_content_reports_failures(monkeypatch):
    """Fetch failures become readable tool results."""
    monkeypatch.setattr(PermissionManager, "request_permission", MagicMock(return_value=True))
    monkeypatch.setattr(
        "loop.tools.web.httpx.stream",
        MagicMock(side_effect=OSError("network unavailable")),
    )

    assert problem(fetch_content("https://my-host.local/file.txt"))["detail"] == (
        "network unavailable"
    )


def test_fetch_content_authorizes_and_pins_each_redirect_target(monkeypatch):
    """Each redirect is separately planned, approved, and connected through new pinned DNS."""
    redirected = redirect_response("https://other.example/target")
    content = stream_response(b"moved content")
    stream = MagicMock(side_effect=[redirected, content])
    confirm = MagicMock(return_value=True)

    def resolve(hostname, *_args, **_kwargs):
        """Resolve each approved host to a distinct public address."""
        address = "93.184.216.34" if hostname == "my-host.local" else "93.184.216.35"
        return [(None, None, None, None, (address, 0))]

    monkeypatch.setattr("loop.tools.web.socket.getaddrinfo", resolve)
    monkeypatch.setattr(PermissionManager, "request_permission", confirm)
    monkeypatch.setattr("loop.tools.web.httpx.stream", stream)

    result = json.loads(fetch_content("https://my-host.local/redirect"))

    assert result["content"] == "moved content"
    assert result["source"] == "https://my-host.local/redirect"
    assert [call.args[1] for call in stream.call_args_list] == [
        "https://my-host.local/redirect",
        "https://other.example/target",
    ]
    assert [
        call.kwargs["transport"]._pool._network_backend._addresses  # pylint: disable=protected-access
        for call in stream.call_args_list
    ] == [("93.184.216.34",), ("93.184.216.35",)]
    assert confirm.call_count == 2
    assert "https://my-host.local/redirect" in confirm.call_args_list[0].args[0]
    assert "https://other.example/target" in confirm.call_args_list[1].args[0]
    redirected.__exit__.assert_called_once_with(None, None, None)
    redirected.iter_bytes.assert_not_called()
    assert stream.call_args_list[1].kwargs["headers"] == stream.call_args_list[0].kwargs["headers"]


def test_fetch_content_stops_when_redirect_authorization_is_denied(monkeypatch):
    """A denied redirected URL is reported without connecting to the new destination."""
    redirected = redirect_response("https://other.example/target")
    stream = MagicMock(return_value=redirected)
    confirm = MagicMock(side_effect=[True, False])
    monkeypatch.setattr(PermissionManager, "request_permission", confirm)
    monkeypatch.setattr("loop.tools.web.httpx.stream", stream)

    result = problem(fetch_content("https://my-host.local/redirect"))

    assert result["code"] == "tool.denied"
    assert result["title"] == "Additional operation denied"
    assert stream.call_count == 1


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
    monkeypatch.setattr("loop.tools.web.httpx.stream", stream)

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
    monkeypatch.setattr("loop.tools.web.httpx.stream", stream)

    assert "redirect loop" in fetch_content("https://my-host.local/start")
    assert "redirect limit" in fetch_content("https://my-host.local/chain")
    assert stream.call_count == 7


def test_fetch_content_requires_an_authorized_network_target_for_each_redirect(monkeypatch):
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
        additional_authorizer=lambda arguments: OperationPlan(arguments=arguments),
    )
    monkeypatch.setattr("loop.tools.web.httpx.stream", MagicMock(return_value=response))

    result = web_module.fetch_content(context, "https://my-host.local/start")

    assert "Authorized redirect network target is missing" in result.detail


def test_fetch_content_rejects_unsupported_redirect_schemes(monkeypatch):
    """A redirect to a non-HTTP scheme fails validation before another connection."""
    response = redirect_response("file:///etc/passwd")
    stream = MagicMock(return_value=response)
    monkeypatch.setattr(PermissionManager, "request_permission", MagicMock(return_value=True))
    monkeypatch.setattr("loop.tools.web.httpx.stream", stream)

    result = problem(fetch_content("https://my-host.local/start"))

    assert result["code"] == "network.fetch_failed"
    assert stream.call_count == 1


def test_fetch_content_commands_fail_closed_when_a_redirect_needs_authorization(monkeypatch):
    """Direct command execution retains redirect rejection without a permission checkpoint."""
    response = redirect_response("https://other.example/target")
    stream = MagicMock(return_value=response)
    monkeypatch.setattr("loop.tools.web.httpx.stream", stream)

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
    monkeypatch.setattr("loop.tools.web.httpx.stream", MagicMock(return_value=response))

    assert json.loads(fetch_content("https://my-host.local:8443/file"))["content"] == "content"
    assert "https://my-host.local:8443/file" in confirm.call_args.args[0]


def test_fetch_content_denies_private_addresses_resolved_during_planning(monkeypatch):
    """A hostname resolving to a private address is denied before the request starts."""
    stream = MagicMock()
    monkeypatch.setattr(
        "loop.tools.web.socket.getaddrinfo",
        lambda *_args, **_kwargs: [(None, None, None, None, ("127.0.0.1", 0))],
    )
    monkeypatch.setattr("loop.tools.web.httpx.stream", stream)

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
    monkeypatch, resolver
):
    """Resolution errors stop planning before approval or a request can begin."""
    confirm = MagicMock(return_value=True)
    stream = MagicMock()
    monkeypatch.setattr("loop.tools.web.socket.getaddrinfo", resolver)
    monkeypatch.setattr(PermissionManager, "request_permission", confirm)
    monkeypatch.setattr("loop.tools.web.httpx.stream", stream)

    result = fetch_content("https://service.test/content")

    assert problem(result)["code"] == "tool.planning_failed"
    confirm.assert_not_called()
    stream.assert_not_called()


def test_fetch_content_fails_closed_when_resolution_raises(monkeypatch):
    """A DNS failure stops planning before approval or a request can begin."""

    def unresolved(*_args, **_kwargs):
        """Simulate a resolver unable to locate the requested hostname."""
        raise __import__("socket").gaierror

    monkeypatch.setattr("loop.tools.web.socket.getaddrinfo", unresolved)

    assert problem(fetch_content("https://service.test/content"))["code"] == (
        "tool.planning_failed"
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


def test_pinned_address_backend_delegates_retry_sleep():
    """The connection backend preserves HTTP Core retry timing behavior."""
    backend = web_module.PinnedAddressBackend(("93.184.216.34",))
    backend._backend = MagicMock()  # pylint: disable=protected-access

    backend.sleep(0.1)

    backend._backend.sleep.assert_called_once_with(0.1)  # pylint: disable=protected-access


def test_web_tools_fail_closed_without_an_authorized_network_operation(monkeypatch):
    """Direct execution cannot fetch or reload content without a planned network target."""
    context = ToolContext(ConsoleInteraction(), "fetch_content")
    monkeypatch.setattr("loop.tools.web.cached_path", lambda _handle: None)
    monkeypatch.setattr(
        "loop.tools.web.cached_metadata",
        lambda _handle: {"source": "https://my-host.local", "reloadable": True},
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
    monkeypatch.setattr("loop.tools.web.httpx.stream", MagicMock(return_value=response))

    assert problem(fetch_content("https://my-host.local/file.bin"))["detail"] == (
        "Content at 'https://my-host.local/file.bin' appears to be binary."
    )
    response.raise_for_status.assert_called_once_with()


def test_fetch_content_is_bounded_and_cached_for_continuation(monkeypatch):
    """Large web text returns bounded parts and schema guidance for cursor continuation."""
    content = ("line\n" * 5_000).encode()
    response = stream_response(content)
    monkeypatch.setattr(PermissionManager, "request_permission", MagicMock(return_value=True))
    monkeypatch.setattr("loop.tools.web.httpx.stream", MagicMock(return_value=response))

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
    monkeypatch.setattr("loop.tools.web.httpx.stream", stream)

    assert "not a supported text response" in fetch_content("https://my-host.local/image.png")
    assert "download limit" in fetch_content("https://my-host.local/large.txt")


def test_fetch_content_rejects_invalid_utf8(monkeypatch):
    """Streaming rejects text responses that are not valid UTF-8."""
    response = stream_response(b"\xff")
    monkeypatch.setattr(PermissionManager, "request_permission", MagicMock(return_value=True))
    monkeypatch.setattr("loop.tools.web.httpx.stream", MagicMock(return_value=response))

    assert "utf-8" in fetch_content("https://my-host.local/invalid.txt")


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
    monkeypatch.setattr("loop.tools.web.httpx.stream", stream)
    fetched = json.loads(fetch_content("https://my-host.local/source.txt"))
    lookups = 0

    def expired_then_repopulated(handle):
        """Hide the old artifact until the reload writes the same handle."""
        nonlocal lookups
        lookups += 1
        return None if lookups <= 2 else resolve_cached_path(handle)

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
    monkeypatch.setattr("loop.tools.web.cached_path", lambda _handle: None)
    monkeypatch.setattr(
        "loop.tools.web.cached_metadata",
        lambda _handle: {"source": "https://my-host.local/source.txt", "reloadable": True},
    )
    monkeypatch.setattr("loop.tools.web.httpx.stream", MagicMock(return_value=redirected))

    result = problem(read_cached_content("expired"))

    assert result["code"] == "tool.denied"
    assert result["title"] == "Additional operation denied"


def test_read_cached_content_reports_invalid_cursors_and_selectors(monkeypatch):
    """Cached reads reject malformed cursors and conflicting selectors."""
    monkeypatch.setattr(PermissionManager, "request_permission", MagicMock(return_value=True))
    response = stream_response(b"cached")
    monkeypatch.setattr("loop.tools.web.httpx.stream", MagicMock(return_value=response))
    fetched = json.loads(fetch_content("https://my-host.local/content.txt"))

    malformed = read_cached_content(fetched["handle"], cursor="invalid")
    conflicting = read_cached_content(
        fetched["handle"], cursor=fetched.get("next_cursor", "invalid"), start_line=1
    )
    beyond_end = read_cached_content(
        fetched["handle"], cursor=encode_content_cursor(fetched["handle"], 7)
    )

    assert "Invalid cached content cursor" in malformed
    assert "either cursor or start_line" in conflicting
    assert "beyond the end" in beyond_end


def test_read_cached_content_accepts_optional_null_spellings_and_keeps_real_cursors():
    """Nullable selectors preserve bounded continuation and reject other malformed cursors."""
    handle = store_content("first\nsecond\n", "fixture")
    spelled = json.loads(
        read_cached_content(handle, cursor="None", start_line="None", max_lines="None")
    )
    actual = json.loads(read_cached_content(handle, cursor=None, start_line=None, max_lines=None))
    assert spelled == actual
    cursor = encode_content_cursor(handle, 6)
    continued = json.loads(read_cached_content(handle, cursor=cursor, start_line="None"))
    assert continued["content"] == "second\n"
    assert "Invalid cached content cursor" in read_cached_content(handle, cursor=" None ")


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
    monkeypatch.setattr("loop.tools.web.httpx.stream", stream)

    result = fetch_content("file:///etc/passwd")

    assert "Invalid arguments for tool 'fetch_content'" in result
    confirm.assert_not_called()
    stream.assert_not_called()


def test_fetch_content_rejects_malformed_urls(monkeypatch):
    """Malformed HTTP URLs are rejected before confirmation or network access."""
    confirm = MagicMock(return_value=True)
    stream = MagicMock()
    monkeypatch.setattr(PermissionManager, "request_permission", confirm)
    monkeypatch.setattr("loop.tools.web.httpx.stream", stream)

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
        None, "read_cached_content", permission_manager=PermissionManager(tmp_path)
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
