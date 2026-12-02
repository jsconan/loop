"""Provide tools for accessing content on the web."""

import ipaddress
import logging
import os
import socket
from typing import Annotated
from urllib.parse import urlsplit

import httpcore
import httpx
from pydantic import BeforeValidator, Field, HttpUrl, TypeAdapter

from .. import constants
from ..errors import Problem, ProblemException, log_problem
from ..models import ToolResultPresentation, ToolResultPresentationSpec
from ..permissions import Action, FileTarget, NetworkTarget, Operation, OperationPlan
from ..tooling import ToolContext, normalize_optional_null, tool
from ..utils import (
    BoundedTextContent,
    cached_content_continuation,
    cached_metadata,
    cached_path,
    decode_content_cursor,
    open_selected_file,
    read_bounded_text,
    read_bounded_text_stream,
    store_text_stream,
)
from .models import CachedContentResult

_LOGGER = logging.getLogger(__name__)

_HTTP_URL_ADAPTER = TypeAdapter(HttpUrl)


class PinnedAddressBackend:
    """Connect HTTP clients only to the addresses resolved during authorization planning."""

    _addresses: tuple[str, ...]
    _backend: httpcore.SyncBackend

    def __init__(self, addresses: tuple[str, ...]) -> None:
        self._addresses = addresses
        self._backend = httpcore.SyncBackend()

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options=None,
    ):
        """Open a TCP stream to one pinned address while preserving HTTP host identity."""
        del host
        if not self._addresses:
            raise httpcore.ConnectError("No authorized network addresses are available.")
        return self._backend.connect_tcp(
            host=self._addresses[0],
            port=port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )

    def connect_unix_socket(self, path: str, timeout: float | None = None, socket_options=None):
        """Reject Unix-socket connections because web tools authorize only TCP targets."""
        del path, timeout, socket_options
        raise httpcore.ConnectError("Unix-socket connections are not authorized.")

    def sleep(self, seconds: float) -> None:
        """Delegate retry backoff to HTTP Core's synchronous backend."""
        self._backend.sleep(seconds)


class PinnedAddressTransport(httpx.HTTPTransport):
    """Create a direct HTTP transport bound to an authorized address set."""

    def __init__(self, addresses: tuple[str, ...]) -> None:
        super().__init__(trust_env=False)
        self._pool = httpcore.ConnectionPool(network_backend=PinnedAddressBackend(addresses))


def _resolve_addresses(hostname: str) -> tuple[str, ...]:
    """Resolve a hostname once and return the unique numeric addresses for an approved request."""
    try:
        resolved = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve network host '{hostname}'.") from exc
    addresses = tuple(dict.fromkeys(item[4][0] for item in resolved))
    if not addresses:
        raise ValueError(f"Could not resolve network host '{hostname}'.")
    try:
        return tuple(str(ipaddress.ip_address(address)) for address in addresses)
    except ValueError as exc:
        raise ValueError(f"Could not resolve network host '{hostname}'.") from exc


def _cached_result(
    handle: str,
    source: str,
    content: BoundedTextContent,
) -> CachedContentResult:
    """Add cached-content identity and an opaque continuation cursor."""
    next_start_byte = content.pop("next_start_byte", None)
    content.pop("next_start_line", None)
    result = CachedContentResult(handle=handle, source=source, **content)
    if next_start_byte is not None:
        result.update(cached_content_continuation(handle, next_start_byte))
    return result


def _network_plan(arguments: dict[str, object]) -> OperationPlan:
    """Plan one normalized outbound HTTP request."""
    url = str(_HTTP_URL_ADAPTER.validate_python(arguments["url"]))
    parsed = urlsplit(url)
    if parsed.hostname is None:  # pragma: no cover - HttpUrl validates host presence.
        raise ValueError("Network request requires a hostname.")
    origin = f"{parsed.scheme}://{parsed.hostname}"
    if parsed.port is not None:
        origin += f":{parsed.port}"
    normalized = dict(arguments)
    normalized["url"] = url
    return OperationPlan(
        arguments=normalized,
        operations=(
            Operation(
                tool_id="",
                action=Action.NETWORK_REQUEST,
                target=NetworkTarget(
                    url=url,
                    origin=origin,
                    addresses=_resolve_addresses(parsed.hostname),
                ),
            ),
        ),
    )


def _cached_content_plan(arguments: dict[str, object]) -> OperationPlan:
    """Plan local cached access, a source reload, or one redirected reload hop."""
    if "url" in arguments:
        return _network_plan(arguments)
    metadata = cached_metadata(str(arguments["handle"]))
    if metadata is not None and metadata.get("file_sources", ()) is None:
        raise ValueError("Cached source authority is unknown; read the original source again.")
    file_operations = tuple(
        Operation(tool_id="", action=Action.FILESYSTEM_READ, target=FileTarget(path=path))
        for path in (metadata or {}).get("file_sources", ())
    )
    if cached_path(str(arguments["handle"])):
        return OperationPlan(arguments=arguments, operations=file_operations)
    source = metadata["source"] if metadata and metadata["reloadable"] else None
    if source is None:
        return OperationPlan(arguments=arguments)
    network = _network_plan({"url": source})
    return OperationPlan(arguments=arguments, operations=network.operations)


def _cache_url(
    context: ToolContext,
    url: str,
    addresses: tuple[str, ...],
    handle: str | None = None,
    user_agent: str = constants.DEFAULT_USER_AGENT,
) -> str:
    """Stream one validated web source through separately authorized redirect hops."""
    source = url
    current_url = url
    current_addresses = addresses
    visited = {str(httpx.URL(url).copy_with(fragment=None))}
    redirects = 0
    while True:
        with httpx.stream(
            "GET",
            current_url,
            headers={"User-Agent": user_agent},
            follow_redirects=False,
            timeout=30.0,
            transport=PinnedAddressTransport(current_addresses),
        ) as response:
            next_request = response.next_request
            if next_request is not None:
                if redirects >= constants.MAX_REDIRECTS:
                    raise ValueError(f"Content at '{source}' exceeded the redirect limit.")
                redirected_url = str(next_request.url)
            else:
                response.raise_for_status()
                content_type = response.headers.get("content-type", "").lower()
                if content_type and not (
                    content_type.startswith("text/")
                    or "json" in content_type
                    or "xml" in content_type
                    or "javascript" in content_type
                ):
                    raise ValueError(
                        f"Content at '{current_url}' is not a supported text response."
                    )
                try:
                    handle, _ = store_text_stream(
                        response.iter_bytes(),
                        source,
                        constants.MAX_FETCH_BYTES,
                        handle=handle,
                        reloadable=True,
                    )
                except ValueError as exc:
                    if str(exc) == "Content appears to be binary.":
                        raise ValueError(
                            f"Content at '{current_url}' appears to be binary."
                        ) from exc
                    if "download limit" in str(exc):
                        raise ValueError(
                            str(exc).replace("Content", f"Content at '{current_url}'", 1)
                        ) from exc
                    raise
                return handle

        redirected_url = str(_HTTP_URL_ADAPTER.validate_python(redirected_url))
        redirect_identity = str(httpx.URL(redirected_url).copy_with(fragment=None))
        if redirect_identity in visited:
            raise ValueError(f"Content at '{source}' entered a redirect loop.")
        plan = context.authorize_additional({"url": redirected_url})
        operation = plan.operations[0] if len(plan.operations) == 1 else None
        target = operation.target if operation is not None else None
        if not isinstance(target, NetworkTarget):
            raise TypeError("Authorized redirect network target is missing.")
        visited.add(redirect_identity)
        redirects += 1
        current_url = str(plan.arguments["url"])
        current_addresses = target.addresses


@tool(
    actions={Action.NETWORK_REQUEST},
    operation_planner=_network_plan,
    result_presentation=ToolResultPresentationSpec(kind=ToolResultPresentation.TEXT),
)
def fetch_content(
    context: ToolContext,
    url: Annotated[
        HttpUrl,
        Field(description="HTTP(S) URL of the content to fetch."),
    ],
) -> CachedContentResult | Problem:
    """Fetch text into a bounded cache and return its first resumable portion."""
    url = str(url)
    try:
        operation = context.operations[0] if context.operations else None
        target = operation.target if operation is not None else None
        if not isinstance(target, NetworkTarget):
            raise TypeError("Authorized network target is missing.")
        handle = _cache_url(context, url, target.addresses, user_agent=context.settings.user_agent)
        resolved = cached_path(handle)
        if resolved is None:  # pragma: no cover - store and resolve are atomic
            raise RuntimeError("Fetched content could not be cached.")
        path, source = resolved
        return _cached_result(handle, source, read_bounded_text(path))
    except ProblemException as exc:
        return exc.problem
    except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
        problem = Problem.from_exception(
            exc,
            code="network.fetch_failed",
            title="Could not fetch content",
            operation="fetch_content",
        )
        log_problem(_LOGGER, problem, exc)
        return problem


@tool(
    actions={Action.NETWORK_REQUEST, Action.FILESYSTEM_READ},
    operation_planner=_cached_content_plan,
    result_presentation=ToolResultPresentationSpec(kind=ToolResultPresentation.TEXT),
)
def read_cached_content(
    context: ToolContext,
    handle: Annotated[
        str,
        Field(description="Opaque handle for cached content or a user-referenced resource."),
    ],
    cursor: Annotated[
        str | None,
        Field(
            description="Opaque continuation cursor returned by a previous content result; "
            "use JSON null (unquoted) for line-based reads and set start_line to JSON null "
            "when using a cursor."
        ),
        BeforeValidator(normalize_optional_null),
    ] = None,
    start_line: Annotated[
        int | None,
        Field(
            description="One-based starting line for deliberate random access. "
            "Use JSON null (unquoted) when using a cursor.",
            ge=1,
        ),
        BeforeValidator(normalize_optional_null),
    ] = None,
    max_lines: Annotated[
        int | None,
        Field(
            description="Line ceiling; the first reached line or byte limit wins. "
            "Use JSON null (unquoted) for no line ceiling.",
            ge=1,
        ),
        BeforeValidator(normalize_optional_null),
    ] = None,
    max_bytes: Annotated[
        int,
        Field(
            description="Requested UTF-8 byte limit; an initial character may adjust it.",
            ge=1,
            le=constants.MAX_TOOL_CONTENT_BYTES,
        ),
    ] = constants.MAX_TOOL_CONTENT_BYTES,
) -> CachedContentResult | Problem:
    """Read a bounded, resumable portion of cached or explicitly referenced text."""
    try:
        metadata = cached_metadata(handle)
        if metadata and metadata.get("file_sources"):
            operations = tuple(
                Operation(
                    tool_id=context.tool_name,
                    action=Action.FILESYSTEM_READ,
                    target=FileTarget(path=source),
                )
                for source in metadata["file_sources"]
            )
            if context.permission_manager is None:
                raise ValueError("Cached file permission authority is unavailable.")
            context.permission_manager.require_policy_ready()
            denial = context.permission_manager.check_boundaries(operations)
            if denial is not None:
                return Problem(
                    code="tool.denied",
                    title="Cached file access denied",
                    detail=denial.reason,
                    operation=context.tool_name,
                )
        resolved = cached_path(handle)
        if resolved is None:
            if metadata is None or not metadata["reloadable"]:
                return Problem(
                    code="content.handle_expired",
                    title="Cached content unavailable",
                    detail="Unknown or expired content handle.",
                    operation="read_cached_content",
                )
            operation = context.operations[0] if context.operations else None
            target = operation.target if operation is not None else None
            if not isinstance(target, NetworkTarget):
                raise TypeError("Authorized network target is missing.")
            _cache_url(
                context,
                metadata["source"],
                target.addresses,
                handle,
                context.settings.user_agent,
            )
            resolved = cached_path(handle)
            if resolved is None:  # pragma: no cover - cache writes and lookup are atomic
                raise RuntimeError("Reloaded content could not be cached.")
        path, source = resolved
        if cursor is not None and start_line is not None:
            raise ValueError("Specify either cursor or start_line, not both.")
        start_byte = decode_content_cursor(cursor, handle) if cursor is not None else None
        if start_byte is not None and start_byte > path.stat().st_size:
            raise ValueError("Cached content cursor is beyond the end of the content.")
        selected = path.lstat()
        descriptor = open_selected_file(path.parent, path, (selected.st_dev, selected.st_ino))
        with os.fdopen(descriptor, "rb") as stream:
            bounded = read_bounded_text_stream(
                stream,
                start_byte=start_byte,
                start_line=None if start_byte is not None else start_line,
                max_lines=max_lines,
                max_bytes=max_bytes,
                allow_nul=bool(metadata and metadata.get("allow_nul", False)),
            )
        if metadata and metadata.get("file_sources"):
            context.permission_manager.require_policy_ready()
            denial = context.permission_manager.check_boundaries(operations)
            if denial is not None:
                return Problem(
                    code="tool.denied",
                    title="Cached file access denied",
                    detail=denial.reason,
                    operation=context.tool_name,
                )
        result = _cached_result(handle, source, bounded)
        context.record_cached_read(handle)
        return result
    except ProblemException as exc:
        return exc.problem
    except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
        problem = Problem.from_exception(
            exc,
            code="content.read_failed",
            title="Could not read cached content",
            operation="read_cached_content",
        )
        log_problem(_LOGGER, problem, exc)
        return problem
