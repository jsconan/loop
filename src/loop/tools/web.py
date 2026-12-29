"""Provide tools for accessing content on the web."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import os
import shutil
import socket
import ssl
import tempfile
import threading
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future, wait
from contextlib import contextmanager
from pathlib import Path
from time import monotonic
from typing import Annotated, BinaryIO, Literal, TypedDict, cast
from urllib.parse import urlsplit

import httpcore
import httpx
from pydantic import BeforeValidator, ConfigDict, Field, HttpUrl, TypeAdapter
from pydantic.json_schema import SkipJsonSchema

from .. import constants
from ..errors import Problem, ProblemException, log_problem
from ..execution.sandbox.selection import public_network_route
from ..models import (
    Message,
    ModelContextItem,
    ToolDefinition,
    ToolResultPresentation,
    ToolResultPresentationSpec,
)
from ..permissions import Action, FileTarget, NetworkTarget, Operation, OperationPlan, Operations
from ..tooling import (
    Tool,
    ToolContext,
    ToolRuntimeSettings,
    normalize_optional_null,
    retained_search_evidence,
    tool,
)
from ..utils import (
    MAX_STREAM_QUERY_CHARS,
    BoundedTextContent,
    CachedContentMetadata,
    RetainedSearchReference,
    StreamSearchBudget,
    TextSearchCase,
    VirtualPath,
    cached_content_call,
    cached_content_continuation,
    cached_metadata,
    cached_owner_allows,
    cached_path,
    create_binary_file,
    encode_content_cursor,
    fit_tool_text_page,
    open_selected_file,
    open_selected_parent,
    parse_content_cursor,
    read_bounded_text,
    read_bounded_text_stream,
    retained_output_search_call,
    search_text_stream,
    store_text_stream,
)
from .models import CachedContentResult, CachedContentSearchResult, FetchedFileResult
from .skills import skill_activation_tools

_LOGGER = logging.getLogger(__name__)

_HTTP_URL_ADAPTER = TypeAdapter(HttpUrl)
_MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
_ARTIFACT_TRANSFER_SECONDS = 120
_DNS_POLL_SECONDS = 0.1
_DNS_SLOTS = threading.BoundedSemaphore(16)
_CACHED_SEARCH_MATCHES = 20
_GROUP_SEARCH_METADATA_BYTES = 2 * 1024
_ArtifactHandle = Annotated[str, Field(min_length=32, max_length=32, pattern=r"^[0-9a-f]+$")]


class _RetainedOutputPair(TypedDict):
    """Carry the two exact handles of a bound combined search through dispatch and replay."""

    __pydantic_config__ = ConfigDict(extra="forbid")
    stdout: _ArtifactHandle
    stderr: _ArtifactHandle


def _bounded_timeout(timeout: float | None, remaining: float) -> float:
    """Apply an absolute transfer budget without extending the client's own timeout."""
    return remaining if timeout is None else min(timeout, remaining)


class _DeadlineStream(httpcore.NetworkStream):
    """Apply one deadline to each socket operation, including header and TLS reads.

    Args:
        stream (httpcore.NetworkStream): Owned transport stream.
        remaining (Callable[[], float]): Current transfer allowance and cancellation check.
    """

    _stream: httpcore.NetworkStream
    _remaining: Callable[[], float]

    def __init__(self, stream: httpcore.NetworkStream, remaining: Callable[[], float]) -> None:
        self._stream = stream
        self._remaining = remaining

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        """Read a bounded block within the remaining transfer time.

        Args:
            max_bytes (int): Maximum bytes to read.
            timeout (float | None): Client socket timeout, if supplied.

        Returns:
            bytes: Received bytes or an empty block at EOF.
        """
        return self._stream.read(max_bytes, timeout=_bounded_timeout(timeout, self._remaining()))

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        """Write a block within the remaining transfer time.

        Args:
            buffer (bytes): Bytes to send.
            timeout (float | None): Client socket timeout, if supplied.
        """
        self._stream.write(buffer, timeout=_bounded_timeout(timeout, self._remaining()))

    def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> _DeadlineStream:
        """Negotiate TLS and carry the same deadline onto the encrypted stream.

        Args:
            ssl_context (ssl.SSLContext): Configured certificate verification context.
            server_hostname (str | None): TLS hostname and server name indication.
            timeout (float | None): Client handshake timeout, if supplied.

        Returns:
            _DeadlineStream: Encrypted stream sharing the transfer allowance.
        """
        stream = self._stream.start_tls(
            ssl_context,
            server_hostname=server_hostname,
            timeout=_bounded_timeout(timeout, self._remaining()),
        )
        return _DeadlineStream(stream, self._remaining)

    def close(self) -> None:
        """Close the owned stream even after the transfer expires."""
        self._stream.close()

    def get_extra_info(self, info: str) -> object:
        """Expose metadata supplied by the underlying stream.

        Args:
            info (str): Transport metadata key.

        Returns:
            object: The requested value or None when unavailable.
        """
        return self._stream.get_extra_info(info)


class PinnedAddressBackend:
    """Connect HTTP clients only to resolved, authorized addresses.

    Args:
        addresses (tuple[str, ...]): Numeric destinations pinned by the authorized lookup.
        remaining (Callable[[], float] | None): Outstanding transfer time, if bounded.
        public_only (bool): Require a qualified public route before opening the socket.
    """

    _addresses: tuple[str, ...]
    _backend: httpcore.SyncBackend
    _remaining: Callable[[], float] | None
    _public_only: bool

    def __init__(
        self,
        addresses: tuple[str, ...],
        remaining: Callable[[], float] | None = None,
        *,
        public_only: bool = False,
    ) -> None:
        self._addresses = addresses
        self._backend = httpcore.SyncBackend()
        self._remaining = remaining
        self._public_only = public_only

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options=None,
    ) -> httpcore.NetworkStream:
        """Open a TCP stream to one pinned address while preserving HTTP host identity.

        Args:
            host (str): Requested HTTP hostname. The backend connects to a pinned IP address.
            port (int): Destination TCP port.
            timeout (float | None): Connect timeout, capped by the remaining transfer budget.
            local_address (str | None): Local bind address, when supplied by HTTP Core.
            socket_options (Iterable[tuple] | None): Socket options supplied by HTTP Core.

        Returns:
            httpcore.NetworkStream: Pinned connection, with transfer deadline checks if bounded.

        Raises:
            httpcore.ConnectError: No pinned address satisfies current route checks or connects.
            httpcore.ConnectTimeout: The TCP connection exceeds its timeout.
            TimeoutError: The transfer deadline expires before opening the connection.
        """
        del host
        for address in self._addresses:
            if self._public_only:
                if self._remaining is not None:
                    self._remaining()
                if not public_network_route(address):
                    continue
            break
        else:
            raise httpcore.ConnectError("No authorized network addresses are available.")
        if self._remaining is not None:
            timeout = _bounded_timeout(timeout, self._remaining())
        stream = self._backend.connect_tcp(
            host=address,
            port=port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )
        return _DeadlineStream(stream, self._remaining) if self._remaining is not None else stream

    def connect_unix_socket(self, path: str, timeout: float | None = None, socket_options=None):
        """Reject Unix-socket connections because web tools authorize only TCP targets."""
        del path, timeout, socket_options
        raise httpcore.ConnectError("Unix-socket connections are not authorized.")

    def sleep(self, seconds: float) -> None:
        """Delegate retry backoff to HTTP Core's synchronous backend."""
        self._backend.sleep(seconds)


class PinnedAddressTransport(httpx.HTTPTransport):
    """Create a direct HTTP transport bound to an authorized address set.

    Args:
        addresses (tuple[str, ...]): Numeric destinations pinned by the authorized lookup.
        remaining (Callable[[], float] | None): Outstanding transfer time, if bounded.
        public_only (bool): Require a qualified public route for each connection.
    """

    def __init__(
        self,
        addresses: tuple[str, ...],
        remaining: Callable[[], float] | None = None,
        *,
        public_only: bool = False,
    ) -> None:
        self._pool = httpcore.ConnectionPool(
            ssl_context=httpx.create_ssl_context(trust_env=False),
            network_backend=PinnedAddressBackend(addresses, remaining, public_only=public_only),
        )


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


def _resolve_addresses_until(
    hostname: str,
    remaining: Callable[[], float] | None,
) -> tuple[str, ...]:
    """Bound the caller's wait while limiting OS resolver work that can outlive it."""
    if remaining is None:
        return _resolve_addresses(hostname)
    remaining()
    if not _DNS_SLOTS.acquire(blocking=False):
        raise OSError("Too many web destination lookups are still in progress.")
    resolved: Future[tuple[str, ...]] = Future()

    def resolve() -> None:
        """Release the slot only after the actual OS resolver returns."""
        try:
            resolved.set_result(_resolve_addresses(hostname))
        except (OSError, ValueError) as error:
            resolved.set_exception(error)
        finally:
            _DNS_SLOTS.release()

    try:
        threading.Thread(target=resolve, daemon=True).start()
    except BaseException:
        _DNS_SLOTS.release()
        raise
    while not resolved.done():
        wait((resolved,), timeout=min(_DNS_POLL_SECONDS, remaining()))
    remaining()
    return resolved.result()


def _cached_result(
    handle: str,
    source: str,
    content: BoundedTextContent,
    *,
    has_read_receipt: bool = False,
) -> CachedContentResult:
    """Fit the result and continue in the original artifact, even for heavily escaped text."""

    def render(page: BoundedTextContent) -> CachedContentResult:
        page = page.copy()
        next_start_byte = page.pop("next_start_byte", None)
        next_end_byte = page.pop("next_end_byte", None)
        page.pop("next_start_line", None)
        result = CachedContentResult(handle=handle, source=source, **page)
        if next_start_byte is not None:
            result.update(cached_content_continuation(handle, next_start_byte))
        if next_end_byte is not None:
            result.update(cached_content_continuation(handle, next_end_byte, backward=True))
        if tail := page.get("tail"):
            result["tail"] = {
                **tail,
                **cached_content_continuation(handle, tail["start_byte"], backward=True),
            }
        return result

    # The registry rewrites receipt-bearing results as UTF-8. Other results keep
    # the default ASCII-escaped envelope, so fit each page against its actual encoding.
    receipt_bytes = len(json.dumps({"read_versions": {handle: None}})) if has_read_receipt else 0
    return fit_tool_text_page(
        content,
        render,
        ensure_ascii=not has_read_receipt,
        reserved_bytes=receipt_bytes,
    )


def _search_cached_content(
    context: ToolContext,
    stream: BinaryIO,
    handle: str,
    query: str,
    start_byte: int,
    max_lines: int | None,
    allow_nul: bool,
    *,
    output_only: bool,
    budget: StreamSearchBudget | None,
    case: TextSearchCase,
) -> CachedContentSearchResult | Problem:
    """Return bounded matches and an exact search continuation on the same artifact."""
    limit = min(max_lines or _CACHED_SEARCH_MATCHES, _CACHED_SEARCH_MATCHES)
    cancellation = context.cancellation_event
    related_mode = ("ending" if budget is not None else "query") if output_only else None
    try:
        page = search_text_stream(
            stream,
            query,
            start_byte=start_byte,
            max_results=limit,
            case=case,
            allow_nul=allow_nul,
            cancelled=cancellation.is_set if cancellation is not None else None,
            related=related_mode,
            budget=budget,
        )
    except InterruptedError:
        return Problem(
            code="content.search_cancelled",
            title="Cached content search cancelled",
            detail="The search was interrupted.",
            operation=context.tool_name,
        )
    related_matches = page.get("related_matches")
    has_excerpts = bool(page["matches"] or related_matches)
    result = {
        **{key: value for key, value in page.items() if key not in ("matches", "related_matches")},
        "handle": handle,
        "guidance": (
            "Read the exact and related excerpts before choosing another action. If an excerpt "
            "gives the reason, cite it and answer without another call. For an inconclusive "
            "search, fill in query in new_query with a different phrase from the affected step."
        ),
        "new_query": (
            retained_output_search_call(
                handle,
                reference=None if context.user_command else "result",
                default=True,
            )
            if output_only
            else cached_content_call(handle, max_lines=max_lines, case=case)
        ),
    }
    if output_only:
        result["prefer_preview"] = has_excerpts
    if page["truncated"]:
        cursor = encode_content_cursor(handle, page["end_byte"])
        result["next_cursor"] = cursor
        result["next_tool_call"] = cached_content_call(
            handle,
            query=query,
            cursor=cursor,
            max_lines=limit,
            case=case,
        )
    return CachedContentSearchResult(
        **result,
        matches=page["matches"],
        **({"related_matches": related_matches} if related_matches else {}),
    )


def _network_plan(arguments: dict[str, object]) -> OperationPlan:
    """Plan one normalized outbound HTTP request without resolving it."""
    url = str(_HTTP_URL_ADAPTER.validate_python(arguments["url"]))
    parsed = urlsplit(url)
    if parsed.hostname is None:  # pragma: no cover - HttpUrl validates host presence.
        raise ValueError("Network request requires a hostname.")
    hostname = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    origin = f"{parsed.scheme}://{hostname}"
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
                target=NetworkTarget(url=url, origin=origin),
            ),
        ),
    )


def _cached_content_plan(arguments: dict[str, object]) -> OperationPlan:
    """Plan local cached access, a source reload, or one redirected reload hop."""
    if "url" in arguments:
        return _network_plan(arguments)
    handle = _cache_read_handle(
        cast(str | None, arguments.get("handle")),
        cast(str | None, arguments.get("cursor")),
    )
    arguments = {**arguments, "handle": handle}
    metadata = cached_metadata(handle)
    sources = _cached_sources(metadata)
    if cached_path(handle):
        return OperationPlan(arguments=arguments, operations=_cached_source_operations(*sources))
    source = (
        metadata["source"]
        if arguments.get("query") is None and metadata and metadata["reloadable"]
        else None
    )
    if source is None:
        return OperationPlan(arguments=arguments)
    network = _network_plan({"url": source})
    return OperationPlan(arguments=arguments, operations=network.operations)


def _cached_sources(
    metadata: CachedContentMetadata | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Distinguish unknown provenance from known read and listing dependencies."""
    sources = (metadata or {}).get("file_sources", ())
    if sources is None:
        raise ValueError("Cached source authority is unknown; read the original source again.")
    return sources, (metadata or {}).get("listing_sources", ())


def _cached_source_operations(
    reads: tuple[str, ...],
    listings: tuple[str, ...],
    *,
    tool_id: str = "",
) -> Operations:
    """Require both read and original listing authority for retained directory names."""
    return tuple(
        Operation(tool_id=tool_id, action=action, target=FileTarget(path=source))
        for action, paths in (
            (Action.FILESYSTEM_READ, dict.fromkeys((*reads, *listings))),
            (Action.FILESYSTEM_LIST, listings),
        )
        for source in paths
    )


def _require_cached_source_access(context: ToolContext, operations: Operations) -> None:
    """Recheck source authority for the selected dispatch mode."""
    if not operations:
        return
    manager = context.permission_manager
    if manager is None:
        raise ValueError("Cached file permission authority is unavailable.")
    if context.user_command:
        manager.require_policy_ready()
        if (denial := manager.check_boundaries(operations)) is not None:
            raise ProblemException(
                Problem(
                    code="tool.denied",
                    title="Cached file access denied",
                    detail=denial.reason,
                    operation=context.tool_name,
                ),
            )
    else:
        manager.require_authorized_effects(operations)


def _cache_read_handle(handle: str | None, cursor: str | None) -> str:
    """Resolve cursor-only reads before applying the same cached-source authority checks."""
    if handle is not None:
        return handle
    if cursor is None:
        raise ValueError("Provide a cached content handle or continuation cursor.")
    selected, _, _ = parse_content_cursor(cursor)
    return selected


def _file_download_plan(arguments: dict[str, object]) -> OperationPlan:
    """Plan an HTTPS request and a create-only destination before filesystem access."""
    url = urlsplit(str(arguments["url"]))
    if url.scheme != "https" or url.username is not None or url.fragment:
        raise ValueError("File downloads require an HTTPS URL without credentials or fragments.")
    plan = _network_plan(arguments)
    if "path" not in arguments:
        return plan  # Subsequent requests authorize only the redirect target.

    return OperationPlan(
        arguments=plan.arguments,
        operations=(
            *plan.operations,
            Operation(
                tool_id="",
                action=Action.FILESYSTEM_CREATE,
                target=FileTarget(path=str(arguments["path"]), expected_exists=False),
            ),
        ),
    )


@contextmanager
def _open_response(
    context: ToolContext,
    operation: Operation,
    headers: dict[str, str],
    *,
    remaining: Callable[[], float] | None = None,
    review_time_left: Callable[[], float] | None = None,
) -> Generator[tuple[str, httpx.Response, Operations]]:
    """Open a pinned GET response through separately authorized redirect hops."""
    manager = context.permission_manager
    target = operation.target
    if manager is None or not isinstance(target, NetworkTarget):
        raise ValueError("An authorized web request is required.")
    visited = {str(httpx.URL(target.url).copy_with(fragment=None))}
    hops: list[Operation] = []
    while True:
        manager.require_web_destination(operation)
        timeout = _bounded_timeout(30.0, remaining()) if remaining is not None else 30.0
        addresses = target.addresses or _resolve_addresses_until(
            urlsplit(target.url).hostname or "",
            remaining,
        )
        bound = operation.model_copy(
            update={
                "target": target.model_copy(update={"addresses": addresses}),
            },
        )
        public_only = manager.require_web_destination(bound)
        hops.append(bound)
        with (
            httpx.Client(
                transport=PinnedAddressTransport(addresses, remaining, public_only=public_only),
                trust_env=False,
            ) as client,
            client.stream(
                "GET",
                target.url,
                headers=headers,
                follow_redirects=False,
                timeout=timeout,
            ) as response,
        ):
            next_request = response.next_request
            if next_request is not None:
                if len(hops) > constants.MAX_REDIRECTS:
                    raise ValueError("The HTTP request exceeded the redirect limit.")
                redirected_url = str(next_request.url)
            else:
                try:
                    response.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    code = exc.response.status_code
                    raise ValueError(f"The HTTP request returned status {code}.") from None
                display = target.origin if len(hops) > 1 else target.url
                yield display, response, tuple(hops)
                return

        try:
            redirected_url = str(_HTTP_URL_ADAPTER.validate_python(redirected_url))
        except ValueError:
            raise ValueError("The redirect did not provide a valid HTTP(S) URL.") from None
        redirect_identity = str(httpx.URL(redirected_url).copy_with(fragment=None))
        if redirect_identity in visited:
            raise ValueError("The HTTP request entered a redirect loop.")
        if remaining is not None:
            remaining()
        try:
            plan = context.authorize_additional(
                {"url": redirected_url},
                review_time_left=review_time_left,
            )
        finally:
            if remaining is not None:
                remaining()
        if len(plan.operations) != 1:
            raise TypeError("Authorized redirect network target is missing.")
        (operation,) = plan.operations
        target = operation.target
        if not isinstance(target, NetworkTarget):
            raise TypeError("Authorized redirect network target is missing.")
        visited.add(redirect_identity)


def _cache_url(
    context: ToolContext,
    operation: Operation,
    handle: str | None = None,
    user_agent: str = constants.DEFAULT_USER_AGENT,
) -> str:
    """Cache a supported text response and retain its original request identity."""
    with _open_response(context, operation, {"User-Agent": user_agent}) as received:
        display, response, _ = received
        content_type = response.headers.get("content-type", "").lower()
        if content_type and not (
            content_type.startswith("text/")
            or "json" in content_type
            or "xml" in content_type
            or "javascript" in content_type
        ):
            raise ValueError(f"Content at '{display}' is not a supported text response.")
        try:
            handle, _ = store_text_stream(
                response.iter_bytes(),
                operation.resource,
                constants.MAX_FETCH_BYTES,
                handle=handle,
                reloadable=True,
            )
        except ValueError as exc:
            if str(exc) == "Content appears to be binary.":
                raise ValueError(f"Content at '{display}' appears to be binary.") from exc
            if "download limit" in str(exc):
                raise ValueError(str(exc).replace("Content", f"Content at '{display}'", 1)) from exc
            raise
        return handle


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
        if operation is None or not isinstance(target, NetworkTarget) or target.url != url:
            raise TypeError("Authorized network target is missing.")
        handle = _cache_url(context, operation, user_agent=context.settings.user_agent)
        resolved = cached_path(handle)
        if resolved is None:  # pragma: no cover - store and resolve are atomic
            raise RuntimeError("Fetched content could not be cached.")
        path, source = resolved
        return _cached_result(handle, source, read_bounded_text(path, preview=True))
    except ProblemException as exc:
        return exc.problem
    except httpx.HTTPError, httpx.InvalidURL:
        return Problem(
            code="network.fetch_failed",
            title="Could not fetch content",
            detail="The HTTP request failed or the response was interrupted.",
            operation=context.tool_name,
        )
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
    actions={Action.NETWORK_REQUEST, Action.FILESYSTEM_CREATE},
    operation_planner=_file_download_plan,
    result_path_fields=(("result", "path"),),
)
def fetch_file(
    context: ToolContext,
    url: Annotated[HttpUrl, Field(description="Exact HTTPS URL of the file to download.")],
    path: Annotated[
        str,
        VirtualPath.METADATA_KEY,
        Field(description="New file under $TMPDIR. The parent must already exist."),
    ],
    sha256: Annotated[
        str | None,
        Field(
            description="Expected SHA-256 from the trusted manifest or lockfile, as 64 hex digits. "
            "Use JSON null (unquoted) when no checksum is available.",
            pattern=r"^[0-9a-fA-F]{64}$",
        ),
    ] = None,
) -> FetchedFileResult | Problem:
    """Download an HTTPS file into private session scratch for offline use."""
    try:
        network, creation = context.operations
        net, destination = network.target, creation.target
        manager = context.permission_manager
        if (
            not isinstance(net, NetworkTarget)
            or not isinstance(destination, FileTarget)
            or net.url != str(url)
            or destination.path != path
        ):
            raise ValueError("Authorized download request and file destination are required.")
        selected = Path(destination.path)
        if manager is None or not selected.parent.is_relative_to(manager.temporary_directory):
            raise ValueError("Choose a new file beneath the active session's $TMPDIR.")
        with open_selected_parent(selected) as descriptor:
            parent = os.fstat(descriptor)
            try:
                os.stat(selected.name, dir_fd=descriptor, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                raise ValueError("Choose a new download path. The destination already exists.")

        staging_root = manager.artifact_staging_directory(parent.st_dev)
        digest = hashlib.sha256()
        size = 0
        deadline = monotonic() + _ARTIFACT_TRANSFER_SECONDS

        def review_time_left() -> float:
            """Retire the pending redirect prompt on expiry or cancellation."""
            if context.cancellation_event is not None and context.cancellation_event.is_set():
                return 0.0
            return max(0.0, deadline - monotonic())

        def remaining() -> float:
            """Bound every network operation and the final publication to this attempt."""
            seconds = review_time_left()
            if seconds <= 0:
                if context.cancellation_event is not None and context.cancellation_event.is_set():
                    raise ValueError("File download was cancelled.")
                raise TimeoutError("File download exceeded its transfer deadline.")
            return seconds

        def commit(publish: Callable[[], None]) -> None:
            """Recheck permission and the attempt's deadline at the final file creation."""

            def checked_publication() -> None:
                """Reject expiry even if ownership changed while waiting for the policy lock."""
                remaining()
                publish()

            remaining()
            manager.publish_artifact(selected, (creation, *hops), checked_publication)

        headers = {"User-Agent": context.settings.user_agent, "Accept-Encoding": "identity"}
        with tempfile.TemporaryFile() as staging:
            with _open_response(
                context,
                network,
                headers,
                remaining=remaining,
                review_time_left=review_time_left,
            ) as received:
                _, response, hops = received
                if (
                    response.status_code != 200
                    or response.headers.get("content-encoding", "identity").casefold() != "identity"
                ):
                    raise ValueError("File download requires a complete, unencoded response.")
                for chunk in response.iter_raw():
                    remaining()
                    size += len(chunk)
                    if size > _MAX_ARTIFACT_BYTES:
                        raise ValueError("File download exceeded its 64 MiB limit.")
                    digest.update(chunk)
                    staging.write(chunk)
            checksum = digest.hexdigest()
            if sha256 is not None and checksum != sha256.lower():
                raise ValueError("Downloaded file did not match the expected SHA-256.")
            remaining()
            staging.seek(0)
            with create_binary_file(
                selected,
                (parent.st_dev, parent.st_ino),
                staging_root,
                commit=commit,
            ) as output:
                shutil.copyfileobj(staging, output, length=constants.DEFAULT_STREAM_CHUNK_SIZE)
                output.seek(0)
                if hashlib.file_digest(output, "sha256").hexdigest() != checksum:
                    raise ValueError("The provisional file did not match the downloaded bytes.")
                remaining()
        context.record_file_version(selected, f"sha256:{checksum}")
        context.invalidate_instructions(selected)
        return {"path": context.display_path(path), "sha256": checksum, "size_bytes": size}
    except ProblemException as exc:
        return exc.problem
    except (OSError, RuntimeError, ValueError, httpx.HTTPError, httpx.InvalidURL) as exc:
        detail = (
            "The HTTPS request failed or the response was interrupted."
            if isinstance(exc, (httpx.HTTPError, httpx.InvalidURL))
            else str(exc)
        )
        problem = Problem(
            code="network.file_download_failed",
            title="Could not download file",
            detail=detail,
            operation=context.tool_name,
        )
        log_problem(_LOGGER, problem)
        return problem


def _cached_read_definition(
    definition: ToolDefinition,
    _settings: ToolRuntimeSettings,
    _services: tuple[str, ...],
) -> ToolDefinition:
    """Offer cursor continuation and selection by handle as separate call shapes."""
    definition.strict = False
    definition.parameters.pop("required")
    definition.parameters["anyOf"] = [
        {
            "required": ["cursor"],
            "properties": {
                "cursor": {"type": "string"},
                "start_line": {"type": "null"},
                "start_byte": {"type": "null"},
                "end_byte": {"type": "null"},
            },
        },
        {
            "required": ["handle"],
            "properties": {"handle": {"type": "string"}, "cursor": {"type": "null"}},
        },
    ]
    return definition


def _snapshot_read_guidance(
    context: Sequence[ModelContextItem],
    _tools: Sequence[Tool],
) -> str | None:
    """Expose the lookup choice that follows from the visible snapshot manifest."""
    latest = context[-1] if context else None
    if not isinstance(latest, Message) or latest.role != "user":
        return None
    if not any(reference.tail_start_byte is not None for reference in latest.context):
        return None
    return (
        "The current request includes an immutable file snapshot. Answer from its labeled "
        "ranges when they show the requested passage. For a passage omitted from the snapshot "
        "at an unknown position, call read_cached_content with its handle and a distinctive "
        "literal query. Omit the edge cursors so the search starts at byte zero. A live file "
        "tool sees the current workspace version."
    )


@tool(
    actions={Action.NETWORK_REQUEST, Action.FILESYSTEM_READ, Action.FILESYSTEM_LIST},
    operation_planner=_cached_content_plan,
    definition_transform=_cached_read_definition,
    request_guidance=_snapshot_read_guidance,
    description=(
        "Recover needed text outside the shown excerpts of retained output or a file snapshot. "
        "Answer questions about text already shown from those excerpts. To read an adjacent "
        "page, use the edge's cursor as the entire position selection. "
        "For random access, use the handle with one line or byte position. "
        "Use a query to search this artifact when the position is unknown. Use "
        "search_retained_output when a current command result offers that search."
    ),
    result_presentation=ToolResultPresentationSpec(kind=ToolResultPresentation.TEXT),
)
def read_cached_content(
    context: ToolContext,
    handle: Annotated[
        str | None,
        Field(
            description="Opaque handle for cached content or a user-referenced resource. "
            "For a command, use the stream handle in the result or in output_handles. "
            "Use JSON null (unquoted) when continuing with a cursor alone.",
        ),
    ] = None,
    cursor: Annotated[
        str | None,
        Field(
            description="A preview cursor identifies the artifact, position and direction. "
            "Pass the supplied cursor alone to continue that edge with the default page size. "
            "With a query, a backward page cursor identifies the artifact for a search from "
            "byte zero. Use JSON null (unquoted) when selecting by handle.",
        ),
        BeforeValidator(normalize_optional_null),
    ] = None,
    start_line: Annotated[
        int | None,
        Field(
            description="One-based starting line for deliberate random access. "
            "Use JSON null (unquoted) when using a cursor, a byte position, or a search.",
            ge=1,
        ),
        BeforeValidator(normalize_optional_null),
    ] = None,
    max_lines: Annotated[
        int | None,
        Field(
            description="The first reached line or byte limit stops a read. "
            "Use JSON null (unquoted) for no read line ceiling. For search, this limits "
            "matching excerpts, up to 20 by default.",
            ge=1,
        ),
        BeforeValidator(normalize_optional_null),
    ] = None,
    max_bytes: Annotated[
        int,
        Field(
            description="Requested UTF-8 byte limit for a read. Search has its own result budget. "
            "Serialization can shorten a page, "
            "and an initial character may exceed a smaller requested limit.",
            ge=1,
            le=constants.MAX_TOOL_CONTENT_BYTES,
        ),
    ] = constants.MAX_TOOL_CONTENT_BYTES,
    start_byte: Annotated[
        int | None,
        Field(
            description="Zero-based byte offset at a UTF-8 character boundary. "
            "Use this for a direct forward read with cursor, start_line, and end_byte set "
            "to JSON null (unquoted). Set max_bytes or max_lines to limit the read.",
            ge=0,
        ),
        BeforeValidator(normalize_optional_null),
    ] = None,
    end_byte: Annotated[
        int | Literal["end"] | None,
        Field(
            description='Read backward up to this exclusive byte boundary, or use "end" '
            "to read the final page. Use JSON null (unquoted) here for a cursor, forward read "
            "or search.",
        ),
        BeforeValidator(normalize_optional_null),
    ] = None,
    query: Annotated[
        str | None,
        Field(
            description="Search the retained artifact for a literal phrase within a line. "
            "Returns matching excerpts and nearby lines as context. Check whether each hit "
            "explains the outcome. If matches are inconclusive, try another term from the "
            "affected step or status. Search starts at byte zero by default. "
            "Use JSON null (unquoted) for any range continuation. To search from the beginning, "
            "provide handle and query and set the cursor to null.",
            min_length=1,
        ),
    ] = None,
    case: Annotated[
        TextSearchCase,
        Field(
            description='Query case strategy. The default "smart" matches lowercase queries '
            'regardless of source capitalization. Use "sensitive" to match case exactly.',
        ),
    ] = "smart",
) -> CachedContentResult | CachedContentSearchResult | Problem:
    """Read or search a bounded range of retained text."""
    return _access_cached_content(
        context,
        handle=handle,
        cursor=cursor,
        start_line=start_line,
        max_lines=max_lines,
        max_bytes=max_bytes,
        start_byte=start_byte,
        end_byte=end_byte,
        query=query,
        case=case,
    )


_DIAGNOSIS_REPLY = (
    "When the records answer the question, use their linked cause and outcome and give the "
    "recorded exit status if known. Follow any applicable loaded skill. Reply without a lookup "
    "when the requested evidence is already visible."
)
_RETAINED_GUIDANCE = {
    "preview": (
        "For a request to explain the recorded outcome, read the shown tail and middle "
        "excerpts before choosing a tool. Answer directly if a displayed record links the failed "
        "action to a specific cause. If the excerpts only show what failed or give the exit "
        "status, call search_retained_output once with a literal phrase naming the affected "
        "action in the closing record. Give the cause supported by the evidence, its consequence "
        "and the recorded exit status. Activate an applicable unloaded skill before evidence work."
    ),
    "middle_context": (
        "Focus the diagnosis on the action that stopped. Include only records that state "
        "its cause or its outcome. When the supplied passages give both, answer directly. "
        "Search only for a specific missing fact the user needs. " + _DIAGNOSIS_REPLY
    ),
    "closing_line": (
        "For a cause-only question, look up the isolated closing record before diagnosing it. "
        "After any applicable skill activation, send one search_retained_output call with "
        "only query, copied from distinct_closing_line.text. Send this call by itself and wait "
        "for the result before opening any source or taking another action. Answer immediately "
        "only when a displayed record itself states what "
        "prevented the action in distinct_closing_line.text."
    ),
    "closing_context": (
        "Read the two passages in distinct_closing_line together. They are records from "
        "the same stream. A cause-only answer is complete when these passages provide the "
        "condition and its outcome. " + _DIAGNOSIS_REPLY
    ),
    "matches": (
        "Check both the exact matches and related_matches in the latest search result. "
        "Read to the end of a matched record to capture the outcome after the matched phrase. "
        "Keep the original quantities when quoting the condition. " + _DIAGNOSIS_REPLY
    ),
}


def retained_search_guidance(
    context: Sequence[ModelContextItem],
    tools: Sequence[Tool],
) -> str | None:
    """Explain how to use the evidence currently on offer from retained-output search.

    Args:
        context (Sequence[ModelContextItem]): History available to the current request.
        tools (Sequence[Tool]): Registered tools offered for generation.

    Returns:
        str | None: Guidance for the current evidence, or None without an unanswered offer.
    """
    available = retained_search_evidence(context, frozenset(skill_activation_tools(tools)))
    if available is None:
        return None
    phase, streams = available
    guidance = _RETAINED_GUIDANCE[phase]
    if streams and phase == "matches":
        passages = " and ".join(
            f"{stream}.matches and {stream}.related_matches" for stream in streams
        )
        guidance = (
            f"The lookup located the affected records in {passages}. For a diagnosis that "
            f"these records answer, use their linked condition and outcome in the final reply. "
            f"{guidance}"
        )
    elif streams:
        passages = " and ".join(
            f"{stream}.middle_excerpts with {stream}.tail" for stream in streams
        )
        guidance = (
            f"Read {passages} together first. When distinct_closing_line is supplied, "
            f"its text is the closing outcome to compare with the middle excerpt. {guidance}"
        )
    return guidance


def _retained_search_definition(
    definition: ToolDefinition,
    _settings: ToolRuntimeSettings,
    _services: tuple[str, ...],
) -> ToolDefinition:
    """Keep the request-bound artifact selector out of the model's call schema."""
    definition.parameters["properties"].pop("handle")
    definition.parameters["required"] = ["query"]
    definition.instructions = (
        "For a cause-only question, find a single record that states both the condition and "
        "its effect on the action that stopped, or records that explicitly link them. "
        "Two lines mentioning the same step do not establish that one caused the other. "
        "If the cause is visible, answer from that record. If it is absent from the preview, "
        "search for the affected action named in the closing outcome, not the text of a warning "
        "without that link. After the search, check related excerpts as well as exact matches. "
        "State only the linked cause and consequence, with the recorded exit status if known. "
        "Apply already-loaded skills without activating them again."
    )
    return definition


@tool(
    definition_transform=_retained_search_definition,
    request_guidance=retained_search_guidance,
    description=(
        "Search stdout or stderr when the current command result offers search_retained_output. "
        "For a file snapshot, use read_cached_content. Apply any matching skill before searching. "
        "Search once when the record behind an outcome is missing. If distinct_closing_line "
        "supplies the outcome, copy query from its text. A displayed record that already links the "
        "cause to that action answers the question directly."
    ),
    result_presentation=ToolResultPresentationSpec(kind=ToolResultPresentation.TEXT),
)
def search_retained_output(
    context: ToolContext,
    query: Annotated[
        str,
        Field(
            description="Case-sensitive literal phrase. When locating the cause of an outcome "
            "with distinct_closing_line, copy the query from distinct_closing_line.text itself. "
            "Check that every word of the query occurs together in that one field.",
            min_length=1,
        ),
    ],
    handle: Annotated[
        RetainedSearchReference | _ArtifactHandle | SkipJsonSchema[_RetainedOutputPair] | None,
        Field(
            description="Exact 32-character artifact handle for a direct search or an older "
            "artifact. When a recent lookup offers result, that selector keeps the exact "
            "artifacts from that lookup.",
        ),
    ] = None,
) -> dict | Problem:
    """Search offered execution evidence with a single query."""
    if isinstance(handle, dict):
        return _search_retained_pair(context, handle, query)
    if handle is None or handle in ("stdout", "stderr", "result"):
        return Problem(
            code="content.search_target_required",
            title="Retained output search target unavailable",
            detail=(
                "Search needs an execution result with a retained output offer. To search "
                "older or explicitly selected text, use read_cached_content."
            ),
            operation=context.tool_name,
        )
    return _access_cached_content(
        context,
        handle=handle,
        query=query,
        output_only=True,
    )


def _search_retained_pair(
    context: ToolContext,
    handles: _RetainedOutputPair,
    query: str,
) -> dict | Problem:
    """Search both verified streams within the allowance of one tool call."""
    # Each stream can repeat the escaped query in its continuation. Leave room for both
    # continuations, the stream offsets and the result's fixed metadata.
    query_bytes = len(json.dumps(query[:MAX_STREAM_QUERY_CHARS]))
    budget = StreamSearchBudget(
        shares=len(handles),
        result_bytes=min(
            constants.MAX_TOOL_CONTENT_BYTES,
            constants.MAX_TOOL_RESULT_BYTES
            - _GROUP_SEARCH_METADATA_BYTES
            - query_bytes * len(handles),
        ),
    )
    without_excerpts = {}
    with_excerpts = {}
    for stream, handle in handles.items():
        result = _access_cached_content(
            context,
            handle=handle,
            query=query,
            max_lines=_CACHED_SEARCH_MATCHES // budget.shares,
            output_only=True,
            search_budget=budget,
        )
        if isinstance(result, Problem):
            return result
        page = {
            key: value
            for key, value in result.items()
            if key not in ("guidance", "prefer_preview", "new_query")
        }
        group = with_excerpts if result["prefer_preview"] else without_excerpts
        group[stream] = page
    return {
        **without_excerpts,
        **with_excerpts,
        "prefer_preview": bool(with_excerpts),
        "output_search": retained_output_search_call(
            tuple(handles),
        ),
        "guidance": (
            "Exact matches locate the query. Related excerpts are selected by their wording. "
            "Search again only for a necessary fact that the excerpts leave unresolved. "
            "When a returned passage explains the failed action, give its quotation and a "
            "brief explanation limited to the link it records. Supply the recorded exit status "
            "separately when available. That completes a request for the cause alone."
        ),
    }


def _access_cached_content(
    context: ToolContext,
    *,
    handle: str | None,
    cursor: str | None = None,
    start_line: int | None = None,
    max_lines: int | None = None,
    max_bytes: int = constants.MAX_TOOL_CONTENT_BYTES,
    start_byte: int | None = None,
    end_byte: int | Literal["end"] | None = None,
    query: str | None = None,
    case: TextSearchCase = "sensitive",
    output_only: bool = False,
    search_budget: StreamSearchBudget | None = None,
) -> CachedContentResult | CachedContentSearchResult | Problem:
    """Read or search a cache artifact with the source authority it was retained under."""
    try:
        handle = _cache_read_handle(handle, cursor)
        directory = (
            Path(context.permission_manager.temporary_directory)
            if context.permission_manager is not None
            else None
        )
        if not cached_owner_allows(handle, directory):
            return Problem(
                code="content.handle_expired",
                title="Cached content unavailable",
                detail="This handle is unavailable in the current session.",
                operation=context.tool_name,
            )
        if cursor is not None:
            cursor_handle, offset, backward = parse_content_cursor(cursor)
            if cursor_handle != handle:
                raise ValueError("Invalid cached content cursor.")
            # A repeated byte boundary is unambiguous only when both the direction and offset agree.
            if backward and end_byte == offset:
                end_byte = None
            elif not backward and start_byte == offset:
                start_byte = None
        if sum(value is not None for value in (cursor, start_line, start_byte, end_byte)) > 1:
            raise ValueError("Specify only one of cursor, start_line, start_byte and end_byte.")
        preview = all(value is None for value in (cursor, start_line, start_byte, end_byte))
        if cursor is not None:
            if not backward:
                start_byte = offset
            elif query is None:
                end_byte = offset
        if query is not None and (start_line is not None or end_byte is not None):
            raise ValueError("For search, start at byte zero or use start_byte or a search cursor.")
        metadata = cached_metadata(handle, user_command=context.user_command)
        sources = _cached_sources(metadata)
        if output_only and any(sources):
            return Problem(
                code="content.output_required",
                title="Retained output required",
                detail="Use read_cached_content to search an artifact with file sources.",
                operation=context.tool_name,
            )
        resolved = cached_path(handle, user_command=context.user_command)
        reload_url = (
            metadata["source"]
            if query is None and metadata is not None and metadata["reloadable"]
            else None
        )
        if resolved is None and reload_url is None:
            return Problem(
                code="content.handle_expired",
                title="Cached content unavailable",
                detail=(
                    "Unknown or expired content handle. Check it against the exact handle "
                    "or cursor supplied in the original result."
                ),
                operation=context.tool_name,
            )
        operations = _cached_source_operations(*sources, tool_id=context.tool_name)
        approved_sources = tuple(
            operation
            for operation in context.operations
            if isinstance(operation.target, FileTarget)
        )
        if not context.user_command and operations != approved_sources:
            return Problem(
                code="tool.denied",
                title="Cached file access denied",
                detail="Cached source authority changed after approval.",
                operation=context.tool_name,
            )
        _require_cached_source_access(context, operations)
        if resolved is None:
            operation = context.operations[0] if context.operations else None
            target = operation.target if operation is not None else None
            if (
                operation is None
                or not isinstance(target, NetworkTarget)
                or target.url != str(_HTTP_URL_ADAPTER.validate_python(reload_url))
            ):
                raise TypeError("Authorized network target is missing.")
            _cache_url(
                context,
                operation,
                handle,
                context.settings.user_agent,
            )
            resolved = cached_path(handle)
            if resolved is None:  # pragma: no cover - cache writes and lookup are atomic
                raise RuntimeError("Reloaded content could not be cached.")
        path, source = resolved
        if start_byte is not None and start_byte > path.stat().st_size:
            raise ValueError("Cached content cursor is beyond the end of the content.")
        selected = path.lstat()
        descriptor = open_selected_file(path.parent, path, (selected.st_dev, selected.st_ino))
        allow_nul = bool(metadata and metadata.get("allow_nul", False))
        with os.fdopen(descriptor, "rb") as stream:
            if query is None:
                page = read_bounded_text_stream(
                    stream,
                    start_byte=start_byte,
                    start_line=None if start_byte is not None else start_line,
                    end_byte=end_byte,
                    preview=preview and max_bytes == constants.MAX_TOOL_CONTENT_BYTES,
                    max_lines=max_lines,
                    max_bytes=max_bytes,
                    allow_nul=allow_nul,
                )
                result = _cached_result(handle, source, page, has_read_receipt=True)
            else:
                result = _search_cached_content(
                    context,
                    stream,
                    handle,
                    query,
                    start_byte or 0,
                    max_lines,
                    allow_nul,
                    output_only=output_only,
                    budget=search_budget,
                    case=case,
                )
        current_metadata = cached_metadata(handle, user_command=context.user_command)
        if _cached_sources(current_metadata) != sources:
            raise PermissionError("Cached source authority changed while reading.")
        _require_cached_source_access(context, operations)
        current_directory = (
            Path(context.permission_manager.temporary_directory)
            if context.permission_manager is not None
            else None
        )
        if not cached_owner_allows(handle, current_directory):
            return Problem(
                code="content.handle_expired",
                title="Cached content unavailable",
                detail="This handle is unavailable in the current session.",
                operation=context.tool_name,
            )
        if query is None:
            context.record_cached_read(handle)
        return result
    except ProblemException as exc:
        return exc.problem
    except httpx.HTTPError, httpx.InvalidURL:
        return Problem(
            code="content.read_failed",
            title="Could not read cached content",
            detail="The HTTP request failed or the response was interrupted.",
            operation=context.tool_name,
        )
    except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
        problem = Problem.from_exception(
            exc,
            code="content.read_failed",
            title="Could not read cached content",
            operation=context.tool_name,
        )
        log_problem(_LOGGER, problem, exc)
        return problem
