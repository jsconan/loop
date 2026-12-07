"""Provide tools for accessing content on the web."""

from __future__ import annotations

import hashlib
import ipaddress
import logging
import os
import shutil
import socket
import ssl
import tempfile
import threading
from collections.abc import Callable, Generator
from concurrent.futures import Future, wait
from contextlib import contextmanager
from pathlib import Path
from time import monotonic
from typing import Annotated, cast
from urllib.parse import urlsplit

import httpcore
import httpx
from pydantic import BeforeValidator, Field, HttpUrl, TypeAdapter

from .. import constants
from ..errors import Problem, ProblemException, log_problem
from ..execution.sandbox.selection import public_network_route
from ..models import ToolResultPresentation, ToolResultPresentationSpec
from ..permissions import Action, FileTarget, NetworkTarget, Operation, OperationPlan, Operations
from ..tooling import ToolContext, normalize_optional_null, tool
from ..utils import (
    BoundedTextContent,
    VirtualPath,
    cached_content_continuation,
    cached_metadata,
    cached_path,
    create_binary_file,
    decode_content_cursor,
    open_selected_file,
    open_selected_parent,
    parse_content_cursor,
    read_bounded_text,
    read_bounded_text_stream,
    store_text_stream,
)
from .models import CachedContentResult, FetchedFileResult

_LOGGER = logging.getLogger(__name__)

_HTTP_URL_ADAPTER = TypeAdapter(HttpUrl)
_MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
_ARTIFACT_TRANSFER_SECONDS = 120
_DNS_POLL_SECONDS = 0.1
_DNS_SLOTS = threading.BoundedSemaphore(16)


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
) -> CachedContentResult:
    """Add cached-content identity and an opaque continuation cursor."""
    next_start_byte = content.pop("next_start_byte", None)
    content.pop("next_start_line", None)
    result = CachedContentResult(handle=handle, source=source, **content)
    if next_start_byte is not None:
        result.update(cached_content_continuation(handle, next_start_byte))
    return result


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
    if metadata is not None and metadata.get("file_sources", ()) is None:
        raise ValueError("Cached source authority is unknown; read the original source again.")
    file_operations = tuple(
        Operation(tool_id="", action=Action.FILESYSTEM_READ, target=FileTarget(path=path))
        for path in (metadata or {}).get("file_sources", ())
    )
    if cached_path(handle):
        return OperationPlan(arguments=arguments, operations=file_operations)
    source = metadata["source"] if metadata and metadata["reloadable"] else None
    if source is None:
        return OperationPlan(arguments=arguments)
    network = _network_plan({"url": source})
    return OperationPlan(arguments=arguments, operations=network.operations)


def _cache_read_handle(handle: str | None, cursor: str | None) -> str:
    """Resolve cursor-only reads before applying the same cached-source authority checks."""
    if handle is not None:
        return handle
    if cursor is None:
        raise ValueError("Provide a cached content handle or continuation cursor.")
    selected, _ = parse_content_cursor(cursor)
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
) -> Generator[tuple[str, httpx.Response, Operations], None, None]:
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
            urlsplit(target.url).hostname or "", remaining
        )
        bound = operation.model_copy(
            update={
                "target": target.model_copy(update={"addresses": addresses}),
            }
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
                {"url": redirected_url}, review_time_left=review_time_left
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
        return _cached_result(handle, source, read_bounded_text(path))
    except ProblemException as exc:
        return exc.problem
    except (httpx.HTTPError, httpx.InvalidURL):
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
            description="Expected SHA-256 from the project's trusted manifest or lockfile. "
            "Use JSON null (unquoted) when no checksum is available.",
            pattern=r"^[0-9a-fA-F]{64}$",
        ),
        BeforeValidator(normalize_optional_null),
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


@tool(
    actions={Action.NETWORK_REQUEST, Action.FILESYSTEM_READ},
    operation_planner=_cached_content_plan,
    result_presentation=ToolResultPresentationSpec(kind=ToolResultPresentation.TEXT),
)
def read_cached_content(
    context: ToolContext,
    handle: Annotated[
        str | None,
        Field(
            description="Opaque handle for cached content or a user-referenced resource. "
            "Use JSON null (unquoted) when continuing with a cursor alone."
        ),
    ] = None,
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
        handle = _cache_read_handle(handle, cursor)
        metadata = cached_metadata(handle, user_command=context.user_command)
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
        resolved = cached_path(handle, user_command=context.user_command)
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
            if (
                operation is None
                or not isinstance(target, NetworkTarget)
                or target.url != str(_HTTP_URL_ADAPTER.validate_python(metadata["source"]))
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
    except (httpx.HTTPError, httpx.InvalidURL):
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
            operation="read_cached_content",
        )
        log_problem(_LOGGER, problem, exc)
        return problem
