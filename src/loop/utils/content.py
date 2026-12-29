"""Bound textual tool content and retain oversized artifacts outside model context."""

import base64
import binascii
import json
import os
import re
from atexit import register
from codecs import getincrementaldecoder
from collections import defaultdict
from collections.abc import Callable, Iterable
from functools import partial
from hashlib import file_digest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from typing import BinaryIO, Literal
from uuid import UUID, uuid4

from .. import constants
from .hashing import sha256_digest
from .json import load_unique_json
from .markdown import markdown_section_bounds
from .models import (
    BoundedTextContent,
    CachedContentMetadata,
    RetainedSearchReference,
    TextContentRange,
    TextSearchCase,
)

_CACHE: TemporaryDirectory[str] | None = None
_SOURCES: dict[str, str] = {}
_METADATA: dict[str, CachedContentMetadata] = {}
# Stream creation binds visibility independently of metadata restored from a session.
_USER_ONLY_HANDLES: set[str] = set()
_OWNERS: dict[str, str] = {}
_LOCK = RLock()
_SCAN_CHUNK_BYTES = 8 * 1024
_TEXT_PREVIEW_BYTES = constants.MAX_TOOL_CONTENT_BYTES // 2
_TEXT_TAIL_BYTES = 2 * 1024
_COMMAND_STREAM_PREVIEW_BYTES = _TEXT_PREVIEW_BYTES // 2
_MIDDLE_EXCERPT_BYTES = 2 * 1024
_MIDDLE_EDGE_BYTES = 272
_MIDDLE_SAMPLE_EDGE_BYTES = 16 * 1024
_MIDDLE_SCAN_BYTES = 8 * 1024 * 1024
_MIDDLE_SCAN_LINES = 128 * 1024
_MIN_LINE_TEMPLATE_EXAMPLES = 3
_MIN_FIXED_LINE_FIELDS = 2
_MIN_VARIABLE_FIELD_BYTES = 8
_FIELD_RUN = re.compile(rb"[A-Za-z0-9]+")

type _LineFields = tuple[bytes, ...]
type _LineShape = tuple[tuple[bytes | None, ...], _LineFields]
type _VariableField = tuple[int, bytes, bytes]
type _LineTemplate = tuple[tuple[tuple[int, bytes], ...], tuple[_VariableField, ...]]


def _cache_path(handle: str) -> Path:
    """Allocate the process-local cache when the first retained artifact needs it."""
    global _CACHE
    with _LOCK:
        if _CACHE is None:
            _CACHE = TemporaryDirectory(prefix=constants.TEMPORARY_CONTENT_DIRECTORY_PREFIX)
            register(_CACHE.cleanup)
        return Path(_CACHE.name, handle)


def get_binary(content: str | bytes) -> bytes:
    """Get the binary representation of the content.

    Args:
        content (str | bytes): The content to convert.

    Returns:
        bytes: The binary representation of the content.
    """
    if isinstance(content, str):
        return content.encode("utf-8")
    return content


def base64_encode(content: str | bytes) -> str:
    """Encode content as a base64 string.

    Args:
        content (str | bytes): The content to encode.

    Returns:
        str: Base64-encoded representation of the content.
    """
    content = get_binary(content)
    return base64.b64encode(content).decode("ascii")


def base64_decode(encoded: str, binary: bool = False) -> str | bytes:
    """Decode a base64 string back into bytes.

    Args:
        encoded (str): Base64-encoded content.
        binary (bool): If True, return raw bytes; otherwise, decode as UTF-8.

    Returns:
        str | bytes: The original content, either as UTF-8 decoded string or raw bytes.
    """
    decoded = base64.b64decode(encoded, validate=True)
    return decoded if binary else decoded.decode("utf-8")


def data_url(content: str | bytes, media_type: str) -> str:
    """Encode content as a MIME-qualified data URL.

    Args:
        content (str | bytes): The content to encode.
        media_type (str): The MIME type of the content.

    Returns:
        str: A data URL representing the encoded content.
    """
    encoded = base64_encode(content)
    return f"data:{media_type};base64,{encoded}"


def encode_content_cursor(handle: str, offset: int, *, backward: bool = False) -> str:
    """Encode an opaque continuation cursor for cached content.

    Args:
        handle (str): Canonical handle identifying the cached content.
        offset (int): Non-negative byte boundary at which reading should resume.
        backward (bool): Read the preceding bytes instead of the following bytes.

    Returns:
        str: URL-safe opaque continuation cursor bound to ``handle``.

    Raises:
        ValueError: If the handle or byte offset is invalid.
    """
    validate_content_handle(handle)
    if offset < 0:
        raise ValueError("Content cursor byte offset must be non-negative.")
    payload = json.dumps([2 if backward else 1, handle, offset], separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(payload).decode().rstrip("=")


def decode_content_cursor(cursor: str, handle: str) -> int:
    """Decode a cached-content cursor and return its byte offset.

    Args:
        cursor (str): Opaque cursor previously returned for cached content.
        handle (str): Canonical handle of the content being read.

    Returns:
        int: Non-negative byte offset at which reading should resume.

    Raises:
        ValueError: If the cursor is malformed, unsupported, or belongs to another handle.
    """
    cursor_handle, start_byte, backward = parse_content_cursor(cursor)
    if cursor_handle != handle or backward:
        raise ValueError("Invalid cached content cursor.")
    return start_byte


def parse_content_cursor(cursor: str) -> tuple[str, int, bool]:
    """Recover the opaque cached-content capability and byte offset from a cursor.

    Args:
        cursor (str): Opaque cursor previously returned for cached content.

    Returns:
        tuple[str, int, bool]: Handle, nonnegative byte boundary, and whether to read backward.

    Raises:
        ValueError: The cursor is malformed or unsupported.
    """
    try:
        padding = "=" * (-len(cursor) % 4)
        payload = base64.b64decode(cursor + padding, altchars=b"-_", validate=True)
        value = json.loads(payload)
        version, cursor_handle, start_byte = value
        if (
            not isinstance(version, int)
            or isinstance(version, bool)
            or version not in (1, 2)
            or not isinstance(cursor_handle, str)
            or not isinstance(start_byte, int)
            or isinstance(start_byte, bool)
            or start_byte < 0
        ):
            raise ValueError
        validate_content_handle(cursor_handle)
    except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError("Invalid cached content cursor.") from exc
    return cursor_handle, start_byte, version == 2


def cached_content_call(
    handle: str,
    *,
    cursor: str | None = None,
    query: str | None = None,
    max_lines: int | None = None,
    case: TextSearchCase = "smart",
) -> dict:
    """Build the arguments needed for a cached read or search.

    Args:
        handle (str): Opaque handle for the cached content.
        cursor (str | None): Resume the selected operation, or start at byte zero.
        query (str | None): Literal search term. None selects a read until a term is supplied.
        max_lines (int | None): Optional ceiling on lines or search matches.
        case (TextSearchCase): Case strategy to preserve for a search.

    Returns:
        dict: Registered tool name and arguments.
    """
    arguments: dict[str, str | int] = {"handle": handle} if cursor is None else {"cursor": cursor}
    if query is not None:
        arguments["query"] = query
    if max_lines is not None:
        arguments["max_lines"] = max_lines
    if case != "smart":
        arguments["case"] = case
    return {"name": "read_cached_content", "arguments": arguments}


def retained_output_search_call(
    target: str | tuple[RetainedSearchReference, ...],
    *,
    query: str | None = None,
    reference: RetainedSearchReference | None = None,
    default: bool = False,
) -> dict:
    """Address a search of retained output without passing any range-read arguments.

    Args:
        target (str | tuple[RetainedSearchReference, ...]): Opaque handle for one artifact or
            names of the streams in a combined search offer.
        query (str | None): Literal search term. None leaves the term for the caller to choose.
        reference (RetainedSearchReference | None): Short selector for the latest result in a
            model request. None uses the exact single handle or an implicit stream group.
        default (bool): Omit the selector when this is the result's sole search offer.

    Returns:
        dict: Registered search tool name and arguments.
    """
    if isinstance(target, tuple):
        return {
            "name": "search_retained_output",
            "arguments": {"query": query, **({"handle": reference} if reference else {})},
            "streams": list(target),
        }
    return {
        "name": "search_retained_output",
        "arguments": (
            {"query": query}
            if reference is not None and default
            else {"handle": reference or target, "query": query}
        ),
    }


def cached_content_continuation(handle: str, offset: int, *, backward: bool = False) -> dict:
    """Build a cache cursor and its complete next tool call at the same byte offset.

    Args:
        handle (str): Opaque handle for the cached content.
        offset (int): Boundary between the preview and the next page.
        backward (bool): Read the preceding bytes instead of the following bytes.

    Returns:
        dict: Content handle, opaque cursor, and ready-to-use tool arguments.
    """
    cursor = encode_content_cursor(handle, offset, backward=backward)
    return {
        "handle": handle,
        "next_cursor": cursor,
        "next_tool_call": cached_content_call(handle, cursor=cursor),
    }


def _cached_tail(handle: str, tail: TextContentRange, after: int) -> dict:
    """Add an inward cursor when the suffix leaves a gap after the prefix."""
    start = tail["start_byte"]
    return {
        **tail,
        **(cached_content_continuation(handle, start, backward=True) if start > after else {}),
    }


def add_text_read_continuations(page: dict, tool_name: str, arguments: dict) -> None:
    """Attach replayable calls at the inward edges of a bounded file or resource read.

    Args:
        page (dict): Result page to decorate, including the selected section if present.
        tool_name (str): Tool responsible for reopening the original source.
        arguments (dict): Stable arguments identifying the source and page limits.
    """
    if "section" in page:
        arguments = {**arguments, "section": page["section"]}
    if page["truncated"]:
        next_line = page.get("next_start_line")
        position = {"start_line": next_line}
        if "next_end_byte" in page:
            position["end_byte"] = page["next_end_byte"]
        else:
            position["start_byte"] = page["next_start_byte"] if next_line is None else None
        page["next_tool_call"] = {"name": tool_name, "arguments": {**arguments, **position}}
    if tail := page.get("tail"):
        page["tail"] = {
            **tail,
            "next_tool_call": {
                "name": tool_name,
                "arguments": {**arguments, "start_line": None, "end_byte": tail["start_byte"]},
            },
        }


def validate_content_handle(handle: str) -> None:
    """Validate an opaque content-read capability.

    Args:
        handle (str): Capability supplied by a persisted reference or tool request.

    Raises:
        ValueError: If the capability is not a canonical random UUID.
    """
    try:
        normalized = UUID(handle).hex
    except ValueError as exc:
        raise ValueError("Invalid content handle.") from exc
    if normalized != handle:
        raise ValueError("Invalid content handle.")


def content_owner(directory: Path) -> str:
    """Identify a live scratch directory, including replacement at the same path.

    Args:
        directory (Path): The directory admitted for the current operation.

    Returns:
        str: Canonical path and filesystem identity.

    Raises:
        OSError: If the directory is unavailable.
    """
    path = directory.resolve(strict=True)
    details = path.stat()
    return f"{path}:{details.st_dev}:{details.st_ino}"


def cached_owner_allows(handle: str, directory: Path | None) -> bool:
    """Check whether the current scratch lease owns a scoped artifact.

    Args:
        handle (str): Requested artifact capability.
        directory (Path | None): Current scratch directory, if available.

    Returns:
        bool: Whether the artifact is unscoped or belongs to the current directory identity.
    """
    with _LOCK:
        owner = _OWNERS.get(handle)
    if owner is None:
        return True
    try:
        return directory is not None and owner == content_owner(directory)
    except OSError:
        return False


def register_cached_metadata(
    handle: str,
    source: str,
    reloadable: bool,
    *,
    allow_nul: bool = False,
    file_sources: tuple[str, ...] | None = (),
    listing_sources: tuple[str, ...] = (),
) -> None:
    """Register artifact metadata loaded from a tool result or newly cached source.

    Args:
        handle (str): Opaque canonical artifact handle.
        source (str): Human-readable source for the content.
        reloadable (bool): Whether the source can recreate an expired artifact.
        allow_nul (bool): Whether the cached text may contain NUL characters.
        file_sources (tuple[str, ...] | None): Exact physical sources for policy rechecks,
            an empty tuple for content without file authority, or None for legacy unknown origins.
        listing_sources (tuple[str, ...]): Physical paths inspected to include directory names.

    Raises:
        ValueError: If the handle or metadata values are invalid.
    """
    validate_content_handle(handle)
    source_paths = (listing_sources,) if file_sources is None else (file_sources, listing_sources)
    if (
        not isinstance(source, str)
        or not isinstance(reloadable, bool)
        or not isinstance(allow_nul, bool)
        or any(
            not isinstance(paths, tuple)
            or any(not isinstance(path, str) or not Path(path).is_absolute() for path in paths)
            for paths in source_paths
        )
    ):
        raise ValueError("Invalid cached content metadata.")
    with _LOCK:
        metadata = CachedContentMetadata(source=source, reloadable=reloadable)
        if file_sources or file_sources is None and not reloadable:
            metadata["file_sources"] = file_sources
        if listing_sources:
            metadata["listing_sources"] = listing_sources
        if allow_nul:
            metadata["allow_nul"] = True
        _METADATA[handle] = metadata


class _ContentSpool:
    """Append decoded output to a process-local artifact and page it without a size ceiling.

    Args:
        source (str): Human-readable source of the captured stream.
        user_only (bool): Restrict cache access to the direct user command surface.
        owner (str | None): Scratch directory identity for later access to the stream.
    """

    handle: str
    source: str
    path: Path
    _lock: RLock
    _size_bytes: int
    _has_replacement: bool
    _discarded: bool

    def __init__(self, source: str, *, user_only: bool = False, owner: str | None = None) -> None:
        self.handle = uuid4().hex
        self.source = source
        self.path = _cache_path(self.handle)
        self._lock = RLock()
        self._size_bytes = 0
        self._has_replacement = False
        self._discarded = False
        descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(descriptor)
        with _LOCK:
            _SOURCES[self.handle] = source
            if user_only:
                _USER_ONLY_HANDLES.add(self.handle)
            if owner is not None:
                _OWNERS[self.handle] = owner
            register_cached_metadata(self.handle, source, False, allow_nul=True)

    @property
    def size_bytes(self) -> int:
        """Return the number of bytes successfully retained."""
        with self._lock:
            return self._size_bytes

    @property
    def has_replacement(self) -> bool:
        """Report whether decoded output contains the Unicode replacement character."""
        with self._lock:
            return self._has_replacement

    @property
    def retained(self) -> bool:
        """Report whether the process-local artifact remains available for reading."""
        with self._lock:
            return not self._discarded

    def append(self, content: str) -> None:
        """Append one complete UTF-8 text chunk without imposing a retention limit."""
        if not isinstance(content, str):
            raise TypeError("Spooled output must be text.")
        encoded = content.encode("utf-8")
        if not encoded:
            return
        with self._lock:
            if self._discarded:
                raise OSError("Output spool is no longer retained.")
            descriptor = os.open(self.path, os.O_WRONLY | os.O_APPEND)
            start = os.fstat(descriptor).st_size
            remaining = memoryview(encoded)
            try:
                while remaining:
                    written = os.write(descriptor, remaining)
                    if written <= 0:
                        raise OSError("Output spool stopped accepting data.")
                    remaining = remaining[written:]
            except BaseException:
                try:
                    os.ftruncate(descriptor, start)
                except OSError:
                    pass
                raise
            finally:
                os.close(descriptor)
            self._size_bytes = start + len(encoded)
            self._has_replacement |= "\ufffd" in content

    def read_page(self, cursor: str | None, max_bytes: int) -> BoundedTextContent:
        """Read one complete-character page from the retained output."""
        start_byte = decode_content_cursor(cursor, self.handle) if cursor is not None else 0
        if (
            not isinstance(max_bytes, int)
            or isinstance(max_bytes, bool)
            or not 1 <= max_bytes <= constants.MAX_TOOL_CONTENT_BYTES
        ):
            raise ValueError(f"max_bytes must be between 1 and {constants.MAX_TOOL_CONTENT_BYTES}.")
        with self._lock:
            if start_byte > self._size_bytes:
                raise ValueError("Content cursor is beyond the end of the content.")
            return read_bounded_text(
                self.path,
                start_byte=start_byte,
                start_line=None,
                max_bytes=max_bytes,
                allow_nul=True,
            )

    def read_prefix(self, max_bytes: int) -> str:
        """Read a complete-character prefix for a bounded result preview."""
        page = self.read_page(None, max_bytes)
        return page["content"]

    def read_tail(self, max_bytes: int, *, after: int = 0) -> dict:
        """Read a suffix bounded by its JSON size and report its exact UTF-8 range."""
        max_bytes = min(max_bytes, _TEXT_TAIL_BYTES)
        with self._lock:
            size = self._size_bytes
            start = max(after, size - max_bytes)
            with self.path.open("rb") as stream:
                stream.seek(start)
                content = stream.read(size - start)
        text = _clip_json_text(content.decode("utf-8", errors="ignore"), max_bytes, tail=True)
        start_byte = size - len(text.encode("utf-8"))
        return _cached_tail(
            self.handle,
            TextContentRange(content=text, start_byte=start_byte, end_byte=size),
            after,
        )

    def stream_result(self, capture_complete: bool, *, include_middle: bool = False) -> dict:
        """Describe the complete retained stream with a bounded preview and cursor."""
        budget = _COMMAND_STREAM_PREVIEW_BYTES
        content = _clip_json_text(self.read_prefix(budget), budget)
        captured = self.size_bytes
        included = len(content.encode("utf-8"))
        preview = {}
        if capture_complete and included < captured:
            if include_middle:
                head = _clip_json_text(content, _MIDDLE_EDGE_BYTES)
                tail = self.read_tail(_MIDDLE_EDGE_BYTES)
                content = head
            else:
                tail = self.read_tail(_TEXT_TAIL_BYTES)
                content = _clip_json_text(content, budget - _json_text_bytes(tail["content"]))
            if include_middle and captured <= _MIDDLE_SCAN_BYTES:
                try:
                    with self._lock, self.path.open("rb") as stream:
                        middle = _distinct_middle_lines(
                            stream,
                            head,
                            tail,
                        )
                except OSError, UnicodeDecodeError:
                    middle = []
                if middle:
                    preview["middle_excerpts"] = middle
            included = len(content.encode("utf-8"))
            preview["tail"] = tail
            preview["continuation"] = (
                "For needed text outside the preview, search with the stream handle and a query. "
                "Use an edge's next_tool_call for an adjacent range."
            )
        result = {
            "content": content,
            **preview,
            "captured_bytes": captured,
            "included_bytes": included,
            "truncated": included < captured or not capture_complete,
            "capture_complete": capture_complete,
            "discarded_characters": 0 if capture_complete else None,
            "decoding_loss": "none" if capture_complete and not self.has_replacement else "unknown",
        }
        if included < captured:
            result.update(cached_content_continuation(self.handle, included))
        elif captured and not capture_complete:
            result["handle"] = self.handle
        return result

    def discard(self) -> None:
        """Remove an unreferenced stream artifact and its process-local capability."""
        with self._lock:
            if self._discarded:
                return
            self.path.unlink(missing_ok=True)
            with _LOCK:
                _SOURCES.pop(self.handle, None)
                _METADATA.pop(self.handle, None)
                _USER_ONLY_HANDLES.discard(self.handle)
                _OWNERS.pop(self.handle, None)
            self._discarded = True


def store_content(
    content: bytes | str,
    source: str,
    *,
    handle: str | None = None,
    file_sources: tuple[str, ...] | None = (),
    listing_sources: tuple[str, ...] = (),
    allow_nul: bool = False,
    owner: str | None = None,
    user_only: bool = False,
) -> str:
    """Store content outside conversation history and return an opaque handle.

    Args:
        content (bytes | str): Raw content to retain.
        source (str): Human-readable origin reported with later reads.
        handle (str | None): Existing canonical handle to populate, or ``None`` to create one.
        file_sources (tuple[str, ...] | None): Physical source paths for later read-policy
            checks, or None if the original source authority is unknown.
        listing_sources (tuple[str, ...]): Physical paths inspected to include directory names.
        allow_nul (bool): Whether the caller has identified NUL characters as text.
        owner (str | None): Scratch directory identity for later access to the snapshot.
        user_only (bool): Restrict access to the direct user command surface.

    Returns:
        str: Opaque process-local content handle.
    """
    encoded = content.encode("utf-8") if isinstance(content, str) else content
    if handle:
        validate_content_handle(handle)
    else:
        handle = uuid4().hex
    with _LOCK:
        _cache_path(handle).write_bytes(encoded)
        register_cached_metadata(
            handle,
            source,
            False,
            allow_nul=allow_nul,
            file_sources=file_sources,
            listing_sources=listing_sources,
        )
        _SOURCES[handle] = source
        if owner is not None:
            _OWNERS[handle] = owner
        if user_only:
            _USER_ONLY_HANDLES.add(handle)
    return handle


def content_identity(content: bytes | str) -> tuple[str, str]:
    """Return an opaque capability and complete digest for immutable content.

    Args:
        content (bytes | str): Immutable content to identify.

    Returns:
        tuple[str, str]: Unpredictable cache handle and algorithm-qualified SHA-256 identity.
    """
    return uuid4().hex, content_digest(content)


def content_digest(content: bytes | str) -> str:
    """Return the algorithm-qualified SHA-256 identity for immutable content.

    Args:
        content (bytes | str): Immutable content to identify.

    Returns:
        str: Algorithm-qualified SHA-256 artifact identity.
    """
    return f"sha256:{sha256_digest(content)}"


def store_text_stream(
    chunks: Iterable[bytes],
    source: str,
    max_bytes: int,
    *,
    handle: str | None = None,
    reloadable: bool = False,
) -> tuple[str, int]:
    """Stream validated UTF-8 text into the artifact cache under a hard byte ceiling.

    Args:
        chunks (Iterable[bytes]): Raw response chunks to validate and retain.
        source (str): Human-readable origin reported with later reads.
        max_bytes (int): Maximum complete content size accepted.
        handle (str | None): Existing canonical handle to repopulate, or ``None`` to create one.
        reloadable (bool): Whether session metadata identifies a reproducible source.

    Returns:
        tuple[str, int]: Opaque handle and complete stored byte size.

    Raises:
        ValueError: If content is binary, invalid UTF-8, or exceeds ``max_bytes``.
    """
    handle = handle or uuid4().hex
    validate_content_handle(handle)
    path = _cache_path(handle)
    size = 0
    decoder = getincrementaldecoder("utf-8")()
    try:
        with path.open("wb") as artifact:
            for chunk in chunks:
                if b"\0" in chunk:
                    raise ValueError("Content appears to be binary.")
                size += len(chunk)
                if size > max_bytes:
                    raise ValueError(f"Content exceeds the {max_bytes}-byte download limit.")
                decoder.decode(chunk)
                artifact.write(chunk)
            decoder.decode(b"", final=True)
    except UnicodeDecodeError, ValueError:
        path.unlink(missing_ok=True)
        raise
    with _LOCK:
        _SOURCES[handle] = source
        register_cached_metadata(handle, source, reloadable)
    return handle, size


def cached_path(handle: str, *, user_command: bool = False) -> tuple[Path, str] | None:
    """Resolve an opaque content handle to its cache path and source.

    Args:
        handle (str): Handle previously returned by :func:`store_content`.
        user_command (bool): Permit output retained by a direct user command.

    Returns:
        tuple[Path, str] | None: Cache path and source for an available handle.
    """
    with _LOCK:
        source = _SOURCES.get(handle)
        if source is None or handle in _USER_ONLY_HANDLES and not user_command:
            return None
        return _cache_path(handle), source


def cached_metadata(handle: str, *, user_command: bool = False) -> CachedContentMetadata | None:
    """Return session-restored source metadata for a current or expired handle.

    Args:
        handle (str): Opaque canonical content handle.
        user_command (bool): Permit metadata retained by a direct user command.

    Returns:
        CachedContentMetadata | None: Registered metadata, or ``None`` when unavailable.
    """
    try:
        validate_content_handle(handle)
    except ValueError:
        return None
    with _LOCK:
        if handle in _USER_ONLY_HANDLES and not user_command:
            return None
        return _METADATA.get(handle)


def _json_text_bytes(text: str) -> int:
    """Count bytes inside a string in the default ASCII JSON serialization."""
    return len(json.dumps(text)) - 2


def _clip_json_text(text: str, max_bytes: int, *, tail: bool = False) -> str:
    """Keep the longest whole-character excerpt within a JSON string budget."""
    if _json_text_bytes(text) <= max_bytes:
        return text
    low, high = 0, len(text) - 1
    while low < high:
        middle = (low + high + 1) // 2
        excerpt = text[-middle:] if tail else text[:middle]
        if _json_text_bytes(excerpt) <= max_bytes:
            low = middle
        else:
            high = middle - 1
    return text[len(text) - low :] if tail else text[:low]


def _field_shape(value: bytes) -> bytes | None:
    """Mask the changing characters of a structured field while preserving delimiters."""
    if len(value) < _MIN_VARIABLE_FIELD_BYTES or value.isalpha():
        return None
    return _FIELD_RUN.sub(b"\0", value)


def _line_shape(fields: _LineFields) -> _LineShape:
    """Index layouts by field structure and literal text."""
    shape = tuple(_field_shape(value) for value in fields)
    literals = tuple(value for value, mask in zip(fields, shape, strict=True) if mask is None)
    return shape, literals


def _line_templates(lines: set[bytes]) -> dict[_LineShape, list[_LineTemplate]]:
    """Infer recurring layouts from complete lines in the sample."""
    examples: defaultdict[_LineShape, set[_LineFields]] = defaultdict(set)
    for line in lines:
        fields = tuple(line.split())
        if len(fields) <= _MIN_FIXED_LINE_FIELDS:
            continue
        examples[_line_shape(fields)].add(fields)

    templates = defaultdict(list)
    groups = list(examples.items())
    while groups:
        shape, rows = groups.pop()
        if len(rows) < _MIN_LINE_TEMPLATE_EXAMPLES:
            continue
        columns = tuple(set(values) for values in zip(*rows, strict=True))
        # Keep low-cardinality fields literal, even if they look structured.
        split = tuple(
            i for i, values in enumerate(columns) if 1 < len(values) < _MIN_LINE_TEMPLATE_EXAMPLES
        )
        if split:
            partitions = defaultdict(set)
            for row in rows:
                partitions[tuple(row[index] for index in split)].add(row)
            groups.extend((shape, partition) for partition in partitions.values())
            continue
        fixed = tuple(
            (index, next(iter(values))) for index, values in enumerate(columns) if len(values) == 1
        )
        if len(fixed) < _MIN_FIXED_LINE_FIELDS:
            continue
        variables = tuple(
            (
                index,
                os.path.commonprefix(tuple(values)),
                os.path.commonprefix(tuple(value[::-1] for value in values))[::-1],
            )
            for index, values in enumerate(columns)
            if len(values) > 1
        )
        templates[shape].append((fixed, variables))
    return templates


def _matching_line_template(
    line: bytes,
    templates: dict[_LineShape, list[_LineTemplate]],
) -> tuple[_LineShape, int] | None:
    """Identify the matching layout after checking its fixed fields and learned affixes."""
    fields = tuple(line.split())
    shape = _line_shape(fields)
    for template_index, (fixed, variables) in enumerate(templates.get(shape, ())):
        if all(fields[index] == value for index, value in fixed) and all(
            fields[index].startswith(prefix) and fields[index].endswith(suffix)
            for index, prefix, suffix in variables
        ):
            return shape, template_index
    return None


def _middle_sample_lines(stream: BinaryIO, size: int) -> set[bytes]:
    """Read bounded samples at both ends without enlarging the displayed preview."""
    sample_size = min(size // 2, _MIDDLE_SAMPLE_EDGE_BYTES)
    prefix = stream.read(sample_size)
    stream.seek(size - sample_size)
    suffix = stream.read(sample_size)
    stream.seek(0)
    return set(BytesIO(prefix[: prefix.rfind(b"\n") + 1])) | set(
        BytesIO(suffix.partition(b"\n")[2]),
    )


def _distinct_middle_lines(
    stream: BinaryIO,
    head: str,
    tail: TextContentRange,
) -> list[TextContentRange]:
    """Keep distinct complete lines if the omitted middle fits after removing repeats."""
    prefix = head.encode("utf-8")
    after = len(prefix)
    before = tail["start_byte"]
    # Match the spool's LF boundaries and exclude lines clipped by the preview.
    head_lines = BytesIO(prefix[: prefix.rfind(b"\n") + 1])
    tail_lines = BytesIO(tail["content"].partition("\n")[2].encode("utf-8"))
    seen = set(head_lines) | set(tail_lines)
    templates = _line_templates(_middle_sample_lines(stream, tail["end_byte"]))
    represented = {
        template
        for line in seen
        if (template := _matching_line_template(line, templates)) is not None
    }
    excerpts = []
    end = 0
    for _ in range(_MIDDLE_SCAN_LINES):
        start = end
        if start >= before:
            return excerpts
        line = stream.readline(_MIDDLE_EXCERPT_BYTES + 1)
        end += len(line)
        if not line or len(line) > _MIDDLE_EXCERPT_BYTES:
            return []
        if not line.endswith(b"\n") and end != tail["end_byte"]:
            return []
        if start < after or end > before or line in seen:
            continue
        if templates and (template := _matching_line_template(line, templates)) is not None:
            if template in represented:
                continue
            # Keep one exact occurrence when the layout is absent from both displayed edges.
            represented.add(template)
        seen.add(line)
        text = line.decode("utf-8")
        if excerpts and excerpts[-1]["end_byte"] == start:
            excerpts[-1]["content"] += text
            excerpts[-1]["end_byte"] = end
        else:
            excerpts.append(TextContentRange(content=text, start_byte=start, end_byte=end))
        if len(json.dumps(excerpts)) > _MIDDLE_EXCERPT_BYTES:
            return []
    return excerpts if end >= before else []


def _shorten_text_page(page: dict, original: dict, length: int) -> None:
    """Keep the proper edge and move the continuation to the last displayed boundary."""
    backward = original.get("direction") == "backward"
    text = original["content"]
    content = text[-length:] if backward else text[:length]
    included = len(content.encode("utf-8"))
    page.update(
        content=content,
        included_bytes=included,
        truncated=True,
        truncation_reason="result_limit",
    )
    page.pop("next_start_line", None)
    if backward:
        start = original["end_byte"] - included
        page.update(start_byte=start, next_end_byte=start)
    else:
        end = original["start_byte"] + included
        page.update(end_byte=end, next_start_byte=end)
    if page.get("start_line") is not None:
        lines = content.count("\n") + int(not content.endswith("\n"))
        page["end_line"] = page["start_line"] + lines - 1
    if "requested_max_bytes" in page:
        page["effective_max_bytes"] = included


def fit_tool_text_page[T](
    page: BoundedTextContent,
    render: Callable[[BoundedTextContent], T],
    *,
    ensure_ascii: bool = True,
    reserved_bytes: int = 0,
) -> T:
    """Fit a text page to the result envelope and render continuations at its new boundary.

    Args:
        page (BoundedTextContent): Contiguous source bytes and their read metadata.
        render (Callable[[BoundedTextContent], T]): Render the page and its exact next tool call
            as a successful tool value without mutating the page.
        ensure_ascii (bool): Whether the result writer escapes non-ASCII characters.
        reserved_bytes (int): Additional JSON bytes appended outside the successful envelope.

    Returns:
        T: Rendered result, with a shorter page when escaping would exceed the result limit.
            When even one character cannot fit alongside the metadata, normal result offloading
            can still handle the unmodified result.
    """
    limit = constants.MAX_TOOL_RESULT_BYTES - reserved_bytes

    def fits(result: T) -> bool:
        serialized = json.dumps({"ok": True, "result": result}, ensure_ascii=ensure_ascii)
        return len(serialized.encode("utf-8")) <= limit

    result = render(page)
    if fits(result):
        return result
    low, high = 1, len(page["content"]) - 1
    shortened = page.copy()
    while low <= high:
        middle = (low + high) // 2
        _shorten_text_page(shortened, page, middle)
        rendered = render(shortened.copy())
        if fits(rendered):
            result = rendered
            low = middle + 1
        else:
            high = middle - 1
    return result


def _bound_file_result(
    payload: dict,
    output: str,
    source: str,
    retain: Callable[..., str],
) -> tuple[str, str] | None:
    """Retain a verified file page and cache its original serialized result when oversized."""
    if payload.get("ok") is not True:
        return None
    result, receipts = payload.get("result"), payload.get("read_versions")
    if not isinstance(result, dict) or not isinstance(receipts, dict):
        return None
    path, version, content = result.get("path"), result.get("version"), result.get("content")
    start, end, size = result.get("start_byte"), result.get("end_byte"), result.get("size_bytes")
    if (
        not isinstance(path, str)
        or not isinstance(version, str)
        or receipts.get(path) != version
        or not isinstance(content, str)
        or not content
        or any(
            not isinstance(value, int) or isinstance(value, bool) for value in (start, end, size)
        )
        or start < 0
        or end > size
    ):
        return None
    try:
        content_bytes = content.encode("utf-8")
    except UnicodeEncodeError:
        return None
    if end != start + len(content_bytes):
        return None
    start_line = result.get("start_line")
    if start_line is not None and (
        not isinstance(start_line, int) or isinstance(start_line, bool) or start_line < 1
    ):
        return None
    handle = uuid4().hex
    bounded = {
        **payload,
        "handle": handle,
        "cached_snapshot_format": "serialized_tool_result",
        "result": dict(result),
    }
    page = bounded["result"]
    previous_call = page.get("next_tool_call")
    previous_arguments = previous_call.get("arguments") if isinstance(previous_call, dict) else None
    arguments = {"path": path, "start_line": None}
    if "section" in page:
        arguments["section"] = page["section"]
    if isinstance(previous_arguments, dict):
        arguments.update(
            (key, previous_arguments[key])
            for key in ("max_lines", "max_bytes")
            if key in previous_arguments
        )
    page["next_tool_call"] = {"name": "read_text_file", "arguments": arguments}
    low, high, best = 1, len(content), None
    while low <= high:
        middle = (low + high) // 2
        _shorten_text_page(page, result, middle)
        if "next_end_byte" in page:
            arguments["end_byte"] = page["next_end_byte"]
        else:
            arguments["start_byte"] = page["next_start_byte"]
        try:
            candidate = json.dumps(bounded, ensure_ascii=False)
            candidate_size = len(candidate.encode("utf-8"))
        except UnicodeEncodeError, RecursionError:
            return None
        if candidate_size <= constants.MAX_TOOL_RESULT_BYTES:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    if best is None:
        return None
    retain(output, source, handle=handle)
    return best, handle


def _bound_command_result(
    payload: dict,
    output: str,
    source: str,
    retain: Callable[..., str],
    directory: Path | None,
    user_only: bool,
) -> tuple[str, str] | None:
    """Keep command status and stream continuations when serialized previews exceed the limit."""
    if payload.get("ok") is True and isinstance(payload.get("result"), dict):
        body = payload["result"]
        bounded = {**payload, "result": dict(body)}
        target = bounded["result"]
    elif payload.get("ok") is False and isinstance(payload.get("problem"), dict):
        problem = payload["problem"]
        if not isinstance(problem.get("metadata"), dict):
            return None
        body = problem["metadata"]
        bounded = {**payload, "problem": {**problem, "metadata": dict(body)}}
        target = bounded["problem"]["metadata"]
    else:
        return None
    exit_code = body.get("exit_code")
    if (
        body.get("boundary") not in ("sandbox", "host")
        or "exit_code" not in body
        or (
            exit_code is not None
            and (not isinstance(exit_code, int) or isinstance(exit_code, bool))
        )
    ):
        return None
    streams = {}
    for name in ("stdout", "stderr"):
        item = body.get(name)
        if not isinstance(item, dict) or not isinstance(item.get("content"), str):
            return None
        try:
            data = item["content"].encode("utf-8")
        except UnicodeEncodeError:
            return None
        captured, included = item.get("captured_bytes"), item.get("included_bytes")
        start, end = item.get("start_byte", 0), item.get("end_byte", included)
        discarded = item.get("discarded_characters")
        if (
            not isinstance(captured, int)
            or isinstance(captured, bool)
            or not isinstance(included, int)
            or isinstance(included, bool)
            or included != len(data)
            or captured < included
            or (not isinstance(start, int) or isinstance(start, bool))
            or start != 0
            or (not isinstance(end, int) or isinstance(end, bool))
            or end != included
            or not isinstance(item.get("truncated"), bool)
            or not isinstance(item.get("capture_complete"), bool)
            or "discarded_characters" not in item
            or (
                discarded is not None
                and (not isinstance(discarded, int) or isinstance(discarded, bool) or discarded < 0)
            )
            or item["capture_complete"] != (discarded == 0)
            or item["truncated"] != (included < captured or discarded != 0)
            or item.get("decoding_loss") not in ("none", "unknown")
        ):
            return None
        previous = item.get("handle")
        if previous is None:
            if captured != included:
                return None
        else:
            if not isinstance(previous, str):
                return None
            try:
                validate_content_handle(previous)
                if not cached_owner_allows(previous, directory):
                    return None
                cached = cached_path(previous, user_command=user_only)
                if cached is None or cached[0].stat().st_size != captured:
                    return None
                with cached[0].open("rb") as stream:
                    if stream.read(included) != data:
                        return None
                if (captured > included or "next_cursor" in item) and decode_content_cursor(
                    item.get("next_cursor"),
                    previous,
                ) != included:
                    return None
            except OSError, TypeError, ValueError:
                return None
        streams[name] = (item["content"], data, previous)
        target[name] = dict(item)

    snapshot = uuid4().hex
    bounded["handle"] = snapshot
    bounded["cached_snapshot_format"] = "serialized_tool_result"
    pending = []
    for name in sorted(
        streams,
        key=lambda key: len(json.dumps(streams[key][0], ensure_ascii=False).encode("utf-8")),
        reverse=True,
    ):
        text, data, previous = streams[name]
        if not text:
            continue
        handle = previous or uuid4().hex
        page = target[name]
        page.update(
            truncated=True,
            continuation=page.get(
                "continuation",
                "Continue this stream using its handle and cursor.",
            ),
        )
        if previous is None:
            pending.append((handle, data, name))
        low, high, best = 0, len(text) - 1, None
        while low <= high:
            middle = (low + high) // 2
            prefix = text[:middle]
            included = len(prefix.encode("utf-8"))
            page.update(
                content=prefix,
                included_bytes=included,
                **cached_content_continuation(handle, included),
            )
            if "end_byte" in page:
                page["end_byte"] = included
            try:
                candidate = json.dumps(bounded, ensure_ascii=False)
                candidate_size = len(candidate.encode("utf-8"))
            except UnicodeEncodeError, RecursionError:
                return None
            if candidate_size <= constants.MAX_TOOL_RESULT_BYTES:
                best = candidate
                low = middle + 1
            else:
                high = middle - 1
        if best is not None:
            for content_handle, content, stream_name in pending:
                retain(
                    content,
                    f"{source} {stream_name}",
                    handle=content_handle,
                    allow_nul=True,
                )
            retain(output, source, handle=snapshot)
            return best, snapshot
        page.update(content="", included_bytes=0, **cached_content_continuation(handle, 0))
        if "end_byte" in page:
            page["end_byte"] = 0
    return None


def bound_tool_result(
    output: str,
    source: str,
    *,
    file_sources: tuple[str, ...] = (),
    listing_sources: tuple[str, ...] = (),
    directory: Path | None = None,
    user_only: bool = False,
) -> tuple[str, str | None]:
    """Bound a serialized result with semantic continuations or disjoint head and tail excerpts.

    Args:
        output (str): Complete serialized tool result.
        source (str): Human-readable origin for the cached content.
        file_sources (tuple[str, ...]): Physical file sources for later authorization checks.
        listing_sources (tuple[str, ...]): Physical paths inspected to include directory names.
        directory (Path | None): Admitted scratch directory for newly retained artifacts.
        user_only (bool): Restrict newly retained artifacts to the direct user command surface.

    Returns:
        tuple[str, str | None]: Bounded result and its original-output cache handle, or the
            unchanged result and ``None`` when it already fits.
    """
    encoded = output.encode("utf-8")
    if len(encoded) <= constants.MAX_TOOL_RESULT_BYTES:
        return output, None
    retain = partial(
        store_content,
        file_sources=file_sources,
        listing_sources=listing_sources,
        owner=content_owner(directory) if directory is not None else None,
        user_only=user_only,
    )
    try:
        payload = load_unique_json(output, duplicate_message="Duplicate tool-result field.")
    except ValueError, RecursionError:
        payload = None
    if isinstance(payload, dict) and "handle" not in payload:
        if file_result := _bound_file_result(payload, output, source, retain):
            return file_result
        if command_result := _bound_command_result(
            payload,
            output,
            source,
            retain,
            directory,
            user_only,
        ):
            return command_result
    handle = retain(encoded, source, allow_nul="\0" in output)
    excerpt_bytes = constants.MAX_TOOL_CONTENT_BYTES // 4
    size = len(encoded)
    while True:
        preview = encoded[:excerpt_bytes].decode("utf-8", errors="ignore")
        suffix = encoded[size - excerpt_bytes :].decode("utf-8", errors="ignore")
        included = len(preview.encode("utf-8"))
        tail_start = size - len(suffix.encode("utf-8"))
        result = json.dumps(
            {
                "content": preview,
                "tail": _cached_tail(
                    handle,
                    TextContentRange(content=suffix, start_byte=tail_start, end_byte=size),
                    included,
                ),
                "size_bytes": size,
                "included_bytes": included,
                "omitted_bytes": tail_start - included,
                "truncated": True,
                "truncation_reason": "tool_result_limit",
                "message": "Use either edge's next_tool_call to read adjacent text. Search "
                "with read_cached_content using handle and query for unknown locations.",
                **cached_content_continuation(handle, included),
            },
            ensure_ascii=False,
        )
        if len(result.encode("utf-8")) <= constants.MAX_TOOL_RESULT_BYTES:
            return result, handle
        excerpt_bytes //= 2


def _seek_to_line(stream, start_line: int) -> int:
    """Seek to a one-based line using fixed-size reads and return the reached line."""
    current_line = 1
    while current_line < start_line:
        chunk_start = stream.tell()
        chunk = stream.read(_SCAN_CHUNK_BYTES)
        if not chunk:
            break
        for index, value in enumerate(chunk):
            if value == ord("\n"):
                current_line += 1
                if current_line == start_line:
                    stream.seek(chunk_start + index + 1)
                    return current_line
    return current_line


def _validate_boundaries(
    start_byte: int | None,
    start_line: int | None,
    max_lines: int | None,
    max_bytes: int,
) -> tuple[int | None, int | None]:
    """Validate and normalize byte and line boundaries."""
    if start_byte == 0 and start_line is not None:
        if start_line == 1 and max_lines is None:
            start_line = None
        else:
            start_byte = None
    elif start_byte is not None and start_line is not None:
        raise ValueError("Specify either start_byte or start_line, not both.")
    if start_byte is None and start_line is None:
        start_line = 1
    if start_byte is not None and start_byte < 0:
        raise ValueError("start_byte must be non-negative.")
    if start_line is not None and start_line < 1:
        raise ValueError("start_line must be at least 1.")
    if max_lines is not None and max_lines < 1:
        raise ValueError("max_lines must be at least 1.")
    if max_bytes < 1 or max_bytes > constants.MAX_TOOL_CONTENT_BYTES:
        raise ValueError(f"max_bytes must be between 1 and {constants.MAX_TOOL_CONTENT_BYTES}.")
    return start_byte, start_line


def read_bounded_text(
    path: Path,
    *,
    section: str | None = None,
    start_byte: int | None = None,
    start_line: int | None = 1,
    end_byte: int | Literal["end"] | None = None,
    preview: bool = False,
    max_lines: int | None = None,
    max_bytes: int = constants.MAX_TOOL_CONTENT_BYTES,
    preserve_line_boundaries: bool = False,
    include_version: bool = False,
    allow_nul: bool = False,
) -> BoundedTextContent:
    """Read a UTF-8 text range subject to independent byte and line ceilings.

    Args:
        path (Path): File containing the text to read.
        section (str | None): Markdown heading fragment without ``#``. Defaults to the whole
            file. Offsets and line numbers remain relative to the source file.
        start_byte (int | None): Zero-based byte offset for direct access. Mutually exclusive with
            a non-default ``start_line``. At the shared byte-zero/line-one origin, an explicit
            ``max_lines`` selects line mode and otherwise ``start_byte`` selects byte mode.
        start_line (int | None): One-based starting line, or ``None`` for byte-oriented access.
        end_byte (int | Literal["end"] | None): Exclusive backward boundary or selected end.
        preview (bool): Show both ends for a default read when the selected range exceeds the limit.
        max_lines (int | None): Optional maximum lines returned from either starting mode.
            Defaults to no line limit. When both ceilings are set, the first reached stops reading.
        max_bytes (int): Requested encoded byte ceiling shared by the preview ranges, capped by
            the application hard limit. If the first character cannot fit, the reader includes
            that one character instead.
        preserve_line_boundaries (bool): Whether line-oriented reads prefer whole lines. The
            requested byte ceiling expands as needed for the first line, up to the hard limit;
            larger lines return a byte-resumable fragment. Defaults to ``False``.
        include_version (bool): Whether to hash the complete source through the read descriptor
            and reject changes during capture. Defaults to ``False``.
        allow_nul (bool): Whether to treat NUL characters as text instead of binary content.
            Defaults to ``False``.

    Returns:
        BoundedTextContent: Text, exact byte range, continuation metadata, and the complete source
            digest when ``include_version`` is enabled. When the first character or line
            exceeds the requested ceiling, requested and effective limits identify the adjustment.

    Raises:
        ValueError: A range is invalid, content is not UTF-8 text, the section cannot be
            selected, or a source changes during section lookup or version capture.
        UnicodeError: A section's source or encoded anchor is not valid UTF-8.
        TypeError: If ``allow_nul`` is not a boolean.
    """
    with path.open("rb") as stream:
        result = read_bounded_text_stream(
            stream,
            section=section,
            start_byte=start_byte,
            start_line=start_line,
            end_byte=end_byte,
            preview=preview,
            max_lines=max_lines,
            max_bytes=max_bytes,
            preserve_line_boundaries=preserve_line_boundaries,
            include_version=include_version,
            allow_nul=allow_nul,
        )
        if include_version or section is not None:
            bound, current = os.fstat(stream.fileno()), path.stat()
            if any(
                getattr(bound, field) != getattr(current, field)
                for field in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
            ):
                raise ValueError("File changed while reading; read it again before editing.")
        return result


def read_bounded_text_stream(
    stream: BinaryIO,
    *,
    section: str | None = None,
    start_byte: int | None = None,
    start_line: int | None = 1,
    end_byte: int | Literal["end"] | None = None,
    preview: bool = False,
    max_lines: int | None = None,
    max_bytes: int = constants.MAX_TOOL_CONTENT_BYTES,
    preserve_line_boundaries: bool = False,
    include_version: bool = False,
    allow_nul: bool = False,
) -> BoundedTextContent:
    """Read a UTF-8 text range subject to independent byte and line ceilings.

    Args:
        stream (BinaryIO): Caller-owned seekable regular file opened in binary mode.
            The stream remains open; reading starts at the requested absolute position.
        section (str | None): Markdown heading fragment without ``#``. Defaults to the whole
            file. The default start selects the heading. Explicit offsets and later line numbers
            refer to the original source and must fall inside the section.
        start_byte (int | None): Zero-based byte offset for direct access. Mutually exclusive with
            a non-default ``start_line``. At the shared byte-zero/line-one origin, an explicit
            ``max_lines`` selects line mode and otherwise ``start_byte`` selects byte mode.
        start_line (int | None): One-based starting line, or ``None`` for byte-oriented access.
        end_byte (int | Literal["end"] | None): Exclusive end for a backward read, or
            ``"end"`` for the end of the selected file or section. Defaults to a forward read.
        preview (bool): On a read from the beginning, show both ends if the range exceeds
            the byte limit. Defaults to a single continuous page.
        max_lines (int | None): Optional maximum lines returned from either starting mode.
            Defaults to no line limit. When both ceilings are set, the first reached stops reading.
        max_bytes (int): Requested encoded byte ceiling shared by the preview ranges, capped by
            the application hard limit. If the first character cannot fit, the reader includes
            that one character instead.
        preserve_line_boundaries (bool): Whether line-oriented reads prefer whole lines. The
            requested byte ceiling expands as needed for the first line, up to the hard limit;
            larger lines return a byte-resumable fragment. Defaults to ``False``.
        include_version (bool): Whether to hash the complete source through the read descriptor
            and reject changes during capture. Defaults to ``False``.
        allow_nul (bool): Whether to treat NUL characters as text instead of binary content.
            Defaults to ``False``.

    Returns:
        BoundedTextContent: Text, exact byte range, continuation metadata, and the complete source
            digest when ``include_version`` is enabled. When the first character or line
            exceeds the requested ceiling, requested and effective limits identify the adjustment.

    Raises:
        ValueError: A range is invalid, content is not UTF-8 text, the section cannot be
            selected, or a source changes during section lookup or version capture.
        UnicodeError: A section's source or encoded anchor is not valid UTF-8.
        TypeError: If ``allow_nul`` is not a boolean.
    """
    start_byte, start_line = _validate_boundaries(start_byte, start_line, max_lines, max_bytes)
    if not isinstance(allow_nul, bool):
        raise TypeError("allow_nul must be a boolean.")

    before = os.fstat(stream.fileno())
    size = before.st_size
    if start_byte is not None and start_byte > size:
        raise ValueError("start_byte is beyond the end of the content.")
    if end_byte is not None and (start_byte is not None or start_line not in (None, 1)):
        raise ValueError("Specify end_byte for a backward read without a starting position.")
    stream.seek(0)
    first, stop = 0, size
    first_line = 1
    if section is not None:
        document = stream.read(constants.MAX_MARKDOWN_SECTION_BYTES + 1)
        first, stop = markdown_section_bounds(document, section)
        first_line += document.count(b"\n", 0, first)
    else:
        probe = stream.read(min(size, _SCAN_CHUNK_BYTES))
        if not allow_nul and b"\0" in probe:
            raise ValueError("Content appears to be binary.")
    if end_byte is not None:
        end = stop if end_byte == "end" else end_byte
        if not first <= end <= stop:
            raise ValueError("end_byte is outside the selected content.")
        result = _read_backward_page(
            stream,
            first,
            end,
            size,
            max_bytes,
            max_lines,
            allow_nul=allow_nul,
        )
    else:
        preview_bytes = min(max_bytes, _TEXT_PREVIEW_BYTES)
        tail_bytes = min(_TEXT_TAIL_BYTES, preview_bytes // 4)
        split = (
            preview
            and start_byte is None
            and start_line == 1
            and max_lines is None
            and stop - first > max_bytes
            and tail_bytes > 0
        )
        result = _read_forward_page(
            stream,
            size,
            first,
            stop,
            first_line,
            start_byte,
            start_line,
            max_lines,
            preview_bytes - tail_bytes if split else max_bytes,
            scoped=section is not None,
            preserve_line_boundaries=preserve_line_boundaries and not split,
            allow_nul=allow_nul,
        )
        if split:
            # Continue by byte and keep the internal head allocation out of limit metadata.
            for key in ("next_start_line", "requested_max_bytes", "effective_max_bytes"):
                result.pop(key, None)
            tail_bytes = min(tail_bytes, preview_bytes - result["included_bytes"])
            if tail_bytes:
                tail = _read_backward_page(
                    stream,
                    result["end_byte"],
                    stop,
                    size,
                    tail_bytes,
                    None,
                    allow_nul=allow_nul,
                )
                if suffix := _clip_json_text(tail["content"], tail_bytes, tail=True):
                    result["tail"] = TextContentRange(
                        content=suffix,
                        start_byte=stop - len(suffix.encode("utf-8")),
                        end_byte=stop,
                    )
    if include_version:
        stream.seek(0)
        result["version"] = f"sha256:{file_digest(stream, 'sha256').hexdigest()}"
    if include_version or section is not None:
        fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        if any(
            getattr(before, field) != getattr(current, field)
            for current in (os.fstat(stream.fileno()),)
            for field in fields
        ):
            raise ValueError("File changed while reading; read it again before editing.")

    if section is not None:
        # Escape anchors that coincide with unset tool arguments so they can be reused.
        result["section"] = (
            f"%{ord(section[0]):02X}{section[1:]}" if section in {"none", "null"} else section
        )
    return result


def _read_backward_page(
    stream: BinaryIO,
    first: int,
    end: int,
    size: int,
    max_bytes: int,
    max_lines: int | None,
    *,
    allow_nul: bool,
) -> BoundedTextContent:
    """Read a suffix without scanning forward from the beginning or splitting a character."""
    window_start = max(first, end - max_bytes)
    probe_start = max(first, window_start - 3)
    stream.seek(probe_start)
    window = stream.read(end - probe_start)
    begin = window_start - probe_start
    aligned = begin
    while aligned and aligned < len(window) and window[aligned] & 0xC0 == 0x80:
        aligned -= 1
    try:
        text = window[aligned:].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Selected range is not valid UTF-8 text.") from exc
    if aligned < begin and len(text) > 1:
        text = text[1:]
    if not allow_nul and "\0" in text:
        raise ValueError("Content appears to be binary.")
    limit = len(text.encode("utf-8"))
    stopped_by_lines = False
    if max_lines is not None:
        splits = max_lines + int(text.endswith("\n"))
        lines = text.rsplit("\n", splits)
        stopped_by_lines = len(lines) > splits
        if stopped_by_lines:
            text = "\n".join(lines[1:])
    included = len(text.encode("utf-8"))
    start = end - included
    result = BoundedTextContent(
        content=text,
        size_bytes=size,
        start_byte=start,
        end_byte=end,
        included_bytes=included,
        truncated=start > first,
        direction="backward",
    )
    if limit > max_bytes:
        result.update(requested_max_bytes=max_bytes, effective_max_bytes=limit)
    if start > first:
        result["next_end_byte"] = start
        result["truncation_reason"] = "lines" if stopped_by_lines else "bytes"
    return result


def _read_forward_page(
    stream: BinaryIO,
    size: int,
    first: int,
    stop: int,
    first_line: int,
    start_byte: int | None,
    start_line: int | None,
    max_lines: int | None,
    max_bytes: int,
    *,
    scoped: bool,
    preserve_line_boundaries: bool,
    allow_nul: bool,
) -> BoundedTextContent:
    """Read the next page, honoring forward line and byte ranges."""
    current_line = 1
    if start_byte is not None:
        stream.seek(start_byte)
        start = start_byte
    else:
        start_line = first_line if start_line == 1 else start_line
        if start_line < first_line:
            raise ValueError("start_line is before the selected Markdown section.")
        stream.seek(first)
        current_line = first_line - 1 + _seek_to_line(stream, start_line - first_line + 1)
        start = stream.tell()
    if scoped and not first <= start < stop:
        raise ValueError("The starting position is outside the selected Markdown section.")

    chunks = []
    remaining = min(max_bytes, stop - start)
    lines_read = 0
    stopped_by_lines = False
    split_line = False
    adjusted_limit = None
    while remaining:
        if max_lines is not None and lines_read >= max_lines:
            stopped_by_lines = True
            break
        chunk = stream.readline(min(remaining + 1, stop - stream.tell()))
        if not chunk:
            break
        if len(chunk) > remaining:
            if start_line is not None and preserve_line_boundaries:
                if chunks:
                    stream.seek(-len(chunk), 1)
                    break
                stream.seek(start)
                chunk = stream.readline(min(constants.MAX_TOOL_CONTENT_BYTES + 1, stop - start))
                split_line = len(chunk) > constants.MAX_TOOL_CONTENT_BYTES
                if split_line:
                    stream.seek(-1, 1)
                    chunk = chunk[:-1]
                chunks.append(chunk)
                adjusted_limit = len(chunk) if len(chunk) > max_bytes else None
                lines_read = 0 if split_line else 1
                stopped_by_lines = max_lines is not None and lines_read >= max_lines
                break
            stream.seek(-(len(chunk) - remaining), 1)
            chunk = chunk[:remaining]
        chunks.append(chunk)
        remaining -= len(chunk)
        if chunk.endswith((b"\n", b"\r")) or remaining:
            lines_read += 1

    end = stream.tell()
    encoded = b"".join(chunks)
    if not allow_nul and b"\0" in encoded:
        raise ValueError("Content appears to be binary.")
    try:
        content = encoded.decode("utf-8")
    except UnicodeDecodeError as exc:
        if exc.end != len(encoded) or exc.reason != "unexpected end of data":
            raise ValueError("Selected range is not valid UTF-8 text.") from exc
        if exc.start:
            if end == stop:
                raise ValueError("Selected range is not valid UTF-8 text.") from exc
            omitted = len(encoded) - exc.start
            encoded = encoded[: exc.start]  # pylint: disable=invalid-slice-index
            end -= omitted
            content = encoded.decode("utf-8")
        else:
            stream.seek(start)
            decoder = getincrementaldecoder("utf-8")()
            encoded, content = b"", ""
            while not content:
                byte = stream.read(1)
                if not byte:
                    raise ValueError("Selected range is not valid UTF-8 text.") from exc
                encoded += byte
                try:
                    content = decoder.decode(byte)
                except UnicodeDecodeError as error:
                    raise ValueError("Selected range is not valid UTF-8 text.") from error
            end = start + len(encoded)
            adjusted_limit = len(encoded)
    more = end < stop
    result = BoundedTextContent(
        content=content,
        size_bytes=size,
        start_byte=start,
        end_byte=end,
        included_bytes=len(encoded),
        truncated=more,
    )
    if adjusted_limit is not None:
        result["requested_max_bytes"] = max_bytes
        result["effective_max_bytes"] = adjusted_limit
    if start_line is not None:
        result["start_line"] = current_line
        if content:
            logical_lines = content.count("\n") + (not content.endswith("\n"))
            result["end_line"] = current_line + logical_lines - 1
        else:
            result["end_line"] = current_line - 1
    if more:
        result["truncation_reason"] = "lines" if stopped_by_lines else "bytes"
        result["next_start_byte"] = end
        if start_line is not None and not split_line:
            result["next_start_line"] = current_line + lines_read
    return result
