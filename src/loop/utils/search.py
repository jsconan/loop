"""Provide bounded search across explicit files with a native or in-process matcher."""

from __future__ import annotations

import base64
import binascii
import json
import os
import shutil
import time
from bisect import bisect_left, bisect_right
from collections import defaultdict, deque
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from dataclasses import dataclass, field
from io import StringIO, TextIOWrapper
from itertools import chain, groupby
from operator import itemgetter
from pathlib import Path
from typing import BinaryIO, Literal

import regex as re

from .. import constants
from .models import (
    RelatedTextSearchExcerpt,
    TextSearchCase,
    TextSearchContext,
    TextSearchExcerpt,
    TextSearchMatch,
    TextSearchRange,
    TextStreamSearch,
)
from .path import open_selected_file
from .process import ProcessCapture, ProcessCaptureStatus

_MAX_QUERY_CHARS = 1000
_MAX_LINE_CHARS = 1000
_INLINE_LITERAL_MAX_BYTES = 1000
_NATIVE_BATCH_SIZE = 200
_SEARCH_SECONDS = 30
_SEARCH_TIMEOUT_MESSAGE = "Search exceeded its time limit."
_CONTEXT_FIELD_BYTES = len(', "context": []')
MAX_STREAM_QUERY_CHARS = 256
_STREAM_EXCERPT_SIDE_BYTES = 256
_STREAM_CONTEXT_LINES = 2
_STREAM_SCAN_BYTES = 64 * 1024 * 1024
_RELATED_SEARCH_TERMS = 2
_RELATED_TERM_MATCHES = 4
_RELATED_RESULT_BYTES = 2 * 1024

type _FileState = tuple[int, int, int, int, int, int, int]
type _RevalidateRead = Callable[[Path, int | None], None]
type _MeasuredMatch = tuple[TextSearchMatch, int]


@dataclass(frozen=True, slots=True)
class StreamSearchBudget:
    """Share stream search byte budgets and one deadline between artifacts.

    Args:
        shares (int): Positive number of artifacts sharing the budget.
        result_bytes (int): Combined serialized allowance for matching excerpts.

    Raises:
        ValueError: If there are no shares or the result budget is empty.
    """

    shares: int = 1
    result_bytes: int = field(default_factory=lambda: constants.MAX_TOOL_CONTENT_BYTES)
    deadline: float = field(default_factory=lambda: time.monotonic() + _SEARCH_SECONDS, init=False)

    def __post_init__(self) -> None:
        if self.shares < 1:
            raise ValueError("A search budget needs at least one share.")
        if self.result_bytes < 1:
            raise ValueError("A search budget needs a positive result byte limit.")


@dataclass(slots=True)
class _CompletedLiteral:
    """Hold complete native results for one file with equivalent literal semantics."""

    state: _FileState
    matches: list[_MeasuredMatch] = field(default_factory=list, init=False)
    contexts: dict[int, str] = field(default_factory=dict, init=False)


@dataclass(slots=True)
class _SearchResults:
    """Apply one result budget to matching lines and their context."""

    max_results: int
    max_bytes: int
    matches: list[TextSearchMatch] = field(default_factory=list, init=False)
    contexts: defaultdict[str, dict[int, str]] = field(
        default_factory=lambda: defaultdict(dict),
        init=False,
    )
    truncated: bool = field(default=False, init=False)
    _retained_bytes: int = field(default=len("[]"), init=False)

    def add_match(self, match: TextSearchMatch, size: int) -> bool:
        """Keep a match within the count and byte limits using its measured JSON size."""
        if self._retained_bytes + size > self.max_bytes or len(self.matches) >= self.max_results:
            self.truncated = True
            return False
        self._retained_bytes += size
        self.matches.append(match)
        return True

    def add_completed_literal(self, relative: str, completed: _CompletedLiteral) -> bool:
        """Keep a completed file's results through the same cutoff as in-process search."""
        cutoff = None
        for match, size in sorted(
            completed.matches,
            key=lambda item: (item[0]["line"], item[0]["column"]),
        ):
            if not self.add_match(match, size):
                cutoff = match["line"]
                break
        if completed.contexts:
            self.contexts[relative] = (
                completed.contexts
                if cutoff is None
                else {
                    number: line for number, line in completed.contexts.items() if number < cutoff
                }
            )
        return cutoff is None

    def finish(self, context_lines: int) -> tuple[list[TextSearchMatch], bool]:
        """Use any remaining bytes for context in match order."""
        context_truncated = _include_context(
            self.matches,
            self.contexts,
            context_lines,
            self.max_bytes - self._retained_bytes,
        )
        return self.matches, self.truncated or context_truncated


def ripgrep_path() -> str:
    """Return the installed ripgrep executable.

    Returns:
        str: Absolute or directly executable path to ripgrep.

    Raises:
        FileNotFoundError: If ripgrep is not installed or available on ``PATH``.
    """
    executable = shutil.which("rg")
    if executable is None:
        raise FileNotFoundError("ripgrep executable 'rg' is not installed or available on PATH.")
    return executable


def _rg_text(value: dict[str, str]) -> str:
    """Decode ripgrep JSON text or a base64 encoded byte value."""
    if "text" in value:
        return value["text"]
    try:
        return base64.b64decode(value["bytes"], validate=True).decode("utf-8", errors="replace")
    except (KeyError, TypeError, binascii.Error) as exc:
        raise RuntimeError("Native search returned invalid structured output.") from exc


def _include_context(
    matches: list[TextSearchMatch],
    contexts: dict[str, dict[int, str]],
    context_lines: int,
    remaining_bytes: int,
) -> bool:
    """Budget context windows in match order using cumulative measured byte costs."""
    if not contexts:
        return False
    for relative, group in groupby(matches, key=itemgetter("path")):
        lines = contexts.get(relative)
        if not lines:
            continue
        line_numbers = sorted(lines)
        line_count = len(line_numbers)
        entries: list[TextSearchContext] = []
        byte_offsets = [0]
        measured_from = measured_end = measured_bytes = 0
        # Amortize list shifts by trimming after two maximum windows expire.
        trim_batch = 2 * (2 * context_lines + 1)
        # Matches within a file are ordered by line, so both bounds advance monotonically.
        start = end = 0
        for match in group:
            match_line = match["line"]
            first_line = match_line - context_lines
            last_line = match_line + context_lines
            while end < line_count and line_numbers[end] <= last_line:
                end += 1
            while start < end and line_numbers[start] < first_line:
                start += 1
            if start == end or (end == start + 1 and line_numbers[start] == match_line):
                continue
            left = start - measured_from
            # Restart the offsets at zero after a gap in measured context.
            if measured_end < start:
                measured_from = measured_end = start
                entries.clear()
                byte_offsets = [0]
                measured_bytes = 0
                left = 0
            elif left >= trim_batch:
                del entries[:left]
                del byte_offsets[:left]
                measured_from = start
                left = 0
            omitted = (
                bisect_left(line_numbers, match_line, start, end) if match_line in lines else end
            )
            byte_limit = byte_offsets[left] + remaining_bytes - _CONTEXT_FIELD_BYTES
            # A native context event can repeat the match line. Credit it when reached.
            if omitted < measured_end:
                index = omitted - measured_from
                if byte_offsets[index] <= byte_limit:
                    byte_limit += byte_offsets[index + 1] - byte_offsets[index]
            while measured_end < end and measured_bytes <= byte_limit:
                number = line_numbers[measured_end]
                item: TextSearchContext = {"line": number, "text": lines[number]}
                size = _result_item_bytes(item)
                entries.append(item)
                measured_bytes += size
                byte_offsets.append(measured_bytes)
                if measured_end == omitted:
                    byte_limit += size
                measured_end += 1
            stop = (
                end
                if measured_bytes <= byte_limit
                else measured_from + bisect_right(byte_offsets, byte_limit, lo=left + 1) - 1
            )
            context = entries[left : stop - measured_from]
            if omitted < stop:
                del context[omitted - start]
            if context:
                match["context"] = context
            if stop < end:
                return True
            remaining_bytes = byte_limit - measured_bytes
    return False


def _result_item_bytes(item: TextSearchMatch | TextSearchContext | TextSearchExcerpt) -> int:
    """Budget the wire JSON representation, including an array separator."""
    return len(json.dumps(item)) + 2


def _read_search_range(stream: BinaryIO, start: int, stop: int, allow_nul: bool) -> bytes:
    """Read an exact range from the snapshot, applying the caller's text policy."""
    stream.seek(start)
    data = stream.read(stop - start)
    if len(data) != stop - start:
        raise ValueError("Text stream changed during search.")
    if not allow_nul and b"\0" in data:
        raise ValueError("Content appears to be binary.")
    return data


def _search_excerpt(
    stream: BinaryIO,
    match: int,
    needle: bytes,
    size: int,
    allow_nul: bool,
) -> tuple[TextSearchExcerpt, dict[str, TextSearchRange]]:
    """Keep a whole-character match excerpt and any complete neighboring lines."""
    start = max(0, match - _STREAM_EXCERPT_SIDE_BYTES)
    stop = min(size, match + len(needle) + _STREAM_EXCERPT_SIDE_BYTES)
    data = _read_search_range(stream, start, min(size, stop + 1), allow_nul)
    index = match - start
    after_match = index + len(needle)
    if data[index:after_match] != needle:
        raise ValueError("Text stream changed during search.")
    left = data.rfind(b"\n", 0, index) + 1
    newline = data.find(b"\n", after_match)
    right = stop - start if newline == -1 else newline

    # A window starting partway through the file may cut its first line.
    before_lines = data[:left].split(b"\n")
    first = 1 if start else 0
    before = b"\n".join(before_lines[first:-1][-_STREAM_CONTEXT_LINES:])
    after = b""
    if newline != -1:
        after_lines = data[newline + 1 :].split(b"\n")
        if stop < size or data.endswith(b"\n"):
            after_lines.pop()
        after = b"\n".join(after_lines[:_STREAM_CONTEXT_LINES])
    context = {
        side: TextSearchRange(
            text=text.decode("utf-8"),
            start_byte=offset,
            end_byte=offset + len(text),
        )
        for side, text, offset in (
            ("before", before, start + left - 1 - len(before)),
            ("after", after, start + newline + 1),
        )
        if text
    }

    while data[left] & 0xC0 == 0x80:
        left += 1
    while right < len(data) and data[right] & 0xC0 == 0x80:
        right -= 1
    excerpt = TextSearchExcerpt(
        text=data[left:right].decode("utf-8"),
        start_byte=start + left,
        end_byte=start + right,
        match_byte=match,
    )
    return excerpt, context


def _include_stream_context(
    contexts: Iterable[tuple[TextSearchExcerpt, dict[str, TextSearchRange]]],
    remaining: int,
) -> None:
    """Spend only the bytes left after admitting matching excerpts."""
    for excerpt, context in contexts:
        # The comma and space in the result replace the braces counted here.
        context_size = len(json.dumps({"context": context}))
        if context_size <= remaining:
            excerpt["context"] = context
            remaining -= context_size


def search_text_stream(
    stream: BinaryIO,
    query: str,
    *,
    start_byte: int,
    max_results: int,
    case: TextSearchCase = "sensitive",
    allow_nul: bool = False,
    cancelled: Callable[[], bool] | None = None,
    related: Literal["query", "ending"] | None = None,
    budget: StreamSearchBudget | None = None,
) -> TextStreamSearch:
    """Find literal matches in a bounded snapshot of an authorized text stream.

    Args:
        stream (BinaryIO): Caller-owned regular file open for binary reads.
        query (str): Literal of 1 to 256 characters within a single line.
        start_byte (int): First byte at which a match may start.
        max_results (int): Positive maximum number of matching excerpts to return.
        case (TextSearchCase): Literal case strategy, matching the workspace search options.
        allow_nul (bool): Whether the stream's text can contain NUL characters.
        cancelled (Callable[[], bool] | None): Optional check for a cancelled search.
        related (Literal["query", "ending"] | None): Include bounded hits for parts of a
            sparse literal query. For a combined output search, "ending" also permits
            earlier hits for words from the stream's last line when the query gives no hits.
        budget (StreamSearchBudget | None): Byte and time allowance, shared by related scans.
            None uses the full allowance for one artifact.

    Returns:
        TextStreamSearch: Matching excerpts using original byte offsets and up to two complete
            lines on either side when the result budget permits. Includes the captured size and
            the next byte to search when a scan, result, or time limit is reached.

    Raises:
        ValueError: If the query, range, or result count is invalid, or the stream changes or
            contains non-text data in a selected range.
        InterruptedError: If the caller cancels during the scan.
    """
    if not 1 <= len(query) <= MAX_STREAM_QUERY_CHARS or "\n" in query:
        raise ValueError(f"Search requires 1 to {MAX_STREAM_QUERY_CHARS} characters on one line.")
    if max_results < 1:
        raise ValueError("Search requires a positive result limit.")
    size = os.fstat(stream.fileno()).st_size
    if not 0 <= start_byte <= size:
        raise ValueError("The search byte offset is outside the cached content.")
    chunk_bytes = constants.DEFAULT_STREAM_CHUNK_SIZE
    if start_byte and not allow_nul:
        _read_search_range(stream, 0, min(size, chunk_bytes), allow_nul)
    budget = budget or StreamSearchBudget()
    result = _scan_stream(
        stream,
        query,
        size,
        start_byte,
        max_results,
        budget,
        allow_nul,
        cancelled,
        case=case,
    )
    if related and not result["truncated"] and len(result["matches"]) <= 1:
        additional = _related_stream_matches(
            stream,
            query,
            result,
            budget,
            allow_nul,
            cancelled,
            use_ending=related == "ending",
        )
        if additional:
            result["related_matches"] = additional
    return result


def _scan_stream(
    stream: BinaryIO,
    query: str,
    size: int,
    start_byte: int,
    max_results: int,
    budget: StreamSearchBudget,
    allow_nul: bool,
    cancelled: Callable[[], bool] | None,
    *,
    case: TextSearchCase = "sensitive",
) -> TextStreamSearch:
    """Scan one literal against the size captured at the start of the search."""
    needle = query.encode("utf-8")
    pattern = _search_pattern(query, regex=False, case=case) if case != "sensitive" else None
    # Case-equivalent text can use a different number of UTF-8 bytes.
    overlap = (4 * len(query.casefold()) if pattern else len(needle)) - 1
    stop = min(size, start_byte + _STREAM_SCAN_BYTES // budget.shares)
    matches: list[TextSearchExcerpt] = []
    contexts: list[tuple[TextSearchExcerpt, dict[str, TextSearchRange]]] = []
    remaining = budget.result_bytes // budget.shares - len("[]")
    position = start_byte
    reason = "scan_limit"
    while position < stop:
        if cancelled is not None and cancelled():
            raise InterruptedError("Cached content search cancelled.")
        if time.monotonic() >= budget.deadline:
            reason = "time_limit"
            break
        end = min(stop, position + constants.DEFAULT_STREAM_CHUNK_SIZE)
        # Read enough overlap to see any match that starts before this block ends.
        data = _read_search_range(stream, position, min(size, end + overlap), allow_nul)
        if pattern:
            text = data.decode("utf-8", errors="surrogateescape")
            hit = pattern.search(text)
            found = (
                len(text[: hit.start()].encode("utf-8", errors="surrogateescape")) if hit else -1
            )
            matched = hit.group().encode("utf-8") if hit else b""
        else:
            found = data.find(needle)
            matched = needle
        if not 0 <= found < end - position:
            position = end
            continue
        position += found
        if len(matches) >= max_results:
            reason = "result_limit"
            break
        excerpt, context = _search_excerpt(stream, position, matched, size, allow_nul)
        cost = _result_item_bytes(excerpt)
        if not matches and cost > remaining:
            # A large surrounding line must not prevent the cursor from reaching this hit.
            excerpt = TextSearchExcerpt(
                text=matched.decode("utf-8"),
                start_byte=position,
                end_byte=position + len(matched),
                match_byte=position,
            )
            context = {}
            cost = _result_item_bytes(excerpt)
        if cost > remaining:
            reason = "result_limit"
            break
        matches.append(excerpt)
        if context:
            contexts.append((excerpt, context))
        remaining -= cost
        # Avoid returning hits already visible in this excerpt. Search across its trailing edge.
        position = min(stop, max(position + len(matched), excerpt["end_byte"] - overlap))

    _include_stream_context(contexts, remaining)

    result = TextStreamSearch(
        matches=matches,
        size_bytes=size,
        start_byte=start_byte,
        end_byte=position,
        truncated=position < size,
    )
    if result["truncated"]:
        result["truncation_reason"] = reason
    return result


def _related_stream_matches(
    stream: BinaryIO,
    query: str,
    literal: TextStreamSearch,
    budget: StreamSearchBudget,
    allow_nul: bool,
    cancelled: Callable[[], bool] | None,
    *,
    use_ending: bool,
) -> list[RelatedTextSearchExcerpt]:
    """Find rare terms from the query, its single hit, or an unmatched stream ending."""
    literal_bytes = len("[]") + sum(_result_item_bytes(match) for match in literal["matches"])
    remaining = min(
        _RELATED_RESULT_BYTES // budget.shares,
        budget.result_bytes // budget.shares - literal_bytes - len(', "related_matches": []'),
    )
    if remaining <= 0:
        return []

    words = dict.fromkeys(re.findall(r"\w+", query))
    if len(words) < 2:
        words = (
            dict.fromkeys(
                word
                for word in re.findall(r"\w+", literal["matches"][0]["text"])
                if word not in words
            )
            if literal["matches"]
            else {}
        )
    terms = sorted(
        (word for word in words if len(word) <= MAX_STREAM_QUERY_CHARS),
        key=len,
        reverse=True,
    )[:_RELATED_SEARCH_TERMS]
    size = literal["size_bytes"]
    scan_budget = _STREAM_SCAN_BYTES // budget.shares
    spent = size * (1 + len(terms))
    if not size or spent > scan_budget:
        return []

    candidates: list[tuple[str, int | None]] = [(term, None) for term in terms]
    sample_bytes = min(size, _STREAM_EXCERPT_SIDE_BYTES)
    if use_ending and not literal["matches"] and spent + sample_bytes + size <= scan_budget:
        if cancelled is not None and cancelled():
            raise InterruptedError("Cached content search cancelled.")
        if time.monotonic() < budget.deadline:
            sample_start = size - sample_bytes
            sample = _read_search_range(stream, sample_start, size, allow_nul).rstrip()
            preceding, newline, line = sample.rpartition(b"\n")
            if newline or not sample_start:
                line_start = sample_start + len(preceding) + len(newline)
                end_words = dict.fromkeys(re.findall(r"\w+", line.decode("utf-8")))
                limit = min(_RELATED_SEARCH_TERMS, (scan_budget - spent - sample_bytes) // size)
                end_terms = sorted(
                    (word for word in end_words if word not in words),
                    key=len,
                    reverse=True,
                )
                candidates.extend((term, line_start) for term in end_terms[:limit])

    seen = {(match["start_byte"], match["end_byte"]) for match in literal["matches"]}
    related = []
    contexts = []
    for index, (term, before) in enumerate(candidates):
        if index == len(terms) and related:
            break
        hits = _scan_stream(
            stream,
            term,
            size,
            literal["start_byte"],
            _RELATED_TERM_MATCHES,
            budget,
            allow_nul,
            cancelled,
        )
        if hits["truncated"]:
            continue
        for match in hits["matches"]:
            bounds = (match["start_byte"], match["end_byte"])
            if bounds in seen or (before is not None and match["start_byte"] >= before):
                continue
            context = match.pop("context", None)
            hit = RelatedTextSearchExcerpt(**match, term=term)
            if before is not None:
                hit["from_stream_ending"] = True
            cost = _result_item_bytes(hit)
            if cost > remaining:
                continue
            related.append(hit)
            if context:
                contexts.append((hit, context))
            remaining -= cost
            seen.add(bounds)
    _include_stream_context(contexts, remaining)
    return related


def search_text_paths(
    paths: Iterable[Path],
    query: str,
    *,
    root: Path,
    regex: bool = False,
    case: TextSearchCase = "smart",
    context_lines: int = 0,
    max_results: int = 100,
    max_bytes: int = constants.MAX_TOOL_CONTENT_BYTES,
    opener: Callable[[Path], int] | None = None,
    native_runner: Callable[[tuple[str, ...], tuple[int, ...], float], ProcessCapture | None]
    | None = None,
    revalidate: _RevalidateRead | None = None,
) -> tuple[list[TextSearchMatch], bool]:
    """Search explicit files without granting an external executable host authority.

    Args:
        paths (Iterable[Path]): Explicit visible files to search without further discovery.
        query (str): Literal text or regular expression to locate.
        root (Path): Canonical directory used for relative result paths.
        regex (bool): Whether ``query`` is a regular expression. Defaults to literal text.
        case (TextSearchCase): Case matching strategy.
        context_lines (int): Number of neighboring lines retained around every match.
        max_results (int): Maximum matching lines returned across every file.
        max_bytes (int): Maximum JSON bytes budgeted for the matches and their context.
        opener (Callable[[Path], int] | None): Policy-bound descriptor opener for direct tools,
            or None for a trusted caller using selected file identities.
        native_runner (Callable | None): Trusted read-only argv executor for searches that need
            ripgrep. It borrows the descriptors and returns None when native execution is
            unavailable. None uses the bounded in-process matcher for every search.
        revalidate (Callable[[Path, int | None], None] | None): Recheck current read policy
            before reusing a descriptor or, with None, a completed literal result. Trusted
            callers may omit policy revalidation.

    Returns:
        tuple[list[TextSearchMatch], bool]: Sorted matches and whether further matches were omitted.

    Raises:
        RuntimeError: If a pattern, selected file, or bounded search cannot be handled safely.
        PermissionError: If current policy denies reuse of a completed result.
    """
    if len(query) > _MAX_QUERY_CHARS:
        raise RuntimeError("Search pattern exceeds the length limit.")
    root = root.resolve(strict=True)
    candidates = sorted({path.resolve(strict=True) for path in paths})
    if any(not path.is_relative_to(root) for path in candidates):
        raise RuntimeError("Selected search file escaped its authorized root.")
    deadline = time.monotonic() + _SEARCH_SECONDS
    if native_runner is not None and candidates:
        result = _search_native(
            candidates,
            query,
            opener=opener,
            root=root,
            regex=regex,
            case=case,
            context_lines=context_lines,
            max_results=max_results,
            max_bytes=max_bytes,
            deadline=deadline,
            runner=native_runner,
            revalidate=revalidate,
        )
    else:
        result = _search_in_process(
            candidates,
            query,
            root=root,
            regex=regex,
            case=case,
            context_lines=context_lines,
            max_results=max_results,
            max_bytes=max_bytes,
            opener=opener,
            deadline=deadline,
        )
    if time.monotonic() >= deadline:
        raise RuntimeError(_SEARCH_TIMEOUT_MESSAGE)
    return result


def _search_pattern(query: str, *, regex: bool, case: TextSearchCase) -> re.Pattern[str]:
    """Compile an in-process pattern with the public search diagnostic."""
    flags = re.IGNORECASE if case == "insensitive" or (case == "smart" and query.islower()) else 0
    try:
        return re.compile(query if regex else re.escape(query), flags)
    except re.error as exc:
        raise RuntimeError(f"regex parse error: {exc}") from exc


def _search_in_process(
    candidates: Iterable[Path],
    query: str,
    *,
    root: Path,
    regex: bool,
    case: TextSearchCase,
    context_lines: int,
    max_results: int,
    max_bytes: int,
    deadline: float,
    opener: Callable[[Path], int] | None = None,
    selected_text: str | None = None,
    opened: dict[Path, BinaryIO] | None = None,
    revalidate: _RevalidateRead | None = None,
    completed_literals: dict[str, _CompletedLiteral] | None = None,
) -> tuple[list[TextSearchMatch], bool]:
    """Search authorized inputs and reuse current literal results in file order."""
    pattern = _search_pattern(query, regex=regex, case=case)
    results = _SearchResults(max_results, max_bytes)
    result_limit_reached = False
    for path in candidates:
        if time.monotonic() >= deadline:
            raise RuntimeError(_SEARCH_TIMEOUT_MESSAGE)
        relative = str(path.relative_to(root))
        completed = completed_literals.get(relative) if completed_literals is not None else None
        if completed is not None:
            if revalidate is not None:
                revalidate(path, None)
            current = _file_is_current(path, completed.state)
            if time.monotonic() >= deadline:
                raise RuntimeError(_SEARCH_TIMEOUT_MESSAGE)
            if current:
                if not results.add_completed_literal(relative, completed):
                    break
                continue
        previous: deque[tuple[int, str]] = deque(maxlen=context_lines)
        trailing = 0
        try:
            source = opened.get(path) if opened is not None else None
            if source is not None:
                if revalidate is not None:
                    revalidate(path, source.fileno())
                source.seek(0)
                stream = TextIOWrapper(source, encoding="utf-8", errors="replace")
            elif selected_text is None:
                descriptor = _open_search_file(path, root, opener)
                stream = os.fdopen(descriptor, "r", encoding="utf-8", errors="replace")
            else:
                stream = StringIO(selected_text)
            with stream:
                if selected_text is None:
                    if "\0" in stream.read(constants.DEFAULT_STREAM_CHUNK_SIZE):
                        continue
                    stream.seek(0)
                number = 0
                while raw := stream.readline(_MAX_LINE_CHARS + 2):
                    number += 1
                    if len(raw) > _MAX_LINE_CHARS and not raw.endswith("\n"):
                        results.truncated = True
                        while raw and not raw.endswith("\n"):
                            if time.monotonic() >= deadline:
                                raise RuntimeError(_SEARCH_TIMEOUT_MESSAGE)
                            raw = stream.readline(_MAX_LINE_CHARS + 2)
                        previous.clear()
                        trailing = 0
                        continue
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise RuntimeError(_SEARCH_TIMEOUT_MESSAGE)
                    line = raw.rstrip("\r\n")
                    try:
                        found = pattern.search(line, timeout=min(0.1, remaining))
                    except TimeoutError as exc:
                        raise RuntimeError("Search pattern exceeded its time limit.") from exc
                    if found is not None:
                        match: TextSearchMatch = {
                            "path": relative,
                            "line": number,
                            "column": found.start() + 1,
                            "text": line,
                        }
                        if not results.add_match(match, _result_item_bytes(match)):
                            result_limit_reached = True
                            break
                        if previous:
                            results.contexts[relative].update(previous)
                        trailing = context_lines
                    else:
                        if trailing:
                            results.contexts[relative][number] = line
                            trailing -= 1
                        previous.append((number, line))
        except OSError as exc:
            raise RuntimeError(f"Could not search selected file: {path}") from exc
        if result_limit_reached:
            break
    return results.finish(context_lines)


def _open_search_file(path: Path, root: Path, opener: Callable[[Path], int] | None) -> int:
    """Open a selected file through the caller's policy or a bound regular-file identity."""
    if opener is not None:
        return opener(path)
    selected = path.stat()
    return open_selected_file(root, path, (selected.st_dev, selected.st_ino))


def _small_ascii_text(data: bytes) -> bool:
    """Check the shared input bounds for equivalent ASCII literal matching."""
    return (
        len(data) <= min(_INLINE_LITERAL_MAX_BYTES, _MAX_LINE_CHARS)
        and data.isascii()
        and b"\r" not in data
    )


def _file_state(details: os.stat_result) -> _FileState:
    """Compare a selected file's identity and content state independently of access time."""
    return (
        details.st_dev,
        details.st_ino,
        details.st_mode,
        details.st_nlink,
        details.st_size,
        details.st_ctime_ns,
        details.st_mtime_ns,
    )


def _file_is_current(path: Path, state: _FileState) -> bool:
    """Confirm a completed literal input still names the same unchanged file."""
    try:
        return _file_state(path.lstat()) == state and path.resolve(strict=True) == path
    except OSError:
        return False


def _search_native(
    candidates: list[Path],
    query: str,
    *,
    root: Path,
    opener: Callable[[Path], int] | None,
    regex: bool,
    case: TextSearchCase,
    context_lines: int,
    max_results: int,
    max_bytes: int,
    deadline: float,
    runner: Callable[[tuple[str, ...], tuple[int, ...], float], ProcessCapture | None],
    revalidate: _RevalidateRead | None,
) -> tuple[list[TextSearchMatch], bool]:
    """Search selected descriptors locally when eligible or through the bounded helper."""
    results = _SearchResults(max_results, max_bytes)
    completed_paths: list[Path] = []
    literal = not regex and query.isascii() and "\0" not in query and "\n" not in query
    inline_literal = literal and len(candidates) <= _NATIVE_BATCH_SIZE
    reusable_files: dict[str, _FileState] = {}
    measured_matches: list[_MeasuredMatch] = []
    for offset in range(0, len(candidates), _NATIVE_BATCH_SIZE):
        end = offset + _NATIVE_BATCH_SIZE
        check_literal = literal and end < len(candidates)
        batch_states: dict[int, _FileState] = {}
        with ExitStack() as stack:
            selected: dict[Path, BinaryIO] = {}
            inline_snapshot: tuple[Path, bytes] | None = None
            for path in candidates[offset:end]:
                if time.monotonic() >= deadline:
                    raise RuntimeError(_SEARCH_TIMEOUT_MESSAGE)
                try:
                    descriptor = _open_search_file(path, root, opener)
                    source = stack.enter_context(os.fdopen(descriptor, "rb", buffering=0))
                    before = os.fstat(descriptor) if check_literal else None
                    head = os.read(descriptor, constants.DEFAULT_STREAM_CHUNK_SIZE)
                    if b"\0" in head:
                        source.close()
                        continue
                    if (
                        inline_literal
                        and not selected
                        and _small_ascii_text(head)
                        and len(head) == os.fstat(descriptor).st_size
                    ):
                        inline_snapshot = path, head
                    if (
                        before is not None
                        and len(head) == before.st_size
                        and _small_ascii_text(head)
                    ):
                        batch_states[descriptor] = _file_state(before)
                except OSError as exc:
                    raise RuntimeError(f"Could not search selected file: {path}") from exc
                selected[path] = source
            if not selected:
                continue
            if inline_snapshot is not None and len(selected) == 1:
                # Both matchers agree on ASCII literals and line boundaries in this view.
                path, head = inline_snapshot
                return _search_in_process(
                    [path],
                    query,
                    root=root,
                    regex=False,
                    case=case,
                    context_lines=context_lines,
                    max_results=max_results,
                    max_bytes=max_bytes,
                    deadline=deadline,
                    selected_text=head.decode("ascii"),
                )
            names = {}
            for path, source in selected.items():
                try:
                    descriptor = source.fileno()
                    os.lseek(descriptor, 0, os.SEEK_SET)
                except OSError as exc:
                    raise RuntimeError(f"Could not search selected file: {path}") from exc
                names[descriptor] = str(path.relative_to(root))
            arguments = [
                "--json",
                "--no-config",
                "--no-ignore",
                "--hidden",
                "--color=never",
                f"--max-columns={_MAX_LINE_CHARS}",
                "--max-columns-preview",
            ]
            if not regex:
                arguments.append("--fixed-strings")
            arguments.append(
                {
                    "smart": "--smart-case",
                    "sensitive": "--case-sensitive",
                    "insensitive": "--ignore-case",
                }[case],
            )
            if context_lines:
                arguments.extend(("--context", str(context_lines)))
            arguments.extend(("--regexp", query, "--", *(f"/dev/fd/{fd}" for fd in names)))
            if time.monotonic() >= deadline:
                raise RuntimeError(_SEARCH_TIMEOUT_MESSAGE)
            capture = runner(tuple(arguments), tuple(names), deadline)
            if capture is None:
                completed_literals = {
                    relative: _CompletedLiteral(state) for relative, state in reusable_files.items()
                }
                if completed_literals:
                    for entry in measured_matches:
                        if (completed := completed_literals.get(entry[0]["path"])) is not None:
                            completed.matches.append(entry)
                    for relative, lines in results.contexts.items():
                        if (completed := completed_literals.get(relative)) is not None:
                            completed.contexts = lines
                return _search_in_process(
                    chain(completed_paths, selected, candidates[end:]),
                    query,
                    root=root,
                    regex=regex,
                    case=case,
                    context_lines=context_lines,
                    max_results=max_results,
                    max_bytes=max_bytes,
                    deadline=deadline,
                    opener=opener,
                    opened=selected,
                    revalidate=revalidate,
                    completed_literals=completed_literals,
                )
            if capture.status is not ProcessCaptureStatus.COMPLETED:
                raise RuntimeError("Native search exceeded its time limit or was cancelled.")
            if capture.exit_code not in (0, 1):
                detail = (
                    capture.stderr.strip() or f"ripgrep exited with status {capture.exit_code}."
                )
                raise RuntimeError(f"regex parse error: {detail}" if regex else detail)
            completed_paths.extend(selected)
            results.truncated = capture.stdout_discarded != 0
            for raw in capture.stdout.splitlines():
                try:
                    event = json.loads(raw)
                except json.JSONDecodeError:
                    if results.truncated:
                        break
                    raise RuntimeError(
                        "Native search returned invalid structured output.",
                    ) from None
                kind = event.get("type")
                if kind not in {"match", "context"}:
                    continue
                data = event["data"]
                path_value = _rg_text(data["path"])
                relative = names.get(int(path_value.rsplit("/", 1)[-1]))
                if relative is None:
                    raise RuntimeError("Native search returned an unselected path.")
                line = _rg_text(data["lines"])
                line = line.rstrip("\r\n")
                number = data["line_number"]
                if kind == "context":
                    results.contexts[relative][number] = line
                    continue
                start = data["submatches"][0]["start"] if data["submatches"] else 0
                column = len(line.encode("utf-8")[:start].decode("utf-8", errors="replace")) + 1
                match: TextSearchMatch = {
                    "path": relative,
                    "line": number,
                    "column": column,
                    "text": line,
                }
                size = _result_item_bytes(match)
                if not results.add_match(match, size):
                    break
                if check_literal:
                    measured_matches.append((match, size))
            if results.truncated:
                break
            for descriptor, state in batch_states.items():
                if _file_state(os.fstat(descriptor)) == state:
                    reusable_files[names[descriptor]] = state
    if regex and not completed_paths:
        _search_pattern(query, regex=True, case=case)
    results.matches.sort(key=lambda item: (item["path"], item["line"], item["column"]))
    return results.finish(context_lines)
