"""Interpret local Markdown links and section ranges without accessing the filesystem."""

import re
from collections.abc import Sequence
from typing import cast
from urllib.parse import unquote, urlsplit

import regex
from markdown_it import MarkdownIt
from markdown_it.common.normalize_url import normalizeLink
from markdown_it.token import Token

from .. import constants

_HEADING_PUNCTUATION = regex.compile(r"[^\p{L}\p{M}\p{N}_ -]")
_LINE_ENDING = re.compile(rb"\r\n?|\n")


def markdown_link_destinations(content: str) -> frozenset[str]:
    """Collect destinations of active links from a CommonMark document.

    Args:
        content (str): Markdown source.

    Returns:
        frozenset[str]: Normalized destinations from parsed links.
    """
    return frozenset(
        cast(str, child.attrGet("href"))
        for token in MarkdownIt("commonmark").parse(content)
        for child in token.children or ()
        if child.type == "link_open"
    )


def parse_local_markdown_link(destination: str) -> tuple[str, str | None]:
    """Split a local link destination before decoding its path.

    Args:
        destination (str): Markdown link destination without its surrounding syntax.

    Returns:
        tuple[str, str | None]: Decoded file path and optional encoded heading fragment.

    Raises:
        ValueError: The destination is malformed or has no local path.
        UnicodeError: The percent-encoded path is not valid UTF-8.
    """
    normalized = normalizeLink(destination)
    link = urlsplit(normalized)
    if link.scheme or link.netloc or link.query or not link.path or normalized.startswith("//"):
        raise ValueError("Link must identify a local file or directory.")
    return unquote(link.path, errors="strict"), link.fragment or None


def markdown_section_bounds(content: bytes, fragment: str) -> tuple[int, int]:
    """Find the original byte range of a Markdown heading and its subsections.

    Args:
        content (bytes): Complete UTF-8 document within the Markdown section scan limit.
        fragment (str): Heading anchor, optionally URL-encoded, without the leading hash.

    Returns:
        tuple[int, int]: Inclusive start and exclusive end byte offsets in the original document.

    Raises:
        ValueError: The document is too large, binary, or has no heading with that anchor.
        UnicodeError: The document or the percent-encoded fragment is not valid UTF-8.
    """
    if len(content) > constants.MAX_MARKDOWN_SECTION_BYTES:
        raise ValueError(
            "Markdown section lookup exceeds the "
            f"{constants.MAX_MARKDOWN_SECTION_BYTES}-byte limit.",
        )
    if b"\0" in content:
        raise ValueError("Content appears to be binary.")
    fragment = unquote(fragment, errors="strict")
    environment = {}
    markdown = MarkdownIt("commonmark").disable("inline")
    tokens = markdown.parse(content.decode("utf-8"), environment)
    headings = [
        (token, tokens[index + 1].content)
        for index, token in enumerate(tokens)
        if token.type == "heading_open" and token.level == 0
    ]
    used = set()
    suffixes = {}
    for index, (heading, inline) in enumerate(headings):
        children = markdown.inline.parse(inline, markdown, environment, [])
        title = _heading_text(children).strip().lower()
        base = _HEADING_PUNCTUATION.sub("", title).replace(" ", "-")
        anchor = base
        suffix = suffixes.get(base, 0)
        while anchor in used:
            suffix += 1
            anchor = f"{base}-{suffix}"
        used.add(anchor)
        suffixes[base] = suffix
        if anchor == fragment:
            stop_line = next(
                (other.map[0] for other, _ in headings[index + 1 :] if other.tag <= heading.tag),
                None,
            )
            return _byte_range(content, heading.map[0], stop_line)
    raise ValueError(f"Markdown heading anchor {fragment!r} was not found.")


def _heading_text(tokens: Sequence[Token]) -> str:
    """Collect visible inline heading text without render markup."""
    parts = []
    for token in tokens:
        if token.type in {"text", "text_special", "code_inline"}:
            parts.append(token.content)
        elif token.type == "image":
            parts.append(_heading_text(token.children or ()))
    return "".join(parts)


def _byte_range(content: bytes, start_line: int, stop_line: int | None) -> tuple[int, int]:
    """Translate CommonMark line offsets without normalizing the source bytes."""
    start_byte = 0
    for line, ending in enumerate(_LINE_ENDING.finditer(content), 1):
        if line == start_line:
            start_byte = ending.end()
        if line == stop_line:
            return start_byte, ending.end()
    return start_byte, len(content)
