"""Define passive file-tool models."""

from typing import Literal, NotRequired, TypedDict

from ..utils import BoundedTextContent, TextSearchMatch, TextStreamSearch


class FolderEntry(TypedDict):
    """Describe a listed folder entry."""

    path: str
    type: Literal["file", "folder"]


class FileContentResult(BoundedTextContent):
    """Describe bounded text loaded from a local file."""

    path: str
    next_tool_call: NotRequired[dict]


class TextSearchResult(TypedDict):
    """Describe bounded matches from a local text search."""

    matches: list[TextSearchMatch]
    truncated: bool


class CachedContentResult(BoundedTextContent):
    """Describe bounded text loaded from a cached artifact."""

    handle: str
    source: str
    next_cursor: NotRequired[str]
    next_tool_call: NotRequired[dict]


class CachedContentSearchResult(TextStreamSearch):
    """Describe matching excerpts and continuation within a retained artifact."""

    handle: str
    guidance: str
    new_query: dict
    prefer_preview: NotRequired[bool]
    next_cursor: NotRequired[str]
    next_tool_call: NotRequired[dict]


class FetchedFileResult(TypedDict):
    """Describe a verified artifact written to private session scratch."""

    path: str
    sha256: str
    size_bytes: int
