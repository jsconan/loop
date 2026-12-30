"""Define passive path utility models."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NotRequired, ReadOnly, Self, TypedDict

from pathspec import GitIgnoreSpec

type Scalar = str | int | float | bool | None
type IgnoreRule = tuple[Path, GitIgnoreSpec]
type IgnoreRules = dict[str, list[IgnoreRule]]
type TextSearchCase = Literal["smart", "sensitive", "insensitive"]
type RetainedSearchReference = Literal["stdout", "stderr", "result"]


class ChoiceLabel(str):
    """Keep a choice's full label and supply a shorter terminal display.

    Args:
        name (str): Full label used in menus and for exact input matching.
        compact (str): Abbreviated display label for a narrow choice line.
    """

    __slots__ = ("compact",)
    compact: str

    def __new__(cls, name: str, compact: str) -> Self:
        label = super().__new__(cls, name)
        label.compact = compact
        return label

    def __getnewargs__(self) -> tuple[str, str]:
        """Preserve both labels when copying the choice name."""
        return str(self), self.compact


@dataclass(frozen=True)
class ChoiceItem:
    """Describe one selectable prompt option.

    Args:
        index (str): Text entered to select the option.
        value (object): Value returned when the option is selected.
        name (str): Human-readable option name accepted as direct input.
        description (str | None): Optional supplementary description of the option.
            Defaults to ``None``.
    """

    index: str
    value: object
    name: str
    description: str | None = None

    @property
    def label(self) -> str:
        """Return a human-readable label for the option."""
        return f"({self.index}) {self.name}"


class TextContentRange(TypedDict):
    """Describe a textual excerpt at an exact half-open byte range."""

    content: str
    start_byte: int
    end_byte: int


class BoundedTextContent(TextContentRange):
    """Describe a bounded text page, optionally with a second excerpt from the end."""

    size_bytes: int
    included_bytes: int
    truncated: bool
    section: NotRequired[str]
    version: NotRequired[str]
    truncation_reason: NotRequired[Literal["bytes", "lines", "result_limit"]]
    requested_max_bytes: NotRequired[int]
    effective_max_bytes: NotRequired[int]
    start_line: NotRequired[int]
    end_line: NotRequired[int]
    next_start_byte: NotRequired[int]
    next_start_line: NotRequired[int]
    next_end_byte: NotRequired[int]
    direction: NotRequired[Literal["backward"]]
    tail: NotRequired[TextContentRange]


class CachedContentMetadata(TypedDict):
    """Describe persisted information used to recover an expired artifact."""

    source: str
    reloadable: bool
    allow_nul: NotRequired[bool]
    file_sources: NotRequired[tuple[str, ...] | None]
    listing_sources: NotRequired[tuple[str, ...]]


class TextSearchContext(TypedDict):
    """Describe a read-only neighboring source line that matches may share."""

    line: ReadOnly[int]
    text: ReadOnly[str]


class TextSearchMatch(TypedDict):
    """Describe one matching source line returned by text search."""

    path: str
    line: int
    column: int
    text: str
    context: NotRequired[list[TextSearchContext]]


class TextSearchRange(TypedDict):
    """Describe an excerpt and its exact original byte offsets."""

    text: str
    start_byte: int
    end_byte: int


class TextSearchExcerpt(TextSearchRange):
    """Describe a literal hit and any neighboring source excerpts."""

    match_byte: int
    context: NotRequired[dict[str, TextSearchRange]]


class RelatedTextSearchExcerpt(TextSearchExcerpt):
    """Describe related evidence from the original phrase or the captured stream."""

    term: str
    from_stream_ending: NotRequired[bool]


class TextStreamSearch(TypedDict):
    """Describe matching excerpts and the part of a stream searched for match starts."""

    matches: list[TextSearchExcerpt]
    size_bytes: int
    start_byte: int
    end_byte: int
    truncated: bool
    truncation_reason: NotRequired[Literal["scan_limit", "result_limit", "time_limit"]]
    related_matches: NotRequired[list[RelatedTextSearchExcerpt]]
