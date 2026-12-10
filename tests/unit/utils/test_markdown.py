"""Verify local Markdown destinations and byte-exact heading ranges."""

import pytest

from loop import constants
from loop.utils import markdown_section_bounds, parse_local_markdown_link


def test_local_link_splits_components_before_decoding_path():
    """Encoded filename delimiters are independent of the heading fragment."""
    assert parse_local_markdown_link("notes/guide%20%23one.md#caf%C3%A9") == (
        "notes/guide #one.md",
        "caf%C3%A9",
    )
    assert parse_local_markdown_link("notes.md#") == ("notes.md", None)
    assert parse_local_markdown_link("notes.md#heading\ttext") == ("notes.md", "heading%09text")


@pytest.mark.parametrize(
    "destination",
    ["https://host/doc.md#part", "//host/doc.md", "///doc.md", "#part", "doc.md?query#part"],
)
def test_local_link_requires_a_local_path(destination):
    """External, query, and same-document-only links have no workspace attachment target."""
    with pytest.raises(ValueError, match="local file or directory"):
        parse_local_markdown_link(destination)


def test_markdown_range_uses_rendered_heading_text_and_original_line_endings():
    """A formatted Setext heading includes its real descendants and skips code headings."""
    selected = (
        b"*Caf&eacute;* `API` ![**Map**](image.png)\r\n"
        b"---\r\nDescription.\r\n\r\n"
        b"```markdown\r\n## Fake\r\n```\r\n\r\n"
        b"> ## Quoted\r\n\r\n"
        b"### Real child\r\nChild text.\r\n\r\n"
    )
    before = b"# Title\r\n\r\n"
    source = before + selected + b"## Next\r\nSibling.\r\n"

    start, stop = markdown_section_bounds(source, "caf%C3%A9-api-map")

    assert (start, stop) == (len(before), len(before) + len(selected))
    assert source[start:stop] == selected
    with pytest.raises(ValueError, match="anchor 'fake' was not found"):
        markdown_section_bounds(source, "fake")


def test_duplicate_anchors_skip_already_used_suffixes():
    """A generated duplicate anchor cannot reuse an earlier heading's literal anchor."""
    first = b"## Change!\nOne\n## Change-1\nTwo\n"
    last = b"## Change\nThree"

    assert markdown_section_bounds(first + last, "change-2") == (
        len(first),
        len(first + last),
    )


def test_markdown_range_requires_a_bounded_utf8_document(monkeypatch):
    """Binary and oversized documents cannot produce section snapshots."""
    monkeypatch.setattr(constants, "MAX_MARKDOWN_SECTION_BYTES", 16)

    with pytest.raises(ValueError, match="16-byte limit"):
        markdown_section_bounds(b"# Title\n" + b"x" * 16, "title")
    with pytest.raises(ValueError, match="binary"):
        markdown_section_bounds(b"# Title\0\n", "title")
    with pytest.raises(UnicodeError):
        markdown_section_bounds(b"# Title\xff\n", "title")
