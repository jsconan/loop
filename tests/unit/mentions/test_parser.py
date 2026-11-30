"""Tests for exact mention parsing."""

from loop.mentions.models import Mention
from loop.mentions.parser import parse_mentions


def test_parser_finds_longest_exact_candidates_with_safe_boundaries():
    """Parsing prefers exact longest values and ignores email-like and unknown marker text."""
    text = "Email a@b.test, use $code, inspect (@my file.py), ignore $unknown."

    assert parse_mentions(
        text,
        {"@": ("my", "my file.py"), "$": ("code",)},
    ) == (
        Mention("$", "code", 20, 25),
        Mention("@", "my file.py", 36, 47),
    )


def test_parser_accepts_start_whitespace_and_punctuation_boundaries():
    """Mentions work at input start and after whitespace while requiring a valid end boundary."""
    assert parse_mentions("@file.py next $skill!", {"@": ("file.py",), "$": ("skill",)}) == (
        Mention("@", "file.py", 0, 8),
        Mention("$", "skill", 14, 20),
    )
    assert parse_mentions("prefix@file.py @file.pyx", {"@": ("file.py",)}) == ()


def test_parser_decodes_exact_bounded_mentions_and_preserves_legacy_matching():
    """Delimited syntax disambiguates spaces and escaped delimiters without breaking bare names."""
    text = r"Use $[code] review, $[code review], and @[docs/a\]b\\c.md]."

    assert parse_mentions(
        text,
        {"$": ("code", "code review"), "@": (r"docs/a]b\c.md",)},
    ) == (
        Mention("$", "code", 4, 11),
        Mention("$", "code review", 20, 34),
        Mention("@", r"docs/a]b\c.md", 40, 58),
    )
    assert parse_mentions("$[unknown] $[unclosed", {"$": ("unknown skill",)}) == (
        Mention("$", "unknown", 0, 10),
    )

    assert parse_mentions(
        r'''$"double \" quote" $'single \' quote' @"back\\slash.md"''',
        {"$": ('double " quote', "single ' quote"), "@": (r"back\slash.md",)},
    ) == (
        Mention("$", 'double " quote', 0, 18),
        Mention("$", "single ' quote", 19, 37),
        Mention("@", r"back\slash.md", 38, 55),
    )


def test_parser_resolves_markdown_link_destinations():
    """Markdown mention links resolve exact destinations and include the full link span."""
    text = r"Read @[guide](docs/guide.md), @[API docs](docs/api_(v2).md), and @[x](a\(b\).md)."

    assert parse_mentions(
        text,
        {"@": ("docs/guide.md", "docs/api_(v2).md", "a(b).md")},
    ) == (
        Mention("@", "docs/guide.md", 5, 28),
        Mention("@", "docs/api_(v2).md", 30, 59),
        Mention("@", "a(b).md", 65, 80),
    )


def test_parser_accepts_explicit_unknown_targets_but_rejects_malformed_destinations():
    """Explicit targets reach handler validation while malformed destinations remain text."""
    assert parse_mentions(
        "@[name](unknown) @[name](path with spaces) @[name](unclosed",
        {"@": ("name",)},
    ) == (Mention("@", "unknown", 0, 16),)


def test_parser_marks_ordinary_markdown_links_as_optional_mentions():
    """Ordinary links resolve optionally while images and malformed links remain ordinary text."""
    text = (
        "Read [guide](docs/guide.md), ![image](image.png), [label] text, "
        "[bad](path with spaces), and [unclosed"
    )

    assert parse_mentions(text, {"@": ()}, optional_link_marker="@") == (
        Mention("@", "docs/guide.md", 5, 27, required=False),
    )


def test_parser_keeps_markdown_images_literal_with_an_exclamation_marker():
    """Markdown images stay literal while bracketed mentions and ordinary links still resolve."""
    text = "![Preview](image.png) ![notes.txt] [Guide](guide.txt)"

    mentions = parse_mentions(text, {"!": ()}, optional_link_marker="!")

    assert [(item.value, item.required) for item in mentions] == [
        ("notes.txt", True),
        ("guide.txt", False),
    ]
