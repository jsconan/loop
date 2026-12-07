"""Verify exact HTTP origins shared by policy and the native mediators."""

import pytest

from loop.utils.network import normalize_egress_origin, reviewable_origin


@pytest.mark.parametrize(
    ("value", "canonical"),
    [
        ("https://EXAMPLE.com", "https://example.com"),
        ("http://example.com:8080", "http://example.com:8080"),
        ("https://[2001:db8::1]", "https://[2001:db8::1]"),
        ("http://127.0.0.1", "http://127.0.0.1"),
    ],
)
def test_egress_origin_normalizes_exact_http_authorities(value, canonical):
    """Origin grants use one stable HTTP authority without request content."""
    assert normalize_egress_origin(value) == canonical


@pytest.mark.parametrize(
    "value",
    [
        None,
        "https://x/after",
        "https://user:x@host",
        "https://host?x=1",
        "https://host#part",
        "https://host:0",
        "https://host:443",
        "https://host:99999",
        "https://001.002.003.004",
        "https://host.",
        "https://a..b",
        "https://-bad",
        "https://host%25alias",
        "ftp://host",
        "https://é.example",
        "https://" + "x" * 256,
        " https://host",
    ],
)
def test_egress_origin_rejects_ambiguous_or_unsupported_spelling(value):
    """Malformed origins never become a broader grant through URL parsing."""
    with pytest.raises(ValueError):
        normalize_egress_origin(value)


@pytest.mark.parametrize(
    ("origin", "reviewable"),
    [
        ("https://example.com", True),
        ("http://8.8.8.8", True),
        ("http://127.0.0.1", False),
        ("https://[2001:4860:4860::8888]", False),
        ("https://localhost", False),
        ("https://foo.localhost", False),
        ("https://intranet", False),
        ("https://", False),
    ],
)
def test_only_public_ipv4_candidates_are_reviewable(origin, reviewable):
    """The broker can rule out unsupported and private literals before it resolves a name."""
    assert reviewable_origin(origin) is reviewable
