"""Verify human-readable quantities and their rounding boundaries."""

import pytest

from loop.utils import format_bytes, format_duration, format_tokens


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        (0, "0 bytes"),
        (1, "1 byte"),
        (999, "999 bytes"),
        (1000, "1 kB"),
        (1024, "1.02 kB"),
        (1235, "1.24 kB"),
        (1245, "1.24 kB"),
        (999994, "999.99 kB"),
        (999995, "1 MB"),
        (950505472, "950.51 MB"),
        (1950000000, "1.95 GB"),
        (999_995 * 10**24 - 1, "999.99 RB"),
        (999_995 * 10**24, "1 QB"),
    ],
)
def test_format_bytes_uses_decimal_units_and_carries_rounding(size, expected):
    """Keep small counts exact and use the correct unit after rounding."""
    rendered = format_bytes(size)

    assert rendered == expected


@pytest.mark.parametrize(
    ("count", "decimals", "expected"),
    [
        (0, 0, "0"),
        (999, 0, "999"),
        (999.49, 0, "999"),
        (999.5, 0, "1k"),
        (999.94, 1, "999.9"),
        (999.95, 1, "1k"),
        (59, 1, "59.0"),
        (59.25, 1, "59.2"),
        (125000, 0, "125k"),
        (1357.5, 1, "1.36k"),
        (1014.9999999999999, 1, "1.01k"),
        (-1015.0, 1, "-1.02k"),
        (1025.0, 1, "1.02k"),
        (999995, 0, "1M"),
        (2_000_000_000, 0, "2G"),
        (10**33, 0, "1,000Q"),
        (float("inf"), 1, "inf"),
        (float("nan"), 1, "nan"),
    ],
)
def test_format_tokens_keeps_counts_and_rates_readable(count, decimals, expected):
    """Scale token measurements without losing their unit or requiring a float conversion."""
    rendered = format_tokens(count, decimals=decimals)

    assert rendered == expected


@pytest.mark.parametrize(
    ("seconds", "decimals", "expected"),
    [
        (0, 2, "0.00s"),
        (0.001, 3, "0.001s"),
        (59.49, 0, "59s"),
        (59.5, 0, "1min"),
        (59.994, 2, "59.99s"),
        (59.999, 2, "1min"),
        (-59.999, 2, "-1min"),
        (60.125, 3, "1min 0.125s"),
        (356, 2, "5min 56s"),
        (3599.999, 2, "1h"),
        (86399.999, 2, "1d"),
        (90061.5, 2, "1d 1h 1min 1.5s"),
        (float("inf"), 2, "infs"),
    ],
)
def test_format_duration_carries_seconds_into_larger_units(seconds, decimals, expected):
    """Preserve subsecond precision and carry rounding into minutes, hours, and days."""
    rendered = format_duration(seconds, decimals=decimals)

    assert rendered == expected
