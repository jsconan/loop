"""Format numeric quantities for human-readable output."""

from math import isfinite

_DECIMAL_PREFIXES = ("k", "M", "G", "T", "P", "E", "Z", "Y", "R", "Q")


def _format_scaled(value: float, *, decimals: int = 0) -> tuple[str, str]:
    """Return a display number and decimal prefix, carrying across unit boundaries."""
    magnitude = abs(value)
    if magnitude < 999.5 or (magnitude < 1000 and round(magnitude, decimals) < 1000):
        number = str(value) if isinstance(value, int) and not decimals else f"{value:.{decimals}f}"
        return number, ""
    if isinstance(value, float) and not isfinite(value):
        return str(value), ""

    numerator, denominator = magnitude.as_integer_ratio()
    hundredths = numerator * 100
    for prefix in _DECIMAL_PREFIXES:
        denominator *= 1000
        rounded, remainder = divmod(hundredths, denominator)
        # Round to nearest, breaking ties toward the even hundredth.
        twice_remainder = remainder * 2
        if twice_remainder > denominator or (twice_remainder == denominator and rounded % 2):
            rounded += 1
        if rounded < 100_000:
            break
    whole, fraction = divmod(rounded, 100)
    sign = "-" if value < 0 else ""
    number = f"{sign}{whole:,}"
    if fraction:
        number += f".{fraction:02d}".rstrip("0")
    return number, prefix


def format_bytes(size: int) -> str:
    """Render a byte size with decimal units.

    Args:
        size (int): Exact size in bytes.

    Returns:
        str: Bytes below a kilobyte, or a scaled value with up to two decimal places.
    """
    number, prefix = _format_scaled(size)
    if prefix:
        return f"{number} {prefix}B"
    return f"{number} {'byte' if size == 1 else 'bytes'}"


def format_tokens(count: float, *, decimals: int = 0) -> str:
    """Render a compact token count or rate with a decimal prefix when useful.

    Args:
        count (int | float): Token count, average count, or rate.
        decimals (int): Fractional digits for unscaled averages or rates.

    Returns:
        str: A number with up to two decimal places when scaled. Add labels at the call site.
    """
    number, prefix = _format_scaled(count, decimals=decimals)
    return number + prefix


def format_duration(seconds: float, *, decimals: int = 2) -> str:
    """Render elapsed seconds with larger time units when they apply.

    Args:
        seconds (float): Duration in seconds.
        decimals (int): Fractional digits of second precision before decomposing the duration.

    Returns:
        str: Seconds alone, or nonzero day, hour, minute and second components.
    """
    text = f"{seconds:.{decimals}f}"
    # Even at whole-second precision, values below 59.5 cannot round to a minute.
    if abs(seconds) < 59.5 or not isfinite(seconds):
        return f"{text}s"
    whole, _, fraction = text.lstrip("-").partition(".")
    remaining = int(whole)
    if remaining < 60:
        return f"{text}s"

    parts = []
    for unit, period in (("d", 86400), ("h", 3600), ("min", 60)):
        count, remaining = divmod(remaining, period)
        if count:
            parts.append(f"{count}{unit}")
    fraction = fraction.rstrip("0")
    if fraction:
        parts.append(f"{remaining}.{fraction}s")
    elif remaining:
        parts.append(f"{remaining}s")
    sign = "-" if seconds < 0 else ""
    return sign + " ".join(parts)
