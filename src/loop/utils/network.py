"""Validate exact HTTP origins shared by policy and native proxies."""

import ipaddress
import re
from urllib.parse import urlsplit

MAX_ORIGIN_BYTES = 255
MAX_ORIGIN_REVIEWS = 32


def normalize_egress_origin(value: str) -> str:
    """Return one unambiguous HTTP or HTTPS origin for mediated egress.

    Args:
        value (str): Absolute origin with an optional explicit TCP port.

    Returns:
        str: Lowercase ASCII origin with a canonical IP address or DNS name.

    Raises:
        ValueError: The spelling is ambiguous, contains request data, or is unsupported.
    """
    if not isinstance(value, str) or not value.isascii() or len(value) > MAX_ORIGIN_BYTES:
        raise ValueError("Mediated egress requires a bounded ASCII HTTP(S) origin.")
    try:
        parsed = urlsplit(value)
        port = parsed.port
        host = parsed.hostname
    except ValueError as error:
        raise ValueError("Invalid mediated egress origin.") from error
    if (
        parsed.scheme not in {"http", "https"}
        or host is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
        or not parsed.netloc
        or value != value.strip()
        or "%" in host
        or (port is not None and not 1 <= port <= 65535)
    ):
        raise ValueError("Mediated egress requires an HTTP(S) origin without credentials or path.")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        if (
            host.endswith(".")
            or len(host) > 253
            or any(
                not 1 <= len(label) <= 63
                or re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?", label) is None
                for label in host.split(".")
            )
            or re.fullmatch(r"[0-9.]+", host) is not None
        ):
            raise ValueError("Mediated egress host is ambiguous.") from None
        normalized = host.lower()
    else:
        normalized = f"[{address.compressed}]" if address.version == 6 else str(address)
    expected = f"{parsed.scheme}://{normalized}"
    if port is not None and port != (80 if parsed.scheme == "http" else 443):
        expected += f":{port}"
    if value.lower() != expected:
        raise ValueError("Mediated egress origin must use its canonical spelling.")
    return expected


def reviewable_origin(origin: str) -> bool:
    """Check whether an exact origin is eligible for public-route review before DNS.

    Args:
        origin (str): Canonical origin parsed by the proxy.

    Returns:
        bool: Whether the origin could use the mediator's public IPv4 route.
    """
    host = urlsplit(origin).hostname
    if host is None or host == "localhost" or host.endswith(".localhost"):
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return "." in host
    return address.version == 4 and address.is_global
