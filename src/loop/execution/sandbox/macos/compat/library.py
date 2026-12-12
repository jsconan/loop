"""Prepare the packaged macOS native compatibility library for one attempt."""

import os
import secrets
import shlex
from pathlib import Path

from .....utils.hashing import sha256_digest

HTTP_PROXY_SERVICE = "http_proxy"
_LIBRARY = Path(__file__).with_name("proxy_bridge.dylib")
_LIBRARY_SHA256 = "007338d9c93e81571e1e202168ea9451bbd7d167acfee15d9f32205cba9d7fc1"
_CENSUS_LIBRARY = Path(__file__).with_name("census.dylib")
_CENSUS_SHA256 = "679b61816264b2a07038c678e5ea0d8b8b06211f2e22a7d4075d046e535eb0c6"
_MAX_LIBRARY_BYTES = 160 * 1024


def _copy_library(source: Path, checksum: str, path: Path) -> Path:
    """Place the reviewed bytes at a fresh name owned by the caller."""
    with source.open("rb") as resource:
        contents = resource.read(_MAX_LIBRARY_BYTES)
    if sha256_digest(contents) != checksum:
        raise OSError("The packaged macOS compatibility library could not be verified.")
    with path.open("xb") as output:
        output.write(contents)
        os.fchmod(output.fileno(), 0o500)
    return path


def prepare_census_library(directory: Path) -> Path:
    """Copy the same-process directory reader into trusted private storage.

    Args:
        directory (Path): Fresh backend-owned directory for loading the verified bytes.

    Returns:
        Path: Exact verified library path.

    Raises:
        OSError: The reviewed library or the private copy is unavailable.
    """
    return _copy_library(
        _CENSUS_LIBRARY,
        _CENSUS_SHA256,
        directory / f"{secrets.token_hex(16)}.dylib",
    )


def prepare_proxy_bridge(directory: Path) -> Path:
    """Place the reviewed compatibility library in the attempt's sealed runtime assets.

    Args:
        directory (Path): Fresh backend-owned directory for the library and startup file.

    Returns:
        Path: Exact library path to expose inside Seatbelt.

    Raises:
        OSError: The reviewed library or the private copy is unavailable.
    """
    path = _copy_library(_LIBRARY, _LIBRARY_SHA256, directory / _LIBRARY.name)
    with path.with_suffix(".sh").open("x", encoding="utf-8") as startup:
        startup.write(f"export DYLD_INSERT_LIBRARIES={shlex.quote(str(path))}\n")
        os.fchmod(startup.fileno(), 0o400)
    return path
