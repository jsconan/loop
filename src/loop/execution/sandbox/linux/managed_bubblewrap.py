"""Fetch a reviewed fixed Bubblewrap before administrator sandbox setup."""

import fcntl
import hashlib
import io
import json
import os
import subprocess
import tarfile
import urllib.request
from http.client import HTTPException
from importlib.resources import files
from pathlib import Path

from .constants import PACKAGE_NAMESPACE
from .host import (
    bind_host_file,
    discover_tool,
    managed_bubblewrap_identity,
    require_fixed_bubblewrap,
    require_managed_bubblewrap_bytes,
)

_ARCHIVE = "https://deb.debian.org/debian/"
_UPSTREAM_VERSION = (0, 13, 1)
_VERSION = ".".join(map(str, _UPSTREAM_VERSION)) + "-1"
_MAX_DOWNLOAD_BYTES = 1024 * 1024
_LINUX_F_ADD_SEALS = 1033
_LINUX_FULL_FILE_SEALS = 0xF


def _fetch(path: str) -> bytes:
    """Fetch a bounded exact HTTPS object without accepting a mirror redirect."""
    url = _ARCHIVE + path
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            if response.url != url or response.status != 200:
                raise OSError("Managed Bubblewrap archive location changed.")
            data = response.read(_MAX_DOWNLOAD_BYTES + 1)
    except HTTPException as error:
        raise OSError(
            "Could not download managed Bubblewrap. Check the network and proxy settings.",
        ) from error
    if len(data) > _MAX_DOWNLOAD_BYTES:
        raise ValueError("Managed Bubblewrap archive object exceeds its size limit.")
    return data


def _extract_binary(package: bytes) -> bytes:
    """Extract one root-owned regular executable from a sealed reviewed Debian package."""
    tool = bind_host_file(Path("/usr/bin/dpkg-deb"))
    descriptor = os.memfd_create("loop-reviewed-bwrap-deb", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        if os.write(descriptor, package) != len(package):
            raise OSError("Incomplete reviewed Bubblewrap package staging.")
        fcntl.fcntl(descriptor, _LINUX_F_ADD_SEALS, _LINUX_FULL_FILE_SEALS)
        with tool.open_verified() as executable:
            result = subprocess.run(
                [
                    f"/proc/self/fd/{executable}",
                    "--fsys-tarfile",
                    f"/proc/self/fd/{descriptor}",
                ],
                pass_fds=(executable, descriptor),
                capture_output=True,
                timeout=10,
                check=False,
            )
    finally:
        os.close(descriptor)
    if result.returncode != 0 or len(result.stdout) > 4 * 1024 * 1024:
        raise ValueError("Reviewed Bubblewrap package cannot be extracted.")
    with tarfile.open(fileobj=io.BytesIO(result.stdout), mode="r:") as archive:
        matches = [member for member in archive if member.name == "./usr/bin/bwrap"]
        if (
            len(matches) != 1
            or not matches[0].isreg()
            or matches[0].uid != 0
            or matches[0].gid != 0
            or matches[0].mode != 0o755
        ):
            raise ValueError("Bubblewrap package executable ownership or mode changed.")
        stream = archive.extractfile(matches[0])
        if stream is None:
            raise ValueError("Bubblewrap package executable is unavailable.")
        return stream.read()


def _download_managed_bubblewrap() -> bytes:
    """Fetch exactly the package reviewed against Debian's signed archive."""
    architecture = managed_bubblewrap_identity().architecture
    manifest = json.loads(
        files(PACKAGE_NAMESPACE)
        .joinpath("execution/sandbox/linux/resources/bwrap/provenance.json")
        .read_text(encoding="utf-8"),
    )
    if manifest["archive"] != _ARCHIVE or manifest["version"] != _VERSION:
        raise ValueError("Managed Bubblewrap provenance manifest changed.")
    entry = manifest["binaries"][architecture]
    filename = f"pool/main/b/bubblewrap/bubblewrap_{_VERSION}_{architecture}.deb"
    package = _fetch(filename)
    if (
        len(package) != entry["package_size"]
        or hashlib.sha256(package).hexdigest() != entry["package_sha256"]
    ):
        raise ValueError("Downloaded Bubblewrap package differs from reviewed bytes.")
    binary = _extract_binary(package)
    if (
        len(binary) != entry["elf_size"]
        or hashlib.sha256(binary).hexdigest() != entry["elf_sha256"]
    ):
        raise ValueError("Extracted Bubblewrap differs from reviewed bytes.")
    require_managed_bubblewrap_bytes(binary)
    return binary


def selected_bubblewrap_bytes() -> bytes:
    """Select a verified system helper or fetch the reviewed Debian package by digest.

    Returns:
        bytes: Exact compatible Bubblewrap executable to copy into the protected catalog.

    Raises:
        ValueError: Required host or archive authority, artifact or ELF validation fails.
        OSError: No fixed host or downloadable qualified helper is available.
        subprocess.TimeoutExpired: Required package extraction exceeds its bound.
        tarfile.TarError: Required package contents cannot be read.
    """
    try:
        helper = discover_tool("bwrap")
    except OSError:
        helper = None
    if helper is not None:
        try:
            version = require_fixed_bubblewrap(helper)
        except ValueError:
            pass
        else:
            if version < _UPSTREAM_VERSION:
                try:
                    return _download_managed_bubblewrap()
                except OSError, ValueError, subprocess.TimeoutExpired, tarfile.TarError:
                    # The verified system helper remains usable if the optional upgrade fails.
                    pass
            with helper.open_verified() as descriptor:
                data = os.pread(descriptor, helper.identity[4] + 1, 0)
            if len(data) != helper.identity[4] or hashlib.sha256(data).hexdigest() != helper.digest:
                raise ValueError("Authenticated helper changed during catalog read.")
            return data
    return _download_managed_bubblewrap()
