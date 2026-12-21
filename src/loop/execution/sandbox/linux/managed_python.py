"""Prepare the pinned Python distribution for an optional Linux receiver install."""

import hashlib
import io
import os
import platform
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from http.client import HTTPException
from importlib.resources import files
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from ....constants import NATIVE_INSTALLATION_DIRECTORY
from .constants import MANAGEMENT_RECORD_NAME, PACKAGE_NAMESPACE
from .host import HostFile, bind_host_file
from .receiver_python import (
    MANAGED_PYTHON_DIRECTORY,
    MANAGED_PYTHON_DYNLOAD,
    MANAGED_PYTHON_EXECUTABLE,
    MANAGED_PYTHON_LIBRARY,
    MANAGED_PYTHON_LIMITS,
    SYSTEM_PYTHON_CANDIDATES,
    SYSTEM_PYTHON_DIRECTORIES,
)
from .records import read_generation

_RELEASE = "20261201"
_VERSION = "3.14.10"
_DISTRIBUTION = "https://github.com/astral-sh/python-build-standalone/releases/download/"
_ARCHIVES = {
    "x86_64": (36_872_459, "5fb0ad8fb10728de5e0edc7d70b816263cbeed6760cea9d0bcd9846fd2039589"),
    "aarch64": (30_820_528, "c621a9b25eeca6cd6f5d0d7c5b555c3a5d6035703986b0e14625cc181e83a34c"),
}
_STDLIB = "python/lib/python3.14/"
_EXCLUDED = {
    "__pycache__",
    "ensurepip",
    "idlelib",
    "pydoc_data",
    "site-packages",
    "test",
    "tests",
    "tkinter",
    "turtledemo",
}
_PROBE_IMPORTS = (
    "import array, ctypes, fcntl, hashlib, os, resource, select, socket, sqlite3, ssl, "
    "sys, termios, tomllib, urllib.request; "
)


@dataclass(frozen=True)
class SetupPython:
    """Keep the one interpreter chosen for a reviewed Linux setup.

    Args:
        system (HostFile | None): Authenticated system executable, or None for a managed build.
        bundle (dict[str, bytes]): Verified executable and library for a managed build.
    """

    system: HostFile | None
    bundle: dict[str, bytes]


def _system_python() -> HostFile | None:
    """Qualify a protected system interpreter and skip named older versions."""
    for candidate in SYSTEM_PYTHON_CANDIDATES:
        try:
            interpreter = bind_host_file(candidate)
            version = re.fullmatch(r"python3\.([0-9]+)", interpreter.path.name)
            if interpreter.path.parent not in SYSTEM_PYTHON_DIRECTORIES or (
                version is not None and int(version[1]) < 14
            ):
                continue
            with interpreter.open_verified() as descriptor:
                subprocess.run(
                    [
                        str(interpreter.path),
                        "-I",
                        "-S",
                        "-B",
                        "-c",
                        _PROBE_IMPORTS
                        + "sys.exit(sys.version_info < (3, 14) or not hasattr(os, 'memfd_create'))",
                    ],
                    executable=f"/proc/self/fd/{descriptor}",
                    pass_fds=(descriptor,),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env={"PATH": os.defpath, "LC_ALL": "C"},
                    timeout=10,
                    check=True,
                )
        except OSError, ValueError, subprocess.SubprocessError:
            continue
        return interpreter
    return None


def select_setup_python(
    record: Path = NATIVE_INSTALLATION_DIRECTORY / MANAGEMENT_RECORD_NAME,
) -> SetupPython:
    """Use a compatible protected system Python or prepare the verified managed build.

    Args:
        record (Path): Fixed management record from which installed managed files may be reused.

    Returns:
        SetupPython: Qualified system executable or the exact verified managed runtime.

    Raises:
        OSError: No compatible system interpreter or available managed distribution exists.
        ValueError: Protected installation authority or the managed distribution differs.
    """
    system = _system_python()
    if system is not None:
        return SetupPython(system, {})
    if record.exists() or record.is_symlink():
        installed, _authority = read_generation(record, partial=True)
        bundle = {}
        for name, limit in MANAGED_PYTHON_LIMITS.items():
            artifact = installed.artifacts.get(name)
            if artifact is None or not artifact.path.exists():
                break
            with artifact.open_verified() as descriptor:
                data = os.pread(descriptor, limit + 1, 0)
            if not 0 < len(data) <= limit or hashlib.sha256(data).hexdigest() != artifact.digest:
                raise ValueError("Recorded managed Python bytes changed during setup preparation.")
            bundle[name] = data
        else:
            return SetupPython(None, bundle)
    return SetupPython(None, prepare_receiver_python())


def _receiver_files(data: bytes) -> dict[str, bytes]:
    """Derive two deterministic runtime files from the digest-verified upstream archive."""
    library = io.BytesIO()
    with (
        tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive,
        ZipFile(library, "w") as stdlib,
    ):
        executable = archive.extractfile("python/bin/python3.14").read()
        for member in archive:
            if not member.isfile() or not member.name.startswith(_STDLIB):
                continue
            name = member.name.removeprefix(_STDLIB)
            if (name.endswith(".py") or name == "LICENSE.txt") and not _EXCLUDED.intersection(
                Path(name).parts,
            ):
                stdlib.writestr(ZipInfo(name), archive.extractfile(member).read())
    return {
        MANAGED_PYTHON_EXECUTABLE: executable,
        MANAGED_PYTHON_LIBRARY: library.getvalue(),
    }


def _prepare_library(bundled: dict[str, bytes], *, recovery: bool) -> bytes:
    """Compile the library once under the verified build and check its isolated import paths."""
    compiler = (
        files(PACKAGE_NAMESPACE)
        .joinpath("execution/sandbox/linux/resources/receiver_library.py")
        .read_text(encoding="utf-8")
    )
    with tempfile.TemporaryDirectory(prefix="loop-receiver-python-") as directory:
        root = Path(directory).resolve(strict=True)
        for name, data in bundled.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        dynload = root / MANAGED_PYTHON_DYNLOAD
        dynload.mkdir(parents=True)
        executable = root / MANAGED_PYTHON_EXECUTABLE
        executable.chmod(0o500)
        library = root / MANAGED_PYTHON_LIBRARY
        cached = root / "cached.zip"
        prefix = root / MANAGED_PYTHON_DIRECTORY
        probe = (
            _PROBE_IMPORTS
            + f"expected = ({str(library)!r}, {str(dynload.parent)!r}, {str(dynload)!r}); "
            f"incompatible = (sys.version.split()[0] != {_VERSION!r} "
            f"or sys.prefix != {str(prefix)!r} or sys.exec_prefix != sys.prefix "
            "or tuple(sys.path) != expected or not hasattr(os, 'memfd_create')); "
            "sys.exit(incompatible)"
        )
        command = [str(executable), "-I", "-S", "-B", "-c"]
        options = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "env": {"PATH": os.defpath, "LC_ALL": "C"},
            "timeout": 20,
        }
        try:
            subprocess.run([*command, compiler, str(library), str(cached)], check=True, **options)
            cached.replace(library)
            if not recovery:
                subprocess.run([*command, probe], check=True, **options)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
            raise OSError("Managed receiver Python preparation failed on this host.") from error
        with library.open("rb") as stream:
            prepared = stream.read(MANAGED_PYTHON_LIMITS[MANAGED_PYTHON_LIBRARY] + 1)
        if len(prepared) > MANAGED_PYTHON_LIMITS[MANAGED_PYTHON_LIBRARY]:
            raise ValueError("Compiled receiver Python library exceeds its size limit.")
        return prepared


def prepare_receiver_python(*, recovery: bool = False) -> dict[str, bytes]:
    """Download and authenticate the exact interpreter and qualify its host compatibility.

    Args:
        recovery (bool): Reproduce the archived library without probing host capabilities.

    Returns:
        dict[str, bytes]: Fixed archive-derived executable and relocated standard library.

    Raises:
        OSError: Download or execution fails or the architecture has no reviewed distribution.
        ValueError: The archive or executable differs from reviewed expectations.
    """
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise ValueError("Managed receiver Python requires a real management terminal.")
    architecture = platform.machine().lower()
    if architecture not in _ARCHIVES:
        raise OSError("No managed receiver Python is reviewed for this machine architecture.")
    length, digest = _ARCHIVES[architecture]
    url = (
        f"{_DISTRIBUTION}{_RELEASE}/cpython-{_VERSION}%2B{_RELEASE}-{architecture}"
        "-unknown-linux-gnu-install_only_stripped.tar.gz"
    )
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read(length + 1)
    except HTTPException as error:
        raise OSError(
            "Could not download managed receiver Python. Check the network and proxy settings.",
        ) from error
    if len(data) != length or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Downloaded receiver Python differs from the reviewed archive.")
    bundled = _receiver_files(data)
    bundled[MANAGED_PYTHON_LIBRARY] = _prepare_library(bundled, recovery=recovery)
    return bundled
