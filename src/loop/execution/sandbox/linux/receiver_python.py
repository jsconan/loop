"""Publish and resolve the interpreter selected for a protected Linux generation."""

import hashlib
import os
import shlex
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

from .constants import PACKAGE_NAMESPACE
from .host import HostFile, bind_host_file

if TYPE_CHECKING:
    from .installation import GenerationLifecycle

PYTHON_LAUNCHER_FILENAME = "loop-python"
PYTHON_PATH_FILENAME = "python-path"
PYTHON_CHECKSUM_FILENAME = "python.sha256"
SYSTEM_PYTHON_PATH = Path("/usr/bin/python3")
SYSTEM_PYTHON_CANDIDATES = (Path("/usr/bin/python3.14"), SYSTEM_PYTHON_PATH)
SYSTEM_PYTHON_DIRECTORIES = (Path("/usr/bin"), Path("/bin"))
MANAGED_PYTHON_DIRECTORY = "receiver-python"
MANAGED_PYTHON_EXECUTABLE = f"{MANAGED_PYTHON_DIRECTORY}/bin/python3.14"
MANAGED_PYTHON_LIBRARY = f"{MANAGED_PYTHON_DIRECTORY}/lib/python314.zip"
MANAGED_PYTHON_DYNLOAD = f"{MANAGED_PYTHON_DIRECTORY}/lib/python3.14/lib-dynload"
MANAGED_PYTHON_LANDMARK = f"{MANAGED_PYTHON_DYNLOAD}/.loop-stdlib"
MANAGED_PYTHON_LIMITS = {
    MANAGED_PYTHON_EXECUTABLE: 32 * 1024 * 1024,
    MANAGED_PYTHON_LIBRARY: 12 * 1024 * 1024,
}
REGISTRATION_FD_ENVIRONMENT_VARIABLE = "LOOP_NATIVE_REGISTRATION_FD"
_MAX_PYTHON_PATH_BYTES = 1_024


def python_artifacts(
    directory: Path,
    interpreter: Path | None,
    bundled: dict[str, bytes],
) -> dict[str, bytes]:
    """Render the immutable launcher and exact interpreter choice for reviewed installation.

    Args:
        directory (Path): Canonical target of the protected generation.
        interpreter (Path | None): Qualified system interpreter, or None for a managed runtime.
        bundled (dict[str, bytes]): Both verified managed assets, or empty for a system install.

    Returns:
        dict[str, bytes]: Launcher, path selection and any managed assets and their checksum list.

    Raises:
        ValueError: The interpreter and bundle do not describe one complete runtime choice.
    """
    if interpreter is None:
        if bundled.keys() != MANAGED_PYTHON_LIMITS.keys():
            raise ValueError("Invalid reviewed managed Python inventory.")
        executable = directory / MANAGED_PYTHON_EXECUTABLE
        checksum_file = str(directory / PYTHON_CHECKSUM_FILENAME)
        checksums = "".join(
            f"{hashlib.sha256(bundled[name]).hexdigest()}  {name}\n"
            for name in MANAGED_PYTHON_LIMITS
        )
        contents = {
            **bundled,
            MANAGED_PYTHON_LANDMARK: b"",
            PYTHON_CHECKSUM_FILENAME: checksums.encode("ascii"),
        }
    else:
        if bundled or interpreter.parent not in SYSTEM_PYTHON_DIRECTORIES:
            raise ValueError("Invalid reviewed system Python selection.")
        executable = interpreter
        checksum_file = ""
        contents = {}
    launcher = (
        files(PACKAGE_NAMESPACE)
        .joinpath("execution/sandbox/linux/resources/python_launcher.sh")
        .read_text(encoding="utf-8")
    )
    contents[PYTHON_PATH_FILENAME] = f"{executable}\n".encode("ascii")
    contents[PYTHON_LAUNCHER_FILENAME] = (
        "#!/bin/sh\nset -eu\nPATH=/usr/bin:/bin\nLC_ALL=C\nexport PATH LC_ALL\n"
        f"root={shlex.quote(str(directory))}\n"
        f"python={shlex.quote(str(executable))}\n"
        f"checksum_file={shlex.quote(checksum_file)}\n" + launcher
    ).encode("ascii")
    return contents


def installed_python(installed: GenerationLifecycle, deadline: float) -> HostFile:
    """Bind the protected interpreter selected by the authenticated installation.

    Args:
        installed (GenerationLifecycle): Original authenticated installed generation.
        deadline (float): Original preparation deadline.

    Returns:
        HostFile: Managed artifact or protected compatible system binary.

    Raises:
        ValueError: The interpreter selection is missing or differs from protected authority.
        OSError: Original interpreter files cannot be inspected.
    """
    selection = installed.artifacts.get(PYTHON_PATH_FILENAME)
    if selection is None or not 1 < selection.identity[4] <= _MAX_PYTHON_PATH_BYTES:
        raise ValueError("Installed Python selection is unavailable; use /sandbox refresh.")
    with selection.open_verified(deadline=deadline) as descriptor:
        data = os.pread(descriptor, _MAX_PYTHON_PATH_BYTES + 1, 0)
    path = Path(data.decode("ascii").removesuffix("\n"))
    if data != f"{path}\n".encode("ascii"):
        raise ValueError("Installed Python selection has an invalid path.")
    managed = installed.artifacts.get(MANAGED_PYTHON_EXECUTABLE)
    if managed is not None:
        if managed.path != path or MANAGED_PYTHON_LIBRARY not in installed.artifacts:
            raise ValueError("Installed managed Python differs from the reviewed selection.")
        return managed
    if path.parent not in SYSTEM_PYTHON_DIRECTORIES:
        raise ValueError("Installed system Python lies outside the protected system binaries.")
    interpreter = bind_host_file(path, deadline=deadline)
    if interpreter.path != path:
        raise ValueError("Installed system Python aliases another path; use /sandbox refresh.")
    return interpreter
