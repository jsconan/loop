"""Verify the reviewed and installed Python launcher authority."""

import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from loop.execution.sandbox.linux import receiver_python as module


def test_python_artifacts_record_the_protected_system_choice(tmp_path):
    """A qualified system Python creates a launcher without distributing an interpreter."""
    executable = Path("/usr/bin/python3.14")

    contents = module.python_artifacts(tmp_path, executable, {})

    assert contents[module.PYTHON_PATH_FILENAME] == b"/usr/bin/python3.14\n"
    assert set(contents) == {module.PYTHON_LAUNCHER_FILENAME, module.PYTHON_PATH_FILENAME}
    assert b"python=/usr/bin/python3.14\n" in contents[module.PYTHON_LAUNCHER_FILENAME]


def test_python_artifacts_bind_the_managed_executable_and_library(tmp_path):
    """The managed launcher verifies both exact artifacts before starting Python."""
    bundle = {name: name.encode() for name in module.MANAGED_PYTHON_LIMITS}

    contents = module.python_artifacts(tmp_path, None, bundle)

    assert {name: contents[name] for name in bundle} == bundle
    expected = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in bundle.items()
    )
    assert contents[module.PYTHON_CHECKSUM_FILENAME] == expected.encode()


@pytest.mark.parametrize(
    ("path", "bundled"),
    [(None, {}), (Path("/usr/bin/python3.14"), {"other": b"x"}), (Path("/private/python"), {})],
)
def test_python_artifacts_refuse_an_invalid_choice(tmp_path, path, bundled):
    """Missing managed assets or an out-of-scope system path cannot become launch authority."""
    with pytest.raises(ValueError, match="Invalid reviewed"):
        module.python_artifacts(tmp_path, path, bundled)


@pytest.fixture
def installation(tmp_path):
    """Expose a disposable record binding without reading the local system interpreter."""
    path = tmp_path / "python-path"
    path.write_bytes(b"/usr/bin/python3.14\n")

    @contextmanager
    def open_verified(**kwargs):
        """Return the selection only through its bound descriptor."""
        assert kwargs["deadline"] == 50
        with path.open("rb") as stream:
            yield stream.fileno()

    return SimpleNamespace(
        artifacts={
            module.PYTHON_PATH_FILENAME: SimpleNamespace(
                identity=(0, 0, 0, 0, path.stat().st_size),
                open_verified=open_verified,
            ),
        },
    ), path


def test_installed_python_binds_the_original_system_path(installation, monkeypatch):
    """Revalidate the selected system location for a new attempt."""
    installed, _path = installation
    bound = SimpleNamespace(path=Path("/usr/bin/python3.14"))
    bind = Mock(return_value=bound)
    monkeypatch.setattr(module, "bind_host_file", bind)

    assert module.installed_python(installed, 50) is bound
    bind.assert_called_once_with(bound.path, deadline=50)


@pytest.mark.parametrize("change", ["absent", "size", "spelling", "outside", "alias"])
def test_installed_python_rejects_an_invalid_system_selection(installation, monkeypatch, change):
    """Refuse missing authority, oversized or noncanonical paths and replaced aliases."""
    installed, path = installation
    bind = Mock(return_value=SimpleNamespace(path=Path("/usr/bin/python3.15")))
    monkeypatch.setattr(module, "bind_host_file", bind)
    if change == "absent":
        installed.artifacts.clear()
    elif change == "size":
        installed.artifacts[module.PYTHON_PATH_FILENAME].identity = (0, 0, 0, 0, 1_025)
    elif change == "spelling":
        path.write_bytes(b"/usr/bin//python3.14\n")
    elif change == "outside":
        path.write_bytes(b"/outside/python3.14\n")

    with pytest.raises(ValueError, match="Python"):
        module.installed_python(installed, 50)

    assert bind.call_count == (change == "alias")


@pytest.mark.parametrize("change", [None, "path", "library"])
def test_installed_python_authenticates_the_selected_managed_pair(installation, change):
    """Use only the originally recorded managed interpreter and library."""
    installed, path = installation
    executable = path.parent / module.MANAGED_PYTHON_EXECUTABLE
    path.write_bytes(os.fsencode(executable) + b"\n")
    bound = SimpleNamespace(path=path if change == "path" else executable)
    installed.artifacts[module.MANAGED_PYTHON_EXECUTABLE] = bound
    if change != "library":
        installed.artifacts[module.MANAGED_PYTHON_LIBRARY] = object()

    if change is None:
        assert module.installed_python(installed, 50) is bound
    else:
        with pytest.raises(ValueError, match="reviewed selection"):
            module.installed_python(installed, 50)
