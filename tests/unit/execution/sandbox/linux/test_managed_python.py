"""Verify pinned archive preparation and the isolated interpreter compatibility probe."""

import hashlib
import io
import subprocess
import tarfile
from contextlib import contextmanager, nullcontext
from http.client import InvalidURL
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from loop.execution.sandbox.linux import managed_python as module


@pytest.mark.parametrize("case", ["compatible", "old", "outside", "probe", "missing"])
def test_setup_selects_system_python_before_downloading(tmp_path, monkeypatch, case):
    """Keep the protected system interpreter when its isolated compatibility probe succeeds."""
    candidate = Path("/usr/bin/python3.14")
    protected = {
        "old": Path("/usr/bin/python3.12"),
        "outside": Path("/outside/python3.14"),
    }.get(case, candidate)
    interpreter = SimpleNamespace(path=protected, open_verified=Mock(return_value=nullcontext(7)))
    bind = Mock(
        return_value=interpreter,
        side_effect=FileNotFoundError("unavailable") if case == "missing" else None,
    )
    run = Mock(
        side_effect=subprocess.CalledProcessError(1, ["python"]) if case == "probe" else None,
    )
    managed = Mock(return_value={"qualified": b"managed"})
    monkeypatch.setattr(module, "SYSTEM_PYTHON_CANDIDATES", (candidate,))
    monkeypatch.setattr(module, "bind_host_file", bind)
    monkeypatch.setattr(module.subprocess, "run", run)
    monkeypatch.setattr(module, "prepare_receiver_python", managed)

    result = module.select_setup_python(tmp_path / "management.json")

    if case == "compatible":
        assert result == module.SetupPython(interpreter, {})
        assert run.call_args.kwargs["pass_fds"] == (7,)
        managed.assert_not_called()
    else:
        assert result == module.SetupPython(None, managed.return_value)
        assert run.call_count == (case == "probe")


@pytest.mark.parametrize("case", ["recorded", "partial", "changed"])
def test_setup_reuses_authenticated_managed_bytes(tmp_path, monkeypatch, case):
    """Use retained managed files offline and refuse bytes that changed during copying."""
    path = tmp_path / "record"
    path.touch()
    artifacts = {}
    bundle = {}
    for name in module.MANAGED_PYTHON_LIMITS:
        artifact = tmp_path / name
        artifact.parent.mkdir(parents=True, exist_ok=True)
        data = name.encode()
        artifact.write_bytes(data)
        bundle[name] = data

        @contextmanager
        def opened(source=artifact):
            """Keep the fixture descriptor available while reading archived bytes."""
            with source.open("rb") as stream:
                yield stream.fileno()

        artifacts[name] = SimpleNamespace(
            path=artifact,
            digest=hashlib.sha256(data).hexdigest(),
            open_verified=opened,
        )
    if case == "partial":
        artifacts.pop(module.MANAGED_PYTHON_LIBRARY)
    elif case == "changed":
        artifacts[module.MANAGED_PYTHON_LIBRARY].path.write_bytes(b"changed")
    monkeypatch.setattr(module, "_system_python", Mock(return_value=None))
    monkeypatch.setattr(
        module,
        "read_generation",
        Mock(return_value=(SimpleNamespace(artifacts=artifacts), None)),
    )
    download = Mock(return_value=bundle)
    monkeypatch.setattr(module, "prepare_receiver_python", download)

    if case == "changed":
        with pytest.raises(ValueError, match="bytes changed"):
            module.select_setup_python(path)
    else:
        assert module.select_setup_python(path) == module.SetupPython(None, bundle)

    assert download.call_count == (case == "partial")


@pytest.fixture
def archive(monkeypatch):
    """Review a synthetic archive without opening a network connection or executing it."""
    package = io.BytesIO()
    with tarfile.open(fileobj=package, mode="w:gz") as tar:
        for name, data in {
            "python/bin/python3.14": b"python",
            "python/lib/python3.14/encodings/__init__.py": b"source",
            "python/lib/python3.14/LICENSE.txt": b"license",
            "python/lib/python3.14/test/test_example.py": b"test",
            "python/lib/python3.14/unneeded.data": b"data",
        }.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
        directory = tarfile.TarInfo("python/lib/python3.14/encodings")
        directory.type = tarfile.DIRTYPE
        tar.addfile(directory)
    data = package.getvalue()
    opened = Mock(return_value=io.BytesIO(data))
    compiler = Mock(side_effect=lambda bundled, **_: bundled[module.MANAGED_PYTHON_LIBRARY])
    monkeypatch.setattr(
        module,
        "sys",
        SimpleNamespace(stdin=Mock(isatty=lambda: True), stdout=Mock(isatty=lambda: True)),
    )
    monkeypatch.setattr(module.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        module,
        "_ARCHIVES",
        {"x86_64": (len(data), hashlib.sha256(data).hexdigest())},
    )
    monkeypatch.setattr(module.urllib.request, "urlopen", opened)
    monkeypatch.setattr(module, "_prepare_library", compiler)
    return data, opened, compiler


@pytest.mark.parametrize("recovery", [False, True])
def test_prepare_receiver_python_relocates_verified_files(archive, recovery):
    """Retain the interpreter, needed library and license from the verified release."""
    _data, opened, compiler = archive

    prepared = module.prepare_receiver_python(recovery=recovery)

    assert prepared[module.MANAGED_PYTHON_EXECUTABLE] == b"python"
    with ZipFile(io.BytesIO(prepared[module.MANAGED_PYTHON_LIBRARY])) as library:
        assert library.namelist() == ["encodings/__init__.py", "LICENSE.txt"]
        assert library.read("encodings/__init__.py") == b"source"
    assert "/20261201/" in opened.call_args.args[0]
    assert opened.call_args.args[0].endswith(
        "x86_64-unknown-linux-gnu-install_only_stripped.tar.gz",
    )
    compiler.assert_called_once_with(prepared, recovery=recovery)


def test_prepare_receiver_python_reports_transport_failure(archive):
    """Report an invalid proxy without compiling an interpreter or displaying proxy details."""
    _data, opened, compiler = archive
    opened.side_effect = InvalidURL("private proxy value")

    with pytest.raises(OSError, match="Check the network and proxy settings") as error:
        module.prepare_receiver_python()

    assert "private proxy value" not in str(error.value)
    compiler.assert_not_called()


@pytest.mark.parametrize("change", ["length", "digest"])
def test_prepare_receiver_python_refuses_unverified_download(archive, change):
    """Only the exact release bytes may reach runtime preparation."""
    data, opened, compiler = archive
    opened.return_value = io.BytesIO(data[:-1] if change == "length" else data[:-1] + b"\xff")

    with pytest.raises(ValueError, match="differs from the reviewed archive"):
        module.prepare_receiver_python()

    compiler.assert_not_called()


@pytest.mark.parametrize("change", ["stdin", "stdout", "architecture"])
def test_prepare_receiver_python_refuses_before_fetch(archive, monkeypatch, change):
    """Preparation needs a real terminal and a reviewed architecture."""
    _data, opened, _compiler = archive
    if change == "architecture":
        monkeypatch.setattr(module.platform, "machine", lambda: "other")
        expected = OSError
    else:
        monkeypatch.setattr(getattr(module.sys, change), "isatty", lambda: False)
        expected = ValueError

    with pytest.raises(expected, match="management terminal|machine architecture"):
        module.prepare_receiver_python()

    opened.assert_not_called()


@pytest.mark.parametrize(
    "failure",
    [None, "recover", "exit", "limit", OSError, subprocess.TimeoutExpired],
)
def test_prepare_library_uses_the_staged_interpreter(monkeypatch, failure):
    """Prepare bytecode with the exact staged runtime and verify its scoped import paths."""
    prepared = {
        module.MANAGED_PYTHON_EXECUTABLE: b"python",
        module.MANAGED_PYTHON_LIBRARY: b"stdlib",
    }

    def run(argv, **kwargs):
        """Model deterministic compilation or a probe under the staged interpreter."""
        executable = Path(argv[0])
        assert executable.read_bytes() == b"python"
        assert executable.stat().st_mode & 0o777 == 0o500
        root = executable.parents[2]
        assert (root / module.MANAGED_PYTHON_DYNLOAD).is_dir()
        assert argv[1:5] == ["-I", "-S", "-B", "-c"]
        assert kwargs["env"] == {"PATH": module.os.defpath, "LC_ALL": "C"}
        assert kwargs["timeout"] == 20
        assert kwargs["check"] is True
        if failure is OSError:
            raise OSError("Exec unavailable")
        if failure is subprocess.TimeoutExpired:
            raise subprocess.TimeoutExpired(argv, 20)
        if failure == "exit":
            raise subprocess.CalledProcessError(1, argv)
        if len(argv) == 8:
            assert Path(argv[-2]).read_bytes() == b"stdlib"
            Path(argv[-1]).write_bytes(b"compiled")
        else:
            assert (root / module.MANAGED_PYTHON_LIBRARY).read_bytes() == b"compiled"
            assert "tuple(sys.path)" in argv[-1]

    process = Mock(side_effect=run)
    monkeypatch.setattr(module.subprocess, "run", process)

    if failure in {None, "recover"}:
        assert module._prepare_library(prepared, recovery=failure == "recover") == b"compiled"
        assert process.call_count == (1 if failure == "recover" else 2)
    elif failure == "limit":
        monkeypatch.setitem(module.MANAGED_PYTHON_LIMITS, module.MANAGED_PYTHON_LIBRARY, 4)
        with pytest.raises(ValueError, match="size limit"):
            module._prepare_library(prepared, recovery=False)
    else:
        with pytest.raises(OSError, match="preparation failed"):
            module._prepare_library(prepared, recovery=False)

    assert not Path(process.call_args.args[0][0]).exists()
