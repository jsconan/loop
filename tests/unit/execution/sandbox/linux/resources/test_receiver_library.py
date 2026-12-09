"""Verify the managed standard-library cache preserves sources and checked bytecode."""

import runpy
from importlib.util import MAGIC_NUMBER, source_hash
from zipfile import ZipFile

from loop.execution.sandbox.linux.resources import receiver_library as module


def test_receiver_library_caches_sources_with_the_reviewed_build(tmp_path):
    """Generate reproducible importable bytecode and keep the original source and license."""
    source = tmp_path / "source.zip"
    first = tmp_path / "first.zip"
    second = tmp_path / "second.zip"
    program = b"VALUE = 42\n"
    with ZipFile(source, "x") as archive:
        archive.writestr("example.py", program)
        archive.writestr("LICENSE.txt", b"license")

    module.cache_library(source, first)
    module.cache_library(source, second)

    assert first.read_bytes() == second.read_bytes()
    with ZipFile(first) as archive:
        assert archive.read("example.py") == program
        assert archive.read("LICENSE.txt") == b"license"
        assert archive.read("example.pyc")[:16] == (
            MAGIC_NUMBER + b"\x03\x00\x00\x00" + source_hash(program)
        )


def test_receiver_library_executable_entry_prepares_the_named_archive(tmp_path, monkeypatch):
    """The isolated subprocess writes its cache to the explicitly selected destination."""
    source = tmp_path / "source.zip"
    destination = tmp_path / "cached.zip"
    with ZipFile(source, "x") as archive:
        archive.writestr("LICENSE.txt", b"license")
    monkeypatch.setattr(module.sys, "argv", [module.__file__, str(source), str(destination)])

    runpy.run_path(module.__file__, run_name="__main__")

    with ZipFile(destination) as archive:
        assert archive.namelist() == ["LICENSE.txt"]
