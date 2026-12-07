"""Verify preparation of the packaged macOS compatibility library."""

import stat

import pytest

from loop.execution.sandbox.macos.compat import library


def test_prepare_census_library_copies_only_the_verified_witness_reader(tmp_path):
    """The host gets a private copy of the signed census image."""
    prepared = library.prepare_census_library(tmp_path)
    assert prepared.parent == tmp_path and prepared.suffix == ".dylib"
    assert len(prepared.stem) == 32
    assert prepared.read_bytes()[:4] == b"\xca\xfe\xba\xbe"
    assert stat.S_IMODE(prepared.stat().st_mode) == 0o500
    assert tuple(tmp_path.iterdir()) == (prepared,)
    assert library.prepare_census_library(tmp_path) != prepared


def test_prepare_proxy_bridge_copies_the_packaged_asset_into_owned_storage(tmp_path):
    """The library is a private copy and never replaces an existing path."""
    prepared = library.prepare_proxy_bridge(tmp_path)

    assert prepared.parent == tmp_path
    assert prepared.read_bytes()[:4] == b"\xca\xfe\xba\xbe"
    assert stat.S_IMODE(prepared.stat().st_mode) == 0o500
    startup = prepared.with_suffix(".sh")
    assert startup.read_text() == f"export DYLD_INSERT_LIBRARIES={prepared}\n"
    assert stat.S_IMODE(startup.stat().st_mode) == 0o400
    with pytest.raises(FileExistsError):
        library.prepare_proxy_bridge(tmp_path)


def test_prepare_proxy_bridge_rejects_modified_library(tmp_path, monkeypatch):
    """A different packaged file cannot enter the sandbox runtime."""
    package = tmp_path / "modified.dylib"
    package.write_bytes(b"not the reviewed bridge")
    target = tmp_path / "attempt"
    target.mkdir()
    monkeypatch.setattr(library, "_LIBRARY", package)

    with pytest.raises(OSError, match="could not be verified"):
        library.prepare_proxy_bridge(target)

    assert not list(target.iterdir())
