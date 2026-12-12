"""Verify native directory metadata parsing and safe fallback."""

import os
import stat
import struct
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from loop.execution.sandbox.macos import metadata


@pytest.mark.parametrize(
    "case",
    [
        "ordinary",
        "linked",
        "foreign-device",
        "missing",
        "error",
        "truncated",
        "bad-name",
        "count-overflow",
        "row-overflow",
        "read-failure",
    ],
)
def test_native_directory_entries_use_only_complete_single_link_evidence(
    tmp_path,
    monkeypatch,
    case,
):
    """The native path includes every name and defers ambiguous entries to no-follow stat."""
    name = b"payload\0" if case != "bad-name" else b"a/b\0"
    descriptor = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    details = SimpleNamespace(st_size=8192, st_dev=os.fstat(descriptor).st_dev)
    layout = struct.Struct("=7Ii4IQI")
    expected = 0xA204000B
    entry = (
        layout.pack(
            {"truncated": 1, "row-overflow": 65_536}.get(case, layout.size + len(name)),
            expected,
            0,
            0,
            0 if case == "missing" else 1,
            0,
            int(case == "error"),
            layout.size - 28,
            len(name),
            details.st_dev + int(case == "foreign-device"),
            1,
            0,
            123,
            2 if case == "linked" else 1,
        )
        + name
    )

    def batch(_fd, _selection, output, _length, options):
        """Supply one batched record with its native returned-attribute mask."""
        assert options == 8
        output[: len(entry)] = entry
        return {"count-overflow": 32_769, "row-overflow": 2, "read-failure": -1}.get(case, 1)

    reader = Mock()
    reader.side_effect = lambda *args: batch(*args) if reader.call_count == 1 else 0
    monkeypatch.setattr(metadata, "_bulk_reader", lambda: reader)
    try:
        result = metadata.directory_inventory(10.0, lambda: 1.0)(descriptor, details)
    finally:
        os.close(descriptor)
    if case in {"error", "truncated", "bad-name", "count-overflow", "row-overflow", "read-failure"}:
        assert result is None
    else:
        assert result == [("payload", 123, case == "ordinary")]


def test_native_directory_inventory_respects_deadline_and_small_directory_fallback(
    tmp_path,
    monkeypatch,
):
    """Small directories use ordinary stat and a large inventory honors its original deadline."""
    reader = Mock()
    monkeypatch.setattr(metadata, "_bulk_reader", lambda: reader)
    descriptor = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        scan = metadata.directory_inventory(10.0, lambda: 10.0)
        assert scan(descriptor, SimpleNamespace(st_size=1)) is None
        with pytest.raises(TimeoutError, match="Alias inventory deadline expired"):
            scan(descriptor, SimpleNamespace(st_size=8192, st_dev=1))
    finally:
        os.close(descriptor)
    reader.assert_not_called()


@pytest.mark.parametrize("available", [False, True])
def test_native_directory_inventory_loads_only_an_available_system_api(
    tmp_path,
    monkeypatch,
    available,
):
    """Older platforms can fall back when the descriptor operation is unavailable."""
    function = Mock(return_value=0)
    library = SimpleNamespace(getattrlistbulk=function) if available else SimpleNamespace()
    loader = Mock(return_value=library)
    monkeypatch.setattr(metadata.ctypes, "CDLL", loader)
    metadata._bulk_reader.cache_clear()
    descriptor = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        scan = metadata.directory_inventory(10.0, lambda: 1.0)
        assert scan(descriptor, SimpleNamespace(st_size=8192, st_dev=1)) == (
            [] if available else None
        )
        assert scan(descriptor, SimpleNamespace(st_size=8192, st_dev=1)) == (
            [] if available else None
        )
    finally:
        os.close(descriptor)
        metadata._bulk_reader.cache_clear()
    loader.assert_called_once_with(None)
    assert function.call_count == (2 if available else 0)


@pytest.mark.parametrize("mode", ["loaded", "missing-image", "missing-symbol"])
def test_closing_inventory_maps_only_a_verified_private_image(tmp_path, monkeypatch, mode):
    """The closing reader uses the checked local library and supports ordinary fallback."""
    monkeypatch.setattr(metadata, "_OVERRIDES_AT_IMPORT", False)
    mapping = Mock()
    if mode == "missing-image":
        mapping.side_effect = OSError("Native image unavailable")
    elif mode == "missing-symbol":
        mapping.return_value = SimpleNamespace()
    prepare = Mock(side_effect=lambda root: root / "checked-census.dylib")
    descriptors = range(5, 5 + len(tmp_path.parts) - 1)
    ancestor = Mock(return_value=SimpleNamespace(st_uid=os.getuid(), st_mode=stat.S_IFDIR | 0o700))
    opener = Mock(side_effect=descriptors)

    monkeypatch.setattr(metadata, "prepare_census_library", prepare)
    monkeypatch.setattr(metadata, "has_extended_access_acl", Mock(return_value=False))
    monkeypatch.setattr(
        metadata,
        "os",
        SimpleNamespace(
            environ=os.environ,
            getuid=os.getuid,
            open=opener,
            fstat=ancestor,
            close=Mock(),
            fsencode=os.fsencode,
        ),
    )
    monkeypatch.setattr(metadata, "ensure_private_directory", Mock())
    monkeypatch.setattr(metadata.ctypes, "CDLL", mapping)
    monkeypatch.setattr(metadata, "_bulk_reader", lambda: None)
    try:
        reader = metadata.closing_inventory(10.0, lambda: 1.0, Mock(), (), tmp_path)
    finally:
        metadata._membership_reader.cache_clear()

    prepare.assert_called_once()
    private = prepare.call_args.args[0]
    assert private.parent == tmp_path
    assert private.name.startswith("census-")
    assert not private.exists()
    assert ancestor.call_count == len(descriptors)
    metadata.ensure_private_directory.assert_called_once_with(
        tmp_path,
        anchor=(tmp_path.parent, descriptors[-1]),
    )
    mapping.assert_called_once_with(
        str(private / "checked-census.dylib"),
        mode=metadata.ctypes.RTLD_LOCAL,
    )
    assert (reader is not None) is (mode == "loaded")


@pytest.mark.parametrize("when", ["startup", "present", "recovered"])
def test_closing_inventory_declines_loader_overrides_and_retries_transient_errors(
    tmp_path,
    monkeypatch,
    when,
):
    """Only verified loads are cached, and loader overrides never reach the native loader."""
    prepare = Mock(side_effect=[OSError("Temporary copy failure."), tmp_path / "verified.dylib"])
    loader = Mock()
    monkeypatch.setattr(metadata, "prepare_census_library", prepare)
    monkeypatch.setattr(metadata, "_library_parent", lambda _: nullcontext(7))
    monkeypatch.setattr(metadata, "ensure_private_directory", Mock())
    monkeypatch.setattr(metadata.ctypes, "CDLL", loader)
    monkeypatch.setattr(metadata, "_bulk_reader", lambda: None)
    monkeypatch.setattr(metadata, "_OVERRIDES_AT_IMPORT", when == "startup")
    if when == "present":
        monkeypatch.setenv("DYLD_LIBRARY_PATH", str(tmp_path))
    try:
        assert metadata.closing_inventory(10.0, lambda: 1.0, Mock(), (), tmp_path) is None
        loader.assert_not_called()
        if when == "recovered":
            assert metadata.closing_inventory(10.0, lambda: 1.0, Mock(), (), tmp_path)
            assert metadata.closing_inventory(10.0, lambda: 1.0, Mock(), (), tmp_path)
            assert prepare.call_count == 2
            loader.assert_called_once()
        else:
            prepare.assert_not_called()
    finally:
        metadata._membership_reader.cache_clear()


@pytest.mark.parametrize("case", ["relative", "root", "parent", "writable", "owner", "acl", "path"])
def test_closing_inventory_uses_system_reader_if_loading_ancestry_is_unsafe(monkeypatch, case):
    """An untrusted ancestor cannot supply a path for code loaded into the host process."""
    base = Path("/account/state")
    directory = {"relative": Path("account"), "root": Path("/"), "parent": base / ".."}.get(
        case,
        base,
    )
    opener = Mock(side_effect=[5, NotADirectoryError] if case == "path" else [5, 6])
    closed = Mock()
    root = SimpleNamespace(st_uid=0, st_mode=stat.S_IFDIR | 0o755)
    parent = SimpleNamespace(
        st_uid=55 if case == "owner" else 501,
        st_mode=stat.S_IFDIR | (0o775 if case == "writable" else 0o750),
    )
    monkeypatch.setattr(metadata, "_OVERRIDES_AT_IMPORT", False)
    monkeypatch.setattr(
        metadata,
        "os",
        SimpleNamespace(
            environ={},
            getuid=lambda: 501,
            open=opener,
            fstat=Mock(side_effect=[root, parent]),
            close=closed,
        ),
    )
    acl = Mock(side_effect=[False, case == "acl"])
    monkeypatch.setattr(metadata, "has_extended_access_acl", acl)
    loader = Mock()
    monkeypatch.setattr(metadata, "prepare_census_library", loader)
    read = Mock()
    monkeypatch.setattr(metadata, "_system_membership", Mock(return_value=read))

    assert metadata.closing_inventory(10.0, lambda: 1.0, Mock(), (), directory) is read
    loader.assert_not_called()
    if case in {"relative", "root", "parent"}:
        opener.assert_not_called()
        closed.assert_not_called()
    else:
        assert opener.call_args_list[1].kwargs == {"dir_fd": 5}
        assert [call.args[0] for call in closed.call_args_list] == (
            [5] if case == "path" else [5, 6]
        )


@pytest.mark.parametrize("batched", [False, True])
def test_system_closing_inventory_retains_the_same_physical_evidence(
    tmp_path,
    monkeypatch,
    batched,
):
    """The system reader preserves directories, aliases and exact guarded names."""
    (tmp_path / "ordinary").touch()
    (tmp_path / "controlled").touch()
    (tmp_path / "directory").mkdir()
    (tmp_path / "symbolic").symlink_to(tmp_path / "ordinary")
    (tmp_path / "linked").touch()
    (tmp_path / "peer").hardlink_to(tmp_path / "linked")
    layout = struct.Struct("=7Ii7IQI")
    rows = bytearray()
    expected = {}
    entries = sorted(tmp_path.iterdir())
    for path in entries:
        info = path.lstat()
        name = os.fsencode(path.name) + b"\0"
        kind = {stat.S_IFDIR: 2, stat.S_IFLNK: 5, stat.S_IFREG: 1}[stat.S_IFMT(info.st_mode)]
        directory = kind == 2
        rows.extend(
            layout.pack(
                layout.size + len(name),
                0xA207800B,
                0,
                4 if directory else 0,
                0 if directory else 1,
                0,
                0,
                layout.size - 28,
                len(name),
                info.st_dev + (path.name == "peer"),
                kind,
                info.st_uid,
                info.st_gid,
                info.st_mode,
                0,
                info.st_ino,
                0 if directory else info.st_nlink,
            ),
        )
        rows.extend(name)
        if path.name != "ordinary":
            state = (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_gid)
            expected[path.name] = state if directory else (*state, info.st_nlink)

    def batch(_fd, _selection, output, _length, options):
        """Provide complete Darwin attributes in one batch per directory read."""
        assert options == 8
        if read.call_count % 2:
            output[: len(rows)] = rows
            return len(entries)
        return 0

    read = Mock(side_effect=batch)
    monkeypatch.setattr(metadata, "_membership_reader", Mock(side_effect=OSError("No image.")))
    monkeypatch.setattr(metadata, "_bulk_reader", lambda: read)
    reader = metadata.closing_inventory(
        10.0,
        lambda: 1.0,
        lambda _path, name: name == "controlled",
        ("controlled",),
        tmp_path,
    )
    descriptor = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        details = SimpleNamespace(
            st_size=4096 if batched else 1,
            st_dev=os.fstat(descriptor).st_dev,
        )
        assert dict(reader(tmp_path, descriptor, details)) == expected
        assert dict(reader(tmp_path, descriptor, details)) == expected
    finally:
        os.close(descriptor)
    assert read.call_count == (4 if batched else 0)


@pytest.mark.parametrize("mode", ["error", "too-many", "record", "missing", "deadline"])
def test_system_closing_inventory_rejects_incomplete_native_evidence(tmp_path, monkeypatch, mode):
    """Incomplete metadata and vanished entries require a new cursor or a timed refusal."""
    layout = struct.Struct("=7Ii7IQI")
    name = b"missing\0"
    record = (
        layout.pack(
            layout.size + len(name),
            0xA207800B,
            0,
            0,
            0,
            0,
            mode == "record",
            layout.size - 28,
            len(name),
            1,
            1,
            11,
            12,
            stat.S_IFREG,
            0,
            13,
            1,
        )
        + name
    )

    def batch(_fd, _selection, output, _length, _options):
        """Supply a failed read, a bad record or a name requiring a fresh stat."""
        output[: len(record)] = record
        return {"error": -1, "too-many": 32_769}.get(mode, 1)

    monkeypatch.setattr(metadata, "_membership_reader", Mock(side_effect=OSError("No image.")))
    monkeypatch.setattr(metadata, "_bulk_reader", lambda: batch)
    reader = metadata.closing_inventory(
        10.0,
        lambda: 10.0 if mode == "deadline" else 1.0,
        Mock(),
        (),
        tmp_path,
    )
    descriptor = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        details = SimpleNamespace(st_size=4096, st_dev=1)
        if mode == "deadline":
            with pytest.raises(TimeoutError, match="Alias inventory deadline expired"):
                reader(tmp_path, descriptor, details)
        else:
            assert reader(tmp_path, descriptor, details) is None
    finally:
        os.close(descriptor)


@pytest.mark.parametrize("mode", ["missing", "deadline"])
def test_system_closing_inventory_rechecks_incomplete_small_directories(
    tmp_path,
    monkeypatch,
    mode,
):
    """Ordinary no-follow scans keep the deadline and decline vanished entries."""
    (tmp_path / "member").touch()
    monkeypatch.setattr(metadata, "_membership_reader", Mock(side_effect=OSError("No image.")))
    monkeypatch.setattr(metadata, "_bulk_reader", Mock(return_value=Mock()))
    reader = metadata.closing_inventory(
        10.0,
        lambda: 10.0 if mode == "deadline" else 1.0,
        Mock(),
        (),
        tmp_path,
    )
    descriptor = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        if mode == "deadline":
            with pytest.raises(TimeoutError, match="Alias inventory deadline expired"):
                reader(tmp_path, descriptor, SimpleNamespace(st_size=1))
        else:
            monkeypatch.setattr(metadata.os, "scandir", Mock(side_effect=FileNotFoundError))
            assert reader(tmp_path, descriptor, SimpleNamespace(st_size=1)) is None
    finally:
        os.close(descriptor)


def test_closing_inventory_filters_only_with_the_exact_guard(tmp_path, monkeypatch):
    """Preserve directory and alias evidence alongside exact named singleton evidence."""
    layout = struct.Struct("=Qi5I")
    inputs = (
        (b"folder", stat.S_IFDIR | 0o700, 1),
        (b"linked", stat.S_IFREG | 0o600, 2),
        (b"symbolic", stat.S_IFLNK | 0o755, 1),
        (b"AGENTS.md", stat.S_IFREG | 0o600, 1),
        (b".env.example", stat.S_IFREG | 0o600, 1),
    )
    packed = b"".join(
        layout.pack(inode, 1, mode, 11, 12, links, len(name)) + name
        for inode, (name, mode, links) in enumerate(inputs, 1)
    )

    def batch(descriptor, device, candidates, count, buffer, _capacity, _limit, time_left):
        """Return the projected rows as they are packed by the native library."""
        assert (descriptor, device, time_left) == (7, 1, 9.0)
        assert count == len(candidates)
        assert b"agents.md" in candidates and b"library" in candidates
        buffer[: len(packed)] = packed
        return len(packed)

    monkeypatch.setattr(metadata, "_membership_reader", lambda *_storage: batch)
    guard = Mock(side_effect=lambda _parent, name: name == "AGENTS.md")
    reader = metadata.closing_inventory(10.0, lambda: 1.0, guard, ("AGENTS.md",), tmp_path)

    expected = [
        ("folder", (1, 1, inputs[0][1], 11, 12)),
        ("linked", (1, 2, inputs[1][1], 11, 12, 2)),
        ("symbolic", (1, 3, inputs[2][1], 11, 12, 1)),
        ("AGENTS.md", (1, 4, inputs[3][1], 11, 12, 1)),
    ]
    assert reader(tmp_path, 7, SimpleNamespace(st_dev=1)) == expected
    assert reader(tmp_path, 7, SimpleNamespace(st_dev=1)) == expected
    assert [call.args for call in guard.call_args_list] == [
        (tmp_path, "AGENTS.md"),
        (tmp_path, ".env.example"),
    ] * 2


@pytest.mark.parametrize("mode", ["fallback", "bad-size", "header", "name", "empty-name"])
def test_closing_inventory_rejects_an_incomplete_native_batch(tmp_path, monkeypatch, mode):
    """A partial projection is never used as complete membership evidence."""
    layout = struct.Struct("=Qi5I")

    def read(_fd, _device, _names, _count, buffer, capacity, _limit, _seconds):
        """Supply a bounded malformed result or the native fallback code."""
        header = layout.pack(1, 1, stat.S_IFDIR, 0, 0, 1, 0 if mode == "empty-name" else 8)
        buffer[: len(header)] = header
        return {"fallback": -1, "bad-size": capacity + 1, "header": 1}.get(mode, layout.size)

    monkeypatch.setattr(metadata, "_membership_reader", lambda *_storage: read)
    reader = metadata.closing_inventory(10.0, lambda: 1.0, Mock(), (), tmp_path)
    assert reader(tmp_path, 7, SimpleNamespace(st_dev=1)) is None


@pytest.mark.parametrize("stage", ["before", "native", "after"])
def test_closing_inventory_keeps_the_original_deadline(tmp_path, monkeypatch, stage):
    """Native acceleration still refuses when its shared preparation budget expires."""
    read = Mock(return_value=-2 if stage == "native" else 0)
    monkeypatch.setattr(metadata, "_membership_reader", lambda *_storage: read)
    clock = Mock(side_effect=[10.0] if stage == "before" else [1.0, 10.0])
    reader = metadata.closing_inventory(10.0, clock, Mock(), (), tmp_path)

    with pytest.raises(TimeoutError, match="Alias inventory deadline expired"):
        reader(tmp_path, 7, SimpleNamespace(st_dev=1))
    assert read.call_count == int(stage != "before")
