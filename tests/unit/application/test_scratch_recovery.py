"""Verify that reviewed scratch recovery creates an independent generation."""

import os
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from loop.application import ApplicationPaths
from loop.application import scratch_recovery as module
from loop.application.scratch_recovery import ScratchRecovery
from loop.models import Message
from loop.session import Session, SQLiteSessionStore
from loop.session.store import WorkingDirectoryBinding
from loop.utils import ensure_private_directory
from loop.workspace import Workspace, WorkspaceRepository


@pytest.fixture
def legacy_scratch(tmp_path, monkeypatch):
    """Provide one saved session with old device identity and a current private volume."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(module, "filesystem_uuid", lambda _: "current-volume")
    monkeypatch.setattr(module, "copy_darwin_file_data", _copy_file)
    root = tmp_path / "project"
    root.mkdir()
    paths = ApplicationPaths(tmp_path / "config", tmp_path / "data", tmp_path / "state")
    workspace = WorkspaceRepository(paths.workspace_catalog).initialize(Workspace.discover(root))
    storage = paths.for_workspace(workspace.id, root)
    store = SQLiteSessionStore(storage.sessions, workspace_id=workspace.id)
    source = paths.session_scratch / ("a" * 32) / "files"
    ensure_private_directory(source)
    (source / "draft").write_bytes(b"saved working data")
    session = Session(id="saved-session", workspace_id=workspace.id, name="Keep this name")
    session.add_message(Message(role="user", content="Saved conversation"))
    store.save(session)
    original = WorkingDirectoryBinding(
        str(source),
        source.stat().st_dev + 1,
        source.stat().st_ino,
        ordinary_names=True,
    )
    store.bind_working_directory(session.id, original)
    return SimpleNamespace(
        root=root,
        paths=paths,
        store=store,
        source=source,
        session=session,
        original=original,
    )


def _copy_file(source, destination, *, directory):
    """Copy only fixture data in portable tests, leaving the Darwin API to native smoke tests."""
    if not directory:
        os.write(destination, os.read(source, 4096))


def _discover(fixture, *, scope="workspace", session_id=None, root=None):
    """Select reviewed candidates using the effective application profile."""
    return tuple(
        ScratchRecovery.discover(
            fixture.paths,
            root or fixture.root,
            scope=scope,
            session_id=session_id,
        ),
    )


def test_reviewed_copy_preserves_history_data_and_inert_links(
    legacy_scratch,
    tmp_path,
    monkeypatch,
):
    """A legacy schema is read-only until approval, then binds only the fresh copy."""
    fixture = legacy_scratch
    content = fixture.source / "draft"
    content.chmod(0o700)
    (fixture.source / "nested").mkdir()
    (fixture.source / "nested" / "data").write_bytes(b"nested payload")
    outside = tmp_path / "outside"
    outside.write_bytes(b"foreign data")
    (fixture.source / "alias").symlink_to(outside)
    (fixture.source / "relative").symlink_to("draft")
    with closing(sqlite3.connect(fixture.store.path)) as connection, connection:
        connection.execute("ALTER TABLE working_directories DROP COLUMN volume_uuid")
        before = connection.execute("SELECT session, revision FROM sessions").fetchall()
    snapshot = fixture.store.path.read_bytes()
    audit = Mock()
    monkeypatch.setattr(module, "telemetry_audit", audit)

    (review,) = _discover(fixture, scope="user", root=tmp_path)
    assert fixture.store.path.read_bytes() == snapshot
    review.apply()

    replacement = fixture.store.working_binding(fixture.session.id)
    copied = Path(replacement.generation)
    assert copied != fixture.source
    assert replacement.matches(copied.stat().st_dev, copied.stat().st_ino, "current-volume")
    assert not replacement.ordinary_names
    assert (copied / "draft").read_bytes() == content.read_bytes()
    assert (copied / "draft").stat().st_mode & 0o777 == 0o700
    assert (copied / "nested" / "data").read_bytes() == b"nested payload"
    assert (copied / "alias").readlink() == outside
    assert (copied / "relative").readlink() == Path("draft")
    (copied / "draft").write_text("changed only in the recovered generation")
    assert content.read_bytes() == b"saved working data"
    assert outside.read_bytes() == b"foreign data"
    with closing(sqlite3.connect(fixture.store.path)) as connection:
        assert connection.execute("SELECT session, revision FROM sessions").fetchall() == before
    audit.assert_called_once_with(
        "session.working_directory.recovered",
        session_id=fixture.session.id,
    )


def test_recovery_selection_requires_a_registered_workspace_database(legacy_scratch, tmp_path):
    """A workspace scope cannot select stale paths from another profile or checkout."""
    fixture = legacy_scratch
    empty = ApplicationPaths(tmp_path / "empty-config", tmp_path / "empty-data", tmp_path / "state")
    other = tmp_path / "other-project"
    other.mkdir()
    WorkspaceRepository(fixture.paths.workspace_catalog).initialize(Workspace.discover(other))

    assert tuple(ScratchRecovery.discover(empty, other, scope="workspace", session_id=None)) == ()
    assert _discover(fixture, root=other) == ()
    assert _discover(fixture, session_id="unrelated") == ()


def test_workspace_recovery_cannot_select_an_identity_reattached_elsewhere(
    legacy_scratch,
    tmp_path,
):
    """Only the current attachment can select the session's scratch by workspace path."""
    fixture = legacy_scratch
    repository = WorkspaceRepository(fixture.paths.workspace_catalog)
    attached = tmp_path / "attached"
    attached.mkdir()
    assert repository.forget(fixture.root)
    repository.attach(attached, fixture.session.workspace_id)

    assert _discover(fixture) == ()
    (review,) = _discover(fixture, root=attached)
    assert review.source == fixture.source


def test_user_recovery_can_select_retained_workspace_storage(legacy_scratch, tmp_path, monkeypatch):
    """A retained registry ID identifies account-owned data even without a verified checkout."""
    fixture = legacy_scratch
    workspace_id = fixture.session.workspace_id
    monkeypatch.setattr(
        WorkspaceRepository,
        "maintenance_locations",
        lambda _, *, selected_root: ((workspace_id, None),) * 2,
    )

    (review,) = _discover(fixture, scope="user", root=tmp_path)

    assert review.workspace == workspace_id
    assert review.source == fixture.source
    assert _discover(fixture) == ()


def test_recovery_refuses_noncanonical_registry_ids(legacy_scratch, monkeypatch):
    """Catalog data cannot authorize a recovery outside its canonical workspace namespace."""
    fixture = legacy_scratch
    workspace_id = "AAAAAAAA-AAAA-4AAA-AAAA-AAAAAAAAAAAA"
    monkeypatch.setattr(
        WorkspaceRepository,
        "maintenance_locations",
        lambda _, *, selected_root: ((workspace_id, fixture.root),),
    )

    with pytest.raises(ValueError, match="Unverified workspace identity"):
        _discover(fixture)


@pytest.mark.parametrize(
    "kind",
    [
        "retired",
        "bound-volume",
        "inode-changed",
        "device-matches",
        "no-volume",
        "relative",
        "outside",
        "missing",
        "aliased",
        "mounted",
    ],
)
def test_recovery_excludes_unrelated_or_unverified_sources(legacy_scratch, monkeypatch, kind):
    """Only live absolute legacy bindings with an independent current volume are offered."""
    fixture = legacy_scratch
    binding = fixture.original
    if kind == "retired":
        binding = replace(binding, retired=True)
    elif kind == "bound-volume":
        binding = replace(binding, volume_uuid="recorded-volume")
    elif kind == "inode-changed":
        binding = replace(binding, inode=binding.inode + 1)
    elif kind == "device-matches":
        binding = replace(binding, device=fixture.source.stat().st_dev)
    elif kind == "no-volume":
        monkeypatch.setattr(module, "filesystem_uuid", lambda _: None)
    elif kind == "relative":
        binding = replace(binding, generation="legacy")
    elif kind == "outside":
        binding = replace(binding, generation=str(fixture.root / ("b" * 32) / "files"))
    elif kind in {"missing", "aliased"}:
        retained = fixture.source.rename(fixture.source.with_name("retained"))
        if kind == "aliased":
            fixture.source.symlink_to(retained, target_is_directory=True)
    else:
        actual = os.fstat

        def stat_mount(fd):
            """Present the files leaf as a different mounted device."""
            result = actual(fd)
            return SimpleNamespace(
                st_ino=result.st_ino,
                st_dev=result.st_dev + int(result.st_ino == binding.inode),
            )

        monkeypatch.setattr(module, "os", SimpleNamespace(fstat=stat_mount))
    fixture.store.bind_working_directory(fixture.session.id, binding)

    assert _discover(fixture) == ()
    assert fixture.store.working_binding(fixture.session.id) == binding


def test_recovery_refuses_source_replacement_after_review(legacy_scratch):
    """Approval for the observed files cannot be applied to a different directory."""
    fixture = legacy_scratch
    (review,) = _discover(fixture)
    retained = fixture.source.rename(fixture.source.with_name("retained"))
    fixture.source.mkdir(mode=0o700)

    with pytest.raises(ValueError, match="changed after review"):
        review.apply()

    assert fixture.store.working_binding(fixture.session.id) == fixture.original
    assert (retained / "draft").read_bytes() == b"saved working data"


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("link", "cannot copy a hard link or special file"),
        ("fifo", "cannot copy a hard link or special file"),
        ("foreign", "unowned or mounted entry"),
        ("unreadable", "disk full"),
        ("open-change", "Scratch storage changed during recovery"),
        ("file-change", "Scratch storage changed during recovery"),
        ("directory-change", "Scratch storage changed during recovery"),
        ("directory-replaced", "The scratch directory changed during recovery"),
        ("volume-change", "The recovery destination changed volume"),
    ],
)
def test_incomplete_recovery_preserves_original_binding(legacy_scratch, monkeypatch, kind, message):
    """Unsupported entries and interrupted copies cannot replace the original session binding."""
    fixture = legacy_scratch
    (review,) = _discover(fixture)
    sibling = fixture.source.parent
    expected_names = {sibling.name}
    if kind == "link":
        os.link(fixture.source / "draft", fixture.source / "hardlink")
    elif kind == "fifo":
        os.mkfifo(fixture.source / "pipe")
    elif kind == "foreign":
        actual = os.stat

        def stat_foreign(path, *, dir_fd=None, follow_symlinks=True):
            """Present the selected source file as owned by a different account."""
            result = actual(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)
            if path == "draft" and dir_fd is not None:
                return SimpleNamespace(st_dev=result.st_dev, st_uid=result.st_uid + 1)
            return result

        monkeypatch.setattr(module.os, "stat", stat_foreign)
    elif kind == "unreadable":
        monkeypatch.setattr(module, "copy_darwin_file_data", Mock(side_effect=OSError("disk full")))
    elif kind == "open-change":
        open_file = os.open

        def open_changed(path, flags, mode=0o777, *, dir_fd=None):
            """Change the source between directory lookup and opening its descriptor."""
            if path == "draft" and dir_fd is not None and flags & os.O_ACCMODE == os.O_RDONLY:
                (fixture.source / "draft").write_bytes(b"edited before open")
            return open_file(path, flags, mode, dir_fd=dir_fd)

        monkeypatch.setattr(module.os, "open", open_changed)
    elif kind == "volume-change":
        monkeypatch.setattr(
            module,
            "filesystem_uuid",
            lambda fd: "current-volume" if os.fstat(fd).st_ino == fixture.original.inode else None,
        )
    else:
        retained = sibling.with_name("retained")
        if kind == "directory-replaced":
            expected_names.add(retained.name)

        def copy_then_change(source, destination, *, directory):
            """Simulate changes by a writer outside the maintenance lease."""
            _copy_file(source, destination, directory=directory)
            if kind == "file-change" and not directory:
                (fixture.source / "draft").write_bytes(b"concurrent edit")
            elif kind == "directory-change" and directory:
                (fixture.source / "added").touch()
            elif kind == "directory-replaced" and directory:
                sibling.rename(retained)
                ensure_private_directory(fixture.source)

        monkeypatch.setattr(module, "copy_darwin_file_data", copy_then_change)

    with pytest.raises((ValueError, OSError), match=message):
        review.apply()

    assert fixture.store.working_binding(fixture.session.id) == fixture.original
    assert {entry.name for entry in sibling.parent.iterdir()} == expected_names


def test_recovery_discards_unused_copy_if_the_binding_changes_during_review(legacy_scratch):
    """An obsolete review cannot undo retirement or leave an unnecessary copy."""
    fixture = legacy_scratch
    (review,) = _discover(fixture)
    retired = replace(fixture.original, retired=True)
    fixture.store.bind_working_directory(fixture.session.id, retired)

    with pytest.raises(ValueError, match="binding changed"):
        review.apply()

    assert fixture.store.working_binding(fixture.session.id) == retired
    assert (fixture.source / "draft").read_bytes() == b"saved working data"
    assert list(fixture.paths.session_scratch.glob("*/files/draft")) == [fixture.source / "draft"]


def test_recovery_discards_uncommitted_copy_if_database_changes(legacy_scratch, monkeypatch):
    """A failed precommit recheck leaves only the original generation."""
    fixture = legacy_scratch
    (review,) = _discover(fixture)

    def replace_database(source, destination, *, directory):
        """Replace the reviewed database namespace while copying."""
        _copy_file(source, destination, directory=directory)
        if directory:
            path = fixture.store.path
            path.rename(path.with_suffix(".original"))
            path.touch()

    monkeypatch.setattr(module, "copy_darwin_file_data", replace_database)
    with pytest.raises(ValueError, match="Storage changed after review"):
        review.apply()

    assert list(fixture.paths.session_scratch.glob("*/files/draft")) == [fixture.source / "draft"]
    assert fixture.store.path.with_suffix(".original").is_file()
