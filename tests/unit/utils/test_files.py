"""Tests for general filesystem mutation utilities."""

import os
from unittest.mock import MagicMock

import pytest

from loop.utils.files import (
    create_binary_file,
    is_binary_file,
    is_sqlite_storage_path,
    write_text_atomically,
)
from loop.utils.hashing import sha256_digest


def publish_file(publish):
    """Publish test data once the filesystem utility has verified its file slot."""
    publish()


@pytest.mark.parametrize("field", ["expected_parent_device", "expected_parent_inode"])
def test_atomic_write_checks_individually_supplied_parent_identity(tmp_path, field):
    """A single captured parent identity component remains an enforced precondition."""
    target = tmp_path / "new"
    with pytest.raises(RuntimeError, match="parent changed"):
        write_text_atomically(target, "content", expected_digest=None, **{field: -1})
    assert not target.exists()


def test_is_binary_file_detects_nul_bytes_within_its_bounded_probe(tmp_path):
    """Binary detection distinguishes NUL-marked prefixes from ordinary UTF-8 text."""
    binary = tmp_path / "binary.dat"
    binary.write_bytes(b"text\0binary")
    text = tmp_path / "text.txt"
    text.write_text("ordinary text", encoding="utf-8")

    assert is_binary_file(binary) is True
    assert is_binary_file(text, probe_bytes=4) is False


def test_sqlite_storage_paths_reserve_sidecar_names_before_sqlite_opens_them(tmp_path):
    """Protect alternate spellings of sidecars within the managed database directory."""
    state = tmp_path / "state"
    state.mkdir()
    database = state / "app.db"
    database.touch()
    sidecar = state / "APP.DB-WAL"

    assert not sidecar.exists()
    assert is_sqlite_storage_path(sidecar, database)
    assert not is_sqlite_storage_path(tmp_path / sidecar.name, database)
    assert not is_sqlite_storage_path(tmp_path / "missing" / sidecar.name, database)


def test_create_binary_file_never_replaces_an_existing_destination(tmp_path):
    """Publish completed bytes exclusively and remove provisional data when publication fails."""
    info = tmp_path.stat()
    identity = (info.st_dev, info.st_ino)
    stage = tmp_path / "stage"
    stage.mkdir(mode=0o700)
    target = tmp_path / "artifact"
    with create_binary_file(target, identity, stage, commit=publish_file) as output:
        output.write(b"\0artifact")
        assert not target.exists()
    assert target.read_bytes() == b"\0artifact"
    with (
        pytest.raises(RuntimeError, match="creation was cancelled"),
        create_binary_file(target, identity, stage, commit=publish_file) as output,
    ):
        output.write(b"different")
    assert list(stage.iterdir()) == []
    assert target.read_bytes() == b"\0artifact"


@pytest.mark.parametrize("change", ["parent", "linked", "replaced"])
def test_create_binary_file_rejects_rebound_authority(tmp_path, change):
    """A changed directory or staged inode cannot publish bytes to the selected name."""
    parent = tmp_path / "parent"
    parent.mkdir()
    info = parent.stat()
    stage = tmp_path / "stage"
    stage.mkdir(mode=0o700)
    with (
        pytest.raises(RuntimeError, match="changed"),
        create_binary_file(
            parent / "artifact",
            (info.st_dev, info.st_ino),
            stage,
            commit=publish_file,
        ) as output,
    ):
        output.write(b"bytes")
        temporary = next(stage.iterdir())
        if change == "parent":
            parent.rename(tmp_path / "original")
            parent.mkdir()
        elif change == "linked":
            (parent / "linked").hardlink_to(temporary)
        else:
            temporary.unlink()
            temporary.write_bytes(b"foreign")
    assert not (parent / "artifact").exists()
    if change == "replaced":
        assert temporary.read_bytes() == b"foreign"


@pytest.mark.parametrize("reason", ["device", "permissions"])
def test_create_binary_file_requires_protected_staging_on_the_target_device(tmp_path, reason):
    """Refuse publication if the staging directory has no private compatible authority."""
    target = tmp_path / "target"
    stage = tmp_path / "stage"
    stage.mkdir(mode=0o700)
    info = tmp_path.stat()
    if reason == "permissions":
        stage.chmod(0o770)
    device = info.st_dev + (reason == "device")
    with (
        pytest.raises(OSError, match="not privately controlled on this device"),
        create_binary_file(target, (device, info.st_ino), stage, commit=publish_file),
    ):
        pytest.fail("An unqualified staging directory opened")
    assert not target.exists() and list(stage.iterdir()) == []


def test_write_text_atomically_creates_and_replaces_expected_files(tmp_path):
    """Atomic text writes exclusively create new files and replace approved content."""
    target = tmp_path / "target.txt"

    write_text_atomically(target, "created", expected_digest=None)
    digest = sha256_digest(target.read_bytes())
    write_text_atomically(target, "replaced", expected_digest=digest)

    assert target.read_text(encoding="utf-8") == "replaced"


def test_write_text_atomically_preserves_existing_permission_bits(tmp_path):
    """Atomic replacement copies regular-file permission bits to staged content."""
    target = tmp_path / "executable"
    target.write_text("old", encoding="utf-8")
    target.chmod(0o755)
    digest = sha256_digest(target.read_bytes())

    write_text_atomically(target, "new", expected_digest=digest)

    assert target.stat().st_mode & 0o777 == 0o755


def test_atomic_replacement_requires_current_alias_accounting(tmp_path):
    """A linked destination needs a current bound timestamp and preserves the other inode name."""
    target = tmp_path / "target"
    target.write_text("ordinary")
    alias = tmp_path / "alias"
    alias.hardlink_to(target)
    digest = sha256_digest(b"ordinary")
    status = target.stat()
    for changes in (
        {},
        {"expected_ctime_ns": status.st_ctime_ns},
        {"expected_ctime_ns": -1, "expected_link_count": status.st_nlink},
        {"expected_ctime_ns": status.st_ctime_ns, "expected_link_count": -1},
    ):
        with pytest.raises(RuntimeError, match="replacement was cancelled"):
            write_text_atomically(target, "new", expected_digest=digest, **changes)
    write_text_atomically(
        target,
        "new",
        expected_digest=digest,
        expected_device=status.st_dev,
        expected_inode=status.st_ino,
        expected_ctime_ns=status.st_ctime_ns,
        expected_link_count=status.st_nlink,
    )
    assert target.read_text() == "new"
    assert alias.read_text() == "ordinary"


def test_write_text_atomically_rejects_changed_creation_and_replacement_targets(tmp_path):
    """Atomic text writes fail closed when destination state differs from the precondition."""
    target = tmp_path / "target.txt"
    target.write_text("existing", encoding="utf-8")

    with pytest.raises(RuntimeError, match="creation was cancelled"):
        write_text_atomically(target, "new", expected_digest=None)
    with pytest.raises(RuntimeError, match="replacement was cancelled"):
        write_text_atomically(target, "new", expected_digest="wrong")

    assert target.read_text(encoding="utf-8") == "existing"


def test_write_text_atomically_rejects_a_disappeared_replacement_target(tmp_path):
    """A destination removed after approval is normalized as failed replacement state."""
    target = tmp_path / "target.txt"
    target.write_text("approved", encoding="utf-8")
    digest = sha256_digest(target.read_bytes())
    target.unlink()

    with pytest.raises(RuntimeError, match="replacement was cancelled"):
        write_text_atomically(target, "new", expected_digest=digest)

    assert not target.exists()


def test_write_text_atomically_rejects_missing_and_rebound_parent_directories(tmp_path):
    """Atomic writes validate parent directory identity before staging any content."""
    missing_target = tmp_path / "missing" / "target"
    with pytest.raises(RuntimeError, match="parent changed"):
        write_text_atomically(missing_target, "new", expected_digest=None)

    target = tmp_path / "target"
    with pytest.raises(RuntimeError, match="parent changed"):
        write_text_atomically(
            target,
            "new",
            expected_digest=None,
            expected_parent_device=tmp_path.stat().st_dev,
            expected_parent_inode=tmp_path.stat().st_ino + 1,
        )

    parent_file = tmp_path / "parent-file"
    parent_file.write_text("not a directory", encoding="utf-8")
    with pytest.raises(RuntimeError, match="parent changed"):
        write_text_atomically(parent_file / "target", "new", expected_digest=None)


def test_write_text_atomically_treats_a_symbolic_link_as_an_existing_creation_target(tmp_path):
    """Exclusive creation cannot replace a symbolic link, including a dangling one."""
    target = tmp_path / "target.txt"
    target.symlink_to(tmp_path / "missing.txt")

    with pytest.raises(RuntimeError, match="creation was cancelled"):
        write_text_atomically(target, "new", expected_digest=None)

    assert target.is_symlink()


def test_write_text_atomically_cleans_up_staged_content_after_commit_failure(tmp_path, monkeypatch):
    """A failed atomic commit leaves the destination intact and removes its staging file."""
    target = tmp_path / "target.txt"
    target.write_text("old", encoding="utf-8")
    digest = sha256_digest(target.read_bytes())
    monkeypatch.setattr(os, "replace", MagicMock(side_effect=OSError("commit failed")))

    with pytest.raises(OSError, match="commit failed"):
        write_text_atomically(target, "new", expected_digest=digest)

    assert list(tmp_path.iterdir()) == [target]
    assert target.read_text(encoding="utf-8") == "old"
