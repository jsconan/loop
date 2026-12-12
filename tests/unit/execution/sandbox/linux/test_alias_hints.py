"""Verify that Linux peer-directory hints are private, bounded, and disposable."""

import json
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from loop import constants
from loop.execution.sandbox.linux import alias_hints, host
from loop.execution.sandbox.linux.alias_hints import AliasDirectoryHints, LinkWitness


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    """Provide an isolated substitute for the per-user runtime directory."""
    monkeypatch.setattr(host, "SYSTEM_RUNTIME_DIRECTORY", tmp_path)
    directory = tmp_path / "user" / str(os.getuid())
    directory.mkdir(mode=0o700, parents=True)
    return directory


@pytest.mark.parametrize("case", ["missing", "shared", "unsafe", "symlink", "unreadable"])
def test_unavailable_runtime_hint_store_does_not_block_preparation(runtime, monkeypatch, case):
    """Missing or unsafe runtime state supplies no hints."""
    store = runtime / constants.APP_DIRECTORY
    if case == "missing":
        runtime.rmdir()
    elif case == "shared":
        runtime.chmod(0o750)
    elif case == "unsafe":
        store.mkdir()
        store.chmod(0o750)
    elif case == "symlink":
        store.symlink_to(runtime, target_is_directory=True)
    else:
        inspect = os.fstat

        def stat_descriptor(descriptor):
            """Fail while inspecting the existing cache directory."""
            if os.path.samestat(inspect(descriptor), store.stat()):
                raise OSError("unreadable directory")
            return inspect(descriptor)

        store.mkdir(mode=0o700)
        monkeypatch.setattr(alias_hints.os, "fstat", stat_descriptor)
    with AliasDirectoryHints.open(runtime, (runtime,)) as hints:
        assert hints is None


def test_linux_peer_hints_are_scoped_and_replaced_atomically(runtime, monkeypatch):
    """Only matching scope receives hints, and a failed replacement preserves prior data."""
    monkeypatch.setattr(alias_hints, "sha256_digest", lambda _: "0")
    source = runtime / "account"
    expected = frozenset((str(source), str(source / "store")))
    with AliasDirectoryHints.open(runtime, (source,)) as hints:
        assert hints is not None
        assert not hints.directories
        hints.store(frozenset())
        hints.store(expected)
    with AliasDirectoryHints.open(runtime / "other", (source,)) as hints:
        assert not hints.directories
    filename = next((runtime / constants.APP_DIRECTORY).iterdir())
    before = filename.stat()
    with AliasDirectoryHints.open(runtime, (source,)) as hints:
        assert hints.directories == expected
        hints.store(expected)
        assert os.path.samestat(before, filename.stat())
        with monkeypatch.context() as faults:
            faults.setattr(alias_hints.os, "replace", Mock(side_effect=OSError("interrupted")))
            hints.store(frozenset({str(source / "new")}))
        assert tuple(filename.parent.iterdir()) == (filename,)
    with AliasDirectoryHints.open(runtime, (source,)) as hints:
        assert hints.directories == expected


def test_linux_peer_hints_survive_switching_workspaces(runtime, monkeypatch):
    """Unrelated scopes in different slots retain their own previously verified names."""
    other_workspace = runtime / "other"
    monkeypatch.setattr(
        alias_hints,
        "sha256_digest",
        lambda scope: "1" if json.loads(scope)[0] == str(other_workspace) else "0",
    )
    first = frozenset({str(runtime / "first-peer")})
    second = frozenset({str(runtime / "second-peer")})
    with AliasDirectoryHints.open(runtime, (runtime,)) as hints:
        hints.store(first)
    with AliasDirectoryHints.open(other_workspace, (runtime,)) as hints:
        hints.store(second)
    with AliasDirectoryHints.open(runtime, (runtime,)) as hints:
        assert hints.directories == first
    with AliasDirectoryHints.open(other_workspace, (runtime,)) as hints:
        assert hints.directories == second


def test_linux_review_witness_is_bound_to_the_exact_scope(runtime, monkeypatch):
    """Keep the last observed workspace name and reject mismatched or malformed hints."""
    monkeypatch.setattr(alias_hints.time, "monotonic_ns", lambda: 5)
    witness = LinkWitness(runtime / "workspace" / "file", (1, 2, 2, 3), 5)
    workspace = witness.path.parent
    with AliasDirectoryHints.open(runtime, ()) as hints:
        assert hints.review_witness("scope") is None
        hints.store_review_witness("scope", witness)
        assert hints.review_witness("scope") == witness
        assert hints.review_witness("other") is None
        filename = next((runtime / constants.APP_DIRECTORY).glob("hardlink-review-*.json"))
        for value in (
            ["scope", None, [1, 2, 2, 3], 5],
            ["scope", str(witness.path), 1, 5],
            ["scope", str(witness.path), [1], 5],
            ["scope", str(witness.path), [1, 2, True, 3], 5],
            ["scope", str(witness.path), [1, 2, 2, 3], True],
            ["scope", str(witness.path), [1, 2, 2, 3], 5, "invalid topology"],
            ["scope", str(witness.path), [1, 2, 2, 3], 5, [[str(workspace), [1, 2]]]],
        ):
            filename.write_text(json.dumps(value))
            assert hints.review_witness("scope") is None

        hints.store_review_witness("scope", witness)
        monkeypatch.setattr(alias_hints.time, "monotonic_ns", lambda: 1_000_000_000_000)
        assert hints.review_witness("scope") is None
        monkeypatch.setattr(alias_hints.time, "monotonic_ns", lambda: 4)
        assert hints.review_witness("scope") is None


@pytest.mark.parametrize("view", ["legacy", "outside", "missing"])
def test_review_hint_requires_live_directory_topology(runtime, view):
    """Unknown, unscoped or missing directories cannot support a cached permission proposal."""
    workspace = runtime / "workspace"
    topology = {
        "legacy": (),
        "outside": ((str(runtime), (1, 2, 3, 4)),),
        "missing": ((str(workspace / "retired"), (1, 2, 3, 4)),),
    }[view]
    witness = LinkWitness(workspace / "file", (1, 2, 2, 3), 5, topology)
    assert not witness.topology_is_current((workspace,))


def test_linux_review_hint_directory_releases_descriptor(runtime, monkeypatch):
    """Repeated lookups keep descriptor ownership when a hint path is a directory."""
    with AliasDirectoryHints.open(runtime, ()) as hints:
        hints.store_review_witness("scope", LinkWitness(runtime, (1, 2, 2, 3), 0))
        filename = next((runtime / constants.APP_DIRECTORY).glob("hardlink-review-*.json"))
        filename.unlink()
        filename.mkdir()
        opened = []
        real_open = os.open

        def capture(path, flags, **options):
            """Keep the descriptor number returned for the malformed hint."""
            handle = real_open(path, flags, **options)
            if path == filename.name:
                opened.append(handle)
            return handle

        monkeypatch.setattr(os, "open", capture)
        assert hints.review_witness("scope") is None
        assert len(opened) == 1
        with pytest.raises(OSError):
            os.fstat(opened[0])


def test_closed_native_view_updates_or_clears_its_review_hint(runtime, monkeypatch):
    """Share a bounded review hint with the client and clear it after resolving all peers."""
    now = [5]
    monkeypatch.setattr(alias_hints.time, "monotonic_ns", lambda: now[0])
    workspace = runtime / "workspace"
    peer_source = runtime / "outside"
    witness = LinkWitness(workspace / "linked", (1, 2, 2, 3), now[0])
    with (
        AliasDirectoryHints.open(workspace, (peer_source,)) as receiver,
        AliasDirectoryHints.open(workspace, ()) as application,
    ):
        receiver.update_review_witness("scope", witness)
        assert application.review_witness("scope") == witness
        now[0] += 1
        receiver.update_review_witness("scope", witness._replace(observed_ns=now[0]))
        assert application.review_witness("scope") == witness
        renamed = witness._replace(path=workspace / "renamed")
        receiver.update_review_witness("scope", renamed)
        assert application.review_witness("scope") == renamed
        changed = renamed._replace(state=(1, 2, 2, 4))
        receiver.update_review_witness("scope", changed)
        assert application.review_witness("scope") == changed
        now[0] += 500 * 1_000_000_000
        renewed = changed._replace(observed_ns=now[0])
        receiver.update_review_witness("scope", renewed)
        assert application.review_witness("scope") == renewed
        receiver.update_review_witness("other", None)
        assert application.review_witness("scope") == renewed
        receiver.update_review_witness("scope", None)
        assert application.review_witness("scope") is None


@pytest.mark.parametrize(
    "case",
    ["oversized", "invalid", "wrong-shape", "wrong-member", "writable", "linked", "fifo"],
)
def test_linux_hint_reader_ignores_invalid_state(runtime, monkeypatch, case):
    """Malformed data and non-private files never supply directory suggestions."""
    monkeypatch.setattr(alias_hints, "sha256_digest", lambda _: "0")
    directory = runtime / constants.APP_DIRECTORY
    directory.mkdir(mode=0o700)
    path = directory / "hardlink-peer-directories-0.json"
    scope = [str(runtime), str(runtime / "source")]
    if case == "fifo":
        os.mkfifo(path, mode=0o600)
    else:
        data = {
            "oversized": " " * 513,
            "invalid": "[",
            "wrong-shape": json.dumps([scope, {"path": "directory"}]),
            "wrong-member": json.dumps([scope, [None]]),
        }.get(case, json.dumps([scope, [str(runtime)]]))
        path.write_text(data)
        path.chmod(0o640 if case == "writable" else 0o600)
        if case == "linked":
            (directory / "peer").hardlink_to(path)
    monkeypatch.setattr(alias_hints, "_MAX_BYTES", 512)
    with AliasDirectoryHints.open(runtime, (runtime / "source",)) as hints:
        assert not hints.directories
        hints.store(frozenset({"d" * 513}))
    if case == "oversized":
        assert path.stat().st_size == 513


def test_linux_hint_reader_caps_a_file_that_grows_after_stat(runtime, monkeypatch):
    """Files that change size during the bounded read cannot supply hints."""
    monkeypatch.setattr(alias_hints, "sha256_digest", lambda _: "0")
    directory = runtime / constants.APP_DIRECTORY
    directory.mkdir(mode=0o700)
    path = directory / "hardlink-peer-directories-0.json"
    path.write_text(" " * 513)
    path.chmod(0o600)
    identity = path.stat()
    inspect = os.fstat

    def stat_descriptor(descriptor):
        """Report the earlier size only for the selected hint file."""
        current = inspect(descriptor)
        if os.path.samestat(current, identity):
            return SimpleNamespace(
                st_mode=current.st_mode,
                st_uid=current.st_uid,
                st_nlink=current.st_nlink,
                st_size=3,
            )
        return current

    monkeypatch.setattr(alias_hints, "_MAX_BYTES", 512)
    monkeypatch.setattr(alias_hints.os, "fstat", stat_descriptor)
    with AliasDirectoryHints.open(runtime, (runtime,)) as hints:
        assert not hints.directories
