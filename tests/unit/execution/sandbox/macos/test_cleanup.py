"""Verify cleanup authority for ignored macOS output paths."""

import errno
import os
import struct
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from loop.execution.sandbox import SandboxRequest
from loop.execution.sandbox.macos import cleanup as macos_cleanup
from loop.execution.sandbox.macos.cleanup import OutputCleanup


@pytest.fixture
def output(tmp_path):
    """Create an ignored output containing a packaged skill-shaped artifact."""
    (tmp_path / ".git").mkdir()
    ignore = tmp_path / ".gitignore"
    ignore.write_text("/output/\n", encoding="utf-8")
    ignore.chmod(0o600)
    root = tmp_path / "output" / "module" / ".agents" / "skills"
    target = root / "example" / "SKILL.md"
    target.parent.mkdir(parents=True)
    target.write_text("ordinary data", encoding="utf-8")
    return root, target


def approved(workspace, **changes):
    """Bind the cleanup fixture to its ordinary workspace write authority."""
    return SandboxRequest.create(
        **{
            "source": "true",
            "cwd": workspace,
            "workspace": workspace,
            "network": False,
            "read_roots": (),
            "write_roots": (workspace,),
            "environment": {},
            "policy_version": "test",
            "deadline": time.monotonic() + 30,
            "workspace_id": "test",
            "protected_instruction_names": ("AGENTS.md", "SKILL.md"),
            **changes,
        },
    )


@pytest.mark.parametrize(
    "authority",
    ["active", "external", "read_only", "explicit_skill", "nested_repository", "unignored"],
)
def test_cleanup_requires_writable_ignored_project_data(tmp_path, output, authority):
    """Active, independently granted, and unignored skill scopes receive no cleanup grant."""
    root, target = output
    options = {}
    if authority == "active":
        root = tmp_path / ".agents" / "skills"
        root.mkdir(parents=True)
    elif authority == "external":
        root = tmp_path.parent / ".agents" / "skills"
    elif authority == "read_only":
        options["write_roots"] = ()
    elif authority == "explicit_skill":
        options["read_roots"] = (target.parent,)
    elif authority == "nested_repository":
        (root.parents[1] / ".git").mkdir()
    else:
        (tmp_path / ".gitignore").write_text("/elsewhere/\n", encoding="utf-8")

    cleanup = OutputCleanup(approved(tmp_path, **options), (root,))

    assert not cleanup
    with pytest.raises(PermissionError, match="outside cleanup authority"):
        cleanup.remove(target, directory=False)
    assert target.is_file()


@pytest.mark.parametrize("kind", ["symlink", "mutable", "oversized", "directory", "acl", "changed"])
def test_cleanup_requires_stable_ordinary_ignore_file(tmp_path, output, kind, monkeypatch):
    """An unsafe ignore file leaves the native skill protection in force."""
    root, _ = output
    ignore = tmp_path / ".gitignore"
    if kind == "symlink":
        original = tmp_path / "ignore-fixture"
        ignore.rename(original)
        ignore.symlink_to(original)
    elif kind == "mutable":
        ignore.chmod(0o666)
    elif kind == "oversized":
        ignore.write_bytes(b"/output/\n" + b"x" * (64 * 1024))
    elif kind == "directory":
        ignore.unlink()
        ignore.mkdir()
        original_open = os.open
        opened = []

        def watch_open(path, *args, **keywords):
            """Record the descriptor opened for the nonregular ignore entry."""
            descriptor = original_open(path, *args, **keywords)
            if path == ignore.name:
                opened.append(descriptor)
            return descriptor

        monkeypatch.setattr(macos_cleanup.os, "open", watch_open)
    elif kind == "acl":
        monkeypatch.setattr(macos_cleanup, "has_extended_access_acl", MagicMock(return_value=True))
    else:

        def replace_ignore(_descriptor, *, ignore_darwin_denies):
            """Replace the trusted source while the original descriptor remains open."""
            assert ignore_darwin_denies
            ignore.rename(tmp_path / "previous-ignore")
            ignore.write_text("/output/\n", encoding="utf-8")
            return False

        monkeypatch.setattr(macos_cleanup, "has_extended_access_acl", replace_ignore)

    assert not OutputCleanup(approved(tmp_path), (root,))
    if kind == "directory":
        assert len(opened) == 1
        with pytest.raises(OSError) as error:
            os.fstat(opened[0])
        assert error.value.errno == errno.EBADF


def test_cleanup_removes_files_and_empty_directories_only(tmp_path, output):
    """Existing ignored artifact files and their empty parents can be removed."""
    root, target = output
    cleanup = OutputCleanup(approved(tmp_path), (root,))

    assert cleanup
    with pytest.raises(OSError) as error:
        cleanup.remove(target.parent, directory=True)
    assert error.value.errno == errno.ENOTEMPTY
    with pytest.raises(PermissionError, match="requested entry"):
        cleanup.remove(target, directory=True)
    with pytest.raises(PermissionError, match="requested entry"):
        cleanup.remove(target.parent, directory=False)

    cleanup.remove(target, directory=False)
    for path in (target.parent, *target.parent.parents):
        if path == tmp_path:
            break
        cleanup.remove(path, directory=True)
    assert not (tmp_path / "output").exists()
    assert (tmp_path / ".gitignore").is_file()


def test_cleanup_preserves_control_alias_targets(tmp_path, output):
    """An active skill alias keeps its target while neighboring artifacts remain removable."""
    root, target = output
    sibling = root.parents[2] / "module2" / ".agents" / "skills"
    sibling.mkdir(parents=True)
    alias = tmp_path / ".agents" / "skills" / "review" / "SKILL.md"
    alias.parent.mkdir(parents=True)
    alias.symlink_to(target)
    other = root / "example" / "scratch.txt"
    other.touch()
    cleanup = OutputCleanup(approved(tmp_path), (root, sibling), (alias,))

    assert cleanup
    with pytest.raises(PermissionError, match="outside cleanup authority"):
        cleanup.remove(target, directory=False)
    with pytest.raises(PermissionError, match="outside cleanup authority"):
        cleanup.remove(target.parent, directory=True)
    cleanup.remove(other, directory=False)
    assert not other.exists()
    assert alias.is_file()


def test_cleanup_stays_closed_when_control_alias_cannot_be_resolved(tmp_path, output, monkeypatch):
    """Uncertain control aliases leave the existing native guard in force."""
    root, target = output
    alias = tmp_path / ".agents" / "skills"
    alias.parent.mkdir()
    alias.symlink_to(root)
    resolve = Path.resolve

    def unreadable(path, **options):
        """Inject a resolver failure for the protected workspace alias."""
        if path == alias:
            raise OSError("Control alias could not be resolved.")
        return resolve(path, **options)

    bound = approved(tmp_path)
    monkeypatch.setattr(Path, "resolve", unreadable)
    assert not OutputCleanup(bound, (root,), (alias,))
    assert target.is_file()


@pytest.mark.parametrize("kind", ["outside", "parent_traversal", "hard_denial", "symlink", "link"])
def test_cleanup_preserves_hard_boundaries(tmp_path, output, kind):
    """Removal cannot follow a symlink, unlink a shared inode, or cross a policy boundary."""
    root, target = output
    requested = target
    options = {}
    if kind == "outside":
        requested = tmp_path.parent / "outside"
    elif kind == "parent_traversal":
        requested = root / ".." / "outside"
    elif kind == "hard_denial":
        options["hard_denied_paths"] = (target,)
    elif kind == "symlink":
        requested = target.with_name("link")
        requested.symlink_to(target)
    else:
        target.with_name("peer").hardlink_to(target)

    cleanup = OutputCleanup(approved(tmp_path, **options), (root,))
    with pytest.raises(PermissionError):
        cleanup.remove(requested, directory=False)
    assert target.read_text(encoding="utf-8") == "ordinary data"


def test_cleanup_revalidates_output_before_removal(tmp_path, output, monkeypatch):
    """A changed ignore rule or substituted output root revokes the cleanup scope."""
    root, target = output
    cleanup = OutputCleanup(approved(tmp_path), (root,))
    (tmp_path / ".gitignore").write_text("", encoding="utf-8")
    with pytest.raises(PermissionError, match="outside cleanup authority"):
        cleanup.remove(target, directory=False)

    (tmp_path / ".gitignore").write_text("/output/\n", encoding="utf-8")
    original = macos_cleanup.open_selected_parent
    output_root = tmp_path / "output"
    backup = tmp_path / "backup"

    @contextmanager
    def replace_before_open(path):
        """Substitute the bound directory between the policy check and its descriptor bind."""
        if path == output_root:
            output_root.rename(backup)
            output_root.mkdir()
        with original(path) as parent:
            yield parent

    monkeypatch.setattr(macos_cleanup, "open_selected_parent", replace_before_open)
    with pytest.raises(PermissionError, match="output root changed"):
        cleanup.remove(target, directory=False)
    assert (backup / target.relative_to(output_root)).is_file()


def test_cleanup_refuses_removing_an_ancestor_of_a_future_hard_denial(tmp_path, output):
    """A managed future path retains its existing empty parent."""
    root, target = output
    cleanup = OutputCleanup(
        approved(tmp_path, hard_denied_paths=(target.parent / "future",)),
        (root,),
    )
    cleanup.remove(target, directory=False)
    with pytest.raises(PermissionError, match="outside cleanup authority"):
        cleanup.remove(target.parent, directory=True)
    assert target.parent.is_dir()


def test_cleanup_stops_owning_a_removed_or_replaced_output_root(tmp_path, output):
    """A different directory at the original name never inherits cleanup approval."""
    root, target = output
    cleanup = OutputCleanup(approved(tmp_path), (root,))
    output_root = tmp_path / "output"
    saved = output_root.with_name("saved")
    output_root.rename(saved)
    target.parent.mkdir(parents=True)
    target.write_text("replacement", encoding="utf-8")

    with pytest.raises(PermissionError, match="outside cleanup authority"):
        cleanup.remove(target, directory=False)
    assert target.read_text(encoding="utf-8") == "replacement"
    assert (saved / target.relative_to(output_root)).is_file()


@pytest.mark.parametrize("running", [False, True])
def test_cleanup_socket_bounds_requests_and_audits_only_completed_removals(
    tmp_path,
    output,
    monkeypatch,
    running,
):
    """The owned socket accepts bounded removals and reports their audit outcome."""
    root, target = output
    listener = MagicMock()
    listener.__enter__.return_value = listener
    wake_reader = MagicMock()
    wake_writer = MagicMock()
    selector = MagicMock()
    selector.__enter__.return_value = selector
    correlation = ContextVar("cleanup_test_correlation", default=None)
    audit_contexts = []

    def observe_audit(*_args, **_kwargs):
        """Record correlation from the worker that emitted the audit event."""
        audit_contexts.append(correlation.get())

    audit = MagicMock(side_effect=observe_audit)
    stopping = MagicMock()
    stopped = False

    def stop():
        """Publish the controlled service shutdown signal."""
        nonlocal stopped
        stopped = True

    now = 1_000_000_000
    clock = [now]

    def frame(operation, path, *, token=b"t" * 32, deadline=now + 100_000_000, wrong=False):
        """Encode one complete native removal request."""
        parent = path.parent.stat()
        header = struct.pack(
            "!32scQQQ",
            token,
            operation,
            parent.st_dev,
            parent.st_ino + wrong,
            deadline,
        )
        return header + os.fsencode(path).ljust(1024, b"\0")

    stopping.set.side_effect = stop
    stopping.is_set.side_effect = lambda: stopped
    messages = [
        (b"partial", errno.EINVAL),
        (frame(b"x", target), errno.EINVAL),
        (frame(b"f", target)[:57] + b"f" * 1024, errno.EINVAL),
        (frame(b"f", target, token=b"x" * 32), errno.EACCES),
        (frame(b"f", Path("/outside")), errno.EACCES),
        (frame(b"f", tmp_path / "ordinary"), errno.EACCES),
        (frame(b"f", root / "changed"), errno.EACCES),
        (frame(b"f", root / "refused"), errno.EACCES),
        (frame(b"f", target, wrong=True), errno.EACCES),
        (frame(b"f", target, deadline=now), errno.ETIMEDOUT),
        (frame(b"f", target), errno.ETIMEDOUT),
        (frame(b"f", target), 0),
        (frame(b"f", target), errno.ENOENT),
        (frame(b"d", target.parent), 0),
    ]
    clients = []
    for data, _code in messages:
        client = MagicMock()
        client.__enter__.return_value = client
        client.recv.side_effect = [data[:100], data[100:], b""]
        clients.append(client)
    disconnected = MagicMock()
    disconnected.__enter__.return_value = disconnected
    disconnected.recv.side_effect = ConnectionResetError
    clients.append(disconnected)
    expired = MagicMock()
    expired.__enter__.return_value = expired

    def expired_read(_size):
        """Advance beyond the absolute read budget after a valid fragment arrives."""
        clock[0] += 200_000_000
        return b"t"

    expired.recv.side_effect = expired_read
    clients.append(expired)
    listener.accept.side_effect = [BlockingIOError, *((client, None) for client in clients)]

    def select():
        """Expose each queued client, then wake the listener for shutdown."""
        clock[0] = now
        if listener.accept.call_count == len(clients) + 1:
            stop()

    def worker(*, target, args, daemon):
        """Run the deterministic socket loop against the injected transport."""

        def start():
            """Model a new thread that starts without ambient command context."""
            token = correlation.set(None)
            try:
                target(*args)
            finally:
                correlation.reset(token)

        return MagicMock(start=MagicMock(side_effect=start), is_alive=lambda: running)

    selector.select.side_effect = select

    def clock_gettime_ns(clock_id):
        """Use a controlled sample from the client’s platform clock."""
        assert clock_id == time.CLOCK_MONOTONIC
        return clock[0]

    monkeypatch.setattr(macos_cleanup.time, "clock_gettime_ns", clock_gettime_ns)
    monkeypatch.setattr(macos_cleanup, "read_ready", MagicMock(side_effect=[True, False, False]))
    monkeypatch.setattr(macos_cleanup, "telemetry_audit", audit)
    monkeypatch.setattr(macos_cleanup.secrets, "token_bytes", lambda size: b"t" * size)
    monkeypatch.setattr(
        macos_cleanup,
        "threading",
        SimpleNamespace(Event=lambda: stopping, Thread=worker),
    )
    monkeypatch.setattr(
        macos_cleanup,
        "socket",
        SimpleNamespace(
            socket=lambda *_args: listener,
            socketpair=lambda: (wake_reader, wake_writer),
            AF_UNIX=1,
            SOCK_STREAM=1,
        ),
    )
    monkeypatch.setattr(
        macos_cleanup,
        "selectors",
        SimpleNamespace(DefaultSelector=lambda: selector, EVENT_READ=1),
    )
    original = macos_cleanup.OutputCleanup.remove

    def remove(cleanup, path, **options):
        """Inject filesystem failures at the owned removal boundary."""
        if path.name == "changed":
            raise RuntimeError("Directory identity changed.")
        if path.name == "refused":
            raise OSError("Unclassified filesystem refusal.")
        original(cleanup, path, **options)

    monkeypatch.setattr(macos_cleanup.OutputCleanup, "remove", remove)
    cleanup = OutputCleanup(approved(tmp_path), (root,))
    endpoint = tmp_path / "cleanup.sock"
    token = correlation.set("command")
    try:
        outcome = pytest.raises(TimeoutError, match="did not finish") if running else nullcontext()
        with outcome, cleanup.listen(endpoint):
            pass
    finally:
        correlation.reset(token)

    listener.bind.assert_called_once_with(str(endpoint))
    for client, (_, code) in zip(clients, messages):
        client.sendall.assert_called_once_with(code.to_bytes(2, "big"))
    disconnected.sendall.assert_not_called()
    expired.sendall.assert_not_called()
    assert not target.parent.exists()
    assert [entry.kwargs["entry_type"] for entry in audit.call_args_list] == ["file", "directory"]
    assert audit_contexts == ["command", "command"]
    with pytest.raises(PermissionError, match="cleanup scope has closed"):
        cleanup.remove(root, directory=True)
