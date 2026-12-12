"""Verify native generated-directory eligibility and publication boundaries."""

import errno
import fcntl
import os
import struct
import tempfile
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from loop.execution.sandbox.contracts import SandboxRequest
from loop.execution.sandbox.linux import bootstrap, outputs


@pytest.fixture
def bound(tmp_path, monkeypatch):
    """Bind a real workspace and private scratch independently of running kernel features."""
    monkeypatch.setattr(outputs, "output_view_available", lambda: True)
    monkeypatch.setattr(
        outputs,
        "read_mountinfo",
        lambda: [["1", "2", "0:1", "/", "/", "rw", "-", "ext4", "-", "rw"]],
    )
    scratch = tmp_path.parent / "temporary" / "stage-owner"
    scratch.mkdir(mode=0o700)
    request = SandboxRequest.create(
        source="true",
        workspace=tmp_path,
        cwd=tmp_path,
        read_roots=(),
        write_roots=(tmp_path,),
        network=False,
        environment={"TMPDIR": str(scratch), "PATH": "/usr/bin:/bin"},
        scratch_root=scratch,
        workspace_id="generated-output",
        policy_version="linux-native-v1",
        deadline=100,
    )
    return request, scratch


@pytest.mark.parametrize(
    ("device", "release", "config", "supported"),
    [
        (True, "kernel-test", b"CONFIG_FUSE_PASSTHROUGH=y\n", True),
        (True, "kernel-test", b"# CONFIG_FUSE_PASSTHROUGH is not set\n", False),
        (True, "kernel-test", None, False),
        (False, "kernel-test", b"CONFIG_FUSE_PASSTHROUGH=y\n", False),
        (True, "../different", None, False),
    ],
)
def test_native_workspace_view_requires_kernel_support(
    tmp_path,
    monkeypatch,
    device,
    release,
    config,
    supported,
):
    """Use a present FUSE device and the bound running kernel's configuration."""
    monkeypatch.setattr(Path, "is_char_device", lambda _: device)
    monkeypatch.setattr(outputs.os, "uname", lambda: SimpleNamespace(release=release))
    monkeypatch.setattr(outputs, "_KERNEL_CONFIG_DIRECTORY", tmp_path)
    if config is not None:
        (tmp_path / f"config-{release}").write_bytes(config)

    assert outputs.output_view_available() is supported


def test_directory_rules_grant_only_literal_unprotected_output(bound, monkeypatch):
    """Ignore language could describe ordinary files and protected source as well."""
    request, scratch = bound
    manifest = request.workspace / ".agentignore"
    manifest.write_text(
        "build/\n/elsewhere/\nbuild/\nanything\na/**/cache/\n.env/\nAGENTS.md/\n../\nblocked/\n",
        encoding="utf-8",
    )
    manifest.chmod(0o664)
    group = manifest.stat().st_gid
    monkeypatch.setattr(outputs.os, "getgid", lambda: group)
    request = replace(request, hard_denied_paths=(request.workspace / "blocked",))

    with outputs.prepare_output_view(request, scratch) as (guarded, stage):
        assert guarded and stage is not None
        assert stage.names == ("build", "elsewhere")
        assert os.listdir(stage.stage_fd) == []


@pytest.mark.parametrize("kind", ["missing", "alias", "permissions", "exception", "file", "bytes"])
def test_unsuitable_declarations_keep_ordinary_command_view(bound, kind):
    """Guard ordinary writes when the ignore input supplies no output route."""
    request, scratch = bound
    manifest = request.workspace / ".agentignore"
    if kind == "alias":
        target = request.workspace / "target"
        target.write_text("build/\n", encoding="utf-8")
        manifest.symlink_to(target)
    elif kind == "permissions":
        manifest.write_text("build/\n", encoding="utf-8")
        manifest.chmod(0o666)
    elif kind == "exception":
        manifest.write_text("build/\n!build/\n", encoding="utf-8")
    elif kind == "file":
        manifest.write_text("build\n", encoding="utf-8")
    elif kind == "bytes":
        manifest.write_bytes(b"build/\n\xff")

    with outputs.prepare_output_view(request, scratch) as (guarded, stage):
        assert guarded and stage is None


def test_scope_and_native_support_gate_the_stage(bound, monkeypatch):
    """Keep the ordinary path for read-only attempts and unavailable kernel support."""
    request, scratch = bound
    (request.workspace / ".agentignore").write_text("build/\n", encoding="utf-8")
    with outputs.prepare_output_view(replace(request, write_roots=()), scratch) as (guarded, stage):
        assert not guarded and stage is None

    monkeypatch.setattr(outputs, "output_view_available", lambda: False)
    with outputs.prepare_output_view(request, scratch) as (guarded, stage):
        assert not guarded and stage is None


@pytest.mark.parametrize("topology", ["mount", "unavailable", "empty"])
def test_native_projection_leaves_uncertain_or_nested_mounts_in_the_raw_view(
    bound,
    monkeypatch,
    topology,
):
    """Keep distinct descendant mounts and preserve the ordinary path when topology is unavailable."""
    request, scratch = bound
    mount = ["2", "1", "0:2", "/", str(request.workspace / "child"), "rw", "-", "tmpfs", "-", "rw"]
    inventory = Mock(
        return_value=[mount] if topology == "mount" else [],
        side_effect=OSError("mount table unavailable") if topology == "unavailable" else None,
    )
    monkeypatch.setattr(outputs, "read_mountinfo", inventory)
    with outputs.prepare_output_view(request, scratch) as (guarded, stage):
        assert not guarded and stage is None


@pytest.mark.parametrize(
    "alternate",
    ["owned", "link", "shared", "scratch-error", "alternate-error"],
)
def test_cross_volume_output_stays_in_protected_workspace_storage(bound, monkeypatch, alternate):
    """Use a pinned same-volume private directory without adopting an unsafe existing entry."""
    request, scratch = bound
    workspace = request.workspace
    (workspace / ".agentignore").write_text("build/\n", encoding="utf-8")
    protected = workspace / ".loop"
    if alternate == "link":
        protected.symlink_to(scratch)
    elif alternate == "shared":
        protected.mkdir()
        protected.chmod(0o755)
    original_stat = Path.stat
    original_temporary_directory = tempfile.TemporaryDirectory

    def stat_on_separate_device(path, **kwargs):
        """Report a different device for the configured scratch parent."""
        details = original_stat(path, **kwargs)
        if path != scratch.parent or alternate == "scratch-error":
            return details
        values = list(details)
        values[2] += 1
        return os.stat_result(values)

    def owned_directory(*, prefix, dir):
        """Model the Linux descriptor path on platforms without procfs."""
        if alternate in {"scratch-error", "alternate-error"}:
            raise PermissionError("Temporary output parent is unavailable.")
        assert os.path.samestat(os.fstat(int(dir.name)), protected.stat())
        return original_temporary_directory(prefix=prefix, dir=protected)

    monkeypatch.setattr(Path, "stat", stat_on_separate_device)
    monkeypatch.setattr(outputs.tempfile, "TemporaryDirectory", owned_directory)
    if alternate == "scratch-error":
        with (
            pytest.raises(PermissionError, match="Temporary output parent"),
            outputs.prepare_output_view(request, scratch),
        ):
            pytest.fail("Unavailable private scratch was admitted")
        return
    with outputs.prepare_output_view(request, scratch) as (guarded, stage):
        assert guarded
        assert (stage is not None) is (alternate == "owned")
        if stage is not None:
            assert os.path.samestat(os.fstat(stage.stage_fd), next(protected.iterdir()).stat())
    if alternate == "owned":
        assert not list(protected.iterdir())


@pytest.mark.parametrize("scope", ["exact-file", "nested-grant", "shared-backing-parent"])
def test_guard_keeps_other_grants_without_creating_a_stage(bound, scope):
    """Keep live protection on a view that cannot route freshly generated directories."""
    request, scratch = bound
    workspace = request.workspace
    (workspace / ".agentignore").write_text("build/\n", encoding="utf-8")
    if scope == "exact-file":
        request = replace(request, write_files=(workspace / "ordinary",))
    elif scope == "nested-grant":
        request = replace(request, write_roots=(workspace, workspace / "existing"))
    else:
        request = replace(request, read_roots=(scratch.parent,))
    with outputs.prepare_output_view(request, scratch) as (guarded, stage):
        assert guarded and stage is None


def test_manifest_io_failure_is_not_an_absent_rule(bound, monkeypatch):
    """Keep unexpected native file errors observable during preparation."""
    request, scratch = bound
    open_real = os.open

    def open_manifest(path, *args, **kwargs):
        """Return a native I/O error for the rule file only."""
        if path == ".agentignore":
            raise OSError(errno.EIO, "manifest input/output error")
        return open_real(path, *args, **kwargs)

    monkeypatch.setattr(outputs.os, "open", open_manifest)
    with (
        pytest.raises(OSError, match="manifest input/output error"),
        outputs.prepare_output_view(request, scratch),
    ):
        pytest.fail("Preparation admitted an unreadable manifest")


def test_manifest_rejects_an_incomplete_read(bound, monkeypatch):
    """Ignore an incomplete snapshot without granting a partial set of routes."""
    request, scratch = bound
    (request.workspace / ".agentignore").write_text("build/\n", encoding="utf-8")
    monkeypatch.setattr(outputs.os, "read", lambda *_: b"build")
    with outputs.prepare_output_view(request, scratch) as (guarded, stage):
        assert guarded and stage is None


@pytest.mark.parametrize("retained", [True, False])
def test_publication_rechecks_only_the_routes_being_published(bound, monkeypatch, retained):
    """Allow a declaration replacement only if it still authorizes each staged root."""
    request, scratch = bound
    manifest = request.workspace / ".agentignore"
    manifest.write_text("build/\nunused/\n", encoding="utf-8")
    rename = Mock(return_value=0)
    monkeypatch.setattr(
        outputs.ctypes,
        "CDLL",
        Mock(return_value=SimpleNamespace(renameat2=rename)),
    )
    with outputs.prepare_output_view(request, scratch) as (guarded, stage):
        assert guarded and stage is not None
        os.mkdir("build", dir_fd=stage.stage_fd)
        renewed = manifest.with_name("replacement")
        renewed.write_text("build/\nnew/\n" if retained else "new/\n", encoding="utf-8")
        renewed.replace(manifest)

        if retained:
            stage.publish(request)
            rename.assert_called_once_with(
                stage.stage_fd,
                b"build",
                stage.workspace_fd,
                b"build",
                1,
            )
        else:
            with pytest.raises(ValueError, match="output authority changed"):
                stage.publish(request)
            rename.assert_not_called()


def test_publication_refuses_a_different_workspace_binding(bound):
    """Keep staged data private if the supplied workspace identity changes."""
    request, scratch = bound
    (request.workspace / ".agentignore").write_text("build/\n", encoding="utf-8")
    other = request.workspace / "other"
    other.mkdir()
    with outputs.prepare_output_view(request, scratch) as (guarded, stage):
        assert guarded and stage is not None
        os.mkdir("build", dir_fd=stage.stage_fd)
        with pytest.raises(ValueError, match="output authority changed"):
            stage.publish(replace(request, workspace=other))
        assert not (other / "build").exists()


@pytest.mark.parametrize("result", ["empty", "directory", "unlisted", "file", "conflict"])
def test_publication_preserves_unexpected_and_competing_entries(bound, monkeypatch, result):
    """Publish directories through a no-replacement operation after checking the whole stage."""
    request, scratch = bound
    (request.workspace / ".agentignore").write_text("build/\n", encoding="utf-8")
    rename = Mock(return_value=1 if result == "conflict" else 0)
    monkeypatch.setattr(
        outputs.ctypes,
        "CDLL",
        Mock(return_value=SimpleNamespace(renameat2=rename)),
    )
    monkeypatch.setattr(outputs.ctypes, "get_errno", lambda: errno.EEXIST)

    with outputs.prepare_output_view(request, scratch) as (guarded, stage):
        assert guarded and stage is not None
        if result == "unlisted":
            os.mkdir("other", dir_fd=stage.stage_fd)
        elif result == "file":
            descriptor = os.open("build", os.O_WRONLY | os.O_CREAT, 0o600, dir_fd=stage.stage_fd)
            os.close(descriptor)
        elif result != "empty":
            os.mkdir("build", dir_fd=stage.stage_fd)
        if result in {"unlisted", "file"}:
            with pytest.raises(ValueError, match="unexpected root"):
                stage.publish(request)
        elif result == "conflict":
            with pytest.raises(OSError, match="could not publish|Could not publish") as raised:
                stage.publish(request)
            assert raised.value.errno == errno.EEXIST
        else:
            stage.publish(request)
        if result in {"directory", "conflict"}:
            rename.assert_called_once_with(
                stage.stage_fd,
                b"build",
                stage.workspace_fd,
                b"build",
                1,
            )
        else:
            rename.assert_not_called()


@pytest.mark.parametrize("scenario", ["published", "occupied", "partial", "malformed", "full"])
def test_published_directories_are_recorded_before_becoming_visible(bound, monkeypatch, scenario):
    """Keep directory protection in step with the no-replacement move."""
    request, scratch = bound
    (request.workspace / ".agentignore").write_text("build/\n", encoding="utf-8")
    registry = scratch / "registry"
    initial = {
        "malformed": b"x",
        "full": b"x" * 65536,
    }.get(scenario, b"")
    registry.write_bytes(initial)
    rename = Mock(return_value=1 if scenario == "occupied" else 0)
    monkeypatch.setattr(
        outputs.ctypes,
        "CDLL",
        lambda *_a, **_kw: SimpleNamespace(renameat2=rename),
    )
    monkeypatch.setattr(outputs.ctypes, "get_errno", lambda: errno.EEXIST)
    if scenario == "partial":
        write = os.pwrite

        def partial_write(descriptor, record, offset):
            """Produce a partial record to exercise rollback."""
            return write(descriptor, record[:4], offset)

        monkeypatch.setattr(outputs.os, "pwrite", partial_write)

    with outputs.prepare_output_view(request, scratch) as (guarded, stage):
        assert guarded and stage is not None
        os.mkdir("build", dir_fd=stage.stage_fd)
        details = os.stat("build", dir_fd=stage.stage_fd)
        with registry.open("r+b") as inventory:
            if scenario in {"malformed", "full"}:
                with pytest.raises(ValueError, match="publication data exceeds"):
                    stage.publish(request, inventory.fileno())
                rename.assert_not_called()
            elif scenario in {"occupied", "partial"}:
                with pytest.raises(OSError, match="isolated generated"):
                    stage.publish(request, inventory.fileno())
            else:
                stage.publish(request, inventory.fileno())
                rename.assert_called_once()
    expected = (
        struct.pack("=QQ", details.st_dev, details.st_ino) if scenario == "published" else initial
    )
    assert registry.read_bytes() == expected


@pytest.mark.parametrize("conflict", ["present", "late"])
def test_multiple_generated_roots_report_partial_publication_only_after_a_late_conflict(
    bound,
    monkeypatch,
    conflict,
):
    """Preflight occupied roots and identify committed output if a later atomic move fails."""
    request, scratch = bound
    workspace = request.workspace
    (workspace / ".agentignore").write_text("build/\nreport/\n", encoding="utf-8")

    def rename(source, name, target, destination, flags):
        """Move the first directory like renameat2 and simulate a late conflict for the second."""
        assert flags == 1
        if name == b"report":
            return -1
        os.rename(name, destination, src_dir_fd=source, dst_dir_fd=target)
        return 0

    monkeypatch.setattr(
        outputs.ctypes,
        "CDLL",
        lambda *_a, **_kw: SimpleNamespace(renameat2=Mock(side_effect=rename)),
    )
    monkeypatch.setattr(outputs.ctypes, "get_errno", lambda: errno.EEXIST)
    if conflict == "present":
        (workspace / "report").mkdir()
    with outputs.prepare_output_view(request, scratch) as (_guarded, stage):
        assert stage is not None
        for name in ("build", "report"):
            os.mkdir(name, dir_fd=stage.stage_fd)
        if conflict == "present":
            with pytest.raises(ValueError, match="destination 'report' already exists"):
                stage.publish(request)
        else:
            with pytest.raises(ValueError, match="Committed roots: build"):
                stage.publish(request)
        assert (workspace / "build").exists() is (conflict == "late")


@pytest.mark.parametrize("expires", [False, True])
def test_output_transaction_reuses_the_original_phase_deadline(monkeypatch, expires):
    """Wait for a concurrent filesystem operation only within the existing deadline."""
    lock = Mock(side_effect=[BlockingIOError(), None, None])
    sleep = Mock()
    monkeypatch.setattr(
        outputs,
        "fcntl",
        SimpleNamespace(
            flock=lock,
            LOCK_UN=fcntl.LOCK_UN,
            LOCK_EX=fcntl.LOCK_EX,
            LOCK_NB=fcntl.LOCK_NB,
        ),
    )
    monkeypatch.setattr(outputs, "time", SimpleNamespace(monotonic=lambda: 10, sleep=sleep))
    deadline = 10 if expires else 11

    if expires:
        with (
            pytest.raises(TimeoutError, match="authority is busy"),
            outputs.output_transaction(9, deadline),
        ):
            pytest.fail("A timed-out transaction started")
        sleep.assert_not_called()
    else:
        with (
            pytest.raises(ValueError, match="publication failed"),
            outputs.output_transaction(9, deadline),
        ):
            raise ValueError("publication failed")
        sleep.assert_called_once_with(0.001)

    mode = fcntl.LOCK_EX | fcntl.LOCK_NB
    assert lock.call_args_list == [
        call(9, mode),
        *([] if expires else [call(9, mode), call(9, fcntl.LOCK_UN)]),
    ]


@pytest.mark.parametrize(
    ("scenario", "refused"),
    [
        ("disjoint", False),
        ("compatible", False),
        ("raw", True),
        ("ancestor", True),
        ("projected_ancestor", True),
        ("bind_alias", True),
        ("mount_subtree", True),
        ("unrelated_mount", True),
        ("malformed_mount", True),
        ("same_attempt", False),
    ],
)
def test_publication_checks_active_writer_scopes(bound, monkeypatch, scenario, refused):
    """Keep simultaneous live writes only where the publisher can prove the boundary."""
    request, scratch = bound
    workspace = request.workspace
    (workspace / ".agentignore").write_text("build/\n", encoding="utf-8")
    other = workspace.parent / "other-project"
    other.mkdir()
    existing_scopes = {}
    set_lock, get_lock = 37, 36

    def file_lock(descriptor, operation, argument):
        """Model per-description byte-range conflict queries on a read-only inode."""
        lock = outputs._WriterRange.from_buffer_copy(argument)
        if operation == set_lock:
            assert lock.kind == fcntl.F_RDLCK and lock.length == 1
            existing_scopes.setdefault(descriptor, set()).add(lock.start)
        else:
            assert operation == get_lock and lock.kind == fcntl.F_WRLCK
            lock.kind = fcntl.F_UNLCK
            if any(
                lock.start <= point < lock.start + lock.length
                for owner, points in existing_scopes.items()
                if owner != descriptor
                for point in points
            ):
                lock.kind = fcntl.F_RDLCK
        return bytes(lock)

    monkeypatch.setattr(
        outputs,
        "fcntl",
        SimpleNamespace(
            fcntl=file_lock,
            F_RDLCK=fcntl.F_RDLCK,
            F_WRLCK=fcntl.F_WRLCK,
            F_UNLCK=fcntl.F_UNLCK,
        ),
    )
    info = workspace.stat()
    device = f"{os.major(info.st_dev)}:{os.minor(info.st_dev)}"
    mount = ["1", "2", device, "/", "/", "rw", "-", "ext4", "/dev/root", "rw"]
    mounts = [mount]
    if scenario == "bind_alias":
        mounts.append(["3", "1", device, "/", "/other", *mount[5:]])
    elif scenario == "mount_subtree":
        mount[3] = "/bind"
    elif scenario == "unrelated_mount":
        mount[4] = "/outside"
    elif scenario == "malformed_mount":
        mounts.append(["bad"])
    with outputs.prepare_output_view(request, scratch) as (guarded, stage):
        assert guarded and stage is not None
        monkeypatch.setattr(outputs, "read_mountinfo", lambda: mounts)
        outputs.register_output_writer(9, request, scratch, True)
        if scenario != "same_attempt":
            writer = request
            if scenario in {"disjoint", "bind_alias", "mount_subtree", "unrelated_mount"}:
                writer = replace(request, workspace=other, write_roots=(other,))
            elif scenario in {"ancestor", "projected_ancestor"}:
                writer = replace(
                    request,
                    workspace=workspace.parent,
                    write_roots=(workspace.parent,),
                )
            # Scratch is disjoint for different attempts even in a single workspace.
            scratch_peer = scratch.with_name("peer")
            scratch_peer.mkdir()
            outputs.register_output_writer(
                10,
                writer,
                scratch_peer,
                scenario in {"compatible", "projected_ancestor"},
            )
        if refused:
            with pytest.raises(ValueError, match="overlapping native writer"):
                outputs.verify_output_writers(9, request, stage)
        else:
            outputs.verify_output_writers(9, request, stage)


@pytest.mark.parametrize(
    "scenario",
    ["missing", "fresh", "shared", "replaced", "mode", "linked", "other-owner", "io"],
)
def test_publication_registry_requires_the_same_live_inventory(tmp_path, monkeypatch, scenario):
    """Share a live inventory and refuse an unrelated replacement until prior views close."""
    root = os.open(tmp_path, os.O_RDONLY)
    registry = tmp_path / "published-output"
    registry.touch(mode=0o600)
    registry.write_bytes(b"prior record")
    current_stat = os.fstat
    if scenario == "mode":
        registry.chmod(0o644)
    elif scenario == "linked":
        (tmp_path / "other-name").hardlink_to(registry)

    def owner(descriptor):
        """Report a different owner only for the registry under examination."""
        state = current_stat(descriptor)
        if scenario == "other-owner":
            parts = list(state)
            parts[4] = state.st_uid + 1
            return os.stat_result(parts)
        return state

    def conflict(descriptor, _offset):
        """Represent live views sharing the original inode or a removed predecessor."""
        return scenario == "shared" or (scenario == "replaced" and descriptor == 17)

    monkeypatch.setattr(outputs.os, "fstat", owner)
    monkeypatch.setattr(
        outputs,
        "native_runtime_directory",
        lambda: nullcontext(None if scenario == "missing" else root),
    )
    monkeypatch.setattr(outputs, "output_transaction", lambda *_: nullcontext())
    monkeypatch.setattr(outputs, "_other_writer", conflict)
    hold = Mock(
        side_effect=OSError(errno.EIO, "registry lease failed") if scenario == "io" else None,
    )
    monkeypatch.setattr(outputs, "_hold_writer", hold)
    try:
        if scenario == "io":
            with (
                pytest.raises(OSError, match="registry lease failed"),
                outputs.publication_registry(17, 50),
            ):
                pytest.fail("A failed lease was used")
        else:
            with outputs.publication_registry(17, 50) as descriptor:
                if scenario in {"fresh", "shared"}:
                    assert descriptor is not None
                    assert os.path.samestat(current_stat(descriptor), registry.stat())
                    hold.assert_has_calls([call(descriptor, 0), call(17, outputs._GUARDED_WRITERS)])
                else:
                    assert descriptor is None
                    hold.assert_not_called()
    finally:
        os.close(root)
    assert registry.read_bytes() == (b"" if scenario in {"fresh", "io"} else b"prior record")


@pytest.fixture
def projection(monkeypatch, bound):
    """Provide independent trusted setup and process boundaries for portable tests."""
    request, _ = bound
    status = Mock(return_value={"CapEff": (1 << 21) | (1 << 8) | (1 << 33), "NoNewPrivs": 1})
    monkeypatch.setattr(bootstrap, "_status", status)
    monkeypatch.chdir(request.cwd)
    operations = SimpleNamespace(
        mount=Mock(return_value=0),
        prctl=Mock(return_value=0),
        unshare=Mock(return_value=0),
        capget=Mock(return_value=0),
        capset=Mock(return_value=0),
    )
    monkeypatch.setattr(outputs.ctypes, "CDLL", Mock(return_value=operations))
    monkeypatch.setattr(outputs.ctypes, "get_errno", lambda: errno.EPERM)
    child = SimpleNamespace(
        open=Mock(return_value=10),
        pipe=Mock(return_value=(11, 12)),
        fork=Mock(return_value=99),
        close=Mock(),
        read=Mock(side_effect=[b"N", b"\x01"]),
        write=Mock(),
        chdir=Mock(),
        set_inheritable=Mock(),
        execve=Mock(),
        _exit=Mock(side_effect=SystemExit),
        fsencode=os.fsencode,
        strerror=os.strerror,
        O_RDWR=os.O_RDWR,
        O_CLOEXEC=os.O_CLOEXEC,
    )
    monkeypatch.setattr(outputs, "os", child)
    selector = Mock(return_value=([11], [], []))
    monkeypatch.setattr(outputs, "select", SimpleNamespace(select=selector))
    monkeypatch.setattr(outputs, "time", SimpleNamespace(monotonic=lambda: 0))
    return request, status, operations, child, selector


@pytest.mark.parametrize(
    "scenario",
    ["ready", "timeout", "marker", "mount", "authority", "child", "cwd"],
)
def test_projection_mounts_only_a_confirmed_confined_worker(projection, scenario):
    """Establish confinement before source execution and discard setup descriptors."""
    request, status, kernel, child, selector = projection
    confine = Mock()
    activate = Mock()
    if scenario == "timeout":
        selector.return_value = ([], [], [])
        expected = pytest.raises(TimeoutError, match="did not finish setup")
    elif scenario == "marker":
        child.read.side_effect = [b"N", b"!"]
        expected = pytest.raises(ValueError, match="did not establish")
    elif scenario == "mount":
        kernel.mount.return_value = -1
        expected = pytest.raises(OSError, match="Operation not permitted")
    elif scenario == "authority":
        status.return_value["CapEff"] = 0
        expected = pytest.raises(ValueError, match="original native setup authority")
    elif scenario == "child":
        child.fork.return_value = 0
        expected = pytest.raises(SystemExit)
    elif scenario == "cwd":
        child.chdir.side_effect = lambda _: os.chdir(request.cwd.parent)
        expected = pytest.raises(ValueError, match="Projected working directory differs")
    else:
        outputs.project_workspace(request, ["build"], 13, confine, activate)
        child.chdir.assert_called_once_with(request.cwd)
        kernel.capset.assert_called_once()
        activate.assert_called_once_with(11)
        assert child.close.call_args_list == [call(12), call(13), call(10), call(11)]
        return

    with expected:
        outputs.project_workspace(request, ["build"], 13, confine, activate)

    if scenario == "child":
        confine.assert_called_once_with((10, 13, 12))
        child.write.assert_called_once_with(12, b"N")
        assert Path(child.execve.call_args.args[0]).name == "workspace-view"
        assert Path(child.execve.call_args.args[1][-4]).name == "outputs.lock"
        assert child.execve.call_args.args[1][-2] == str(outputs.NATIVE_PROJECTED_LINKS_PATH)
    else:
        confine.assert_not_called()
        child.execve.assert_not_called()
