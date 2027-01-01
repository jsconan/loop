"""Verify bound Linux path inspection, private masks and protected ancestor preparation."""

import errno
import fcntl
import os
import struct
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from loop.execution.sandbox.contracts import SandboxRequest
from loop.execution.sandbox.linux import alias_hints, host
from loop.execution.sandbox.linux import paths as linux_paths
from loop.execution.sandbox.linux.paths import (
    MountBudget,
    bind_paths,
    prepare_paths,
)
from loop.permissions.protection import HardlinkInventory, IncompleteHardlinkAliases

from ..helpers import logical_private_name

_TEST_NATIVE_SCRATCH = Path("/test-native-scratch")
_TEST_NATIVE_ALIASES = Path("/test-native-aliases")


@pytest.fixture
def bound(monkeypatch, tmp_path):
    """Keep simulated inner mounts distinct from any enclosing Loop namespace."""
    workspace, scratch = tmp_path / "workspace", tmp_path / "scratch"
    workspace.mkdir()
    scratch.mkdir(mode=0o700)
    monkeypatch.setattr(
        "loop.execution.sandbox.contracts.tempfile.gettempdir",
        lambda: str(tmp_path),
    )
    monkeypatch.setattr("loop.execution.sandbox.linux.paths.time.monotonic", lambda: 0)
    monkeypatch.setattr(linux_paths, "NATIVE_SCRATCH_PATH", _TEST_NATIVE_SCRATCH)
    monkeypatch.setattr(linux_paths, "NATIVE_ALIAS_PATH", _TEST_NATIVE_ALIASES)
    monkeypatch.setattr(
        linux_paths,
        "is_protected_external_read",
        lambda path: logical_private_name(path, tmp_path.parent),
    )

    def create(**changes):
        """Bind a fresh request without launching source or inspecting shell effects."""
        values = {
            "source": "printf must-not-run",
            "cwd": workspace,
            "workspace": workspace,
            "read_roots": (),
            "write_roots": (workspace,),
            "network": False,
            "environment": {"PATH": str(workspace), "TMPDIR": str(scratch)},
            "policy_version": "path-test",
            "deadline": 1000,
            "workspace_id": "path-test",
        }
        values.update(changes)
        return SandboxRequest.create(**values)

    return create, workspace, scratch


def mount_arguments(request, scratch, *, budget=None, **options):
    """Prepare actual mounts with a controlled native resource budget."""
    if budget is None:
        budget = MountBudget(1_000_000, (10_000,), 0, 0, 9000)
    return linux_paths.mount_arguments(request, scratch, measure=lambda _args: budget, **options)


def _read_only_targets(arguments):
    """List the canonical and mirrored destinations of read-only binds."""
    return {
        Path(arguments[index + 2])
        for index, value in enumerate(arguments)
        if value == "--ro-bind-fd"
    }


def _external_executable_request(create, scratch, tools):
    """Create a request whose PATH contains one external executable identity."""
    tools.mkdir()
    executable = tools / "tool"
    executable.write_text("tool", encoding="utf-8")
    executable.chmod(0o755)
    details = executable.stat()
    request = create(
        environment={"PATH": str(tools), "TMPDIR": str(scratch)},
        executable_identities=(("tool", executable, executable, details.st_dev, details.st_ino),),
    )
    return request, executable


def test_prepare_paths_preserves_sorted_protection_private_masks_and_ancestor_writes(bound):
    """Nested controls and private files produce anchors without changing unrelated bytes."""
    create, workspace, scratch = bound
    protected = workspace / "nested/AGENTS.md"
    protected.parent.mkdir()
    protected.write_text("instructions")
    ordinary = protected.parent / "ordinary"
    ordinary.write_text("unchanged")
    skills = workspace / ".agents/skills"
    skills.mkdir(parents=True)
    (skills / "entry").write_text("protected")
    private = workspace / "nested/.Aws"
    private.write_text("private")
    config = scratch / ".Config"
    config.mkdir()
    (config / "secret").write_text("private")
    custom = workspace / "CUSTOM.md"
    custom.write_text("custom")
    git = workspace / ".git"
    git.mkdir()
    (git / "config").write_text("git")
    result = prepare_paths(create(protected_instruction_names=("CUSTOM.md",)), scratch)
    assert result[:4] == (
        tuple(sorted((protected, skills, custom, git))),
        tuple(sorted((private, config))),
        tuple(sorted((protected.parent, skills, skills.parent, git, config))),
        {},
    )
    assert ordinary.read_text() == "unchanged"
    assert not (workspace / "must-not-run").exists()


@pytest.mark.parametrize("scope", ["workspace", "narrow", "read_only", "outside"])
def test_output_ignore_guards_use_the_verified_writable_directory_view(bound, tmp_path, scope):
    """Narrow write scopes reopen only the path to their new output children."""
    create, workspace, scratch = bound
    branch = workspace / "branch"
    project = branch / "project"
    existing = project / "existing"
    existing.mkdir(parents=True)
    neighbor = workspace / "neighbor"
    neighbor.mkdir()
    (workspace / "alias").symlink_to(neighbor, target_is_directory=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    write_roots = {
        "workspace": (workspace,),
        "narrow": (project,),
        "read_only": (),
        "outside": (outside,),
    }[scope]
    request = create(cwd=project, write_roots=write_roots)
    preview = linux_paths.output_ignore_guards(request)
    verified = prepare_paths(request, scratch).ignore_guards

    assert preview == verified
    if scope == "workspace":
        assert verified.parents == (workspace, branch, project)
        assert verified.closed_subtrees == (workspace / ".git", existing, neighbor)
    elif scope == "narrow":
        assert verified.parents == (workspace, project)
        assert verified.closed_subtrees == (workspace / ".git", existing)
    else:
        assert verified is None


def test_prepare_paths_uses_only_the_mask_for_a_denied_control_file(bound):
    """A hard-denied control file has no native mount carrying its original data."""
    create, workspace, scratch = bound
    instructions = workspace / "AGENTS.md"
    instructions.write_text("denied-instructions")
    assert prepare_paths(create(hard_denied_paths=(instructions,)), scratch)[:4] == (
        (),
        (instructions,),
        (),
        {},
    )


@pytest.mark.parametrize("read_only", [False, True])
def test_prepare_paths_records_read_only_hardlinks_for_granted_roots(bound, tmp_path, read_only):
    """Writable hardlinks get mounts; links within an already read-only root need none."""
    create, workspace, scratch = bound
    external = tmp_path / "external"
    external.mkdir()
    outside = external / "outside"
    outside.write_text("original")
    root = external if read_only else workspace
    os.link(outside, root / "alias")
    request = create(read_roots=(external,), write_roots=() if read_only else (workspace,))
    expected_mounts = {} if read_only else {str(root / "alias"): outside.stat()}
    assert prepare_paths(request, scratch)[:4] == ((), (), (), expected_mounts)
    assert outside.read_text() == "original"


def test_prepare_paths_reclassifies_renamed_subtree_at_protected_destination(
    bound,
    tmp_path,
    monkeypatch,
):
    """Apply the native control policy when a renamed directory becomes its ancestor."""
    create, workspace, scratch = bound
    origin = workspace / "published"
    (origin / "skills").mkdir(parents=True)
    peer = workspace / "data"
    peer.touch()
    (origin / "skills/link").hardlink_to(peer)
    witness = tmp_path / "z-witness"
    witness.mkdir()
    approved = create(read_roots=(witness,))
    witness_identity = witness.stat()
    destination = workspace / ".agents"
    scandir = os.scandir
    moved = False

    @contextmanager
    def publish_after_scan(target):
        """Move the verified branch when the walk reaches a later approved root."""
        nonlocal moved
        with scandir(target) as entries:
            yield entries
        if (
            not moved
            and isinstance(target, int)
            and os.path.samestat(os.fstat(target), witness_identity)
        ):
            origin.rename(destination)
            moved = True

    monkeypatch.setattr(os, "scandir", publish_after_scan)
    with pytest.raises(ValueError, match="aliases protected or private data"):
        prepare_paths(approved, scratch)
    assert moved and (destination / "skills/link").samefile(peer)


@pytest.mark.parametrize(
    "case,refusal",
    [
        ("approved", None),
        ("public-storage", None),
        ("owner-only-traversal", None),
        ("account-group-peer", None),
        ("other-group-directory", "names outside the verified scope"),
        ("group-directory-acl", "names outside the verified scope"),
        ("group-directory-acl-unavailable", "names outside the verified scope"),
        ("group-directory-private-peer", "names outside the verified scope"),
        ("account-group-file", None),
        ("private-ancestor-peer", None),
        ("several-installations", None),
        ("scoped-sources", None),
        ("protected-source-ancestor", "owner-controlled account directory"),
        ("separate-home-filesystem", None),
        ("missing-revision", "Unapproved Linux hardlink source"),
        ("wrong-account", "Unapproved Linux hardlink source"),
        ("shared-write-home", "owner-controlled account directory"),
        ("denied-home", "owner-controlled account directory"),
        ("writable-parent", "unsafe account ancestry"),
        ("other-group-peer", "names outside the verified scope"),
        ("public-write-peer", "names outside the verified scope"),
        ("denied-file", "names outside the verified scope"),
        ("protected-file", "names outside the verified scope"),
        ("protected-storage", "names outside the verified scope"),
        ("third-name", "names outside the verified scope"),
        ("peer-file-mount", "names outside the verified scope"),
        ("workspace-file-mount", "shared dependency has a mounted alias"),
        ("mounted-account-alias", "source has a mounted alias"),
        ("mounted-home-alias", "source has a mounted alias"),
        ("bad-mountinfo", "Ambiguous Linux hardlink source mount authority"),
        ("changed-mountinfo", "source mounts changed"),
    ],
)
def test_account_peers_check_native_policy_without_becoming_a_mount(
    bound,
    tmp_path,
    monkeypatch,
    case,
    refusal,
):
    """Verify ordinary account peer names and refuse protected or uncertain peer evidence."""
    create, workspace, scratch = bound
    account = tmp_path / "account"
    account.mkdir()
    account.chmod(0o755)
    storage = account / ("AGENTS.md/store" if case == "protected-source-ancestor" else "storage")
    storage.mkdir(mode=0o700, parents=True)
    source = storage / ("AGENTS.md" if case == "protected-file" else "package")
    source.write_text("dependency")
    source.chmod(0o644)
    alias = workspace / "dependency"
    alias.hardlink_to(source)
    if case == "third-name":
        (tmp_path / "other").hardlink_to(source)
    alternate = account / "other-installation"
    if case in {"several-installations", "scoped-sources", "protected-storage"}:
        alternate.mkdir(mode=0o755)
        (alternate / "package").hardlink_to(source)
    if case in {"public-storage", "other-group-peer", "public-write-peer", "account-group-file"}:
        storage.chmod(0o755)
    if case in {
        "account-group-peer",
        "other-group-directory",
        "group-directory-acl",
        "group-directory-acl-unavailable",
        "group-directory-private-peer",
    }:
        storage.chmod(0o775)
        if case in {"group-directory-acl", "group-directory-acl-unavailable"}:
            acl = (
                Mock(return_value=b"extended ACL")
                if case == "group-directory-acl"
                else Mock(side_effect=OSError(errno.EACCES, "ACL unavailable"))
            )
        else:
            acl = Mock(side_effect=OSError(errno.ENODATA, "no extended ACL"))
        monkeypatch.setattr(linux_paths.os, "getgid", lambda: storage.stat().st_gid)
        monkeypatch.setattr(linux_paths.os, "getxattr", acl)
    if case == "group-directory-private-peer":
        private_peer = storage / ".loop"
        private_peer.mkdir(mode=0o700)
        (private_peer / "package").hardlink_to(source)
    if case == "private-ancestor-peer":
        private = storage / "cache"
        private.mkdir(mode=0o775)
        private.chmod(0o775)
        source = source.rename(private / source.name)
        alternate.mkdir(mode=0o700)
        (alternate / "package").hardlink_to(source)
    if case == "shared-write-home":
        account.chmod(0o770)
    if case == "writable-parent":
        tmp_path.chmod(0o770)
    if case in {
        "account-group-peer",
        "account-group-file",
        "other-group-peer",
        "owner-only-traversal",
    }:
        source.chmod(0o664)
    if case in {
        "account-group-peer",
        "account-group-file",
        "other-group-peer",
        "other-group-directory",
    }:
        account_group = source.stat().st_gid + int(
            case in {"other-group-peer", "other-group-directory"},
        )
        monkeypatch.setattr(linux_paths.os, "getgid", lambda: account_group)
    if case == "public-write-peer":
        source.chmod(0o666)
    denial = {"denied-home": (account,), "denied-file": (source,)}.get(case, ())
    selected_sources = {
        "scoped-sources": (storage, alternate),
        "protected-source-ancestor": (storage,),
    }.get(case, (account,))
    request = create(
        hard_denied_paths=denial,
        protected_host_roots=(alternate,) if case == "protected-storage" else (),
        permission_revision=None if case == "missing-revision" else 2,
    ).with_backend_options((), selected_sources)
    mount = {
        "peer-file-mount": source,
        "workspace-file-mount": alias,
        "mounted-account-alias": account,
        "separate-home-filesystem": account,
        "mounted-home-alias": tmp_path,
    }.get(case, Path("/"))
    mount_root = "/subtree" if case in {"mounted-home-alias", "mounted-account-alias"} else "/"
    fields = ["1", "0", "1:0", mount_root, str(mount), "rw", "-", "ext4", "device", "rw"]
    first = [[]] if case == "bad-mountinfo" else [fields]
    changed = [[*fields[:4], str(workspace / "late-mount"), *fields[5:]]]
    mountinfo = Mock(side_effect=[first, changed if case == "changed-mountinfo" else first])
    monkeypatch.setattr(linux_paths, "read_mountinfo", mountinfo)
    resolved = tmp_path / "another-account" if case == "wrong-account" else account
    monkeypatch.setattr(linux_paths, "hardlink_source_paths", lambda *_, **_options: (resolved,))
    if refusal is None:
        assert prepare_paths(request, scratch)[:4] == ((), (), (), {str(alias): source.stat()})
    else:
        with pytest.raises(ValueError, match=refusal):
            prepare_paths(request, scratch)
    if case in {"group-directory-acl", "group-directory-acl-unavailable"}:
        acl.assert_called()
    assert source.stat().st_nlink == (
        3
        if case
        in {
            "private-ancestor-peer",
            "several-installations",
            "scoped-sources",
            "protected-storage",
            "third-name",
            "group-directory-private-peer",
        }
        else 2
    )


@pytest.mark.parametrize(
    ("case", "refusal"),
    [
        ("approved", None),
        ("narrow-private", None),
        ("account-only", "names outside the verified scope"),
        ("regular-child", "names outside the verified scope"),
        ("public-child", "names outside the verified scope"),
        ("foreign-child", "names outside the verified scope"),
        ("private-name", "names outside the verified scope"),
        ("denied-child", "names outside the verified scope"),
        ("child-acl", "names outside the verified scope"),
        ("narrow-public", "source is not private"),
        ("non-sticky", "requires a protected sticky root"),
    ],
)
def test_temporary_peers_require_an_approved_private_branch(
    bound,
    tmp_path,
    monkeypatch,
    case,
    refusal,
):
    """Accept only authorized metadata peers under a real private temporary branch."""
    create, workspace, scratch = bound
    account, temporary = tmp_path / "account", tmp_path / "host-temporary"
    branch = temporary / (".loop" if case == "private-name" else "branch")
    account.mkdir(mode=0o700)
    temporary.mkdir()
    branch.mkdir(mode=0o700)
    temporary.chmod(0o777 if case == "non-sticky" else 0o1777)
    if case in {"public-child", "narrow-public"}:
        branch.chmod(0o755)
    visible = workspace / "data"
    visible.write_text("shared data")
    (account / "peer").hardlink_to(visible)
    peer = (temporary if case == "regular-child" else branch) / "peer"
    peer.hardlink_to(visible)
    anchor, owner = temporary.stat(), branch.stat()
    lstat, fstat = Path.lstat, os.fstat

    def owner_metadata(details):
        """Model the root-owned sticky anchor and a foreign directory without root privileges."""
        if os.path.samestat(details, anchor):
            uid = 0
        elif case == "foreign-child" and os.path.samestat(details, owner):
            uid = os.getuid() + 1
        else:
            return details
        values = list(details)
        values[4] = uid
        return os.stat_result(
            values,
            {"st_mtime_ns": details.st_mtime_ns, "st_ctime_ns": details.st_ctime_ns},
        )

    def getxattr(descriptor, _name):
        """Return an access ACL only for the selected private branch."""
        if case == "child-acl" and os.path.samestat(fstat(descriptor), owner):
            return b"managed-access-acl"
        raise OSError(errno.ENODATA, "no extended ACL")

    if case == "foreign-child":
        scandir = os.scandir

        @contextmanager
        def foreign_directory(descriptor):
            """Present the same foreign owner in both the directory entry and its descriptor."""
            with scandir(descriptor) as entries:
                if isinstance(descriptor, int) and os.path.samestat(fstat(descriptor), anchor):
                    yield (
                        SimpleNamespace(
                            name=entry.name,
                            inode=entry.inode,
                            is_dir=entry.is_dir,
                            stat=Mock(return_value=owner_metadata(owner)),
                        )
                        if entry.name == branch.name
                        else entry
                        for entry in entries
                    )
                else:
                    yield entries

        monkeypatch.setattr(os, "scandir", foreign_directory)
    monkeypatch.setattr(Path, "lstat", lambda path: owner_metadata(lstat(path)))
    monkeypatch.setattr(os, "fstat", lambda desc: owner_metadata(fstat(desc)))
    monkeypatch.setattr(os, "getxattr", getxattr)
    monkeypatch.setattr(linux_paths, "protected_path", lambda path, **_kwargs: path)
    monkeypatch.setattr(linux_paths, "temporary_hardlink_sources", lambda *_: (temporary,))
    monkeypatch.setattr(
        linux_paths,
        "hardlink_source_paths",
        lambda *_, include_temporary=False, **_options: (
            (account, temporary) if include_temporary else (account,)
        ),
    )
    monkeypatch.setattr(
        linux_paths,
        "read_mountinfo",
        lambda: [["1", "0", "1:0", "/", "/", "rw", "-", "ext4", "disk", "rw"]],
    )
    sources = {
        "account-only": (account,),
        "narrow-private": (account, branch),
        "narrow-public": (account, branch),
    }.get(case, (account, temporary))
    request = create(
        permission_revision=1,
        hard_denied_paths=(branch,) if case == "denied-child" else (),
    ).with_backend_options((), sources)

    if refusal is None:
        assert prepare_paths(request, scratch).hardlinked == {str(visible): visible.stat()}
    else:
        with pytest.raises(ValueError, match=refusal):
            prepare_paths(request, scratch)
    assert visible.stat().st_nlink == 3


@pytest.mark.parametrize("concealed", [False, True])
def test_cache_is_unused_when_all_visible_links_are_accounted_for(
    bound,
    tmp_path,
    monkeypatch,
    concealed,
):
    """Ordinary and masked files work without inspecting an unrelated unsafe cache."""
    create, workspace, scratch = bound
    cache = tmp_path / ".cache"
    cache.mkdir()
    cache.chmod(0o777)
    directory = workspace / "retired"
    directory.mkdir()
    (directory / "first").write_text("data")
    peer = (tmp_path if concealed else directory) / "second"
    peer.hardlink_to(directory / "first")
    request = create(
        hard_denied_paths=(directory,) if concealed else (),
        permission_revision=1,
    ).with_backend_options((), (cache,))
    mountinfo = Mock(side_effect=AssertionError("Unexpected cache inspection."))
    monkeypatch.setattr(linux_paths, "read_mountinfo", mountinfo)
    monkeypatch.setattr(linux_paths, "hardlink_source_paths", lambda *_, **_options: (cache,))

    _, private, _, immutable = prepare_paths(request, scratch)[:4]
    assert (directory in private) is concealed
    assert (str(directory / "first") in immutable) is not concealed
    mountinfo.assert_not_called()


@pytest.mark.parametrize("case", ["ordinary", "world_writable", "hard_denied", "access_acl"])
def test_filesystem_metadata_only_verifies_eligible_external_peers(
    bound,
    tmp_path,
    monkeypatch,
    case,
):
    """Require closed and permitted external witnesses for the visible inode."""
    create, workspace, scratch = bound
    account, external = tmp_path / "account", tmp_path / "device"
    external.mkdir(mode=0o755)
    store = external / "package-store"
    store.mkdir(mode=0o755)
    if case == "world_writable":
        external.chmod(0o777)
    if case == "access_acl":
        store.chmod(0o775)
    peer = store / "shared.py"
    peer.write_text("value = 1\n")
    visible = workspace / "shared.py"
    visible.hardlink_to(peer)
    monkeypatch.setattr(
        linux_paths,
        "hardlink_source_paths",
        lambda *_, include_filesystem=False, **_options: (
            (account, external) if include_filesystem else (account,)
        ),
    )
    monkeypatch.setattr(
        linux_paths,
        "read_mountinfo",
        lambda: [["1", "0", "1:0", "/", "/", "rw", "-", "ext4", "disk", "rw"]],
    )
    monkeypatch.setattr(linux_paths, "temporary_hardlink_sources", lambda *_: (tmp_path / "temp",))
    monkeypatch.setattr(os, "getxattr", Mock(return_value=b"acl"))
    request = create(
        permission_revision=1,
        hard_denied_paths=(store,) if case == "hard_denied" else (),
    ).with_backend_options((), (external,))

    with pytest.raises(ValueError, match="names outside the verified scope"):
        prepare_paths(request.with_backend_options((), ()), scratch)
    if case == "ordinary":
        assert prepare_paths(request, scratch).hardlinked == {str(visible): visible.stat()}
    else:
        expected = (
            "world-writable" if case == "world_writable" else "names outside the verified scope"
        )
        with pytest.raises(ValueError, match=expected):
            prepare_paths(request, scratch)
    assert visible.stat().st_nlink == 2


@pytest.mark.parametrize("case", ["current", "moved", "partial", "denied", "changed-ancestry"])
def test_linux_peer_directory_hints_still_require_a_complete_current_view(
    bound,
    tmp_path,
    monkeypatch,
    case,
):
    """Broaden an incomplete hint search within the same verified data view."""
    create, workspace, scratch = bound
    parent = tmp_path / "cache-parent"
    account = parent / "account"
    old, new = account / "old", account / "new"
    parent.mkdir(mode=0o755)
    account.mkdir(mode=0o755)
    old.mkdir(mode=0o755)
    new.mkdir(mode=0o755)
    peer = old / "data"
    peer.write_text("shared data")
    visible = workspace / "data"
    visible.hardlink_to(peer)
    hints = Mock(directories=frozenset(map(str, (account, old))))
    if case in {"moved", "changed-ancestry"}:
        peer.rename(new / peer.name)
    elif case == "partial":
        (new / peer.name).hardlink_to(peer)
    denial = (old,) if case == "denied" else ()
    request = create(hard_denied_paths=denial, permission_revision=1).with_backend_options(
        (),
        (account,),
    )
    monkeypatch.setattr(linux_paths, "hardlink_source_paths", lambda *_, **_options: (account,))
    mounts = Mock(return_value=[["1", "0", "1:0", "/", "/", "rw", "-", "ext4", "disk", "rw"]])
    monkeypatch.setattr(linux_paths, "read_mountinfo", mounts)
    scans = []
    scan = HardlinkInventory.scan

    def observe_scan(inventory, roots, *args, **kwargs):
        """Record complete scans of the admitted data view."""
        scans.append(roots)
        return scan(inventory, roots, *args, **kwargs)

    monkeypatch.setattr(HardlinkInventory, "scan", observe_scan)
    if case == "changed-ancestry":
        scandir = os.scandir
        hinted_directory = old.stat()

        @contextmanager
        def finish_hinted_search(descriptor):
            """Withdraw source ancestry authority before the wider search."""
            with scandir(descriptor) as entries:
                yield entries
            if isinstance(descriptor, int) and os.path.samestat(
                os.fstat(descriptor),
                hinted_directory,
            ):
                parent.chmod(0o777)

        monkeypatch.setattr(os, "scandir", finish_hinted_search)
        with pytest.raises(ValueError, match="unsafe account ancestry"):
            prepare_paths(request, scratch, alias_hints=hints)
        hints.store.assert_not_called()
    elif case == "denied":
        with pytest.raises(ValueError, match="names outside the verified scope"):
            prepare_paths(request, scratch, alias_hints=hints)
        hints.store.assert_not_called()
    else:
        assert prepare_paths(request, scratch, alias_hints=hints)[:4] == (
            (),
            (),
            (),
            {str(visible): visible.stat()},
        )
        expected = {"moved": (new,), "partial": (old, new)}.get(case, (old,))
        hints.store.assert_called_once_with(frozenset(map(str, (account, *expected))))
    assert scans == [(workspace, scratch)]
    assert mounts.call_count == (1 if case == "changed-ancestry" else 2)


def test_native_inventory_clears_review_hint_after_a_peer_directory_moves(
    bound,
    tmp_path,
    monkeypatch,
):
    """Stop offering metadata access once the same inode's names are in the data view."""
    create, workspace, scratch = bound
    account = tmp_path / "account"
    peers = account / "peers"
    account.mkdir(mode=0o755)
    peers.mkdir(mode=0o755)
    original = peers / "remote-name"
    original.write_text("shared")
    visible = workspace / "local-name"
    visible.hardlink_to(original)
    runtime = tmp_path / "runtime"
    (runtime / "user" / str(os.getuid())).mkdir(mode=0o700, parents=True)
    monkeypatch.setattr(host, "SYSTEM_RUNTIME_DIRECTORY", runtime)
    monkeypatch.setattr(linux_paths, "hardlink_source_paths", lambda *_, **_options: (account,))
    monkeypatch.setattr(
        linux_paths,
        "read_mountinfo",
        lambda: [["1", "0", "1:0", "/", "/", "rw", "-", "ext4", "disk", "rw"]],
    )
    request = create(permission_revision=1).with_backend_options((), (account,))
    view = alias_hints.review_scope(request)
    with alias_hints.AliasDirectoryHints.open(workspace, (account,)) as hints:
        prepare_paths(request, scratch, alias_hints=hints)
        recorded = hints.review_witness(view)
        assert recorded is not None and recorded.path == visible
        peers.rename(workspace / "peers")
        assert recorded.matches(visible.stat())
        prepare_paths(request, scratch, alias_hints=hints)
        assert hints.review_witness(view) is None


def test_advisory_link_review_rechecks_a_changed_opening_witness(bound, tmp_path, monkeypatch):
    """Use a fresh inode observation if a linked file changes during advisory discovery."""
    create, workspace, scratch = bound
    name = workspace / "shared"
    name.write_text("original")
    (tmp_path / "peer").hardlink_to(name)
    identity = workspace.stat()
    scandir = os.scandir
    updated = False

    @contextmanager
    def observe(descriptor):
        """Change the inode once after the physical directory has been examined."""
        nonlocal updated
        with scandir(descriptor) as entries:
            yield entries
        if not updated and os.path.samestat(os.fstat(descriptor), identity):
            name.write_text("longer current content")
            os.utime(name, (0, 0))
            updated = True

    monkeypatch.setattr(os, "scandir", observe)
    with pytest.raises(linux_paths.IncompleteHardlinkAliases) as error:
        prepare_paths(create(), scratch, advisory=True)
    observed_name, details = error.value.witness
    assert updated and observed_name == name and details.st_size == name.stat().st_size


def test_advisory_review_rebuilds_when_its_first_group_is_already_complete(bound, tmp_path):
    """A local alias group cannot conceal another group that needs account metadata review."""
    create, workspace, scratch = bound
    local = workspace / "local"
    local.touch()
    (workspace / "local-peer").hardlink_to(local)
    directory = workspace / "directory"
    directory.mkdir()
    needs_review = directory / "shared"
    needs_review.touch()
    (tmp_path / "outside-peer").hardlink_to(needs_review)

    with pytest.raises(IncompleteHardlinkAliases) as refusal:
        prepare_paths(create(), scratch, advisory=True)

    assert refusal.value.witness[0] == needs_review


def test_advisory_link_review_closes_its_witness_without_closing_other_inodes(
    bound,
    tmp_path,
    monkeypatch,
):
    """The review proposal needs a live missing peer, while admission closes every name."""
    create, workspace, scratch = bound
    name = workspace / "shared"
    name.write_text("external peer")
    (tmp_path / "peer").hardlink_to(name)
    ordinary = workspace / "ordinary"
    ordinary.write_text("complete group")
    alias = workspace / "ordinary-alias"
    alias.hardlink_to(ordinary)
    lstat = os.lstat
    checked = set()

    def observe(path, *args, **kwargs):
        """Record the closing checks separately from the opening directory walk."""
        if isinstance(path, str):
            checked.add(path)
        return lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", observe)
    with pytest.raises(linux_paths.IncompleteHardlinkAliases):
        prepare_paths(create(), scratch, advisory=True)
    assert str(name) in checked
    assert checked.isdisjoint((str(ordinary), str(alias)))
    checked.clear()

    with pytest.raises(linux_paths.IncompleteHardlinkAliases):
        prepare_paths(create(), scratch)
    assert {str(name), str(ordinary), str(alias)} <= checked


@pytest.mark.parametrize("case", ["changed", "different-name"])
def test_linux_hardlink_binding_requires_the_current_inventory_identity(binding, monkeypatch, case):
    """The actual mount descriptor must match both the verified inode and name."""
    _, parent, _, _ = binding
    file = parent / "shared"
    file.touch()
    (parent / "peer").hardlink_to(file)
    original = file.stat()
    if case == "changed":
        file.write_text("changed after inspection")
        os.utime(file, (0, 0))
        expected = "Linux bound mount source changed"
    else:
        monkeypatch.setattr(os, "readlink", Mock(return_value=str(parent / "peer")))
        expected = "Linux hardlink mount source is not canonical"
    with (
        ExitStack() as opened,
        pytest.raises(ValueError, match=expected),
    ):
        linux_paths._bind_sources((file,), opened, float("inf"), hardlinks={str(file): original})


@pytest.mark.parametrize("authority", ["read", "write", "workspace", "descendant"])
def test_runtime_duplicate_does_not_reclassify_system_hardlinks_as_data(
    bound,
    tmp_path,
    monkeypatch,
    authority,
):
    """Only exact authenticated read-only runtime duplicates avoid the data alias census."""
    create, _, scratch = bound
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    selected = runtime / "child" if authority == "descendant" else runtime
    selected.mkdir(exist_ok=True)
    outside = tmp_path / "outside"
    outside.write_text("system-tool")
    (selected / "tool").hardlink_to(outside)
    changes = {"read_roots": (selected,)}
    if authority == "write":
        changes["write_roots"] = (selected,)
    elif authority == "workspace":
        changes.update(workspace=selected, cwd=selected, write_roots=())
    request = create(**changes)
    with pytest.raises(ValueError, match="Incomplete hardlink aliases"):
        prepare_paths(request, scratch)
    if authority == "read":
        assert prepare_paths(request, scratch, runtime_roots=(runtime,))[:4] == ((), (), (), {})
    else:
        with pytest.raises(ValueError, match="Incomplete hardlink aliases"):
            prepare_paths(request, scratch, runtime_roots=(runtime,))


@pytest.mark.parametrize("source", ["instruction", "private"])
def test_prepare_paths_rejects_hardlinks_to_protected_or_private_files(bound, source):
    """A hardlink cannot expose protected instructions or private workspace data by alias."""
    create, workspace, scratch = bound
    protected = workspace / "AGENTS.md" if source == "instruction" else workspace / ".ssh"
    protected.write_text("restricted")
    os.link(protected, workspace / "alias")
    with pytest.raises(ValueError, match="hardlinked file aliases protected or private data"):
        prepare_paths(create(), scratch)


@pytest.mark.parametrize("name", ["AGENTS.md", ".git", ".ssh", ".loop/alias"])
def test_prepare_paths_rejects_protected_symlinks_without_following_them(bound, tmp_path, name):
    """Protected and private aliases, including descendants, fail before mount preparation."""
    create, workspace, scratch = bound
    outside = tmp_path / "outside"
    outside.mkdir()
    alias = workspace / name
    alias.parent.mkdir(exist_ok=True)
    alias.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="protected or private entry is a symlink"):
        prepare_paths(create(), scratch)


def test_prepare_paths_skips_ordinary_symlinks_and_preserves_bound_read_aliases(bound, tmp_path):
    """Ordinary links are not traversed; shared approved alias identities remain required."""
    create, workspace, scratch = bound
    external = tmp_path / "external"
    external.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "AGENTS.md"
    secret.write_text("outside")
    (workspace / "escape").symlink_to(outside, target_is_directory=True)
    alias = workspace / "approved"
    alias.symlink_to(external, target_is_directory=True)
    request = create(read_roots=(external,), read_aliases=(alias,))
    assert prepare_paths(request, scratch)[:4] == ((), (), (), {})
    alias.unlink()
    alias.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="approved path authority changed"):
        prepare_paths(request, scratch)
    with (
        pytest.raises(ValueError, match="alias target is outside the mounted view"),
        mount_arguments(request, scratch),
    ):
        pytest.fail("A retargeted alias must not reach mount construction.")


@pytest.mark.parametrize("git_create", [False, True])
def test_prepare_paths_limits_git_authority_to_top_level_metadata(bound, git_create):
    """Git write/create grants keep nested Git, instructions and controls protected."""
    create, workspace, scratch = bound
    git = workspace / ".git"
    if git_create:
        request = create(git_create=True)
        assert prepare_paths(request, scratch)[:4] == ((), (), (), {})
        return
    nested = git / "nested/.git"
    nested.mkdir(parents=True)
    (nested / "config").write_text("nested")
    (git / "config").write_text("writable")
    instruction = git / "AGENTS.md"
    instruction.write_text("protected")
    request = create(write_roots=(workspace, git))
    protected, private, anchors, hardlinked = prepare_paths(request, scratch)[:4]
    assert protected == tuple(sorted((nested, instruction)))
    assert private == ()
    assert anchors == tuple(sorted((git, nested.parent, nested)))
    assert hardlinked == {}


@pytest.mark.parametrize("unsafe", ["binding", "mode", "owner", "type"])
def test_prepare_paths_refuses_unsafe_scratch_before_scanning(bound, monkeypatch, tmp_path, unsafe):
    """Only the bound ordinary-owned private directory may supply command scratch."""
    create, _, scratch = bound
    request = create()
    if unsafe == "binding":
        request = replace(
            request,
            environment=tuple({**request.shell_environment(), "TMPDIR": "/unbound"}.items()),
        )
    elif unsafe == "mode":
        scratch.chmod(0o755)
    elif unsafe == "owner":
        monkeypatch.setattr("loop.execution.sandbox.linux.paths.os.getuid", lambda: -1)
    else:
        scratch = tmp_path / "file-scratch"
        scratch.write_text("not a directory")
        request = replace(
            request,
            environment=tuple({**request.shell_environment(), "TMPDIR": str(scratch)}.items()),
        )
    with pytest.raises(ValueError, match="scratch is not a bound private directory"):
        prepare_paths(request, scratch)


@pytest.mark.parametrize("stale_after", [False, True])
def test_prepare_paths_rechecks_shared_authority_before_and_after_inspection(
    bound,
    monkeypatch,
    stale_after,
):
    """A stale shared request never becomes a mount preparation result."""
    create, _, scratch = bound
    request = create()
    responses = iter((True, False) if stale_after else (False,))
    monkeypatch.setattr(SandboxRequest, "paths_are_current", lambda self: next(responses))
    with pytest.raises(ValueError, match="approved path authority changed"):
        prepare_paths(request, scratch)


@pytest.mark.parametrize("phase", ["initial", "directory", "entry", "recheck", "final"])
def test_prepare_paths_enforces_the_deadline_at_every_scan_boundary(bound, monkeypatch, phase):
    """Expired preparation never returns mount authority, including empty or wide directories."""
    create, workspace, scratch = bound
    if phase == "entry":
        (workspace / "input").write_text("input")
    request = create()
    expiry_call = {"initial": 1, "directory": 2, "entry": 3, "recheck": 4, "final": 6}[phase]
    calls = 0

    def clock():
        """Expire exactly at the selected observable scan boundary."""
        nonlocal calls
        calls += 1
        return request.deadline if calls == expiry_call else 0

    monkeypatch.setattr("loop.execution.sandbox.linux.paths.time.monotonic", clock)
    with pytest.raises(TimeoutError, match="deadline expired|exceeded the command deadline"):
        prepare_paths(request, scratch)


@pytest.mark.parametrize("unsafe", ["file", "symlink", "private"])
def test_prepare_paths_rejects_unsafe_grant_roots(bound, tmp_path, unsafe):
    """Root validation refuses malformed direct callers and canonical private data grants."""
    create, _, scratch = bound
    root = tmp_path / (".ssh" if unsafe == "private" else "outside")
    if unsafe == "file":
        root.write_text("not a directory")
    else:
        root.mkdir()
    if unsafe == "symlink":
        alias = tmp_path / "alias"
        alias.symlink_to(root, target_is_directory=True)
        root = alias
    request = replace(create(), read_roots=(root,))
    diagnostic = "includes private data" if unsafe == "private" else "not a real directory"
    with pytest.raises(ValueError, match=diagnostic):
        prepare_paths(request, scratch)


def test_prepare_paths_refuses_unsafe_private_entry_types(bound):
    """A private FIFO cannot be passed as a regular-file or directory mask target."""
    create, workspace, scratch = bound
    os.mkfifo(workspace / ".ssh")
    with pytest.raises(ValueError, match="private entry has an unsafe type"):
        prepare_paths(create(), scratch)


@pytest.mark.parametrize("change", ["descriptor", "pathname", "root"])
def test_prepare_paths_rejects_directory_drift_and_closes_scan_descriptors(
    bound,
    monkeypatch,
    change,
):
    """Changed directory metadata or final root identity fails with every scan FD closed."""
    create, workspace, scratch = bound
    request = create()
    original_fstat = os.fstat
    original_lstat = Path.lstat
    original_close = os.close
    opened, closed = set(), set()
    calls = 0

    def fstat(descriptor):
        """Supply one changed descriptor identity at the final directory check."""
        nonlocal calls
        calls += 1
        opened.add(descriptor)
        details = original_fstat(descriptor)
        if change == "descriptor" and calls == 2:
            values = list(details)
            values[1] += 1
            return os.stat_result(values)
        return details

    root_calls = 0

    def lstat(path, *args, **kwargs):
        """Model pathname drift only at a selected post-scan identity comparison."""
        nonlocal root_calls
        details = original_lstat(path, *args, **kwargs)
        if path == workspace and opened:
            root_calls += 1
            selected = 1 if change == "pathname" else 3
            if change != "descriptor" and root_calls == selected:
                workspace.rename(workspace.with_name("old-workspace"))
                workspace.mkdir()
                details = original_lstat(path, *args, **kwargs)
        return details

    def close(descriptor):
        """Observe closure at the public OS descriptor boundary."""
        closed.add(descriptor)
        original_close(descriptor)

    monkeypatch.setattr("loop.execution.sandbox.linux.paths.os.fstat", fstat)
    monkeypatch.setattr("loop.execution.sandbox.linux.paths.os.close", close)
    monkeypatch.setattr(Path, "lstat", lstat)
    diagnostic = {
        "root": "path root changed",
        "descriptor": "Alias inventory directory changed",
        "pathname": "Alias inventory directory changed",
    }[change]
    with pytest.raises(ValueError, match=diagnostic):
        prepare_paths(request, scratch)
    assert opened == closed


def test_prepare_paths_rechecks_earlier_directories_after_the_complete_walk(bound, monkeypatch):
    """Rebuild mount targets when a protected subtree moves during the first scan."""
    create, workspace, scratch = bound
    nested = workspace / "nested"
    nested.mkdir()
    (nested / "AGENTS.md").write_text("protected")
    request = create()
    original = os.scandir
    identity = nested.stat()
    observations = 0

    @contextmanager
    def scandir(descriptor):
        """Move the prior ancestor after its closing directory read."""
        nonlocal observations
        with original(descriptor) as entries:
            yield entries
        if isinstance(descriptor, int) and os.path.samestat(os.fstat(descriptor), identity):
            observations += 1
            if observations == 2:
                nested.rename(workspace / "old-nested")
                nested.mkdir()

    monkeypatch.setattr(os, "scandir", scandir)
    moved = workspace / "old-nested"
    assert prepare_paths(request, scratch)[:4] == ((moved / "AGENTS.md",), (), (moved,), {})


@pytest.mark.parametrize(
    ("name", "location", "kind"),
    [
        (".aws", "workspace", "directory"),
        (".aws", "scratch", "directory"),
        (".Env.Production", "workspace", "private"),
        ("sensitive", "workspace", "exact-denial"),
        ("WORKSPACE-POLICY.md", "workspace", "control"),
        (".agents/skills", "workspace", "control"),
    ],
)
def test_prepare_paths_classifies_again_after_live_membership_change(
    bound,
    monkeypatch,
    name,
    location,
    kind,
):
    """A membership retry refreshes the protected and private classification before binding."""
    create, workspace, scratch = bound
    path = (scratch if location == "scratch" else workspace) / "nested" / name
    path.parent.mkdir(parents=True)
    directory = path.parent.stat()
    original = os.scandir
    first = True

    @contextmanager
    def scandir(descriptor):
        """Publish a new policy entry just after its initial scan."""
        nonlocal first
        with original(descriptor) as entries:
            yield entries
        if (
            isinstance(descriptor, int)
            and os.path.samestat(os.fstat(descriptor), directory)
            and first
        ):
            first = False
            if kind == "directory":
                path.mkdir()
            else:
                path.touch()
                os.utime(path.parent, (0, 0))

    monkeypatch.setattr(os, "scandir", scandir)
    request = create(
        protected_instruction_names=("WORKSPACE-POLICY.md",),
        hard_denied_paths=(path,) if kind == "exact-denial" else (),
    )
    anchor = path if kind == "directory" else path.parent
    root = scratch if location == "scratch" else workspace
    anchors = (anchor, *(parent for parent in anchor.parents if parent.is_relative_to(root)))
    assert prepare_paths(request, scratch)[:4] == (
        (path,) if kind == "control" else (),
        () if kind == "control" else (path,),
        tuple(sorted(set(anchors) - {root})),
        {},
    )


@pytest.fixture
def binding(monkeypatch, bound):
    """Observe portable descriptor ownership while modeling the Linux O_PATH capability."""
    monkeypatch.setattr(os, "O_PATH", 0, raising=False)
    original_open = os.open
    original_readlink = os.readlink
    descriptors = []
    descriptor_paths = {}

    def open_path(path, flags, *args, **kwargs):
        """Record mount descriptors separately from directory scanning descriptors."""
        descriptor = original_open(path, flags, *args, **kwargs)
        if not flags & os.O_DIRECTORY:
            descriptors.append(descriptor)
            descriptor_paths[f"/proc/self/fd/{descriptor}"] = os.fspath(path)
        return descriptor

    def read_bound_path(path, *args, **kwargs):
        """Model the Linux procfs pathname of a held mount descriptor."""
        if path in descriptor_paths:
            return descriptor_paths[path]
        if hasattr(fcntl, "F_GETPATH") and os.fspath(path).startswith("/proc/self/fd/"):
            data = fcntl.fcntl(int(os.path.basename(path)), fcntl.F_GETPATH, bytes(1024))
            return os.fsdecode(data.split(b"\0", 1)[0])
        return original_readlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_path)
    monkeypatch.setattr(os, "readlink", read_bound_path)
    return *bound, descriptors


@pytest.mark.parametrize("caller_failure", [False, True])
def test_bind_paths_pins_complete_sources_and_closes_them_on_exit(
    binding,
    tmp_path,
    caller_failure,
):
    """All live roots and protection targets are pinned once and owned only by the context."""
    create, workspace, scratch, opened = binding
    protected = workspace / "nested/AGENTS.md"
    protected.parent.mkdir()
    protected.write_text("instructions")
    private_file = workspace / ".ssh"
    private_file.write_text("credential")
    private_directory = scratch / ".aws"
    private_directory.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    request = create(read_roots=(workspace, external))
    expected = {
        workspace,
        scratch,
        external,
        protected,
        protected.parent,
        private_file,
        private_directory,
    }

    def inspect():
        """Require live inode matches and simulate an optional trusted caller failure."""
        with bind_paths(request, scratch) as (inventories, descriptors):
            assert inventories[:4] == (
                (protected,),
                tuple(sorted((private_file, private_directory))),
                tuple(sorted((protected.parent, private_directory))),
                {},
            )
            assert set(descriptors) == expected
            assert len(set(descriptors.values())) == len(expected) == len(opened)
            for path, descriptor in descriptors.items():
                assert os.fstat(descriptor).st_ino == path.lstat().st_ino
                assert not os.get_inheritable(descriptor)
            if caller_failure:
                raise RuntimeError("caller failed")

    if caller_failure:
        with pytest.raises(RuntimeError, match="caller failed"):
            inspect()
    else:
        inspect()
    for descriptor in opened:
        with pytest.raises(OSError) as error:
            os.fstat(descriptor)
        assert error.value.errno == errno.EBADF
    assert private_file.read_text() == "credential"


def test_bind_paths_refuses_missing_linux_descriptor_support(bound, monkeypatch):
    """Unsupported platforms fail before path preparation rather than using pathname binds."""
    create, _, scratch = bound
    monkeypatch.delattr(os, "O_PATH", raising=False)
    with (
        pytest.raises(OSError, match="requires O_PATH") as error,
        bind_paths(create(), scratch),
    ):
        pytest.fail("unsupported platform yielded mount sources")
    assert error.value.errno == errno.ENOTSUP


@pytest.mark.parametrize("unsafe", ["fifo", "symlink", "hardlink", "ancestor_symlink"])
def test_bind_paths_refuses_unsafe_post_scan_sources(binding, monkeypatch, tmp_path, unsafe):
    """Post-scan special files, linked files and noncanonical source paths fail with FDs closed."""
    create, workspace, scratch, opened = binding
    protected = workspace / "nested/AGENTS.md"
    protected.parent.mkdir()
    protected.write_text("instructions")
    outside = tmp_path / "outside"
    outside.write_text("outside")
    request = create()
    original_open = os.open

    def open_path(path, flags, *args, **kwargs):
        """Change the later protected source after the scan and initial root bindings."""
        descriptor = original_open(path, flags, *args, **kwargs)
        if path == scratch and not flags & os.O_DIRECTORY:
            if unsafe == "ancestor_symlink":
                protected.parent.rename(workspace / "old-nested")
                protected.parent.symlink_to(workspace / "old-nested", target_is_directory=True)
            else:
                protected.unlink()
                if unsafe == "fifo":
                    os.mkfifo(protected)
                elif unsafe == "symlink":
                    protected.symlink_to(outside)
                else:
                    os.link(outside, protected)
        return descriptor

    monkeypatch.setattr(os, "open", open_path)
    with (
        pytest.raises(ValueError, match="mount source is not a real directory or single-link file"),
        bind_paths(request, scratch),
    ):
        pytest.fail("unsafe source yielded a binding")
    for descriptor in opened:
        with pytest.raises(OSError) as error:
            os.fstat(descriptor)
        assert error.value.errno == errno.EBADF


@pytest.mark.parametrize("change", ["opening", "pathname", "descriptor", "open_failure"])
def test_bind_paths_refuses_source_drift_and_open_errors(binding, monkeypatch, change):
    """Changed descriptors/pathnames or a failed later open never leak prior mount descriptors."""
    create, workspace, scratch, opened = binding
    request = create()
    original_fstat, original_lstat, original_open = os.fstat, Path.lstat, os.open
    observations = 0

    def fstat(descriptor):
        """Change identity at opening or at the whole-binding descriptor recheck."""
        nonlocal observations
        details = original_fstat(descriptor)
        if descriptor in opened:
            observations += 1
            selected = 1 if change == "opening" else 3
            if change in ("opening", "descriptor") and observations == selected:
                fields = {
                    name: getattr(details, name)
                    for name in (
                        "st_dev",
                        "st_ino",
                        "st_mode",
                        "st_uid",
                        "st_gid",
                        "st_nlink",
                        "st_mtime_ns",
                        "st_ctime_ns",
                    )
                }
                return SimpleNamespace(**{**fields, "st_ino": details.st_ino + 1})
        return details

    def lstat(path, *args, **kwargs):
        """Replace a previously bound pathname at the final source recheck."""
        if change == "pathname" and path == workspace and len(opened) == 2:
            workspace.rename(workspace.with_name("old-workspace"))
            workspace.mkdir()
        return original_lstat(path, *args, **kwargs)

    def open_path(path, flags, *args, **kwargs):
        """Fail a later mount open after a prior descriptor was acquired."""
        if change == "open_failure" and path == scratch and not flags & os.O_DIRECTORY:
            raise PermissionError(errno.EACCES, "controlled source open denial")
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "fstat", fstat)
    monkeypatch.setattr(Path, "lstat", lstat)
    monkeypatch.setattr(os, "open", open_path)
    if change == "open_failure":
        expected, diagnostic = PermissionError, "controlled source open denial"
    else:
        expected = ValueError
        diagnostic = (
            "source changed during binding" if change == "opening" else "bound mount source changed"
        )
    with pytest.raises(expected, match=diagnostic), bind_paths(request, scratch):
        pytest.fail("changed source yielded a binding")
    assert opened
    for descriptor in opened:
        with pytest.raises(OSError) as error:
            original_fstat(descriptor)
        assert error.value.errno == errno.EBADF


def test_bind_paths_rechecks_shared_request_after_descriptor_binding(binding, monkeypatch):
    """Authority changes after scanning still refuse entry and close every pinned root."""
    create, _, scratch, opened = binding
    request = create()
    responses = iter((True, True, False))
    monkeypatch.setattr(SandboxRequest, "paths_are_current", lambda self: next(responses))
    with (
        pytest.raises(ValueError, match="approved path authority changed"),
        bind_paths(request, scratch),
    ):
        pytest.fail("stale request yielded a binding")
    for descriptor in opened:
        with pytest.raises(OSError) as error:
            os.fstat(descriptor)
        assert error.value.errno == errno.EBADF


@pytest.mark.parametrize("phase", ["source", "recheck", "yield"])
def test_bind_paths_enforces_deadline_during_binding_and_before_yield(binding, monkeypatch, phase):
    """Binding expiry closes held descriptors and never hands preparation to a caller."""
    create, _, scratch, opened = binding
    request = create()
    calls = 0

    def clock():
        """Expire after the first real mount descriptor at the selected binding boundary."""
        nonlocal calls
        calls += bool(opened)
        return request.deadline if calls == {"source": 1, "recheck": 2, "yield": 4}[phase] else 0

    monkeypatch.setattr("loop.execution.sandbox.linux.paths.time", SimpleNamespace(monotonic=clock))
    with (
        pytest.raises(TimeoutError, match="exceeded the command deadline"),
        bind_paths(request, scratch),
    ):
        pytest.fail("expired preparation yielded a binding")
    assert opened
    for descriptor in opened:
        with pytest.raises(OSError) as error:
            os.fstat(descriptor)
        assert error.value.errno == errno.EBADF


@pytest.mark.parametrize("read_only", [False, True])
def test_mount_arguments_preserves_grant_roles_protection_and_private_masks(binding, read_only):
    """Preserve sibling writes, apply protections last and inherit no credentials."""
    create, workspace, scratch, opened = binding
    instruction = workspace / "nested/AGENTS.md"
    instruction.parent.mkdir()
    instruction.write_text("instructions")
    private = workspace / ".ssh"
    private.mkdir()
    (private / "AGENTS.md").write_text("private instructions")
    request = create(write_roots=() if read_only else (workspace,))
    expected_guards = (
        None
        if read_only
        else linux_paths.OutputIgnoreGuards(
            (workspace,),
            tuple(sorted((workspace / ".git", private, instruction.parent))),
        )
    )
    observe = Mock()
    with mount_arguments(request, scratch, observe_ignore_guards=observe) as (
        arguments,
        inherited,
        _,
        _,
    ):
        observe.assert_called_once_with(expected_guards)
        operation = "--ro-bind-fd" if read_only else "--bind-fd"
        workspace_index = arguments.index(str(workspace))
        assert arguments[workspace_index - 2] == operation
        workspace_fd = int(arguments[workspace_index - 1])
        nested_index = arguments.index(str(instruction.parent))
        assert arguments[nested_index - 2] == operation
        protected_index = arguments.index(str(instruction))
        assert protected_index > nested_index
        assert arguments[protected_index - 2] == "--ro-bind-fd"
        assert arguments[-5:-3] == ("--dir", str(_TEST_NATIVE_SCRATCH))
        assert arguments[-3] == "--bind-fd"
        assert arguments[-1] == str(_TEST_NATIVE_SCRATCH)
        assert int(arguments[-2]) in inherited
        assert str(private / "AGENTS.md") not in arguments
        assert set(inherited) < set(opened)
        assert workspace_fd in inherited
        assert all(os.fstat(descriptor).st_ino != private.stat().st_ino for descriptor in inherited)
    for descriptor in opened:
        with pytest.raises(OSError) as error:
            os.fstat(descriptor)
        assert error.value.errno == errno.EBADF
    assert (private / "AGENTS.md").read_text() == "private instructions"


@pytest.mark.parametrize("incomplete", [False, True])
def test_mount_arguments_bind_projected_hardlink_identities(binding, monkeypatch, incomplete):
    """Use a read-only identity table for projected names and keep other hardlink mounts."""
    create, workspace, scratch, _ = binding
    separate = workspace.parent / "separate"
    separate.mkdir()
    alias = workspace / "local"
    peer = separate / "peer"
    alias.write_text("shared", encoding="utf-8")
    peer.hardlink_to(alias)
    request = create(write_roots=(workspace, separate))
    if incomplete:
        stream = Mock()
        stream.write.return_value = 0
        monkeypatch.setattr(linux_paths.tempfile, "TemporaryFile", lambda: nullcontext(stream))
        with (
            pytest.raises(OSError, match="identity write was incomplete"),
            mount_arguments(request, scratch, projected_workspace=True),
        ):
            pytest.fail("The projected worker received an incomplete identity table.")
        return

    with mount_arguments(request, scratch, projected_workspace=True) as (
        arguments,
        inherited,
        _,
        _,
    ):
        index = arguments.index("--ro-bind-data")
        destination = arguments[index + 2]
        descriptor = int(arguments[index + 1])
        assert descriptor in inherited
        assert destination == str(linux_paths.NATIVE_PROJECTED_LINKS_PATH)
        assert alias not in _read_only_targets(arguments) and peer in _read_only_targets(arguments)
        details = alias.stat()
        assert os.pread(descriptor, 32, 0) == struct.pack("=QQ", details.st_dev, details.st_ino)


def test_mount_arguments_binds_only_a_private_session_temporary_subdirectory(binding, monkeypatch):
    """The conventional temporary path receives a pinned session-owned subtree."""
    create, _, scratch, _ = binding
    destination = Path("/unit-conventional-temp")
    monkeypatch.setattr(linux_paths, "NATIVE_CONVENTIONAL_TMP_PATH", destination, raising=False)
    request = create(scratch_root=scratch, scratch_data=True)

    with mount_arguments(request, scratch) as (arguments, inherited, _, _):
        index = len(arguments) - 1 - arguments[::-1].index(str(destination))
        assert arguments[index - 2] == "--bind-fd"
        descriptor = int(arguments[index - 1])
        assert descriptor in inherited
        backing = scratch / linux_paths.SESSION_CONVENTIONAL_TMP_NAME
        assert backing.stat().st_ino == os.fstat(descriptor).st_ino
        assert backing.stat().st_mode & 0o777 == 0o700


def test_conventional_temporary_mount_rejects_existing_hardlinks(binding, monkeypatch, tmp_path):
    """The conventional alias cannot bypass the session's shared-inode restriction."""
    create, _, scratch, _ = binding
    destination = Path("/unit-conventional-temp")
    monkeypatch.setattr(linux_paths, "NATIVE_CONVENTIONAL_TMP_PATH", destination)
    subtree = scratch / linux_paths.SESSION_CONVENTIONAL_TMP_NAME
    subtree.mkdir(mode=0o700)
    peers = tmp_path / "peers"
    peers.mkdir()
    outside = peers / "outside"
    outside.write_text("outside-data")
    os.link(outside, subtree / "link")
    request = create(scratch_root=scratch, scratch_data=True)

    with (
        pytest.raises(ValueError, match="Session scratch contains a shared inode"),
        mount_arguments(request, scratch),
    ):
        pytest.fail("A shared inode became accessible through the conventional alias")
    with pytest.raises(ValueError, match="Session scratch contains a shared inode"):
        prepare_paths(request, scratch, advisory=True)


def test_conventional_temporary_refuses_substituted_scratch_before_creation(binding, monkeypatch):
    """A scratch descriptor that no longer matches the grant is never mutated."""
    create, _, scratch, _ = binding
    monkeypatch.setattr(
        linux_paths,
        "NATIVE_CONVENTIONAL_TMP_PATH",
        Path("/unit-conventional-temp"),
    )
    monkeypatch.setattr(SandboxRequest, "directory_matches_descriptor", lambda *_: False)
    request = create(scratch_root=scratch, scratch_data=True)
    with (
        pytest.raises(ValueError, match="changed before temporary preparation"),
        mount_arguments(request, scratch),
    ):
        pytest.fail("An unbound scratch descriptor was used")
    assert not (scratch / linux_paths.SESSION_CONVENTIONAL_TMP_NAME).exists()


@pytest.mark.parametrize("error", [False, True])
def test_conventional_temporary_checks_acl_read_outcomes(binding, monkeypatch, error):
    """An empty ACL is accepted while unexpected inspection errors fail closed."""
    create, _, scratch, _ = binding
    monkeypatch.setattr(
        linux_paths,
        "NATIVE_CONVENTIONAL_TMP_PATH",
        Path("/unit-conventional-temp"),
    )
    request = create(scratch_root=scratch, scratch_data=True)
    original = os.getxattr

    def getxattr(path, name, *args, **kwargs):
        """Return the selected outcome only for the temporary subtree."""
        subtree = scratch / linux_paths.SESSION_CONVENTIONAL_TMP_NAME
        if (
            isinstance(path, int)
            and subtree.exists()
            and os.fstat(path).st_ino == subtree.stat().st_ino
        ):
            if error:
                raise OSError(errno.EIO, "ACL inspection failed")
            return b""
        return original(path, name, *args, **kwargs)

    monkeypatch.setattr(os, "getxattr", getxattr)
    expected = pytest.raises(OSError, match="ACL inspection failed") if error else nullcontext()
    with expected, mount_arguments(request, scratch):
        assert not error


def test_conventional_temporary_rechecks_source_after_scanning(binding, monkeypatch):
    """A changed temporary subtree is refused before any namespace arguments are yielded."""
    from contextlib import contextmanager

    create, _, scratch, _ = binding
    monkeypatch.setattr(
        linux_paths,
        "NATIVE_CONVENTIONAL_TMP_PATH",
        Path("/unit-conventional-temp"),
    )
    original = linux_paths.bind_paths

    @contextmanager
    def changed(*args, **kwargs):
        """Substitute the selected inode after the real binding scan."""
        with original(*args, **kwargs) as result:
            subtree = scratch / linux_paths.SESSION_CONVENTIONAL_TMP_NAME
            subtree.rename(scratch / "replaced")
            subtree.mkdir(mode=0o700)
            yield result

    monkeypatch.setattr(linux_paths, "bind_paths", changed)
    with (
        pytest.raises(ValueError, match="temporary subtree changed during binding"),
        mount_arguments(create(scratch_root=scratch, scratch_data=True), scratch),
    ):
        pytest.fail("A changed temporary subtree was mounted")


def test_conventional_temporary_rechecks_source_after_acl_inspection(binding, monkeypatch):
    """Metadata changed during ACL inspection cannot become a private mount source."""
    create, _, scratch, _ = binding
    monkeypatch.setattr(
        linux_paths,
        "NATIVE_CONVENTIONAL_TMP_PATH",
        Path("/unit-conventional-temp"),
    )
    subtree = scratch / linux_paths.SESSION_CONVENTIONAL_TMP_NAME

    def change_acl_target(_path, _name):
        """Change the inode authority while ACLs are being read."""
        subtree.chmod(0o750)
        return b""

    monkeypatch.setattr(os, "getxattr", change_acl_target)
    with (
        pytest.raises(ValueError, match="temporary subtree changed during inspection"),
        mount_arguments(create(scratch_root=scratch, scratch_data=True), scratch),
    ):
        pytest.fail("A changed temporary subtree was accepted")


def test_mount_arguments_rejects_stale_authority_before_temporary_creation(binding, monkeypatch):
    """Refuse stale grants before creating any temporary subtree."""
    create, _, scratch, _ = binding
    monkeypatch.setattr(SandboxRequest, "paths_are_current", lambda self: False)
    request = create(scratch_root=scratch, scratch_data=True)
    with (
        pytest.raises(ValueError, match="approved path authority changed"),
        mount_arguments(request, scratch),
    ):
        pytest.fail("Stale authority produced mount arguments")
    assert not (scratch / linux_paths.SESSION_CONVENTIONAL_TMP_NAME).exists()


@pytest.mark.parametrize("restricted", [False, True])
def test_conventional_temporary_mount_is_omitted_when_authority_overlaps(
    binding,
    monkeypatch,
    restricted,
):
    """Restricted scratch or an existing grant at the destination keeps the mount unavailable."""
    create, workspace, scratch, _ = binding
    destination = Path("/unit-conventional-temp") if restricted else workspace
    monkeypatch.setattr(linux_paths, "NATIVE_CONVENTIONAL_TMP_PATH", destination)
    request = create(scratch_root=scratch, scratch_data=not restricted)

    assert not linux_paths.conventional_tmp_available(request, scratch)
    with mount_arguments(request, scratch):
        assert not (scratch / linux_paths.SESSION_CONVENTIONAL_TMP_NAME).exists()


def test_conventional_temporary_respects_protected_runtime_paths(binding, monkeypatch):
    """A bound runtime keeps its existing namespace view."""
    create, _, scratch, _ = binding
    destination = Path("/unit-conventional-temp")
    monkeypatch.setattr(linux_paths, "NATIVE_CONVENTIONAL_TMP_PATH", destination)
    roots = (destination / "selected-runtime",)
    request = create(scratch_root=scratch, scratch_data=True)
    assert not linux_paths.conventional_tmp_available(request, scratch, runtime_roots=roots)
    with mount_arguments(request, scratch, runtime_roots=roots):
        assert not (scratch / linux_paths.SESSION_CONVENTIONAL_TMP_NAME).exists()


@pytest.mark.parametrize("kind", ["symlink", "file", "shared", "access-acl", "default-acl"])
def test_conventional_temporary_subtree_refuses_unsafe_existing_authority(
    binding,
    monkeypatch,
    tmp_path,
    kind,
):
    """A substituted, nonprivate or ACL-bearing subtree cannot become a mount source."""
    create, _, scratch, _ = binding
    monkeypatch.setattr(
        linux_paths,
        "NATIVE_CONVENTIONAL_TMP_PATH",
        Path("/unit-conventional-temp"),
    )
    subtree = scratch / linux_paths.SESSION_CONVENTIONAL_TMP_NAME
    if kind == "symlink":
        subtree.symlink_to(tmp_path, target_is_directory=True)
    elif kind == "file":
        subtree.write_text("preserve", encoding="utf-8")
    else:
        subtree.mkdir(mode=0o700)
        if kind == "shared":
            subtree.chmod(0o755)
        if kind.endswith("-acl"):
            acl_name = "system.posix_acl_" + ("access" if kind == "access-acl" else "default")
            original = os.getxattr

            def getxattr(path, name, *args, **kwargs):
                """Expose only the selected synthetic ACL on the owned subtree."""
                if (
                    isinstance(path, int)
                    and os.fstat(path).st_ino == subtree.stat().st_ino
                    and name == acl_name
                ):
                    return b"extended-acl"
                return original(path, name, *args, **kwargs)

            monkeypatch.setattr(os, "getxattr", getxattr)
    request = create(scratch_root=scratch, scratch_data=True)
    if kind in {"symlink", "file"}:
        with pytest.raises(OSError) as error, mount_arguments(request, scratch):
            pytest.fail("An unsafe temporary subtree was mounted")
        assert error.value.errno in (errno.ELOOP, errno.ENOTDIR)
    else:
        expected = "extended access list" if kind.endswith("-acl") else "private real directory"
        with pytest.raises(ValueError, match=expected), mount_arguments(request, scratch):
            pytest.fail("An unsafe temporary subtree was mounted")


def test_mount_arguments_binds_hardlinks_read_only_after_writable_roots(binding, tmp_path):
    """A hardlinked leaf is readable but read-only inside an otherwise writable workspace."""
    create, workspace, scratch, _ = binding
    peers = tmp_path / "peers"
    peers.mkdir()
    outside = peers / "outside"
    outside.write_text("outside-data")
    alias = workspace / "alias"
    os.link(outside, alias)
    request = create(read_roots=(peers,))
    with mount_arguments(request, scratch) as (arguments, inherited, _, _):
        workspace_index = arguments.index(str(workspace))
        alias_index = arguments.index(str(alias))
        assert arguments[workspace_index - 2] == "--bind-fd"
        assert arguments[alias_index - 2] == "--ro-bind-fd"
        descriptor = int(arguments[alias_index - 1])
        assert descriptor in inherited
        assert os.fstat(descriptor).st_ino == alias.stat().st_ino
    assert alias.read_text() == "outside-data"
    assert outside.read_text() == "outside-data"


@pytest.fixture
def shared_files(binding, tmp_path):
    """Create recognized hardlinks from writable paths to an admitted read-only peer root."""
    create, workspace, scratch, _opened = binding
    peers = tmp_path / "peers"
    peers.mkdir()

    counter = 0

    def link(relative):
        """Add one writable name and an independently visible read-only peer."""
        nonlocal counter
        counter += 1
        destination = workspace / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        source = peers / str(counter)
        source.write_text("canary")
        destination.hardlink_to(source)
        return destination

    def request(**changes):
        """Include the peer root in the authorized read view."""
        changes["read_roots"] = (peers, *changes.get("read_roots", ()))
        return create(**changes)

    return request, link, workspace, scratch


def test_mount_budget_measures_encoded_argv_environment_and_free_decimal_slots(monkeypatch):
    """Count fixed argv, environment, duplicate digits and only assignable descriptor slots."""
    monkeypatch.setattr(linux_paths.resource, "getrlimit", lambda _resource: (12, 100))
    entries = Mock(return_value=[*(str(index) for index in range(10)), "500"])
    monkeypatch.setattr(linux_paths.os, "listdir", entries)
    monkeypatch.setattr(linux_paths.os, "open", Mock(return_value=9))
    close = Mock()
    monkeypatch.setattr(linux_paths.os, "close", close)
    arguments = ("helper", "--ro-bind-fd", "34", "/lib/é", "--ro-bind-fd", "34", "/mount")
    environment = {"LC_ALL": "C", "VAR": "✓"}
    fixed = (
        sum(
            len(value.encode()) + 1 + struct.calcsize("P")
            for value in (
                *arguments,
                "LC_ALL=C",
                "VAR=✓",
            )
        )
        + len("helper")
        + 1
        - len("34")
    )
    monkeypatch.setattr(linux_paths.os, "sysconf", lambda _name: fixed + 3)
    budget = MountBudget.measure(arguments, environment, ("34",), 1)
    entries.assert_called_once_with("/proc/self/fd")
    close.assert_called_once_with(9)
    assert budget.free_descriptors == (1, 2)
    assert budget.argument_slots == 9000 - (len(arguments) - 1)
    assert budget.fits(1, 0)  # Decimal widths 1 and 2.
    assert not budget.fits(1, 1)
    assert not budget.fits(2, 0)  # Keep one slot for transient setup.


@pytest.mark.parametrize("ceiling", ["ample", "descriptors", "arguments", "argument_count"])
def test_hardlink_grouping_stops_as_soon_as_the_launch_fits(shared_files, ceiling):
    """Use narrow groups only when actual resources require them, retaining other file mounts."""
    create, link, workspace, scratch = shared_files
    leaves = [
        link(Path(group) / f"branch-{index}" / ("é" * 25))
        for group in ("a", "b")
        for index in range(2)
    ]
    exact_mount_bytes = sum(
        len(option.encode()) + 1 + struct.calcsize("P")
        for leaf in leaves
        for option in ("--ro-bind-fd", "0", str(leaf))
    )
    budgets = {
        "ample": MountBudget(exact_mount_bytes, (4,), 0, 0, 9000),
        "descriptors": MountBudget(exact_mount_bytes, (3,), 0, 0, 9000),
        "arguments": MountBudget(exact_mount_bytes - 1, (4,), 0, 0, 9000),
        "argument_count": MountBudget(exact_mount_bytes, (4,), 0, 0, 9),
    }
    with mount_arguments(create(), scratch, budget=budgets[ceiling]) as (arguments, _, _, _):
        targets = _read_only_targets(arguments)
        assert {leaf for leaf in leaves if leaf in targets} == (
            set(leaves) if ceiling == "ample" else set(leaves[2:])
        )
        assert (workspace / "a" in targets) is (ceiling != "ample")
        assert workspace / "b" not in targets


@pytest.mark.parametrize("slots", [4, 20])
def test_large_hardlink_sets_group_for_latency(shared_files, monkeypatch, slots):
    """Use a narrow read-only subtree while retaining explicit writes outside it."""
    create, link, workspace, scratch = shared_files
    links = [link(Path("group/shared") / str(index)) for index in range(3)]
    nested = workspace / "group/writable"
    nested_links = [link(Path("group/writable/tree") / str(index)) for index in range(2)]
    exact = workspace / "group/output"
    request = create(write_roots=(workspace, nested), write_files=(exact,))
    monkeypatch.setattr(linux_paths, "_COMPACT_HARDLINK_MOUNTS_ABOVE", 3)
    monkeypatch.setattr(linux_paths, "_PREFERRED_HARDLINK_MOUNTS", 3)

    with mount_arguments(request, scratch, budget=MountBudget(100_000, (slots,), 0, 0, 9000)) as (
        arguments,
        _,
        _,
        _,
    ):
        targets = _read_only_targets(arguments)
        assert workspace / "group/shared" in targets
        assert targets.isdisjoint([workspace / "group", nested, nested / "tree", exact, *links])
        assert set(nested_links) <= targets
        assert arguments[arguments.index(str(nested)) - 2] == "--bind-fd"


@pytest.mark.parametrize("slots", [3, 5])
def test_hardlink_launch_still_works_when_latency_target_is_unreachable(
    shared_files,
    monkeypatch,
    slots,
):
    """Fall back to the least grouping needed by the actual launch limits."""
    create, link, workspace, scratch = shared_files
    leaves = [link(Path("group") / str(index)) for index in range(3)]
    root_leaves = [link(f"alias-{index}") for index in range(2)]
    monkeypatch.setattr(linux_paths, "_COMPACT_HARDLINK_MOUNTS_ABOVE", 2)
    monkeypatch.setattr(linux_paths, "_PREFERRED_HARDLINK_MOUNTS", 2)

    with mount_arguments(create(), scratch, budget=MountBudget(100_000, (slots,), 0, 0, 9000)) as (
        arguments,
        _,
        _,
        _,
    ):
        targets = _read_only_targets(arguments)
        assert set(root_leaves) <= targets
        assert (workspace / "group" in targets) is (slots == 3)
        assert set(leaves).isdisjoint(targets) is (slots == 3)


def test_large_hardlink_plan_can_compact_to_its_lowest_reachable_mount_count(
    shared_files,
    monkeypatch,
):
    """Keep a useful grouped plan when a root-level link needs its own mount."""
    create, link, workspace, scratch = shared_files
    links = [link(Path("group") / str(index)) for index in range(3)]
    root_link = link("root-link")
    monkeypatch.setattr(linux_paths, "_COMPACT_HARDLINK_MOUNTS_ABOVE", 3)
    monkeypatch.setattr(linux_paths, "_PREFERRED_HARDLINK_MOUNTS", 1)

    with mount_arguments(create(), scratch) as (arguments, _, _, _):
        targets = _read_only_targets(arguments)
        assert {workspace / "group", root_link} <= targets
        assert targets.isdisjoint(links)


def test_latency_groups_cover_only_immediate_hardlink_names(shared_files, monkeypatch):
    """Keep a mount at each linked file's own parent when deeper linked names also exist."""
    create, link, workspace, scratch = shared_files
    direct = link("group/direct")
    deeper = [link(Path("group/child") / str(index)) for index in range(4)]
    monkeypatch.setattr(linux_paths, "_COMPACT_HARDLINK_MOUNTS_ABOVE", 3)
    monkeypatch.setattr(linux_paths, "_PREFERRED_HARDLINK_MOUNTS", 1)

    with mount_arguments(create(), scratch) as (arguments, _, _, _):
        targets = _read_only_targets(arguments)
        assert {direct, workspace / "group/child"} <= targets
        assert targets.isdisjoint([workspace / "group", *deeper])


@pytest.mark.parametrize("phase", ["directory", "parent", "leaf"])
def test_grouped_hardlink_sources_must_match_the_closed_inventory(shared_files, phase):
    """Refuse the mount plan if grouping would conceal changed name or inode evidence."""
    create, link, workspace, scratch = shared_files
    links = [link(Path("group") / f"child-{index}" / "linked") for index in range(2)]

    def measure(_arguments):
        """Change the selected part of the tree after the census closes."""
        if phase == "leaf":
            links[0].chmod(0o600)
        else:
            directory = workspace / "group" if phase == "directory" else links[0].parent
            directory.rename(directory.with_name("moved"))
            directory.mkdir()
        return MountBudget(100_000, (1,), 0, 0, 9000)

    with (
        pytest.raises(ValueError, match="grouped hardlink.*changed before binding"),
        linux_paths.mount_arguments(create(), scratch, measure=measure),
    ):
        pytest.fail("A grouped mount must retain the observed name and inode evidence.")


@pytest.mark.parametrize("target", ["directory", "parent"])
@pytest.mark.parametrize("change", ["name", "authority"])
def test_grouped_links_refuse_late_directory_changes(shared_files, monkeypatch, target, change):
    """Keep the verified ancestor identities and names current through the final mount fence."""
    create, link, workspace, scratch = shared_files
    links = [link(Path("group") / f"child-{index}" / "linked") for index in range(2)]
    changed = workspace / "group" if target == "directory" else links[0].parent
    readlink = os.readlink

    def observe(path, *args, **kwargs):
        """Report a changed identity or canonical name at the closing descriptor check."""
        resolved = readlink(path, *args, **kwargs)
        if os.fspath(path).startswith("/proc/self/fd/") and resolved == str(changed):
            if change == "name":
                return str(changed.with_name("changed"))
            changed.chmod(0o711)
        return resolved

    monkeypatch.setattr(os, "readlink", observe)
    with (
        pytest.raises(ValueError, match=f"grouped hardlink {target} is no longer canonical"),
        mount_arguments(create(), scratch, budget=MountBudget(100_000, (1,), 0, 0, 9000)),
    ):
        pytest.fail("A changed grouped source must not produce mount arguments.")


def test_hardlink_grouping_restores_disjoint_files_when_a_later_merge_is_enough(shared_files):
    """A wider merge leaves no redundant read-only directory in a disjoint branch."""
    create, link, workspace, scratch = shared_files
    first = [link(Path("a") / str(index)) for index in range(2)]
    second = [link(Path("b") / str(index)) for index in range(4)]
    with mount_arguments(create(), scratch, budget=MountBudget(100_000, (3,), 0, 0, 9000)) as (
        arguments,
        _,
        _,
        _,
    ):
        targets = _read_only_targets(arguments)
        assert set(first) <= targets
        assert workspace / "a" not in targets
        assert workspace / "b" in targets
        assert targets.isdisjoint(second)


def test_hardlink_grouping_updates_ancestor_costs_and_prunes_subsumed_groups(shared_files):
    """Replace children by one ancestor only when the narrower mounts still cannot fit."""
    create, link, workspace, scratch = shared_files
    nested = Path("packages/intermediate/group")
    leaves = [link(nested / f"child-{i // 2}" / str(i)) for i in range(4)]
    leaves.append(link("packages/other/linked"))
    with mount_arguments(create(), scratch, budget=MountBudget(100_000, (1,), 0, 0, 9000)) as (
        arguments,
        _,
        _,
        _,
    ):
        targets = _read_only_targets(arguments)
        assert workspace / "packages" in targets
        assert targets.isdisjoint(
            [
                workspace / nested,
                workspace / nested / "child-0",
                workspace / nested / "child-1",
                *leaves,
            ],
        )


@pytest.mark.parametrize("phase", [2, 5])
def test_scattered_hardlink_grouping_stops_when_its_deadline_expires(
    shared_files,
    monkeypatch,
    phase,
):
    """Stop deadline-expired preparation while measuring or considering subtree mounts."""
    create, link, _, scratch = shared_files
    for index in range(3):
        link(Path("group") / str(index) / "linked")
    request = create()
    calls = [0]

    def budget(_arguments):
        """Start a controlled clock when all fixed sources are ready."""

        def clock():
            """Expire during the selected mount-planning phase."""
            calls[0] += 1
            return request.deadline if calls[0] >= phase else 0

        monkeypatch.setattr(linux_paths.time, "monotonic", clock)
        return MountBudget(100_000, (2,), 0, 0, 9000)

    with (
        pytest.raises(TimeoutError, match="exceeded the command deadline"),
        linux_paths.mount_arguments(request, scratch, measure=budget),
    ):
        pytest.fail("Expired mounts must not be yielded.")


@pytest.mark.parametrize("grant", ["root", "file"])
def test_hardlink_grouping_preserves_explicit_nested_write_grants(shared_files, grant):
    """A group containing an explicit root or exact write slot cannot make that grant read-only."""
    create, link, workspace, scratch = shared_files
    nested = workspace / "group/writable"
    nested.mkdir(parents=True)
    for index in range(3):
        link(Path("group") / str(index) / "linked")
    changes = (
        {"write_roots": (workspace, nested)}
        if grant == "root"
        else {"write_files": (nested / "slot",)}
    )
    with (
        pytest.raises(ValueError, match="exceed the native argument or open-file limit"),
        mount_arguments(create(**changes), scratch, budget=MountBudget(100_000, (2,), 0, 0, 9000)),
    ):
        pytest.fail("A nested write grant was grouped.")


@pytest.mark.parametrize("fixed_fits", [False, True])
def test_large_root_hardlink_sets_fail_before_exceeding_native_limits(shared_files, fixed_fits):
    """Refuse an oversized native launch when the workspace root cannot be grouped."""
    create, link, _, scratch = shared_files
    for index in range(3):
        link(f"alias-{index}")
    budget = MountBudget(100_000, (2,), 0, 0 if fixed_fits else 3, 9000)
    expected = "writable hardlinks exceed" if fixed_fits else "fixed launch arguments"
    with (
        pytest.raises(ValueError, match=expected),
        mount_arguments(create(), scratch, budget=budget),
    ):
        pytest.fail("Oversized native launch must not be yielded.")


def test_mount_arguments_preserves_nested_write_grants_inside_readonly_workspace(binding):
    """Limit nested writes to their subtree and keep instruction files protected."""
    create, workspace, scratch, _ = binding
    nested = workspace / "nested"
    nested.mkdir()
    instruction = nested / "AGENTS.md"
    instruction.write_text("instructions")
    request = create(read_roots=(nested,), write_roots=(nested,))
    with mount_arguments(request, scratch) as (arguments, _, _, _):
        workspace_index = arguments.index(str(workspace))
        nested_index = arguments.index(str(nested))
        instruction_index = arguments.index(str(instruction))
        assert workspace_index < nested_index < instruction_index
        assert arguments[workspace_index - 2] == "--ro-bind-fd"
        assert arguments[nested_index - 2] == "--bind-fd"
        assert arguments[instruction_index - 2] == "--ro-bind-fd"


def test_mount_arguments_keeps_exact_file_parent_mutable_for_filename_policy(binding):
    """Pin the containing directory while leaving the future approved file unmounted."""
    create, workspace, scratch, _ = binding
    parent = workspace / "output"
    parent.mkdir()
    coverage = parent / ".coverage"
    control = parent / "AGENTS.md"
    control.write_text("protected")
    request = create(write_roots=(), write_files=(coverage,))

    with mount_arguments(request, scratch) as (arguments, descriptors, _, _):
        workspace_index = arguments.index(str(workspace))
        parent_index = arguments.index(str(parent))
        control_index = arguments.index(str(control))
        assert workspace_index < parent_index < control_index
        assert arguments[workspace_index - 2] == "--ro-bind-fd"
        assert arguments[parent_index - 2] == "--bind-fd"
        assert int(arguments[parent_index - 1]) in descriptors
        assert arguments[control_index - 2] == "--ro-bind-fd"
        assert str(coverage) not in arguments
        assert not coverage.exists()


def test_prepare_paths_refuses_exact_file_scope_inside_writable_scratch(bound):
    """A scratch-wide filename rule must not expose siblings on an exact-file parent."""
    create, _, scratch = bound
    workspace = scratch / "nested-workspace"
    workspace.mkdir()
    request = create(
        workspace=workspace,
        cwd=workspace,
        write_roots=(),
        write_files=(workspace / ".coverage",),
    )

    with pytest.raises(ValueError, match="cannot overlap the writable scratch view"):
        prepare_paths(request, scratch)


@pytest.mark.parametrize("unsafe", ["missing", "contents", "writable", "hardlink", "directory"])
def test_mount_arguments_refuses_unsafe_private_file_control(binding, tmp_path, unsafe):
    """File masks require a separate empty single-link read-only regular inode."""
    create, workspace, scratch, _ = binding
    (workspace / ".ssh").write_text("private")
    mask = tmp_path / "mask"
    if unsafe == "directory":
        mask.mkdir()
    else:
        mask.write_text("contents" if unsafe == "contents" else "")
    if unsafe == "hardlink":
        os.link(mask, tmp_path / "mask-link")
    descriptor = os.open(mask, os.O_RDWR if unsafe == "writable" else os.O_RDONLY)
    try:
        supplied = None if unsafe == "missing" else descriptor
        diagnostic = (
            "require an empty control inode" if unsafe == "missing" else "control inode is unsafe"
        )
        with (
            pytest.raises(ValueError, match=diagnostic),
            mount_arguments(create(), scratch, empty_mask=supplied),
        ):
            pytest.fail("unsafe control inode produced mount arguments")
        assert os.fstat(descriptor).st_ino == mask.stat().st_ino
    finally:
        os.close(descriptor)


@pytest.mark.parametrize("caller_failure", [False, True])
def test_mount_arguments_owns_only_its_private_mask_duplicate(binding, tmp_path, caller_failure):
    """Close mask duplicates on exit and retain ownership of the original descriptor."""
    create, workspace, scratch, _ = binding
    for name in (".ssh", ".aws"):
        (workspace / name).write_text("credential")
    mask = tmp_path / "mask"
    mask.write_bytes(b"")
    descriptor = os.open(mask, os.O_RDONLY)
    try:
        with (
            (
                pytest.raises(RuntimeError, match="controlled caller failure")
                if caller_failure
                else nullcontext()
            ),
            mount_arguments(create(), scratch, empty_mask=descriptor) as (
                arguments,
                inherited,
                _,
                _,
            ),
        ):
            duplicates = set()
            for name in (".ssh", ".aws"):
                index = arguments.index(str(workspace / name))
                assert arguments[index - 2] == "--ro-bind-fd"
                duplicates.add(int(arguments[index - 1]))
            assert len(duplicates) == 1
            duplicate = duplicates.pop()
            assert duplicate != descriptor and duplicate in inherited
            assert not os.get_inheritable(duplicate)
            assert os.fstat(duplicate).st_ino == mask.stat().st_ino
            if caller_failure:
                raise RuntimeError("controlled caller failure")
        with pytest.raises(OSError) as error:
            os.fstat(duplicate)
        assert error.value.errno == errno.EBADF
        assert os.fstat(descriptor).st_ino == mask.stat().st_ino
    finally:
        os.close(descriptor)


@pytest.mark.parametrize("root", ["filesystem", "home"])
def test_mount_arguments_refuses_whole_filesystem_and_home_views(
    binding,
    monkeypatch,
    tmp_path,
    root,
):
    """Broad grant roots cannot turn the request fragment into a host filesystem view."""
    create, _, scratch, opened = binding
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    request = replace(create(), read_roots=(Path("/") if root == "filesystem" else home,))
    with (
        pytest.raises(ValueError, match="whole filesystem or home"),
        mount_arguments(request, scratch),
    ):
        pytest.fail("broad host root produced mount arguments")
    assert not opened


@pytest.mark.parametrize("reserved", ["NATIVE_SCRATCH_PATH", "NATIVE_ALIAS_PATH"])
def test_mount_arguments_rejects_reserved_namespace_overlap(bound, monkeypatch, reserved):
    """A request grant cannot replace or contain a private namespace destination."""
    create, workspace, scratch = bound
    monkeypatch.setattr(linux_paths, reserved, workspace / "private-view")

    with (
        pytest.raises(ValueError, match="namespace destination overlaps"),
        mount_arguments(create(), scratch),
    ):
        pytest.fail("An overlapping mount authority was accepted")


def test_mount_arguments_keeps_selected_workspace_read_only_in_scratch_mirror(binding):
    """A workspace below scratch stays read-only through both pinned mount spellings."""
    create, _, scratch, _ = binding
    selected = scratch / "selected"
    selected.mkdir()
    (selected / "ordinary").write_text("selected")
    request = create(cwd=selected, workspace=selected, write_roots=())
    with mount_arguments(request, scratch) as (arguments, inherited, _, _):
        for path in (selected, _TEST_NATIVE_SCRATCH / "selected"):
            index = arguments.index(str(path))
            assert arguments[index - 2] == "--ro-bind-fd"
            assert int(arguments[index - 1]) in inherited
        index = arguments.index(str(_TEST_NATIVE_SCRATCH))
        assert arguments[index + 1] == "--bind-fd"


def test_mount_arguments_mirrors_scratch_hardlinks_and_private_masks(binding, tmp_path):
    """The stable scratch view retains read-only linked leaves and masked private entries."""
    create, _, scratch, _ = binding
    peers = tmp_path / "peers"
    peers.mkdir()
    outside = peers / "outside"
    outside.write_text("preserve")
    os.link(outside, scratch / "linked")
    (scratch / ".ssh").mkdir()
    (scratch / ".aws").write_text("private")
    mask = tmp_path / "mask.empty"
    mask.write_bytes(b"")
    with (
        mask.open("rb") as empty,
        mount_arguments(create(read_roots=(peers,)), scratch, empty_mask=empty.fileno()) as (
            arguments,
            inherited,
            _,
            _,
        ),
    ):
        for name in ("linked", ".aws"):
            path = _TEST_NATIVE_SCRATCH / name
            index = arguments.index(str(path))
            assert arguments[index - 2] == "--ro-bind-fd"
            assert int(arguments[index - 1]) in inherited
        index = arguments.index(str(_TEST_NATIVE_SCRATCH / ".ssh"))
        assert arguments[index - 1] == "--tmpfs"


@pytest.mark.parametrize("skip", [False, True])
def test_mount_arguments_pins_external_executables_once_by_file_identity(binding, tmp_path, skip):
    """Mount an external executable by descriptor unless its approved root already supplies it."""
    create, _, scratch, _ = binding
    tools = tmp_path / "tools"
    tools.mkdir()
    executable = tools / "tool"
    executable.write_text("tool", encoding="utf-8")
    executable.chmod(0o755)
    alias = tools / "alias"
    alias.symlink_to(executable)
    details = executable.stat()
    request = create(
        environment={"PATH": str(tools), "TMPDIR": str(scratch)},
        executable_identities=(
            ("tool", executable, executable, details.st_dev, details.st_ino),
            ("alias", alias, executable, details.st_dev, details.st_ino),
        ),
    )

    with mount_arguments(
        request,
        scratch,
        skip_executable_roots=(tools,) if skip else (),
    ) as (arguments, inherited, _, _):
        if skip:
            assert str(executable) not in arguments
        else:
            index = arguments.index(str(executable))
            descriptor = int(arguments[index - 1])
            assert arguments[index - 2] == "--ro-bind-fd"
            assert descriptor in inherited
            assert arguments.count(str(executable)) == 1


def test_mount_arguments_rejects_an_external_executable_without_a_path_root(
    binding,
    monkeypatch,
    tmp_path,
):
    """An executable identity cannot mount from a directory absent from the bound PATH."""
    create, _, scratch, _ = binding
    tools = tmp_path / "tools"
    tools.mkdir()
    executable = tools / "tool"
    executable.write_text("tool", encoding="utf-8")
    executable.chmod(0o755)
    details = executable.stat()
    request = create(environment={"PATH": str(tmp_path / "empty"), "TMPDIR": str(scratch)})
    request = replace(
        request,
        executable_identities=(("tool", executable, executable, details.st_dev, details.st_ino),),
    )
    monkeypatch.setattr(SandboxRequest, "paths_are_current", lambda _self: True)

    with (
        pytest.raises(ValueError, match="outside the mounted PATH roots"),
        mount_arguments(request, scratch),
    ):
        pytest.fail("An external executable without a PATH root was mounted")


def test_mount_arguments_rejects_an_unsafe_external_executable_path_root(binding, tmp_path):
    """A writable external PATH directory cannot supply an automatic executable mount."""
    create, _, scratch, _ = binding
    tools = tmp_path / "tools"
    request, _ = _external_executable_request(create, scratch, tools)
    tools.chmod(0o777)

    with (
        pytest.raises(ValueError, match="executable PATH root is unsafe"),
        mount_arguments(request, scratch),
    ):
        pytest.fail("An unsafe executable PATH root was mounted")


def test_mount_arguments_requires_path_descriptors_for_external_executables(
    binding,
    monkeypatch,
    tmp_path,
):
    """External executable binding refuses when O_PATH cannot pin its inode."""
    create, workspace, scratch, _ = binding
    tools = tmp_path / "tools"
    request, _ = _external_executable_request(create, scratch, tools)
    descriptors = {workspace: 3, scratch: 4, tools: 5}
    monkeypatch.setattr(
        linux_paths,
        "bind_paths",
        lambda *_args, **_kwargs: nullcontext((((), (), (), ()), descriptors)),
    )
    monkeypatch.delattr(linux_paths.os, "O_PATH", raising=False)

    with (
        pytest.raises(OSError, match="executable pinning requires O_PATH"),
        mount_arguments(request, scratch),
    ):
        pytest.fail("An executable was accepted without a pinned descriptor")


def test_mount_arguments_rejects_a_changed_external_executable_path(binding, monkeypatch, tmp_path):
    """A changed PATH spelling fails before its target receives a namespace mount."""
    create, _, scratch, _ = binding
    tools = tmp_path / "tools"
    request, executable = _external_executable_request(create, scratch, tools)
    original_resolve = Path.resolve

    def resolve(path, *args, **kwargs):
        """Return a different target only for the bound executable spelling."""
        if path == executable:
            return tools / "replacement"
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    monkeypatch.setattr(SandboxRequest, "paths_are_current", lambda _self: True)

    with (
        pytest.raises(ValueError, match="executable path changed during binding"),
        mount_arguments(request, scratch),
    ):
        pytest.fail("A changed executable spelling was mounted")


def test_mount_arguments_rejects_an_external_executable_changed_after_open(binding, tmp_path):
    """A multiply linked executable cannot pass descriptor identity validation."""
    create, _, scratch, _ = binding
    tools = tmp_path / "tools"
    executable = tools / "tool"
    tools.mkdir()
    executable.write_text("tool", encoding="utf-8")
    executable.chmod(0o755)
    os.link(executable, tmp_path / "tool-alias")
    details = executable.stat()
    request = create(
        environment={"PATH": str(tools), "TMPDIR": str(scratch)},
        executable_identities=(("tool", executable, executable, details.st_dev, details.st_ino),),
    )

    with (
        pytest.raises(ValueError, match="executable changed during binding"),
        mount_arguments(request, scratch),
    ):
        pytest.fail("A multiply linked executable passed identity validation")


def test_mount_arguments_rechecks_mask_before_yield(binding, monkeypatch, tmp_path):
    """An empty mask changed during construction fails before arguments leave the context."""
    create, workspace, scratch, _ = binding
    (workspace / ".ssh").write_text("private")
    mask = tmp_path / "mask"
    mask.write_bytes(b"")
    descriptor = os.open(mask, os.O_RDONLY)
    original_fstat = os.fstat
    mask_calls = 0

    def fstat(current):
        """Mutate the independently controlled mask at its final identity recheck."""
        nonlocal mask_calls
        details = original_fstat(current)
        if details.st_ino == mask.stat().st_ino:
            mask_calls += 1
            if mask_calls == 2:
                mask.write_text("changed mask")
                details = original_fstat(current)
        return details

    monkeypatch.setattr(os, "fstat", fstat)
    try:
        with (
            pytest.raises(ValueError, match="control inode changed"),
            mount_arguments(create(), scratch, empty_mask=descriptor),
        ):
            pytest.fail("changed mask produced mount arguments")
    finally:
        os.close(descriptor)


def test_mount_arguments_rejects_final_shared_authority_drift(binding, monkeypatch):
    """Reject identity drift after descriptor preparation and before yielding the mount."""
    create, _, scratch, _ = binding
    request = create()
    responses = iter((True, True, True, True, False))
    monkeypatch.setattr(SandboxRequest, "paths_are_current", lambda self: next(responses))
    with (
        pytest.raises(ValueError, match="approved path authority changed"),
        mount_arguments(request, scratch),
    ):
        pytest.fail("stale authority produced mount arguments")


def test_mount_arguments_preserves_external_path_symlink_metadata(bound, monkeypatch, tmp_path):
    """A PATH spelling outside grants uses its pinned canonical directory and original alias."""
    create, _workspace, scratch = bound
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    alias = tmp_path / "commands"
    alias.symlink_to(runtime, target_is_directory=True)
    monkeypatch.setattr(os, "O_PATH", os.O_RDONLY, raising=False)
    request = create(environment={"PATH": str(alias), "TMPDIR": str(scratch)})
    with mount_arguments(request, scratch) as (arguments, _, _, _):
        index = arguments.index("--symlink")
        assert arguments[index : index + 3] == ("--symlink", str(runtime), str(alias))
        assert arguments[-5:-3] == ("--dir", str(_TEST_NATIVE_SCRATCH))
        assert arguments[-3] == "--bind-fd"
        assert arguments[-1] == str(_TEST_NATIVE_SCRATCH)


def test_mount_arguments_skips_path_roots_supplied_by_runtime_mount(bound, monkeypatch, tmp_path):
    """A runtime-covered PATH directory needs no duplicate request mount or alias."""
    create, _workspace, scratch = bound
    runtime = tmp_path / "runtime"
    canonical = runtime / "tool-version/bin"
    canonical.mkdir(parents=True)
    alias = runtime / "tool/bin"
    alias.parent.symlink_to(canonical.parent, target_is_directory=True)
    monkeypatch.setattr(os, "O_PATH", os.O_RDONLY, raising=False)
    request = create(environment={"PATH": str(alias), "TMPDIR": str(scratch)})

    with mount_arguments(request, scratch, skip_path_roots=(alias,)) as (arguments, _, _, _):
        assert str(canonical.parent) not in arguments
        assert str(alias) not in arguments


def test_mount_arguments_requires_skipped_path_roots_to_be_bound(bound, tmp_path):
    """A caller cannot omit mounts for PATH spellings absent from request authority."""
    create, _workspace, scratch = bound
    request = create()

    with (
        pytest.raises(ValueError, match="not bound to this request"),
        mount_arguments(request, scratch, skip_path_roots=(tmp_path / "outside",)),
    ):
        pytest.fail("an unbound PATH root was omitted")


def test_session_scratch_under_private_ancestry_keeps_masks_and_hardlink_guards(bound, tmp_path):
    """Only the exact scratch grant bypasses ancestor rejection and its contents remain guarded."""
    create, _, _ = bound
    scratch = tmp_path / "Library" / "storage" / "session"
    scratch.mkdir(parents=True, mode=0o700)
    private = scratch / ".ssh"
    private.mkdir()
    (private / "key").write_text("secret")
    value = create(
        environment={"PATH": "/usr/bin:/bin", "TMPDIR": str(scratch)},
        scratch_root=scratch,
    )
    _, masked, _, _ = prepare_paths(value, scratch)[:4]
    assert private in masked
    (scratch / "public-alias").hardlink_to(private / "key")
    with pytest.raises(ValueError, match="aliases protected or private"):
        prepare_paths(value, scratch)


@pytest.mark.parametrize("aliases", ["local", "denied", "outside", "workspace"])
def test_fresh_session_data_scan_keeps_shared_files_within_its_own_scope(
    bound,
    tmp_path,
    monkeypatch,
    aliases,
):
    """Verified private scratch links remain writable, and links across its scope are refused."""
    create, workspace, scratch = bound
    (workspace / ".loop").mkdir()
    (scratch / ".loop").mkdir()
    (scratch / "library").write_text("data")
    source = create(scratch_root=scratch, scratch_data=True)
    _, private, _, _ = prepare_paths(source, scratch)[:4]
    assert workspace / ".loop" in private
    assert scratch / ".loop" not in private
    assert scratch / "library" not in private
    if aliases in {"local", "denied"}:
        peer = scratch / "shared"
        peer.hardlink_to(scratch / "library")
        if aliases == "denied":
            denied = create(scratch_root=scratch, scratch_data=True, hard_denied_paths=(peer,))
            with pytest.raises(ValueError, match="aliases protected or private"):
                prepare_paths(denied, scratch)
        else:
            checkout_file = workspace / "local"
            checkout_peer = workspace / "link"
            checkout_file.touch()
            checkout_peer.hardlink_to(checkout_file)
            assert set(prepare_paths(source, scratch).hardlinked) == {
                str(checkout_file),
                str(checkout_peer),
            }
    else:
        peer = (workspace if aliases == "workspace" else tmp_path) / "shared"
        peer.hardlink_to(scratch / "library")
        monkeypatch.setattr(
            linux_paths,
            "hardlink_source_paths",
            lambda *_, **_options: (tmp_path,),
        )
        mountinfo = Mock(side_effect=AssertionError("Scratch peers cannot use account lookup."))
        monkeypatch.setattr(linux_paths, "read_mountinfo", mountinfo)
        account_lookup = create(
            scratch_root=scratch,
            scratch_data=True,
            permission_revision=1,
        ).with_backend_options((), (tmp_path,))
        with pytest.raises(ValueError, match="shared inode outside its scope"):
            prepare_paths(account_lookup, scratch)
        mountinfo.assert_not_called()


def test_scratch_hardlink_scope_cannot_overlap_the_workspace(bound):
    """Require the private scratch grant to be disjoint before classifying its inodes."""
    create, _, scratch = bound
    workspace = scratch / "project"
    workspace.mkdir()
    peer = scratch / "mutable"
    peer.touch()
    (workspace / "linked").hardlink_to(peer)
    with pytest.raises(ValueError, match="Session scratch authority must be explicit and disjoint"):
        create(
            workspace=workspace,
            cwd=workspace,
            write_roots=(),
            scratch_root=scratch,
            scratch_data=True,
        )


def test_prepare_paths_refuses_environment_value_root(bound, tmp_path):
    """A grant rooted inside environment data cannot hide its protected ancestor component."""
    create, _workspace, scratch = bound
    values = tmp_path / ".env.production"
    values.mkdir()
    with pytest.raises(ValueError, match="environment values"):
        prepare_paths(create(read_roots=(values,)), scratch)


def test_prepare_paths_checks_alias_authority_in_one_overlapping_walk(bound, monkeypatch):
    """An inner read grant does not repeat classification or bypass the outer protection."""
    create, workspace, scratch = bound
    inner = workspace / "nested"
    inner.mkdir()
    instruction = inner / "AGENTS.md"
    instruction.write_text("instructions")
    private = inner / "local-settings"
    private.write_text("private")
    request = create(read_roots=(inner,), hard_denied_paths=(private,))
    check = SandboxRequest.denies_path
    classified = []

    def denies_path(value, path):
        """Record policy classification of each physical filesystem entry."""
        classified.append(path)
        return check(value, path)

    monkeypatch.setattr(SandboxRequest, "denies_path", denies_path)
    assert prepare_paths(request, scratch)[:4] == ((instruction,), (private,), (inner,), {})
    assert classified == [private]


@pytest.mark.parametrize(
    "required",
    [
        "unused",
        "cwd",
        "scratch",
        "read",
        "write",
        "executable",
        "extra-alias",
        "visible",
        "visible-complete",
    ],
)
def test_prepare_paths_hides_links_only_inside_denied_directories(
    bound,
    tmp_path,
    monkeypatch,
    required,
):
    """Unaccounted links stay refused unless a native directory mask already conceals them."""
    create, workspace, scratch = bound
    environment = workspace / "tools" / "retired"
    packages = environment / "packages"
    packages.mkdir(parents=True)
    (environment / "bin").mkdir()
    cached = tmp_path / "cache"
    cached.write_text("package data")
    (packages / "data").hardlink_to(cached)
    (packages / ".env").write_text("private")
    if required == "unused":
        (environment / "legacy-tool").symlink_to(cached)
    changes = {
        "write_roots": (workspace,),
        "hard_denied_paths": () if required == "visible" else (environment,),
    }
    if required == "cwd":
        changes["cwd"] = packages
    elif required == "scratch":
        scratch = environment / "temp"
        scratch.mkdir(mode=0o700)
        changes["environment"] = {"PATH": str(workspace), "TMPDIR": str(scratch)}
        changes["scratch_root"] = scratch
    elif required == "read":
        changes["read_roots"] = (packages,)
    elif required == "write":
        changes["write_roots"] = (environment,)
    elif required == "executable":
        runtime = tmp_path / "runtime"
        runtime.mkdir()
        interpreter = runtime / "tool"
        interpreter.write_text("interpreter")
        interpreter.chmod(0o755)
        spelling = environment / "bin/tool"
        spelling.symlink_to(interpreter)
        changes["read_roots"] = (runtime,)
        changes["environment"] = {"PATH": str(spelling.parent), "TMPDIR": str(scratch)}
        detail = interpreter.stat()
        changes["workspace_executable_identities"] = (
            (spelling.name, spelling, interpreter, detail.st_dev, detail.st_ino),
        )
    elif required in {"extra-alias", "visible-complete"}:
        (workspace / "unmasked-link").hardlink_to(cached)
        if required == "visible-complete":
            cached.unlink()
    request = create(**changes)
    if required == "unused":
        assert prepare_paths(request, scratch)[:4] == (
            (),
            (environment,),
            tuple(sorted((environment, environment.parent))),
            {},
        )
    elif required in {"extra-alias", "visible"}:
        with pytest.raises(ValueError, match="Incomplete hardlink aliases"):
            prepare_paths(request, scratch)
    elif required == "visible-complete":
        with pytest.raises(ValueError, match="aliases protected or private data"):
            prepare_paths(request, scratch)
    else:
        with pytest.raises(ValueError, match="A required Linux sandbox path"):
            prepare_paths(request, scratch)
