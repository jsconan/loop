"""Verify the permission-owned protected workspace path specification."""

import gc
import os
import sqlite3
import stat
import threading
import weakref
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from loop.permissions import protection
from loop.permissions.protection import (
    HardlinkInventory,
    inspect_hardlink_aliases,
    is_environment_value,
    is_hard_resource,
    is_protected_external_read,
    protected_workspace_paths,
    validate_hard_denied_paths,
    write_file_state,
)


def test_write_file_state_rejects_an_aliased_parent(tmp_path):
    """An exact scope cannot follow a directory alias even if the leaf is absent."""
    actual = tmp_path / "actual"
    actual.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(actual)
    with pytest.raises(ValueError, match="existing real parent"):
        write_file_state(alias / ".coverage")


def test_protected_paths_bind_default_and_configured_names():
    """Native policy and structured permissions share active control path names."""
    paths = protected_workspace_paths(("POLICY+.md", "AGENTS.md"))

    assert paths.instruction_names == ("AGENTS.md", "SKILL.md", "POLICY+.md")
    assert paths.directories == (".git", ".loop", ".agents/skills")
    assert paths.files == (".gitignore", ".agentignore")


@pytest.mark.parametrize(
    ("relative", "protected"),
    [
        (".agents/skills/demo/asset.txt", True),
        ("nested/.agents/skills/demo/asset.txt", True),
        ("nested/.git/config", True),
        ("nested/.loop/policy", True),
        ("nested/.agents/skills-other/asset.txt", False),
        ("nested/project.git/config", False),
    ],
)
def test_protected_directories_apply_at_nested_instruction_scopes(relative, protected):
    """Nested skill and control roots receive the same classification as root scopes."""
    paths = protected_workspace_paths()

    assert paths.protects_directory(Path(relative)) is protected


@pytest.mark.parametrize("name", ("", ".", "..", "a/b", "a\\b", "a\x00b"))
def test_protected_paths_reject_non_basename_instructions(name):
    """An instruction configuration cannot inject a path or native policy syntax."""
    with pytest.raises(ValueError, match="plain filenames"):
        protected_workspace_paths((name,))


@pytest.mark.parametrize(
    ("name", "denied"),
    [
        (".env", True),
        (".env.local", True),
        (".ENV.PRODUCTION", True),
        (".env.example", False),
        (".env.production.example", False),
        (".env.sample", False),
        (".env.template", False),
        (".env.example.local", True),
        ("environment", False),
    ],
)
def test_environment_values_and_public_templates_have_one_classification(name, denied):
    """Final template suffixes remain public unless trusted policy designates them separately."""
    assert is_environment_value(name) is denied


@pytest.mark.parametrize(
    "path",
    [
        "relative",
        "/a/../b",
        "/a//b",
        "/a/",
        "/a/*",
        "/a/?",
        "/a/[x]",
        "/a/{x}",
        "/a\x00b",
        "/a\nb",
        "/a\\b",
    ],
)
def test_hard_designations_reject_unrepresentable_paths(path):
    """Hard rules never accept glob syntax or ambiguous path normalization."""
    with pytest.raises(ValueError, match="normalized absolute exact paths"):
        validate_hard_denied_paths((path,))


def test_hard_designations_are_bounded_and_do_not_require_existing_files():
    """Future exact files/directories are valid but an oversized policy is refused."""
    assert validate_hard_denied_paths(("/future/secret",)) == ("/future/secret",)
    with pytest.raises(ValueError, match="at most 256"):
        validate_hard_denied_paths(tuple(f"/secret/{number}" for number in range(257)))


def test_hard_names_are_relative_to_workspace_and_scratch(tmp_path):
    """Protected ancestors leave root contents usable and only agent data exempts private names."""
    workspace = tmp_path / "Library/workspace"
    scratch = tmp_path / "Library/scratch"
    assert not is_hard_resource(workspace / "ordinary", workspace=workspace, scratch=scratch)
    assert is_hard_resource(workspace / ".ssh/key", workspace=workspace, scratch=scratch)
    assert is_hard_resource(tmp_path / ".config/key", workspace=None, scratch=scratch)
    assert not is_hard_resource(scratch / "ordinary", workspace=workspace, scratch=scratch)
    assert is_hard_resource(scratch / ".env.local", workspace=workspace, scratch=scratch)
    assert not is_hard_resource(
        scratch / ".env.local",
        workspace=workspace,
        scratch=scratch,
        scratch_data=True,
    )


def test_external_private_components_retain_their_read_boundary():
    """External private ancestry remains denied without treating every environment as private."""
    assert is_protected_external_read(Path("/owned/.SSH/key"))
    assert not is_protected_external_read(Path("/owned/project/public"))


def test_alias_inventory_accounts_for_overlapping_roots_and_skips_symlinks(tmp_path):
    """Every name of a benign inode is counted once across overlapping no-follow roots."""
    nested = tmp_path / "nested"
    nested.mkdir()
    first, second = tmp_path / "first", nested / "second"
    first.write_text("ordinary")
    os.link(first, second)
    (nested / "single").write_text("unlinked")
    (nested / "symbolic").symlink_to(tmp_path.parent, target_is_directory=True)
    assert inspect_hardlink_aliases((nested, tmp_path, nested), float("inf")) == {
        first: (first, second),
        second: (first, second),
    }


def _search_for_peers(view, sources, *, deadline=float("inf"), denied_peer=None):
    """Gather source metadata and return all accounted and incomplete inode groups."""
    with HardlinkInventory.open(deadline) as inventory:
        inventory.scan((view,))
        inventory.search(sources, denied_peer)
        inventory.verify()
        return [
            (set(map(Path, names)), visible, complete)
            for names, visible, complete, _ in inventory.groups()
        ]


@pytest.mark.parametrize("open_depth", [0, 16])
def test_metadata_sources_complete_only_visible_groups_without_opening_files(
    tmp_path,
    monkeypatch,
    open_depth,
):
    """Find needed names across sources without reading payloads or chasing unrelated links."""
    view, cache = tmp_path / "workspace", tmp_path / "cache"
    view.mkdir()
    cache.mkdir()
    nested = cache / "nested"
    nested.mkdir()
    deep = nested / "deeper"
    deep.mkdir()
    first, other = view / "first", view / "other"
    first.touch()
    other.touch()
    (cache / "one").hardlink_to(first)
    (deep / "two").hardlink_to(other)
    unrelated = cache / "unrelated"
    unrelated.touch()
    (tmp_path / "outside").hardlink_to(unrelated)
    (cache / "symbolic").symlink_to(view, target_is_directory=True)
    (cache / "ordinary").touch()
    original_open = os.open

    def only_open_directories(path, flags, **kwargs):
        """Only the admitted view or a pinned source directory can be opened for listing."""
        assert flags & os.O_DIRECTORY and flags & os.O_NOFOLLOW
        if path not in (view, ".") and not (
            kwargs.get("dir_fd") and path in (nested.name, deep.name)
        ):
            search = getattr(os, "O_SEARCH", getattr(os, "O_PATH", os.O_RDONLY))
            assert flags & search == search
        return original_open(path, flags, **kwargs)

    monkeypatch.setattr(os, "open", only_open_directories)
    monkeypatch.setattr("loop.permissions.protection._ALIAS_WALK_OPEN_DEPTH", open_depth)
    groups = _search_for_peers(view, (view, cache, cache))
    assert all(visible == 1 and complete for _, visible, complete in groups)
    assert {frozenset(names) for names, _, _ in groups} == {
        frozenset((first, cache / "one")),
        frozenset((other, deep / "two")),
    }


@pytest.mark.parametrize("nearby_peer", [True, False])
def test_metadata_source_favors_workspace_ancestry_and_retains_full_search(
    tmp_path,
    monkeypatch,
    nearby_peer,
):
    """Find nearby peers before unrelated branches and still account for distant peers."""
    far, near = tmp_path / "a-unrelated", tmp_path / "z-near"
    view = near / "workspace"
    view.mkdir(parents=True)
    far.mkdir()
    visible = view / "artifact"
    visible.touch()
    peer = (near if nearby_peer else far) / "peer"
    peer.hardlink_to(visible)
    original_scandir = os.scandir

    @contextmanager
    def alphabetical_scandir(path):
        """Supply a directory order that visits the unrelated branch first by default."""
        with original_scandir(path) as entries:
            yield iter(sorted(entries, key=lambda entry: entry.name))

    visited = []

    def observe_peer(path, _details, _source_root):
        """Record candidate visits without excluding allowed metadata."""
        visited.append(Path(path))
        return False

    monkeypatch.setattr(os, "scandir", alphabetical_scandir)
    assert _search_for_peers(view, (tmp_path,), denied_peer=observe_peer) == [
        ({visible, peer}, 1, True),
    ]
    if nearby_peer:
        assert far not in visited
    else:
        assert visited.index(near) < visited.index(far)


@pytest.mark.parametrize("peer_outside", [True, False])
def test_unreadable_metadata_descendant_does_not_supply_peer_evidence(
    tmp_path,
    monkeypatch,
    peer_outside,
):
    """Continue past an unreadable optional branch and require every remaining link."""
    near = tmp_path / "near"
    view = near / "workspace"
    view.mkdir(parents=True)
    visible = view / "artifact"
    visible.touch()
    peer = (tmp_path if peer_outside else near) / "peer"
    peer.hardlink_to(visible)
    original_open = os.open

    def deny_branch(path, flags, **kwargs):
        """Emulate a searchable but unreadable ancestor of the admitted workspace."""
        if path == near.name and flags & os.O_DIRECTORY:
            raise PermissionError("Metadata branch is unreadable.")
        return original_open(path, flags, **kwargs)

    # A direct child peer is checked before descending. Use another optional branch
    # so the workspace ancestor is tried even when every peer is accessible elsewhere.
    if peer_outside:
        separate = tmp_path / "other"
        separate.mkdir()
        peer = peer.rename(separate / peer.name)
    monkeypatch.setattr(os, "open", deny_branch)
    groups = _search_for_peers(view, (tmp_path,))
    expected_names = {visible, peer} if peer_outside else {visible}
    assert groups == [(expected_names, 1, peer_outside)]


def test_metadata_source_cannot_complete_a_group_from_a_different_inode_state(tmp_path):
    """Require a fresh admission proof if an external peer disagrees with visible evidence."""
    view, cache = tmp_path / "workspace", tmp_path / "cache"
    view.mkdir()
    cache.mkdir()
    visible = view / "installed"
    visible.touch()
    (cache / "peer").hardlink_to(visible)
    with HardlinkInventory.open(float("inf")) as inventory:
        inventory.scan((view,))
        visible.write_text("updated inode")
        os.utime(visible, (0, 0))
        inventory.search((cache,))
        with pytest.raises(ValueError, match="Alias inventory requires fresh path classification"):
            inventory.verify()


@pytest.mark.parametrize("change", ["contents", "authority"])
def test_metadata_peer_lookup_requires_stable_authority_when_opening_a_branch(
    tmp_path,
    monkeypatch,
    change,
):
    """Use current contents of a pinned peer directory and reject changed permissions."""
    workspace = tmp_path / "workspace"
    account = tmp_path / "account"
    pool = account / "pool"
    workspace.mkdir()
    pool.mkdir(parents=True, mode=0o700)
    installed = workspace / "installed"
    installed.touch()
    peer = pool / "peer"
    peer.hardlink_to(installed)
    original_open = os.open

    def open_branch(path, flags, *args, **kwargs):
        """Change the named branch after its enumeration and before reading its contents."""
        if path == pool.name and flags & os.O_DIRECTORY:
            if change == "contents":
                (pool / "unrelated").touch()
            else:
                pool.chmod(0o750)
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_branch)
    if change == "authority":
        with pytest.raises(ValueError, match="Alias inventory directory changed"):
            _search_for_peers(workspace, (account,))
    else:
        assert _search_for_peers(workspace, (account,)) == [({installed, peer}, 1, True)]


def test_alias_inventory_defers_only_visible_names_for_readonly_binding(tmp_path, monkeypatch):
    """Keep the independent metadata-only peer verification in the closing census."""
    workspace = tmp_path / "workspace"
    account = tmp_path / "account"
    workspace.mkdir()
    account.mkdir()
    visible = workspace / "name"
    visible.write_text("shared")
    peer = account / "peer"
    peer.hardlink_to(visible)
    checked = []
    inspect = os.lstat

    def lstat(path, *args, **kwargs):
        """Record exact name checks performed outside the anchored discovery."""
        if path in {str(visible), str(peer)}:
            checked.append(Path(path))
        return inspect(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat)
    with HardlinkInventory.open(float("inf")) as inventory:

        def snapshot():
            """Observe the authorized view and a metadata-only source."""
            inventory.scan((workspace,))
            inventory.search((account,))

        inventory.capture(snapshot, verify_at_binding=lambda _path: True)
        [(names, visible_count, complete, expected)] = inventory.groups()
        assert (set(names), visible_count, complete) == ({str(visible), str(peer)}, 1, True)
        assert expected.st_ino == visible.stat().st_ino
    assert checked == [peer]


@pytest.mark.parametrize(
    "case",
    ["missing", "private-file", "private-source", "policy", "denied-root", "symlink"],
)
def test_metadata_sources_return_only_visible_unaccounted_names(tmp_path, case):
    """A denied, missing or symbolic peer cannot complete a partially witnessed inode."""
    view, source = tmp_path / "workspace", tmp_path / "source"
    view.mkdir()
    source.mkdir()
    visible = view / "installed"
    visible.touch()
    (source / "public").hardlink_to(visible)
    hidden = {
        "private-file": source / ".env.production",
        "private-source": source / ".SSH/key",
        "policy": source / "designated",
    }.get(case, tmp_path / "outside/peer")
    hidden.parent.mkdir(exist_ok=True)
    hidden.hardlink_to(visible)
    if case == "symlink":
        (source / "other").symlink_to(hidden.parent, target_is_directory=True)
    groups = _search_for_peers(
        view,
        (source, hidden.parent / ".config"),
        denied_peer=lambda path, _details, _source_root: (
            case == "policy"
            and path == str(hidden)
            or case == "denied-root"
            and path == str(source)
        ),
    )
    expected_names = {visible} if case == "denied-root" else {visible, source / "public"}
    assert groups == [(expected_names, 1, False)]


@pytest.mark.parametrize("phase", ["before-open", "after-scan", "source-membership"])
def test_metadata_sources_require_canonical_stable_directories(tmp_path, monkeypatch, phase):
    """Refuse ambiguous roots, symlink ancestors and unstable source directories."""
    view, source = tmp_path / "workspace", tmp_path / "cache"
    view.mkdir()
    source.mkdir()
    installed = view / "installed"
    installed.touch()
    child = source / "child"
    child.mkdir()
    (child / "peer").hardlink_to(installed)
    alias = tmp_path / "symbolic"
    alias.symlink_to(source, target_is_directory=True)
    for root in (Path("relative"), source / ".." / source.name):
        with pytest.raises(ValueError, match="canonical absolute"):
            _search_for_peers(view, (root,))
    with pytest.raises(OSError):
        _search_for_peers(view, (alias / "child",))
    scandir = os.scandir
    open_directory = os.open
    root_identity = source.stat()

    def replace_child():
        """Replace the observed source directory with a different inode."""
        child.rename(tmp_path / "retired")
        child.mkdir()

    @contextmanager
    def replace_scanned_directory(descriptor):
        """Invalidate source evidence after its parent has been scanned."""
        with scandir(descriptor) as entries:
            yield entries
        if os.path.samestat(root_identity, os.fstat(descriptor)):
            if phase == "after-scan":
                replace_child()
            elif phase == "source-membership":
                (source / "other").write_text("ordinary")
                os.utime(source, (0, 0))

    def replace_opened_directory(path, flags, **kwargs):
        """Replace a child between observing and opening its directory entry."""
        if phase == "before-open" and path == child.name and kwargs.get("dir_fd") is not None:
            replace_child()
        return open_directory(path, flags, **kwargs)

    monkeypatch.setattr(os, "scandir", replace_scanned_directory)
    monkeypatch.setattr(os, "open", replace_opened_directory)
    with pytest.raises(ValueError, match="inventory .* changed"):
        _search_for_peers(view, (source,))


@pytest.mark.parametrize("location", ["visible", "source", "duplicate", "changed-type"])
def test_metadata_inventory_counts_physical_directory_entries(tmp_path, monkeypatch, location):
    """Only matching physical file entries can complete a group."""
    view, source = tmp_path / "workspace", tmp_path / "cache"
    view.mkdir()
    source.mkdir()
    visible = view / "file"
    visible.touch()
    (source / "peer").hardlink_to(visible)
    if location == "changed-type":
        (source / "ordinary").touch()
    replaced = source if location in {"source", "changed-type"} else view
    identity = replaced.stat()
    scandir = os.scandir

    @contextmanager
    def mounted_entry(descriptor):
        """Simulate stale directory entries or a duplicate spelling in a pinned directory."""
        with scandir(descriptor) as entries:
            if not os.path.samestat(identity, os.fstat(descriptor)):
                yield entries
            else:
                item = next(
                    entry
                    for entry in entries
                    if location != "changed-type" or entry.name == "ordinary"
                )
                if location == "duplicate":
                    yield [item, item]
                else:
                    entry = SimpleNamespace(
                        name=item.name,
                        is_dir=item.is_dir,
                        stat=item.stat,
                        inode=item.inode,
                    )
                    if location == "visible":
                        entry.inode = lambda: -1
                    elif location == "changed-type":
                        entry.is_dir = lambda **_: True
                    yield [entry]

    monkeypatch.setattr(os, "scandir", mounted_entry)
    diagnostic = {
        "visible": "physical directory entries",
        "source": "Alias inventory requires fresh path classification",
        "duplicate": "duplicate directory entries",
        "changed-type": "Incomplete hardlink",
    }[location]
    if location == "source":
        lstat = os.lstat

        def verify(path, *args, **kwargs):
            """Report a different live device for the provisional peer name."""
            details = lstat(path, *args, **kwargs)
            if path == str(source / "peer"):
                values = list(details)
                values[2] = -1
                return os.stat_result(values)
            return details

        monkeypatch.setattr(os, "lstat", verify)
        with pytest.raises(ValueError, match=diagnostic):
            _search_for_peers(view, (source,))
    elif location == "changed-type":
        assert _search_for_peers(view, (source,)) == [({visible}, 1, False)]
    else:
        with pytest.raises(ValueError, match=diagnostic):
            _search_for_peers(view, (source,))


@pytest.mark.parametrize("change", ["inside", "outside", "removed"])
def test_inventory_rebuilds_changing_link_groups(tmp_path, monkeypatch, change):
    """Rebuild changing hardlink groups and admit them only when their final names are in scope."""
    root = tmp_path / "scoped"
    root.mkdir()
    first, second = root / "first", root / "second"
    first.write_text("content")
    second.hardlink_to(first)
    actual_scan = os.scandir
    late = (tmp_path if change == "outside" else root) / "late"
    published = False

    @contextmanager
    def changed_scan(descriptor):
        """Supply two observations with different link counts for the same inode."""
        with actual_scan(descriptor) as entries:
            ordered = sorted(entries, key=lambda entry: entry.name)

            def entry_observations():
                """Change the link group between two observations exactly once."""
                nonlocal published
                for entry in ordered:
                    yield entry
                    if not published:
                        published = True
                        if change == "removed":
                            second.unlink()
                        else:
                            late.hardlink_to(first)

            yield entry_observations()

    monkeypatch.setattr(os, "scandir", changed_scan)
    if change == "outside":
        with pytest.raises(ValueError, match="Incomplete hardlink aliases"):
            inspect_hardlink_aliases((root,), float("inf"))
    else:
        names = (first, late, second) if change == "inside" else ()
        assert inspect_hardlink_aliases((root,), float("inf")) == dict.fromkeys(names, names)
    assert published


def test_metadata_sources_share_the_original_deadline(tmp_path, monkeypatch):
    """Source traversal spends the original inventory time and stops at its deadline."""
    view, source = tmp_path / "workspace", tmp_path / "cache"
    view.mkdir()
    source.mkdir()
    visible = view / "file"
    visible.touch()
    (source / "peer").hardlink_to(visible)
    times = iter((0, 0, 2))
    monkeypatch.setattr("loop.permissions.protection.time.monotonic", lambda: next(times))
    with pytest.raises(TimeoutError, match="deadline"):
        _search_for_peers(view, (source,), deadline=1)


@pytest.mark.parametrize("lookup_peers", [False, True])
def test_alias_walk_releases_its_inventory_before_cyclic_collection(tmp_path, lookup_peers):
    """Completed data and metadata walks release their in-memory snapshots immediately."""
    view, source = tmp_path / "workspace", tmp_path / "source"
    view.mkdir()
    source.mkdir()
    child = view / "child"
    child.mkdir()
    original = child / "original"
    original.touch()
    if lookup_peers:
        (source / "peer").hardlink_to(original)

    def scan():
        """Return a weak reference to the inventory after completing its owned scope."""
        with HardlinkInventory.open(float("inf")) as inventory:
            inventory.scan((view,))
            if lookup_peers:
                assert inventory.search((source,)) == {str(source)}
            inventory.verify()
            return weakref.ref(inventory)

    enabled = gc.isenabled()
    gc.disable()
    try:
        reference = scan()
        assert reference() is None
    finally:
        if enabled:
            gc.enable()


@pytest.mark.parametrize("guarded", [False, True])
def test_advisory_scan_closes_one_alias_group_without_certifying_the_whole_view(tmp_path, guarded):
    """Unrelated files can be skipped for approval advice but require an admission scan."""
    view = tmp_path / "workspace"
    branch = view / "branch"
    branch.mkdir(parents=True)
    original = view / "original"
    original.touch()
    peer = branch / "peer"
    peer.hardlink_to(original)
    (tmp_path / "outside").hardlink_to(original)
    other = branch / "other"
    other.touch()
    (branch / "second").hardlink_to(other)

    def protected(parent, name):
        """Mark the unrelated inode's two names as policy-relevant."""
        return guarded and parent == branch and name in {"other", "second"}

    with HardlinkInventory.open(float("inf"), guarded_entry=protected) as inventory:
        assert not inventory.scan((view,), first_link_only=True)
        ((names, count, complete, details),) = inventory.groups()
        assert set(names) == {str(original), str(peer)}
        assert count == 2 and not complete
        assert inventory.confirm_advisory_group(details) == inventory.directory_topology(
            tmp_path / "scratch",
        )
        with pytest.raises(ValueError, match="Advisory alias evidence"):
            inventory.verify()
        assert inventory.scan((view,))
        inventory.verify()
        assert len(tuple(inventory.groups())) == 2


def test_metadata_search_stops_before_unneeded_source_subtrees(tmp_path, monkeypatch):
    """Once all names are proved, pending source directories need no inspection."""
    view, source = tmp_path / "workspace", tmp_path / "source"
    view.mkdir()
    source.mkdir()
    original = view / "original"
    original.touch()
    unneeded = source / "deferred"
    unneeded.mkdir()
    peer = source / "peer"
    peer.hardlink_to(original)
    source_identity = source.stat()
    unneeded_identity = unneeded.stat()
    scandir = os.scandir

    @contextmanager
    def order_source_entries(descriptor):
        """Queue the directory before discovering the final peer in its parent."""
        identity = os.fstat(descriptor)
        assert not os.path.samestat(identity, unneeded_identity)
        with scandir(descriptor) as entries:
            if os.path.samestat(identity, source_identity):
                yield iter(sorted(entries, key=lambda entry: entry.name))
            else:
                yield entries

    monkeypatch.setattr(os, "scandir", order_source_entries)
    assert _search_for_peers(view, (source,)) == [({original, peer}, 1, True)]


@pytest.mark.parametrize("outside_view", [False, True])
def test_alias_inventory_searches_only_relevant_source_entries(tmp_path, outside_view):
    """Peer lookup keeps unrelated files out of the verified name groups."""
    view, cache = tmp_path / "workspace", tmp_path / "cache"
    view.mkdir()
    cache.mkdir()
    visible = view / "installed"
    visible.touch()
    directory = cache if outside_view else view
    for index in range(12):
        (directory / f"ordinary-{index}").touch()
        if outside_view:
            unrelated = directory / f"unrelated-{index}"
            unrelated.mkdir()
            (unrelated / "file").touch()
    peer = (cache / "package" if outside_view else view) / "peer"
    peer.parent.mkdir(exist_ok=True)
    peer.hardlink_to(visible)

    def denied_peer(path, _details, _source_root):
        """Only possible matching names and their directories require policy inspection."""
        assert path == str(peer) or Path(path).is_dir()
        return False

    assert _search_for_peers(
        view,
        (cache,) if outside_view else (),
        denied_peer=denied_peer,
    ) == [({visible, peer}, 1 if outside_view else 2, True)]


@pytest.mark.parametrize("case", ["outside", "relative", "symlink", "deadline"])
def test_alias_inventory_refuses_uncertain_or_unbounded_views(tmp_path, case):
    """Outside aliases, unsafe roots and exhausted budgets never produce an admitted view."""
    root = tmp_path / "root"
    root.mkdir()
    source = root / "ordinary"
    source.write_text("canary")
    options = {"deadline": float("inf")}
    error, diagnostic = ValueError, "Incomplete hardlink"
    if case == "outside":
        os.link(source, tmp_path / "outside")
    elif case == "relative":
        root = Path("relative")
        diagnostic = "canonical absolute"
    elif case == "symlink":
        alias = tmp_path / "alias"
        alias.symlink_to(root, target_is_directory=True)
        root = alias
        diagnostic = "canonical absolute"
    else:
        options["deadline"] = 0
        error, diagnostic = TimeoutError, "deadline"
    with pytest.raises(error, match=diagnostic):
        inspect_hardlink_aliases((root,), **options)


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("reader", ["ordinary", "native", "native-fallback"])
def test_deferred_regular_metadata_restarts_for_linked_files(tmp_path, linked, reader):
    """The closing pass must restore the full opening observations for any alias it finds."""
    source = tmp_path / "source"
    source.write_text("canary")
    target = tmp_path / "target"
    if linked:
        target.hardlink_to(source)
    observed = []
    passes = []
    closing_checks = []

    def observe(root, parent, name, details):
        """Retain the complete alias classification passed to the native caller."""
        observed.append((root, parent / name, details.st_nlink))

    def membership(path, descriptor, details):
        """Simulate a native batch supplying the same evidence for linked names."""
        assert path == tmp_path and os.path.samestat(os.fstat(descriptor), details)
        closing_checks.append(path)
        if reader == "native-fallback":
            return None
        if not linked:
            return []
        retained = []
        for selected in (source, target):
            info = selected.lstat()
            state = (
                info.st_dev,
                info.st_ino,
                info.st_mode,
                info.st_uid,
                info.st_gid,
                info.st_nlink,
            )
            retained.append((selected.name, state))
        return retained

    with HardlinkInventory.open(
        float("inf"),
        defer_regular_metadata=True,
        closing_membership=None if reader == "ordinary" else membership,
    ) as inventory:

        def capture():
            """Open a fresh scan with the same classification callback."""
            passes.append(True)
            inventory.scan((tmp_path,), observe)

        inventory.capture(capture)
        groups = list(inventory.groups())
    assert len(passes) == (2 if linked else 1)
    assert closing_checks == ([] if reader == "ordinary" else [tmp_path])
    if linked:
        assert set(observed) == {(tmp_path, source, 2), (tmp_path, target, 2)}
        assert len(groups) == 1 and groups[0][1:3] == (2, True)
    else:
        assert not observed and not groups


@pytest.mark.parametrize("recreated", [False, True])
def test_directory_opening_rechecks_external_hardlink_changes(tmp_path, recreated):
    """A reused opening still finds a new alias whose other name is in the workspace."""
    runtime = tmp_path / "runtime"
    workspace = tmp_path / "workspace"
    runtime.mkdir()
    workspace.mkdir()
    installed = runtime / "library"
    installed.touch()
    with HardlinkInventory.open(float("inf")) as initial:
        initial.scan((runtime,))
        opening = initial.directory_opening(runtime)
    assert opening is not None
    if recreated:
        opening = replace(
            opening,
            records=tuple(replace(record, recheck=False) for record in opening.records),
        )
    alias = workspace / "library"
    alias.hardlink_to(installed)
    scans = []

    with HardlinkInventory.open(float("inf")) as current:

        def capture():
            """Reuse a hint once and rebuild live evidence on stale membership."""
            hints = {runtime: opening} if not scans else None
            scans.append(hints)
            current.scan((workspace, runtime), openings=hints)

        current.capture(capture)
        groups = list(current.groups())
    assert len(scans) == 2
    assert {str(alias), str(installed)} == set(groups[0][0])
    assert groups[0][1:3] == (2, True)


@pytest.mark.parametrize("mode", ["stable", "foreign", "replaced", "scratch", "advisory"])
def test_directory_opening_keeps_both_root_authority_and_live_scan(tmp_path, mode):
    """Borrow only a compatible, still-bound opening from an ordinary full capture."""
    root = tmp_path / "view"
    root.mkdir()
    (root / "marker").touch()
    with HardlinkInventory.open(float("inf"), guarded_entry=lambda _, _name: True) as initial:
        initial.scan((root,))
        opening = initial.directory_opening(root)
    target = root
    scratch = None
    if mode == "foreign":
        target = tmp_path / "other"
        target.mkdir()
    elif mode == "replaced":
        root.rename(tmp_path / "previous")
        root.mkdir()
    elif mode == "scratch":
        scratch = root / "scratch"
        scratch.mkdir()
    (target / "marker").touch()
    observed = []

    def observe(root, parent, name, details):
        """Record named entries that required a live opening walk."""
        observed.append(parent / name)

    with HardlinkInventory.open(
        float("inf"),
        scratch,
        guarded_entry=lambda _, _name: True,
    ) as current:
        current.scan(
            (target,),
            observe,
            first_link_only=mode == "advisory",
            openings={target: opening},
        )
        current.verify()
        if mode == "stable":
            assert current.directory_opening(target) is None
    assert (target / "marker" in observed) is (mode != "stable")


@pytest.mark.parametrize("reason", ["deferred", "alias", "other_root", "spill"])
def test_directory_opening_exports_only_bounded_complete_evidence(tmp_path, monkeypatch, reason):
    """Nonreusable opening views keep the ordinary live inventory path."""
    if reason == "spill":
        monkeypatch.setattr(protection, "_DIRECTORY_CHECKPOINTS_IN_MEMORY", 1)
        (tmp_path / "child").mkdir()
    if reason == "alias":
        source = tmp_path / "file"
        source.touch()
        (tmp_path / "peer").hardlink_to(source)
    with HardlinkInventory.open(
        float("inf"),
        defer_regular_metadata=reason == "deferred",
    ) as inventory:
        inventory.scan((tmp_path,))
        assert (
            inventory.directory_opening(tmp_path.parent if reason == "other_root" else tmp_path)
            is None
        )


def test_directory_opening_cannot_replace_an_already_bound_root(tmp_path):
    """A compatible hint never recaptures a different identity for a bound root."""
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    with HardlinkInventory.open(float("inf")) as current:
        current.scan((runtime,))
        runtime.rename(tmp_path / "previous")
        runtime.mkdir()
        with HardlinkInventory.open(float("inf")) as later:
            later.scan((runtime,))
            opening = later.directory_opening(runtime)

        with pytest.raises(ValueError, match="Alias inventory directory changed"):
            current.scan((runtime,), openings={runtime: opening})


@pytest.mark.parametrize("mode", ["stable", "changed", "read-error", "spilled"])
def test_native_inventory_closes_all_directories_before_reporting_a_stable_view(
    tmp_path,
    monkeypatch,
    mode,
):
    """Independent checks retain ordered verification on changes and read failures."""
    monkeypatch.setattr(protection, "_PARALLEL_MEMBERSHIP_MINIMUM_DIRECTORIES", 2)
    if mode == "spilled":
        monkeypatch.setattr(protection, "_DIRECTORY_CHECKPOINTS_IN_MEMORY", 2)
    roots = tuple(tmp_path / name for name in ("a", "b", "c"))
    for path in roots:
        path.mkdir()
        (path / "ordinary").touch()
    main = threading.get_ident()
    observed = []

    def membership(path, _descriptor, _details):
        """Report a transient changed or unreadable child during independent verification."""
        background = threading.get_ident() != main
        observed.append((path, background))
        if background and mode == "read-error":
            raise OSError("Temporarily unable to read the directory.")
        if background and mode == "changed":
            return [("different", (0, 0, 0, 0, 0, 1))]
        return []

    with HardlinkInventory.open(float("inf"), closing_membership=membership) as inventory:
        inventory.capture(lambda: inventory.scan(roots))
        assert not list(inventory.groups())

    assert {path for path, _background in observed} == set(roots)
    assert any(background for _, background in observed) is (mode != "spilled")
    if mode in {"changed", "read-error"}:
        assert (roots[1], False) in observed


@pytest.mark.parametrize("storage", ["memory", "spilled"])
@pytest.mark.parametrize(
    "change",
    [
        "create",
        "rename",
        "delete",
        "linked",
        "protected",
        "later-change",
        "retained-peer",
        "opening-loss",
    ],
)
def test_deferred_inventory_repairs_only_ordinary_topology(tmp_path, monkeypatch, storage, change):
    """Repair directory churn during closing while recapturing changed peers or guarded names."""
    monkeypatch.setattr(protection, "_PARALLEL_MEMBERSHIP_MINIMUM_DIRECTORIES", 2)
    if storage == "spilled":
        monkeypatch.setattr(protection, "_DIRECTORY_CHECKPOINTS_IN_MEMORY", 3)
    stable, busy = tmp_path / "stable", tmp_path / "busy"
    stable.mkdir()
    busy.mkdir()
    (stable / "ordinary").touch()
    (busy / "ordinary").touch()
    original, published = busy / "original", busy / "published"
    if change in {"rename", "delete"}:
        original.mkdir()
        (original / "empty").mkdir()
    elif change == "opening-loss":
        original.mkdir()
    guarded = busy / "guarded"
    closed = []
    opened = []
    observed = set()
    new_peer = False

    def membership(path, descriptor, _details):
        """Witness one real topology change between opening and closing each attempt."""
        nonlocal new_peer
        if change == "later-change" and path == published and published not in closed:
            (stable / "later").mkdir()
        if change == "retained-peer" and path == published and published not in closed:
            new_peer = True
        if path == busy and busy not in closed:
            if change == "rename":
                original.rename(published)
            elif change == "delete":
                (original / "empty").rmdir()
                original.rmdir()
            elif change == "linked":
                (busy / "peer").hardlink_to(busy / "ordinary")
            elif change == "protected":
                guarded.touch()
            elif change != "opening-loss":
                published.mkdir()
                (published / "ordinary").touch()
        closed.append(path)
        retained = []
        with os.scandir(descriptor) as entries:
            for entry in entries:
                info = entry.stat(follow_symlinks=False)
                state = (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_gid)
                if stat.S_ISDIR(info.st_mode):
                    retained.append((entry.name, state))
                elif path == stable and new_peer:
                    # The membership reader can see a link-count change without a parent edit.
                    retained.append((entry.name, (*state, info.st_nlink + 1)))
                    new_peer = False
                elif info.st_nlink != 1 or path / entry.name == guarded:
                    retained.append((entry.name, (*state, info.st_nlink)))
        return retained

    with HardlinkInventory.open(
        float("inf"),
        guarded_entry=lambda parent, name: parent / name == guarded,
        reusable_rename=lambda *_: True,
        defer_regular_metadata=True,
        closing_membership=membership,
    ) as inventory:

        def observe(_root, parent, name, _details):
            """Record classification and remove an owned directory during opening when requested."""
            path = parent / name
            observed.add(path)
            if change == "opening-loss" and path == original:
                original.rmdir()

        def capture():
            """Remember security-sensitive names supplied to the backend's classification."""
            opened.append(True)
            inventory.scan((tmp_path,), observe)

        inventory.capture(capture)
        actual = inventory.directory_authorities()
        children = inventory.child_directories(busy)
        groups = list(inventory.groups())
    assert set(actual) == {tmp_path, *(path for path in tmp_path.rglob("*") if path.is_dir())}
    assert children == tuple(sorted(path for path in busy.iterdir() if path.is_dir()))
    assert len(opened) == (
        2 if change in {"protected", "linked", "later-change", "retained-peer"} else 1
    )
    assert stable in closed
    assert not new_peer
    assert (guarded in observed) is (change == "protected")
    if change == "linked":
        assert {Path(name) for name in groups[0][0]} == {busy / "peer", busy / "ordinary"}
        assert groups[0][1:3] == (2, True)
    else:
        assert not groups


def test_native_directory_entries_preserve_real_alias_classification(tmp_path):
    """Native single-link evidence keeps full physical checks for the other names."""
    initial = tmp_path / "initial"
    initial.write_text("content")
    peer = tmp_path / "peer"
    peer.hardlink_to(initial)
    ordinary = tmp_path / "ordinary"
    ordinary.write_text("independent")

    def entries(descriptor, details):
        """Supply the physical inode numbers for one bound directory."""
        assert os.path.samestat(os.fstat(descriptor), details)
        return [
            (path.name, path.stat().st_ino, path == ordinary) for path in (initial, peer, ordinary)
        ]

    with HardlinkInventory.open(float("inf"), directory_entries=entries) as inventory:
        inventory.capture(lambda: inventory.scan((tmp_path,)))
        [(names, visible, complete, _)] = list(inventory.groups())
    assert set(names) == {str(initial), str(peer)}
    assert visible == 2 and complete


@pytest.mark.parametrize(
    "stage",
    ["root", "child", "recheck", "new-link", "known-link", "scan-deadline", "final-deadline"],
)
def test_alias_inventory_rechecks_pinned_identities_and_complete_snapshot(
    tmp_path,
    monkeypatch,
    stage,
):
    """Directory replacement, post-scan link changes and late deadline expiry refuse admission."""
    root = tmp_path / "root"
    child = root / "child"
    child.mkdir(parents=True)
    source = child / "ordinary"
    source.write_text("canary")
    if stage == "known-link":
        (child / "known").hardlink_to(source)
    child_identity = child.stat()
    original_fstat = os.fstat
    original_scandir = os.scandir
    calls = {"fstat": 0, "child_scans": 0, "clock": 0}

    def fstat(descriptor):
        """Replace only the identity observed at the selected pinned boundary."""
        details = original_fstat(descriptor)
        calls["fstat"] += 1
        if calls["fstat"] == {"root": 1, "child": 2, "recheck": 3}.get(stage):
            return SimpleNamespace(st_dev=details.st_dev, st_ino=-1)
        return details

    @contextmanager
    def scandir(descriptor):
        """Introduce an external peer after inventorying the admitted directory."""
        is_child = os.path.samestat(original_fstat(descriptor), child_identity)
        if is_child:
            calls["child_scans"] += 1
            if stage == "new-link" and calls["child_scans"] == 2:
                (tmp_path / "injected").hardlink_to(source)
        with original_scandir(descriptor) as entries:
            yield entries
        if is_child and stage == "known-link" and calls["child_scans"] == 1:
            (tmp_path / "injected").hardlink_to(source)

    def clock():
        """Expire during the initial scan or its final verification."""
        calls["clock"] += 1
        return 2 if calls["clock"] >= (3 if stage == "scan-deadline" else 5) else 0

    monkeypatch.setattr("loop.permissions.protection.os.fstat", fstat)
    monkeypatch.setattr(os, "scandir", scandir)
    if stage.endswith("deadline"):
        monkeypatch.setattr("loop.permissions.protection.time.monotonic", clock)
    with pytest.raises(
        TimeoutError if stage.endswith("deadline") else ValueError,
        match=(
            "deadline"
            if stage.endswith("deadline")
            else "Incomplete hardlink"
            if stage in ("new-link", "known-link")
            else "changed"
        ),
    ):
        inspect_hardlink_aliases((root,), 1 if stage.endswith("deadline") else float("inf"))


@pytest.mark.parametrize(
    ("change", "failure"),
    [
        ("completed-output", None),
        ("external-link", "Incomplete hardlink aliases"),
        ("repeated-outputs", None),
        ("persistent-writer", "did not stabilize before the preparation deadline"),
        ("persistent-topology", "did not stabilize before the preparation deadline"),
        ("new-root", "scratch identity changed"),
    ],
)
@pytest.mark.parametrize("bound_scratch", [False, True])
def test_alias_inventory_rechecks_live_directory_membership(
    tmp_path,
    monkeypatch,
    change,
    failure,
    bound_scratch,
):
    """Recount live directory membership within the original budget and refuse unsafe views."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "existing").touch()
    external = tmp_path / "external"
    external.touch()
    root_identity = scratch.stat()
    scandir = os.scandir
    visits = []

    @contextmanager
    def publish_after_scan(descriptor):
        """Publish an output after enumeration and before its directory's final identity check."""
        with scandir(descriptor) as entries:
            yield entries
        if not os.path.samestat(os.fstat(descriptor), root_identity):
            return
        visits.append(descriptor)
        if (
            change == "persistent-writer"
            or (change == "persistent-topology" and len(visits) % 2)
            or (change == "repeated-outputs" and len(visits) <= 5)
        ):
            (scratch / f"output-{len(visits)}").mkdir()
            os.utime(scratch, (len(visits), len(visits)))
        elif len(visits) == 1:
            if change == "new-root":
                scratch.rename(tmp_path / "retired")
                scratch.mkdir()
            else:
                output.mkdir()
                if change == "external-link":
                    alias.hardlink_to(external)
                else:
                    source.touch()
                    alias.hardlink_to(source)
                os.utime(scratch, (1, 1))

    output = scratch / "output"
    source = output / "source"
    alias = output / "alias"
    monkeypatch.setattr(os, "scandir", publish_after_scan)
    options = {"scratch": scratch if bound_scratch else None}
    deadline = float("inf")
    expected_error = ValueError
    if change.startswith("persistent-"):
        deadline = 7
        expected_error = TimeoutError
        monkeypatch.setattr(
            "loop.permissions.protection.time",
            SimpleNamespace(monotonic=lambda: len(visits)),
        )
    if change == "new-root" and not bound_scratch:
        failure = "directory changed"
    if failure:
        with pytest.raises(expected_error, match=failure):
            inspect_hardlink_aliases((scratch,), deadline, **options)
    elif change == "repeated-outputs":
        assert inspect_hardlink_aliases((scratch,), deadline, **options) == {}
        assert len(visits) > 5
    else:
        names = tuple(sorted((source, alias)))
        assert inspect_hardlink_aliases((scratch,), float("inf"), **options) == dict.fromkeys(
            names,
            names,
        )
        assert len(visits) == (4 if bound_scratch else 5)


@pytest.mark.parametrize("change", [None, "scratch", "directory", "missing", "link"])
def test_advisory_group_requires_live_opening_evidence(tmp_path, monkeypatch, change):
    """One visible inode supports review only while its topology and names agree."""
    workspace = tmp_path / "workspace"
    directory = workspace / "subdirectory"
    directory.mkdir(parents=True)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    source = directory / "file"
    source.touch()
    peer = tmp_path / "external"
    peer.hardlink_to(source)

    with HardlinkInventory.open(float("inf"), scratch if change == "scratch" else None) as scan:
        scan.scan((workspace,))
        _, _, _, details = next(scan.groups())
        if change == "directory":
            (directory / "new").touch()
            os.utime(directory, (0, 0))
        elif change == "missing":
            lstat = Path.lstat

            def observe(path):
                """Simulate a directory lost after its parent has been checked."""
                if path == directory:
                    raise FileNotFoundError(path)
                return lstat(path)

            monkeypatch.setattr(Path, "lstat", observe)
        elif change == "link":
            peer.unlink()
        assert (scan.confirm_advisory_group(details) is not None) is (change is None)


def test_alias_topology_retains_siblings_of_scratch(tmp_path):
    """Exclude scratch and its descendants while keeping similarly named data directories."""
    scratch = tmp_path / "scratch"
    (scratch / "child").mkdir(parents=True)
    workspace = tmp_path / "scratch-other"
    workspace.mkdir()
    visible = workspace / "file"
    visible.touch()
    (tmp_path / "external").hardlink_to(visible)

    with HardlinkInventory.open(float("inf"), scratch) as inventory:
        inventory.scan((scratch, workspace))
        ((_, _, _, details),) = inventory.groups()
        topology = inventory.directory_topology(scratch)
        assert [name for name, _ in topology] == [str(workspace)]
        assert inventory.confirm_advisory_group(details) == topology


@pytest.mark.parametrize("vanishes_on", [None, 1, 2])
def test_alias_inventory_reconciles_ordinary_output_changes_without_rescanning(
    tmp_path,
    monkeypatch,
    vanishes_on,
):
    """Ordinary file replacement can outlast an attempt without starving the admitted view."""
    workspace = tmp_path / "workspace"
    writer = workspace / "writer"
    writer.mkdir(parents=True)
    output = writer / "output"
    output.touch()
    staging = writer / "staging"
    transient = writer / "transient"
    root_identity, writer_identity = workspace.stat(), writer.stat()
    scandir = os.scandir
    captures = updates = writer_visits = 0

    def remove_before_stat(entries):
        """Simulate a temporary file removed between readdir and stat."""
        for entry in entries:
            if entry.name == transient.name:
                transient.unlink()
            yield entry

    @contextmanager
    def publish_during_capture(descriptor):
        """Keep the writer active across whole captures and the first local recheck."""
        nonlocal captures, updates, writer_visits
        current = os.fstat(descriptor)
        if os.path.samestat(current, root_identity):
            captures += 1
        writing = os.path.samestat(current, writer_identity)
        if writing:
            writer_visits += 1
        vanishing = writing and writer_visits == vanishes_on
        if vanishing:
            transient.touch()
        with scandir(descriptor) as entries:
            yield remove_before_stat(entries) if vanishing else entries
        if writing and updates < captures + 1:
            updates += 1
            staging.write_text(str(updates))
            staging.replace(output)
            os.utime(writer, (updates, updates))

    monkeypatch.setattr(os, "scandir", publish_during_capture)
    monkeypatch.setattr(
        "loop.permissions.protection.time",
        SimpleNamespace(monotonic=lambda: captures),
    )
    assert inspect_hardlink_aliases((workspace,), 4) == {}
    assert captures == 1
    assert output.read_text() == "2"


@pytest.mark.parametrize(
    "topology",
    [
        "directory",
        "move-before-descent",
        "replace-before-descent",
        "hardlink",
        "cross-directory-hardlink",
        "split-observation",
    ],
)
@pytest.mark.parametrize("spilled", [False, True])
def test_alias_inventory_repairs_topology_without_rescanning_unrelated_roots(
    tmp_path,
    monkeypatch,
    topology,
    spilled,
):
    """Repair the changed names and their known alias dependencies after a complete census."""
    if spilled:
        monkeypatch.setattr(protection, "_DIRECTORY_CHECKPOINTS_IN_MEMORY", 1)
    workspace, unrelated = tmp_path / "a-workspace", tmp_path / "z-unrelated"
    busy, other = workspace / "busy", workspace / "peer-owner"
    busy.mkdir(parents=True)
    other.mkdir()
    unrelated.mkdir()
    roots = (workspace, unrelated)
    if topology == "split-observation":
        other = tmp_path / "zz-approved-peer"
        other.mkdir()
        roots += (other,)
    name = busy / "generation-0"
    directory = topology in {"directory", "move-before-descent", "replace-before-descent"}
    if directory:
        name.mkdir()
        (name / "output").touch()
    else:
        source = other if topology in {"cross-directory-hardlink", "split-observation"} else busy
        source /= "source"
        source.touch()
        name.hardlink_to(source)

    identity, writer = unrelated.stat(), busy.stat()
    scandir = os.scandir
    visits = 0

    @contextmanager
    def publish_after_census(descriptor):
        """Retire the current name whenever the scanner revisits the unrelated root."""
        nonlocal name, visits
        with scandir(descriptor) as entries:
            yield entries
        observed = os.fstat(descriptor)
        if os.path.samestat(identity, observed):
            visits += 1
            if topology not in {"move-before-descent", "replace-before-descent"}:
                name = name.rename(busy / f"generation-{visits}")
                os.utime(busy, (visits, visits))
                if topology == "split-observation":
                    source.write_text(f"generation-{visits}")
                    os.utime(source, (visits, visits))
        elif not visits and os.path.samestat(writer, observed):
            if topology == "move-before-descent":
                name = name.rename(busy / "generation-1")
            elif topology == "replace-before-descent":
                name.rename(tmp_path / "retired")
                name.mkdir()
                (name / "output").touch()

    monkeypatch.setattr(os, "scandir", publish_after_census)
    monkeypatch.setattr(
        "loop.permissions.protection.time",
        SimpleNamespace(monotonic=lambda: visits),
    )
    observed = inspect_hardlink_aliases(roots, 4)
    assert visits == 1
    if directory:
        assert observed == {}
        assert (name / "output").is_file()
    else:
        names = tuple(sorted((name, source)))
        assert observed == dict.fromkeys(names, names)


@pytest.mark.parametrize("topology", ["directory", "hardlink", "cross-directory-hardlink"])
def test_alias_inventory_reuses_verified_children_during_root_topology_churn(
    tmp_path,
    monkeypatch,
    topology,
):
    """Reopen the approved root's entries and any known peers without relisting a quiet child."""
    workspace = tmp_path / "workspace"
    quiet = workspace / "quiet/child"
    quiet.mkdir(parents=True)
    name = workspace / "generation-0"
    if topology == "directory":
        name.mkdir()
        (name / "output").touch()
    else:
        owner = workspace if topology == "hardlink" else workspace / "peer-owner"
        owner.mkdir(exist_ok=True)
        source = owner / "source"
        source.touch()
        name.hardlink_to(source)

    quiet_identity = quiet.stat()
    scandir = os.scandir
    visits = 0

    @contextmanager
    def publish_during_census(descriptor):
        """Keep the root changing whenever an unnecessary full walk reaches quiet data."""
        nonlocal name, visits
        with scandir(descriptor) as entries:
            yield entries
        if os.path.samestat(quiet_identity, os.fstat(descriptor)):
            visits += 1
            name = name.rename(workspace / f"generation-{visits}")
            os.utime(workspace, (visits, visits))

    monkeypatch.setattr(os, "scandir", publish_during_census)
    monkeypatch.setattr(
        "loop.permissions.protection.time",
        SimpleNamespace(monotonic=lambda: visits),
    )
    observed = inspect_hardlink_aliases((workspace,), 4)
    assert visits == 1
    if topology == "directory":
        assert observed == {}
        assert (name / "output").is_file()
    else:
        names = tuple(sorted((name, source)))
        assert observed == dict.fromkeys(names, names)


@pytest.mark.parametrize(
    "change",
    [
        "rename",
        "before-open",
        "before-open-replacement",
        "during-close",
        "during-close-replacement",
        "changed-replacement",
        "inspect-single",
        "peer-change",
    ],
)
def test_alias_inventory_reuses_renamed_subtree_and_rechecks_peers(tmp_path, monkeypatch, change):
    """Keep the verified child evidence and expose the hardlink group at its current names."""
    workspace, later = tmp_path / "a-workspace", tmp_path / "z-later"
    branch = workspace / "generation-0"
    suffix = Path("outputs/empty")
    (branch / suffix).mkdir(parents=True)
    (branch / "linked").mkdir()
    later.mkdir()
    stable = workspace / "stable-peer"
    stable.touch()
    (branch / "linked/peer").hardlink_to(stable)
    if change == "inspect-single":
        (branch / "linked/single").touch()
    quiet_identity, later_identity = (branch / suffix).stat(), later.stat()
    scandir, open_directory, lstat = os.scandir, os.open, os.lstat
    visits = moves = 0
    candidate_opens = 0
    linked_changed = False
    replacement = None

    def rename():
        """Publish the same directory at a distinct sibling spelling."""
        nonlocal branch, moves
        moves += 1
        branch = branch.rename(workspace / f"published-output-generation-{moves}")
        os.utime(workspace, (moves, moves))

    @contextmanager
    def publish_during_census(descriptor):
        """Keep moving the same tree whenever its quiet directory has to be walked again."""
        nonlocal replacement, visits
        current = os.fstat(descriptor)
        with scandir(descriptor) as entries:
            yield entries
        if replacement is not None and os.path.samestat(replacement.stat(), current):
            (replacement / "new-output").mkdir(exist_ok=True)
        quiet = os.path.samestat(quiet_identity, current)
        if quiet:
            visits += 1
        if os.path.samestat(later_identity, current) or quiet and visits > 1:
            previous = branch
            rename()
            if change == "changed-replacement" and moves == 1:
                replacement = previous / suffix
                replacement.mkdir(parents=True)

    def open_after_rename(path, flags, *args, **kwargs):
        """Change the candidate before its first or closing directory open."""
        nonlocal candidate_opens
        if moves == 1 and path == branch.name:
            candidate_opens += 1
            if (
                candidate_opens == 1
                and change.startswith("before-open")
                or candidate_opens == 2
                and change.startswith("during-close")
            ):
                previous = branch
                rename()
                if change.endswith("replacement"):
                    previous.mkdir()
        return open_directory(path, flags, *args, **kwargs)

    def update_link_at_current_path(path, *args, **kwargs):
        """Change a known shared inode when Loop rechecks the relocated names."""
        nonlocal linked_changed
        if (
            change == "peer-change"
            and moves
            and path == str(branch / "linked/peer")
            and not linked_changed
        ):
            linked_changed = True
            stable.write_text("updated shared inode")
            os.utime(stable, (0, 0))
        return lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", publish_during_census)
    monkeypatch.setattr(os, "open", open_after_rename)
    monkeypatch.setattr(os, "lstat", update_link_at_current_path)
    monkeypatch.setattr(
        "loop.permissions.protection.time",
        SimpleNamespace(monotonic=lambda: moves),
    )
    observed = inspect_hardlink_aliases((workspace, later), 4)
    names = (branch / "linked/peer", stable)
    assert observed == dict.fromkeys(names, names)
    assert visits == 1
    assert moves == (2 if "open" in change or "close" in change else 1)
    assert linked_changed == (change == "peer-change")


@pytest.mark.parametrize(
    "change",
    ["add", "remove", "replace", "late-add", "guarded-root", "guarded-child"],
)
@pytest.mark.parametrize("spilled", [False, True])
def test_alias_inventory_rescans_renamed_subtree_when_its_evidence_changes(
    tmp_path,
    monkeypatch,
    change,
    spilled,
):
    """Reclassify the moved names when contents or protected entries need a new observation."""
    if spilled:
        monkeypatch.setattr(protection, "_DIRECTORY_CHECKPOINTS_IN_MEMORY", 1)
    workspace, later = tmp_path / "a-workspace", tmp_path / "z-later"
    before, after = workspace / "initial", workspace / "published"
    (before / "quiet").mkdir(parents=True)
    (before / "contents").mkdir()
    later.mkdir()
    stable = workspace / "stable"
    stable.touch()
    (before / "peer").hardlink_to(stable)
    if change == "late-add":
        (before / "contents/single").touch()
    if change == "guarded-root":
        (before / "control").touch()
    if change == "guarded-child":
        (before / "contents/control").touch()
    quiet_identity, later_identity = (before / "quiet").stat(), later.stat()
    scandir, lstat = os.scandir, Path.lstat
    visits = closing_checks = 0
    published = False

    def add_peer():
        """Add a new alias under an existing descendant of the moved directory."""
        (after / "contents/new-peer").hardlink_to(stable)
        os.utime(after / "contents", (0, 0))

    @contextmanager
    def publish_during_census(descriptor):
        """Publish the tree after the initial walk and optionally change its descendants."""
        nonlocal visits, published
        current = os.fstat(descriptor)
        with scandir(descriptor) as entries:
            yield entries
        if os.path.samestat(quiet_identity, current):
            visits += 1
        if not published and os.path.samestat(later_identity, current):
            before.rename(after)
            os.utime(workspace, (0, 0))
            published = True
            if change == "add":
                add_peer()
            if change in {"remove", "replace"}:
                (after / "contents").rename(later / "old-contents")
                if change == "replace":
                    (after / "contents").mkdir()

    def update_during_closing_check(path):
        """Change a descendant after the first anchored proof, while closing other roots."""
        nonlocal closing_checks
        if published and path == later:
            closing_checks += 1
            if closing_checks == 2 and change == "late-add":
                (tmp_path / "outside-peer").hardlink_to(after / "contents/single")
        return lstat(path)

    monkeypatch.setattr(os, "scandir", publish_during_census)
    monkeypatch.setattr(Path, "lstat", update_during_closing_check)

    def is_control(_parent, name):
        """Name the guarded entry whose evidence must be rebuilt at its new path."""
        return name == "control"

    with HardlinkInventory.open(
        float("inf"),
        guarded_entry=is_control,
        reusable_rename=lambda *_: True,
    ) as inventory:
        inventory.capture(lambda: inventory.scan((workspace, later)))
        groups = {
            frozenset(map(Path, names)): complete for names, _, complete, _ in inventory.groups()
        }
        peers = {stable, after / "peer"}
        if change == "add":
            peers.add(after / "contents/new-peer")
        expected = {frozenset(peers): True}
        if change == "late-add":
            expected[frozenset({after / "contents/single"})] = False
        assert groups == expected
    assert visits >= 2


def test_alias_inventory_reuses_newly_verified_children_on_a_second_repair(tmp_path, monkeypatch):
    """Keep a new child's evidence when the approved root changes again during closing checks."""
    workspace = tmp_path / "workspace"
    quiet = workspace / "quiet"
    quiet.mkdir(parents=True)
    (quiet / "single").touch()
    new_branch = workspace / "new/leaf"
    renamed = workspace / "renamed"
    quiet_identity = quiet.stat()
    scandir = os.scandir
    quiet_visits = branch_visits = 0

    @contextmanager
    def publish_during_closing_check(descriptor):
        """Publish a child during capture and rename a different entry during closing."""
        nonlocal quiet_visits, branch_visits
        current = os.fstat(descriptor)
        if os.path.samestat(quiet_identity, current):
            quiet_visits += 1
        elif new_branch.exists() and os.path.samestat(new_branch.stat(), current):
            branch_visits += 1
        with scandir(descriptor) as entries:
            yield entries
        if os.path.samestat(quiet_identity, current):
            if quiet_visits == 1:
                new_branch.mkdir(parents=True)
                (workspace / "output").mkdir()
                os.utime(workspace, (1, 1))
            elif quiet_visits == 3:
                (workspace / "output").rename(renamed)
                os.utime(workspace, (2, 2))

    monkeypatch.setattr(os, "scandir", publish_during_closing_check)
    assert inspect_hardlink_aliases((workspace,), float("inf")) == {}
    assert renamed.is_dir()
    assert branch_visits == 1


@pytest.mark.parametrize("detach", [False, True])
def test_alias_inventory_closes_new_child_evidence_before_reusing_it(tmp_path, monkeypatch, detach):
    """Re-read provisional children or forget them when a staged branch disappears."""
    workspace = tmp_path / "workspace"
    quiet = workspace / "quiet"
    quiet.mkdir(parents=True)
    incoming = workspace / "incoming"
    leaf = incoming / "nested/leaf"
    names = (leaf / "first", leaf / "second")
    spellings = tuple(map(str, names))
    quiet_identity = quiet.stat()
    scandir, lstat = os.scandir, os.lstat
    published = revised = False

    @contextmanager
    def publish_during_capture(descriptor):
        """Publish a nested tree, then change it between collection and verification."""
        nonlocal published, revised
        current = os.fstat(descriptor)
        with scandir(descriptor) as entries:
            yield entries
        if os.path.samestat(quiet_identity, current) and not published:
            leaf.mkdir(parents=True)
            os.utime(workspace, (0, 0))
            if detach:
                names[0].touch()
                names[1].hardlink_to(names[0])
            published = True
        if not detach and leaf.exists() and not revised and os.path.samestat(leaf.stat(), current):
            revised = True
            names[0].touch()
            names[1].hardlink_to(names[0])
            os.utime(leaf, (0, 0))

    def detach_at_alias_check(path, *args, **kwargs):
        """Remove a provisional tree after its directory checks have already passed."""
        nonlocal revised
        if detach and published and not revised and path in spellings:
            revised = True
            incoming.rename(tmp_path / "retired")
        return lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", publish_during_capture)
    monkeypatch.setattr(os, "lstat", detach_at_alias_check)
    observed = inspect_hardlink_aliases((workspace,), float("inf"))
    assert revised
    if detach:
        assert not incoming.exists()
        assert observed == {}
    else:
        assert observed == dict.fromkeys(names, names)


@pytest.mark.parametrize(
    "change",
    ["stable", "replace-protected", "move-protected", "new-protected"],
)
@pytest.mark.parametrize("spilled", [False, True])
def test_root_repair_reuses_only_current_policy_evidence(tmp_path, monkeypatch, change, spilled):
    """Reuse a stable protected child and rebuild policy when a protected branch changes."""
    if spilled:
        monkeypatch.setattr(protection, "_DIRECTORY_CHECKPOINTS_IN_MEMORY", 1)
    workspace, later = tmp_path / "a-workspace", tmp_path / "z-later"
    branch = workspace / "branch"
    branch.mkdir(parents=True)
    later.mkdir()
    policy = branch / "owner-policy"
    if change != "new-protected":
        policy.touch()
    settled = later.stat()
    scandir = os.scandir
    observed = set()
    captures = visits = 0

    @contextmanager
    def publish_after_scan(descriptor):
        """Change root membership after policy has seen the original child."""
        nonlocal visits
        with scandir(descriptor) as entries:
            yield entries
        if os.path.samestat(settled, os.fstat(descriptor)):
            visits += 1
            if visits == 1:
                (workspace / "output").mkdir()
                if change in {"replace-protected", "move-protected"}:
                    branch.rename(tmp_path / "retired")
                    if change == "replace-protected":
                        branch.mkdir()
                elif change == "new-protected":
                    new = workspace / "new"
                    new.mkdir()
                    (new / policy.name).touch()

    def guard(_parent, name):
        """Select the fixture's policy name at any depth."""
        return name == policy.name

    def observe(_root, parent, name, _details):
        """Record the protected paths that a native policy would have to bind."""
        if guard(parent, name):
            observed.add(parent / name)

    monkeypatch.setattr(os, "scandir", publish_after_scan)
    with HardlinkInventory.open(float("inf"), guarded_entry=guard) as inventory:

        def capture():
            """Rebuild the caller's policy only for a complete new census."""
            nonlocal captures
            captures += 1
            observed.clear()
            inventory.scan((workspace, later), observe)

        inventory.capture(capture)
        assert list(inventory.groups()) == []
    assert (
        observed
        == {
            "stable": {policy},
            "replace-protected": set(),
            "move-protected": set(),
            "new-protected": {workspace / "new" / policy.name},
        }[change]
    )
    assert visits == captures == (1 if change == "stable" else 2)


def test_alias_inventory_reports_unavailable_checkpoint_storage(monkeypatch, tmp_path):
    """Fail closed when the private checkpoint index cannot be opened."""

    def unavailable(*_args, **_kwargs):
        """Inject a SQLite open failure at the storage boundary."""
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr(
        protection,
        "sqlite3",
        SimpleNamespace(**vars(sqlite3) | {"connect": unavailable}),
    )
    with pytest.raises(OSError, match="Alias inventory checkpoint storage is unavailable"):
        inspect_hardlink_aliases((tmp_path,), float("inf"))


@pytest.mark.parametrize("change", ["unchanged", "unlinked", "new-name"])
def test_alias_inventory_reuses_only_current_peers_outside_the_repair(
    tmp_path,
    monkeypatch,
    change,
):
    """Retain complete peers across a repair only when their shared inode evidence agrees."""
    view, later = tmp_path / "a-workspace", tmp_path / "z-unrelated"
    busy = view / "busy"
    busy.mkdir(parents=True)
    later.mkdir()
    source, peer = view / "source", busy / "peer"
    source.touch()
    peer.hardlink_to(source)
    original_directory = busy / "output"
    original_directory.mkdir()
    busy_identity, later_identity = busy.stat(), later.stat()
    scandir = os.scandir
    visits = scans = 0
    additional = busy / "extra-peer"

    @contextmanager
    def publish_during_repair(descriptor):
        """Change a link after the original census has checked its outside name."""
        nonlocal visits, scans
        details = os.fstat(descriptor)
        if os.path.samestat(busy_identity, details):
            scans += 1
            if scans == 3 and change == "unlinked":
                peer.unlink()
            elif scans == 3 and change == "new-name":
                additional.hardlink_to(source)
        with scandir(descriptor) as entries:
            yield entries
        if os.path.samestat(later_identity, details):
            visits += 1
            if visits == 1:
                original_directory.rename(busy / "published")
                os.utime(busy, (0, 0))

    monkeypatch.setattr(os, "scandir", publish_during_repair)
    observed = inspect_hardlink_aliases((view, later), float("inf"))
    if change == "unchanged":
        names = tuple(sorted((source, peer)))
        assert observed == dict.fromkeys(names, names)
        assert visits == 1
    elif change == "unlinked":
        assert observed == {}
        assert visits == 1
    else:
        names = tuple(sorted((source, peer, additional)))
        assert observed == dict.fromkeys(names, names)
        assert visits == 1


def test_alias_inventory_closes_external_name_after_an_unrelated_repair(tmp_path, monkeypatch):
    """Check every external name exactly once after an unrelated directory rename settles."""
    workspace, metadata = tmp_path / "workspace", tmp_path / "metadata"
    busy = workspace / "busy"
    pending = busy / "pending"
    pending.mkdir(parents=True)
    metadata.mkdir()
    source, peer = workspace / "source", metadata / "peer"
    source.touch()
    peer.hardlink_to(source)
    lstat = os.lstat
    checks = []

    def observe_closed_name(path, *args, **kwargs):
        """Record whether the external name is checked after repair begins."""
        if path == str(peer):
            checks.append(path)
        return lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", observe_closed_name)
    with HardlinkInventory.open(float("inf")) as inventory:

        def capture():
            """Rename an ordinary directory after the opening census."""
            inventory.scan((workspace,))
            inventory.search((metadata,))
            pending.rename(busy / "published")
            os.utime(busy, (0, 0))

        inventory.capture(capture)
        [(names, visible, complete, _)] = inventory.groups()
        assert tuple(names) == (str(source), str(peer))
        assert visible == 1 and complete
    assert checks == [str(peer)]


@pytest.mark.parametrize("mode", ["all", "fallback", "visible-at-binding", "all-at-binding"])
def test_alias_inventory_batches_only_required_no_follow_checks(tmp_path, monkeypatch, mode):
    """An exact batch keeps all external names and preserves the scalar fallback."""
    workspace, metadata = tmp_path / "workspace", tmp_path / "metadata"
    workspace.mkdir()
    metadata.mkdir()
    source = workspace / "source"
    location = workspace if mode == "all-at-binding" else metadata
    peer = location / "peer"
    source.touch()
    peer.hardlink_to(source)
    monkeypatch.setattr(protection, "_LINK_BATCH_MINIMUM_GROUPS", 1)
    original = os.lstat
    scalar = []

    def observe_lstat(name, *args, **kwargs):
        """Track the scalar verification of the known paths."""
        if name in {str(source), str(peer)}:
            scalar.append(name)
        return original(name, *args, **kwargs)

    checked = []

    def verify_batch(batch, deadline):
        """Record exact metadata and simulate an unsuccessful native batch when asked."""
        assert deadline == float("inf")
        for state, names in batch:
            for name in names:
                result = original(name)
                assert state == (
                    result.st_dev,
                    result.st_ino,
                    result.st_mode,
                    result.st_uid,
                    result.st_gid,
                    result.st_nlink,
                    result.st_mtime_ns,
                    result.st_ctime_ns,
                )
                checked.append(name)
        return mode != "fallback"

    monkeypatch.setattr(os, "lstat", observe_lstat)
    binding_verifier = (lambda _name: True) if mode.endswith("at-binding") else None
    with HardlinkInventory.open(float("inf"), closing_links=verify_batch) as inventory:

        def capture():
            """Open the data view and look for the peer in the approved metadata directory."""
            inventory.scan((workspace,))
            inventory.search((metadata,))

        inventory.capture(capture, verify_at_binding=binding_verifier)
        [(names, _, complete, _)] = inventory.groups()
        assert complete and set(names) == {str(source), str(peer)}
    expected = {"all-at-binding": set(), "visible-at-binding": {str(peer)}}
    assert set(checked) == expected.get(mode, {str(source), str(peer)})
    assert set(scalar) == ({str(source), str(peer)} if mode == "fallback" else set())


@pytest.mark.parametrize(
    "change",
    ["rename-peer", "incomplete-peer", "inode-write", "remove-repair-root", "replace-repair-root"],
)
def test_alias_inventory_rechecks_changes_during_scoped_repair(tmp_path, monkeypatch, change):
    """Close reused names after a repair and restart if its scope itself disappears."""
    view, later = tmp_path / "a-workspace", tmp_path / "z-unrelated"
    busy = view / "busy"
    busy.mkdir(parents=True)
    later.mkdir()
    ordinary = later / "ordinary"
    ordinary.touch()
    source, peer = busy / "source", busy / "peer"
    source.touch()
    peer.hardlink_to(source)
    directory = busy / "output"
    directory.mkdir()
    busy_identity, later_identity = busy.stat(), later.stat()
    scandir, open_directory = os.scandir, os.open
    observations = scans = 0
    changed_peer = busy / "renamed-peer"

    def write_during_alias_read(entries):
        """Change the inode stamp between two names of the same regular file."""
        written = False
        for entry in entries:
            yield entry
            if not written and entry.name in {source.name, peer.name}:
                source.write_text("updated inode")
                os.utime(source, (0, 0))
                written = True

    @contextmanager
    def publish_at_closing_check(descriptor):
        """Publish again only after repair and before the global aliases close."""
        nonlocal observations, scans
        details = os.fstat(descriptor)
        if os.path.samestat(busy_identity, details):
            scans += 1
        if os.path.samestat(later_identity, details):
            observations += 1
            if observations == 3 and change == "rename-peer":
                peer.rename(changed_peer)
            if observations == 3 and change == "incomplete-peer":
                (tmp_path / "external-peer").hardlink_to(ordinary)
        with scandir(descriptor) as entries:
            if os.path.samestat(busy_identity, details) and scans == 3 and change == "inode-write":
                yield write_during_alias_read(entries)
            else:
                yield entries
        if os.path.samestat(later_identity, details) and observations == 1:
            directory.rename(busy / "published")
            os.utime(busy, (0, 0))

    def remove_on_reopen(path, flags, *args, **kwargs):
        """Retire the nested repair root after Loop selects it for a repair."""
        if (
            change in {"remove-repair-root", "replace-repair-root"}
            and observations == 2
            and path == busy.name
            and os.path.samestat(busy_identity, busy.lstat())
        ):
            busy.rename(view / "retired")
            if change == "replace-repair-root":
                busy.mkdir()
        return open_directory(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", publish_at_closing_check)
    monkeypatch.setattr(os, "open", remove_on_reopen)
    if change == "incomplete-peer":
        with pytest.raises(ValueError, match="Incomplete hardlink aliases"):
            inspect_hardlink_aliases((view, later), float("inf"))
    else:
        names = {
            "remove-repair-root": (view / "retired/peer", view / "retired/source"),
            "replace-repair-root": (view / "retired/peer", view / "retired/source"),
            "rename-peer": (changed_peer, source),
            "inode-write": (peer, source),
        }[change]
        assert inspect_hardlink_aliases((view, later), float("inf")) == dict.fromkeys(names, names)


@pytest.mark.parametrize("change", ["split", "added"])
def test_alias_inventory_refreshes_metadata_only_peers_when_their_group_changes(
    tmp_path,
    monkeypatch,
    change,
):
    """Preserve the separate authority required for approved metadata-only peer discovery."""
    view, later, metadata = (tmp_path / name for name in ("a-view", "z-unrelated", "metadata"))
    busy = view / "busy"
    output = busy / "output"
    output.mkdir(parents=True)
    later.mkdir()
    metadata.mkdir()
    owner = busy if change == "split" else view / "owner"
    owner.mkdir(exist_ok=True)
    source, peer = owner / "source", metadata / "peer"
    source.touch()
    peer.hardlink_to(source)
    identity, busy_identity = later.stat(), busy.stat()
    scandir = os.scandir
    visits = scans = 0
    new_name = busy / "new-peer"

    @contextmanager
    def publish_after_scan(descriptor):
        """Make the first checked subtree contain a metadata-only alias dependency."""
        nonlocal visits, scans
        details = os.fstat(descriptor)
        if os.path.samestat(busy_identity, details):
            scans += 1
            if scans == 3 and change == "added":
                new_name.hardlink_to(source)
        with scandir(descriptor) as entries:
            yield entries
        if os.path.samestat(identity, details):
            visits += 1
            if visits == 1:
                output.rename(busy / "published")
                os.utime(busy, (0, 0))

    monkeypatch.setattr(os, "scandir", publish_after_scan)
    with HardlinkInventory.open(float("inf")) as inventory:

        def snapshot():
            """Rebuild the approved view and scope-limited peer proof together."""
            inventory.scan((view, later))
            inventory.search((metadata,))

        inventory.capture(snapshot)
        [(names, count, complete, _)] = inventory.groups()
        visible = {source, new_name} if change == "added" else {source}
        assert complete and count == len(visible)
        assert set(tuple(names)[:count]) == set(map(str, visible))
        assert tuple(names)[count:] == (str(peer),)
    assert visits == 2


@pytest.mark.parametrize("rename", ["before-open", "after-open"])
def test_alias_inventory_refuses_replaced_or_untraversed_scratch(tmp_path, monkeypatch, rename):
    """The bound private directory must keep its identity and take part in every complete walk."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with pytest.raises(ValueError, match="did not traverse"):
        inspect_hardlink_aliases((), float("inf"), scratch=scratch)
    original_open, original_close = os.open, os.close
    retired = tmp_path / "retired"
    missing_descriptor = None

    def replace_around_open(path, flags):
        """Replace the scratch path between initial binding and opening the root."""
        nonlocal missing_descriptor
        if not retired.exists() and rename == "before-open":
            scratch.rename(retired)
            scratch.mkdir()
        descriptor = original_open(path, flags)
        if not retired.exists() and rename == "after-open":
            scratch.rename(retired)
            missing_descriptor = descriptor
        return descriptor

    def restore_on_close(descriptor):
        """Publish a replacement directory after the old bound path was temporarily absent."""
        nonlocal missing_descriptor
        original_close(descriptor)
        if descriptor == missing_descriptor:
            missing_descriptor = None
            scratch.mkdir()

    monkeypatch.setattr(os, "open", replace_around_open)
    monkeypatch.setattr(os, "close", restore_on_close)
    with pytest.raises(ValueError, match="scratch identity changed"):
        inspect_hardlink_aliases((scratch,), float("inf"), scratch=scratch)


def test_alias_inventory_does_not_move_bound_scratch_with_its_parent(tmp_path, monkeypatch):
    """Keep the scratch binding at its approved path when an enclosing subtree moves."""
    workspace, later = tmp_path / "a-workspace", tmp_path / "z-later"
    original, moved = workspace / "original", workspace / "moved"
    scratch = original / "scratch"
    scratch.mkdir(parents=True)
    later.mkdir()
    witness = later.stat()
    scandir = os.scandir

    @contextmanager
    def publish_after_scan(descriptor):
        """Move the scratch ancestor after its checkpoint was captured."""
        with scandir(descriptor) as entries:
            yield entries
        if not moved.exists() and os.path.samestat(witness, os.fstat(descriptor)):
            original.rename(moved)

    monkeypatch.setattr(os, "scandir", publish_after_scan)
    with pytest.raises(ValueError, match="did not traverse the bound scratch directory"):
        inspect_hardlink_aliases((workspace, later), float("inf"), scratch=scratch)
    assert (moved / "scratch").is_dir()


@pytest.mark.parametrize("during_open", [False, True])
def test_alias_inventory_holds_bound_root_across_retries(tmp_path, monkeypatch, during_open):
    """A fresh census can incorporate membership updates only for the original bound root."""
    root = tmp_path / "workspace"
    root.mkdir()
    identity = root.stat()
    scandir = os.scandir
    open_directory = os.open
    captures = 0

    @contextmanager
    def publish_after_scan(descriptor):
        """Invalidate the first directory checkpoint with a new directory."""
        with scandir(descriptor) as entries:
            yield entries
        if captures == 1 and os.path.samestat(identity, os.fstat(descriptor)):
            (root / "published").mkdir()

    def open_replacement(path, flags, *args, **kwargs):
        """Try to substitute the bound root when the capture starts again."""
        nonlocal captures
        if path == root:
            captures += 1
            if captures == 3:
                root.rename(tmp_path / "retired")
                if during_open:
                    try:
                        return open_directory(path, flags, *args, **kwargs)
                    finally:
                        root.mkdir()
                root.mkdir()
        return open_directory(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", publish_after_scan)
    monkeypatch.setattr(os, "open", open_replacement)
    with pytest.raises(ValueError, match="Alias inventory directory changed"):
        inspect_hardlink_aliases((root,), float("inf"))
    assert captures == (4 if during_open else 3)


@pytest.mark.parametrize("peer_lookup", [False, True])
@pytest.mark.parametrize("spill", [False, True])
def test_alias_inventory_closes_each_directory_stream_before_descending(
    tmp_path,
    monkeypatch,
    peer_lookup,
    spill,
):
    """Keep one open stream and account for nested peers with buffered or spilled checkpoints."""
    monkeypatch.setattr("loop.permissions.protection._ALIAS_WALK_OPEN_DEPTH", 2)
    if spill:
        monkeypatch.setattr("loop.permissions.protection._DIRECTORY_CHECKPOINTS_IN_MEMORY", 2)
    root = tmp_path / "workspace"
    root.mkdir()
    original = root / "original"
    original.touch()
    source = tmp_path / "sources" if peer_lookup else root
    directory = source
    for parts in ("one", "two", "three", "four"):
        directory /= parts
    directory.mkdir(parents=True)
    peer = directory / "peer"
    peer.hardlink_to(original)
    scandir = os.scandir
    scanning = False

    @contextmanager
    def own_one_stream(descriptor):
        """Track live directory iteration at the operating-system boundary."""
        nonlocal scanning
        assert not scanning
        scanning = True
        try:
            with scandir(descriptor) as entries:
                yield entries
        finally:
            scanning = False

    monkeypatch.setattr(os, "scandir", own_one_stream)
    if peer_lookup:
        assert _search_for_peers(root, (source,)) == [({original, peer}, 1, True)]
    else:
        group = tuple(sorted((original, peer)))
        assert inspect_hardlink_aliases((root,), float("inf")) == dict.fromkeys(group, group)
