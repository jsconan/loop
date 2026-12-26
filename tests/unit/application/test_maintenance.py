"""Verify offline selection deletes only reviewed Loop-owned storage."""

import json
import os
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from loop.application import ApplicationPaths
from loop.application import maintenance as module
from loop.application.maintenance import StoragePlan, application_lease
from loop.permissions import PermissionManager, PermissionNamespaceError, SQLitePermissionAudit
from loop.session import SQLiteSessionStore
from loop.session.store import WorkingDirectoryBinding
from loop.utils import filesystem_uuid
from loop.workspace import Workspace, WorkspaceRepository


@pytest.fixture
def storage(tmp_path, monkeypatch):
    """Provide an isolated checkout, profile, and fallback scratch root."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    root = tmp_path / "repo"
    root.mkdir()
    paths = ApplicationPaths(tmp_path / "config", tmp_path / "data", tmp_path / "state")
    repository = WorkspaceRepository(paths.workspace_catalog)
    return root, paths, repository


def _file(path, contents="saved"):
    """Create one owned storage fixture without relying on process umask."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")
    path.chmod(0o600)
    return path


def _bind_external_scratch(paths, workspace, *, matched=True, generation="1"):
    """Bind scratch to its current identity or a legacy binding with an old device ID."""
    storage = paths.for_workspace(workspace.id, workspace.root)
    directory = paths.session_scratch / (generation * 32) / "files"
    directory.mkdir(parents=True, mode=0o700)
    for parent in (directory.parent, directory.parent.parent):
        parent.chmod(0o700)
    _file(directory / "draft")
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        details = os.fstat(descriptor)
        volume = filesystem_uuid(descriptor)
    finally:
        os.close(descriptor)
    storage.data.mkdir(parents=True, mode=0o700, exist_ok=True)
    SQLiteSessionStore(storage.sessions, workspace_id=workspace.id).bind_working_directory(
        f"session-{generation}",
        WorkingDirectoryBinding(
            str(directory),
            details.st_dev + int(not matched),
            details.st_ino,
            volume_uuid=volume if matched else None,
        ),
    )
    return directory


def test_leases_allow_concurrent_sessions_and_refuse_overlapping_maintenance(tmp_path, monkeypatch):
    """The account lock leaves no file and guards both directions of maintenance overlap."""
    monkeypatch.setattr(module.pwd, "getpwuid", lambda _: SimpleNamespace(pw_dir=tmp_path))

    with (
        application_lease(),
        application_lease(),
        pytest.raises(BlockingIOError),
        application_lease(exclusive=True),
    ):
        pytest.fail("A shared session still owns the lease")
    with application_lease(exclusive=True), pytest.raises(BlockingIOError), application_lease():
        pytest.fail("Maintenance still owns the lease")

    assert list(tmp_path.iterdir()) == []


def test_empty_plan_does_not_create_application_storage(storage):
    """First-run status and dry-run can inspect a home without provisioning it."""
    root, paths, _repository = storage

    plan = StoragePlan.build(paths, root, scope="user", purge=True)
    plan.remove()

    assert plan.usage() == (0, True)
    assert not paths.data_root.exists()


def test_factory_reset_preserves_session_and_verification_data(storage):
    """The data-retaining reset clears policy settings, including old recovery copies."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    owned = paths.for_workspace(workspace.id, root)
    saved = (
        _file(paths.user_configuration),
        _file(paths.user_permissions.with_suffix(".yaml.legacy.bak")),
        _file(owned.configuration),
        _file(owned.permissions),
        _file(owned.configuration.parent / ".config.toml.backup-123" / "config.toml"),
        _file(paths.configuration_root / ".config.toml.23.123456789.tmp"),
        _file(owned.configuration.parent / ".config.toml.24.123456789.tmp"),
    )
    history = _file(owned.sessions)
    task = _file(owned.data / "verification-lint.json")
    notes = _file(owned.configuration.parent / ".config.toml.24.notes.tmp")

    selection = StoragePlan.build(paths, root, scope="user", purge=False)
    size, complete = selection.usage()
    selection.remove()

    assert complete and size > 0
    assert all(not path.exists() for path in saved)
    assert history.exists() and task.exists()
    assert notes.read_text() == "saved"
    assert repository.list_by_path(root).id == workspace.id


@pytest.mark.parametrize("scope", ["workspace", "user"])
def test_factory_reset_clears_selected_interrupted_policy_enrollments(storage, scope):
    """An abandoned legacy reservation cannot block defaults after an approved reset."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    other_root = root.with_name("other")
    other_root.mkdir()
    other = repository.initialize(Workspace.discover(other_root))
    owned = paths.for_workspace(workspace.id, root)
    history = _file(owned.sessions)
    registrations = [
        ("workspace", workspace.id),
        ("workspace", other.id),
        ("user", str(paths.data_root)),
    ]
    with closing(sqlite3.connect(paths.workspace_catalog)) as connection, connection:
        connection.execute(
            "CREATE TABLE policy_namespaces(scope TEXT, identity TEXT, generation TEXT, "
            "status TEXT, legacy_hash TEXT, PRIMARY KEY(scope, identity))",
        )
        connection.executemany(
            "INSERT INTO policy_namespaces VALUES (?, ?, ?, 'reserved_legacy', 'legacy')",
            ((*registration, "a" * 32) for registration in registrations),
        )

    progress = []
    StoragePlan.build(paths, root, scope=scope, purge=False).remove(progress.append)

    assert not PermissionManager.verify_saved_policy(
        owned.permissions,
        scope="workspace",
        identity=workspace.id,
        catalog=paths.workspace_catalog,
    )
    with closing(sqlite3.connect(paths.workspace_catalog)) as connection:
        current = connection.execute(
            "SELECT scope, identity FROM policy_namespaces ORDER BY scope DESC",
        ).fetchall()
    assert current == (registrations[1:] if scope == "workspace" else [])
    assert repository.list_by_path(root).id == workspace.id
    assert repository.list_by_path(other_root).id == other.id
    assert history.read_text() == "saved"
    assert progress[-1] == "Clearing the selected permission registrations"


def test_factory_reset_refuses_to_clear_registration_for_a_returning_policy(storage):
    """A saved policy restored while review was open keeps its registry anchor."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    owned = paths.for_workspace(workspace.id, root)
    with closing(
        PermissionManager(
            root,
            configuration_path=owned.permissions,
            user_configuration_path=paths.user_permissions,
            workspace_id=workspace.id,
            namespace_catalog_path=paths.workspace_catalog,
            user_namespace_identity=str(paths.data_root),
            bootstrap_pristine_policy=True,
        ),
    ) as manager:
        manager.require_policy_ready()
    original = owned.permissions.read_bytes()
    owned.permissions.unlink()
    plan = StoragePlan.build(paths, root, scope="workspace", purge=False)
    owned.permissions.write_bytes(original)
    owned.permissions.chmod(0o600)

    with pytest.raises(PermissionNamespaceError, match="Policy appeared during reset"):
        plan.remove()

    assert owned.permissions.read_bytes() == original
    assert PermissionManager.verify_saved_policy(
        owned.permissions,
        scope="workspace",
        identity=workspace.id,
        catalog=paths.workspace_catalog,
    )


def test_workspace_cleanup_preserves_user_files_and_unbound_scratch(storage):
    """Workspace removal deletes its registry, legacy artifacts and bound working data."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    directory = _bind_external_scratch(paths, workspace)
    orphan = _file(paths.session_scratch / ("2" * 32) / "files" / "keep")
    sibling = _file(directory.parent / "keep")
    checkout = _file(root / "source.txt")
    authored = _file(root / ".loop" / "notes.md")
    user = _file(paths.user_configuration)
    user_stage = _file(paths.configuration_root / ".config.toml.7.123456789.tmp")
    workspace_stage = _file(root / ".loop" / ".config.toml.8.123456789.tmp")
    legacy = _file(root / ".loop" / "sessions.db")

    plan = StoragePlan.build(paths, root, scope="workspace", purge=True)
    plan.remove()

    assert repository.list() == ()
    assert not directory.exists()
    assert not legacy.exists()
    assert not workspace_stage.exists()
    assert all(file.exists() for file in (orphan, sibling, checkout, authored, user, user_stage))


@pytest.mark.parametrize("purge", [False, True])
def test_workspace_maintenance_preserves_profile_files_in_checkout(storage, purge):
    """Workspace scope respects shared storage even when the profile uses its .loop folder."""
    root, _paths, _repository = storage
    local = root / ".loop"
    paths = ApplicationPaths(local, local, local)
    repository = WorkspaceRepository(paths.workspace_catalog)
    workspace = repository.initialize(Workspace.discover(root))
    other_root = root.with_name("other-checkout")
    other_root.mkdir()
    other = repository.initialize(Workspace.discover(other_root))
    owned = paths.for_workspace(workspace.id, root)
    other_data = _file(paths.for_workspace(other.id, other_root).data / "notes")
    session = _file(owned.data / "notes")
    local_policy = _file(owned.permissions)
    legacy = _file(local / "sessions.db")
    shared = [
        _file(path)
        for path in (paths.user_configuration, paths.user_permissions, paths.operational_log)
    ]
    audit = SQLitePermissionAudit(paths.permissions_audit)
    audit.append(workspace.id, "selected", {})
    audit.append(other.id, "other", {})

    StoragePlan.build(paths, root, scope="workspace", purge=purge).remove()

    assert not local_policy.exists()
    assert all(fixture.read_text() == "saved" for fixture in (*shared, other_data))
    assert session.exists() is not purge
    assert legacy.exists() is not purge
    assert {item.id for item in repository.list()} == (
        {other.id} if purge else {workspace.id, other.id}
    )
    export = audit.export_jsonl(root / "audit.jsonl")
    assert {json.loads(line)["event_name"] for line in export.read_text().splitlines()} == (
        {"other"} if purge else {"other", "selected"}
    )


def test_user_status_distinguishes_unregistered_scratch_from_changed_bindings(storage):
    """Unregistered generations lower the total without becoming cleanup targets."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    changed = _bind_external_scratch(paths, workspace, matched=False)
    unbound = _file(paths.session_scratch / ("2" * 32) / "files" / "keep")
    _file(paths.session_scratch / "other" / "keep")
    _file(paths.data_root / "scratch")

    _, complete, warnings = StoragePlan.report_usage(paths, root, scope="user")

    assert not complete
    assert warnings == (
        f"Session storage identity changed at {str(changed)!r}.",
        (
            "Excluded 1 scratch generation(s) without a binding in the selected profile "
            f"at {str(paths.session_scratch)!r}."
        ),
        f"Could not inspect scratch namespace {str(paths.data_root / 'scratch')!r}.",
    )
    assert unbound.exists()


def test_user_status_can_bound_unregistered_scratch_inventory(storage, monkeypatch):
    """An incomplete scratch inventory reports only the unregistered generations observed."""
    root, paths, _repository = storage
    for name in ("1", "2", "3"):
        scratch = paths.session_scratch / (name * 32)
        with module.open_private_directory(scratch, create=True):
            pass
    monkeypatch.setattr(module, "_MAX_STATUS_ENTRIES", 2)

    size, complete, warnings = StoragePlan.report_usage(paths, root, scope="user")

    assert (size, complete) == (0, False)
    assert any("Excluded at least 2 scratch generation(s)" in warning for warning in warnings)
    assert any("Scratch inventory stopped after 2 entries" in warning for warning in warnings)
    assert len(list(paths.session_scratch.iterdir())) == 3


def test_user_status_completes_when_every_generation_is_registered(storage):
    """A populated scratch namespace with valid bindings adds no inventory warning."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    _bind_external_scratch(paths, workspace)

    size, complete, warnings = StoragePlan.report_usage(paths, root, scope="user")

    assert size > 0 and complete
    assert warnings == ()


def test_purge_removes_empty_application_folders_and_both_recovery_generations(
    storage,
    monkeypatch,
):
    """Known scratch originals, copies, and empty application containers are removed together."""
    root, paths, repository = storage
    monkeypatch.setattr(
        ApplicationPaths,
        "default_roots",
        staticmethod(lambda: (paths.configuration_root, paths.data_root, paths.state_root)),
    )
    paths = ApplicationPaths(paths.configuration_root, paths.data_root, paths.state_root)
    workspace = repository.initialize(Workspace.discover(root))
    original = _bind_external_scratch(paths, workspace, matched=False)
    _bind_external_scratch(paths, workspace, generation="2")
    with module.open_private_directory(original) as descriptor:
        volume = filesystem_uuid(descriptor) or "original-volume"
    monkeypatch.setattr(module, "filesystem_uuid", lambda _: volume)
    database = paths.for_workspace(workspace.id, root).sessions
    store = SQLiteSessionStore(database, workspace_id=workspace.id)
    stale = store.working_binding("session-1")
    source = replace(stale, device=original.stat().st_dev, volume_uuid=volume)
    replacement = replace(store.working_binding("session-2"), volume_uuid=volume)
    assert store.replace_working_directory("session-1", stale, replacement, source=source)
    _file(root / ".loop" / "config.toml")
    _file(paths.user_configuration)
    _file(paths.operational_log)

    StoragePlan.build(paths, root, scope="user", purge=True).remove()

    assert root.is_dir()
    assert all(
        not path.exists()
        for path in (
            root / ".loop",
            paths.configuration_root,
            paths.data_root,
            paths.state_root,
            paths.session_scratch,
        )
    )


def test_cleanup_rechecks_the_scratch_leaf_after_review(storage):
    """A retained generation parent cannot authorize deletion of a replacement leaf."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    directory = _bind_external_scratch(paths, workspace)
    plan = StoragePlan.build(paths, root, scope="workspace", purge=True)
    original = directory.rename(directory.with_name("original"))
    replacement = _file(directory / "keep")

    with pytest.raises(ValueError, match="changed after review"):
        plan.remove()

    assert replacement.exists()
    assert (original / "draft").exists()


def test_cleanup_refuses_replaced_workspace_location(storage):
    """Workspace cleanup cannot report success against a replacement checkout."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    data = _file(paths.for_workspace(workspace.id, root).data / "keep")
    root.rename(root.with_name("original"))
    config = _file(root / ".loop" / "config.toml")

    with pytest.raises(ValueError, match="Registered workspace location changed identity"):
        StoragePlan.build(paths, root, scope="workspace", purge=True)

    assert data.exists() and config.exists()


def test_cleanup_at_a_detached_path_preserves_the_active_workspace(storage):
    """Reattaching an identity elsewhere removes the old checkout's authority over its data."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    active = root.with_name("active")
    active.mkdir()
    assert repository.forget(workspace.id)
    repository.attach(active, workspace.id)
    old_config = _file(root / ".loop" / "config.toml")
    active_config = _file(active / ".loop" / "config.toml")
    data = _file(paths.for_workspace(workspace.id, active).data / "keep")

    plan = StoragePlan.build(paths, root, scope="workspace", purge=True)
    assert plan.workspace_ids == ()
    plan.remove()

    assert not old_config.exists()
    assert data.is_file() and active_config.is_file()
    assert repository.list_by_path(active).id == workspace.id


@pytest.mark.parametrize("registered", [False, True])
def test_cleanup_refuses_a_recursive_target_containing_a_checkout(storage, registered):
    """A verified storage directory can never authorize removal of a checkout inside it."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    data = paths.for_workspace(workspace.id, root).data
    nested = data / "project"
    source = _file(nested / "keep")
    if registered:
        repository.initialize(Workspace.discover(nested))
    selected = root if registered else nested

    with pytest.raises(ValueError, match="contains workspace"):
        StoragePlan.build(paths, selected, scope="user", purge=True)

    _, complete, warnings = StoragePlan.report_usage(paths, selected, scope="user")
    assert not complete
    assert any("contains workspace" in warning for warning in warnings)
    assert source.is_file()


@pytest.mark.parametrize("kind", ["profile", "local"])
def test_user_cleanup_does_not_prune_an_empty_checkout_at_a_container_path(storage, kind):
    """A workspace root takes precedence over an empty cleanup container."""
    root, paths, repository = storage
    if kind == "profile":
        checkout = paths.data_root / "scratch"
    else:
        repository.initialize(Workspace.discover(root))
        checkout = root / ".loop"
    checkout.mkdir(parents=True)

    StoragePlan.build(paths, checkout, scope="user", purge=True).remove()

    assert checkout.is_dir()


@pytest.mark.parametrize("scope", ["workspace", "user"])
def test_cleanup_prunes_empty_generation_after_interrupted_removal(storage, scope):
    """An interruption during scratch cleanup retains the binding needed by a retry."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    directory = _bind_external_scratch(paths, workspace)
    database = paths.for_workspace(workspace.id, root).sessions
    plan = StoragePlan.build(paths, root, scope=scope, purge=True)

    def interrupt(message):
        """Interrupt after removing the working files and before pruning their parent."""
        if message.endswith(f" {str(directory.parent)!r}"):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        plan.remove(interrupt)

    assert directory.parent.is_dir()
    assert not directory.exists()
    assert database.is_file()
    store = SQLiteSessionStore(database, workspace_id=workspace.id)
    assert store.working_binding("session-1").generation == str(directory)

    StoragePlan.build(paths, root, scope=scope, purge=True).remove()

    assert not database.exists()
    assert not directory.parent.exists()


@pytest.mark.parametrize("overlap", [False, True])
def test_user_cleanup_retains_the_registry_until_registered_folders_are_pruned(storage, overlap):
    """An interrupted purge can still find the empty folder in another registered checkout."""
    root, paths, repository = storage
    if overlap:
        paths = ApplicationPaths(paths.configuration_root, root / ".loop", paths.state_root)
        repository = WorkspaceRepository(paths.workspace_catalog)
        repository.initialize(Workspace.discover(root))
    other = root.with_name("other-checkout")
    other.mkdir()
    repository.initialize(Workspace.discover(other))
    settings = _file(other / ".loop" / "config.toml")
    plan = StoragePlan.build(paths, root, scope="user", purge=True)

    def interrupt(message):
        """Interrupt after deleting workspace settings and before pruning their parent."""
        if message.endswith(f" {str(settings.parent)!r}"):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        plan.remove(interrupt)

    assert settings.parent.is_dir()
    assert not settings.exists()
    assert paths.workspace_catalog.is_file()

    StoragePlan.build(paths, root, scope="user", purge=True).remove()

    assert other.is_dir()
    assert not settings.parent.exists()
    assert not paths.workspace_catalog.exists()
    if overlap:
        assert paths.data_root.is_dir()


def test_cleanup_reports_an_unremovable_empty_container(storage, monkeypatch):
    """Only nonempty-container errors authorize leaving a folder behind."""
    root, paths, _ = storage
    container = _file(root / ".loop" / "config.toml").parent
    plan = StoragePlan.build(paths, root, scope="workspace", purge=True)

    def denied(name, *, dir_fd=None):
        """Simulate a filesystem refusal after file cleanup."""
        raise PermissionError("cannot remove container")

    monkeypatch.setattr(module.os, "rmdir", denied)
    with pytest.raises(PermissionError, match="cannot remove container"):
        plan.remove()

    assert container.is_dir()


def test_user_cleanup_purges_application_state_but_preserves_foreign_files(storage):
    """User cleanup includes forgotten workspaces and only known files in overridden roots."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    repository.forget(workspace.id)
    owned = paths.for_workspace(workspace.id, root)
    _file(owned.data / "retained")
    _file(paths.operational_log.with_suffix(".log.1"))
    _file(paths.state_root / "loop-artifacts-test" / ".loop" / "draft")
    saved = [_file(paths.data_root / "personal"), _file(paths.state_root / "app.log.notes")]

    plan = StoragePlan.build(paths, root, scope="user", purge=True)
    plan.remove()

    assert not owned.data.exists()
    assert not paths.workspace_catalog.exists()
    assert sorted(paths.state_root.iterdir()) == [saved[1]]
    assert all(path.exists() for path in saved)


def test_user_purge_removes_the_workspace_rekey_lock(storage, monkeypatch):
    """Only a full user purge removes the shared rekey lock and its empty data folder."""
    root, paths, repository = storage
    monkeypatch.setattr(
        ApplicationPaths,
        "default_roots",
        staticmethod(lambda: (paths.configuration_root, paths.data_root, paths.state_root)),
    )
    paths = ApplicationPaths(paths.configuration_root, paths.data_root, paths.state_root)
    repository.rekey(root)
    lock = paths.data_root / f".{paths.workspace_catalog.name}.rekey.lock"
    assert lock.is_file()

    StoragePlan.build(paths, root, scope="user", purge=False).remove()
    assert lock.is_file()
    StoragePlan.build(paths, root, scope="workspace", purge=True).remove()
    assert lock.is_file()
    plan = StoragePlan.build(paths, root, scope="user", purge=True)
    plan.remove()

    assert not lock.exists()
    assert not paths.data_root.exists()


def test_user_purge_removes_only_unpublished_rekey_copies(storage):
    """User purge accounts for reserved rekey staging and leaves unrelated storage alone."""
    root, paths, _repository = storage
    workspaces = paths.data_root / "workspaces"
    identity = "3037a20f-02f3-4f2e-a275-e129ba755efa"
    untouched = [
        _file(workspaces / identity / "sessions.db"),
        _file(workspaces / ".notes.rekey.tmp" / "notes"),
        _file(workspaces / ".3037a20f-02f3-1f2e-a275-e129ba755efa.rekey.tmp" / "notes"),
        _file(workspaces / ".FC997FA0-8A23-487C-A150-B2B21F2A57C1.rekey.tmp" / "notes"),
    ]
    previous_usage = StoragePlan.report_usage(paths, root, scope="user")[0]
    copied = _file(workspaces / f".{identity}.rekey.tmp" / "sessions.db")

    StoragePlan.build(paths, root, scope="workspace", purge=True).remove()
    StoragePlan.build(paths, root, scope="user", purge=False).remove()

    assert copied.read_text() == "saved"
    size, complete, warnings = StoragePlan.report_usage(paths, root, scope="user")
    assert size == previous_usage + (copied.parent.stat().st_blocks + copied.stat().st_blocks) * 512
    assert complete and not warnings

    StoragePlan.build(paths, root, scope="user", purge=True).remove()

    assert not copied.parent.exists()
    assert all(path.read_text() == "saved" for path in untouched)


def test_status_keeps_rekey_staging_in_the_selected_profile(storage, tmp_path):
    """An aliased registry cannot redirect the staging inventory into another profile."""
    root, paths, _repository = storage
    name = ".3037a20f-02f3-4f2e-a275-e129ba755efa.rekey.tmp"
    copied = _file(paths.data_root / "workspaces" / name / "sessions.db")
    external = tmp_path / "other-profile"
    outside = _file(external / "workspaces" / name / "sessions.db", "outside" * 8192)
    paths.workspace_catalog.symlink_to(_file(external / paths.workspace_catalog.name))

    size, complete, warnings = StoragePlan.report_usage(paths, root, scope="user")

    assert size == (copied.parent.stat().st_blocks + copied.stat().st_blocks) * 512
    assert not complete
    assert warnings == (f"Could not verify Loop storage at {str(paths.workspace_catalog)!r}.",)
    assert copied.read_text() == "saved" and outside.read_text() == "outside" * 8192


@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
def test_maintenance_rejects_unverified_storage_aliases(storage, tmp_path, kind):
    """Status excludes a settings alias while measuring independent storage."""
    root, paths, _repository = storage
    outside = _file(tmp_path / "external")
    paths.configuration_root.mkdir()
    staged = _file(paths.configuration_root / ".config.toml.23.123456789.tmp")
    log = _file(paths.operational_log)
    if kind == "symlink":
        paths.user_configuration.symlink_to(outside)
    else:
        paths.user_configuration.hardlink_to(outside)

    report = StoragePlan.report_usage(paths, root, scope="user")
    with pytest.raises(ValueError, match="Unverified"):
        StoragePlan.build(paths, root, scope="user", purge=False)

    assert report == (
        (staged.stat().st_blocks + log.stat().st_blocks) * 512,
        False,
        (f"Could not verify Loop storage at {str(paths.user_configuration)!r}.",),
    )
    assert outside.read_text() == "saved"
    assert paths.user_configuration.samefile(outside)


def test_storage_report_does_not_enumerate_an_aliased_settings_directory(
    storage,
    tmp_path,
    monkeypatch,
):
    """An unverified parent prevents enumeration of settings and their companion files."""
    root, paths, _repository = storage
    aliased = root / ".loop"
    external = _file(tmp_path / "external" / "config.toml")
    aliased.symlink_to(external.parent, target_is_directory=True)
    glob = Path.glob

    def checked_glob(path, *args, **kwargs):
        """Detect any attempt to enumerate the unverified directory."""
        assert path != aliased
        return glob(path, *args, **kwargs)

    monkeypatch.setattr(Path, "glob", checked_glob)

    size, complete, warnings = StoragePlan.report_usage(paths, root, scope="workspace")

    assert size == 0 and not complete and len(warnings) == 1
    assert warnings[0].startswith("Could not inspect selected storage (")
    assert external.read_text() == "saved"


def test_working_directory_replacement_is_refused_before_cleanup(storage):
    """A matching inode alone cannot authorize deletion after a legacy device ID changes."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    working = _bind_external_scratch(paths, workspace, matched=False)

    with pytest.raises(ValueError, match="Session storage identity changed"):
        StoragePlan.build(paths, root, scope="workspace", purge=True)

    assert (working / "draft").exists()


def test_usage_includes_verified_storage_when_a_legacy_binding_does_not_match(storage):
    """Read-only sizing skips a stale binding and keeps reporting the rest of the profile."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    stale = _bind_external_scratch(paths, workspace, matched=False)
    verified = _bind_external_scratch(paths, workspace, generation="2")
    verified_marker = _file(verified / "existing")

    size, complete, warnings = StoragePlan.report_usage(paths, root, scope="workspace")
    stale.joinpath("draft").write_bytes(b"untouched scratch contents" * 4_096)

    assert size > 0
    assert complete is False
    assert warnings == (f"Session storage identity changed at {str(stale)!r}.",)
    assert StoragePlan.report_usage(paths, root, scope="workspace") == (size, complete, warnings)
    assert verified_marker.exists()


@pytest.mark.parametrize("damage", ["database", "binding"])
def test_storage_report_keeps_known_bytes_when_a_session_store_cannot_be_read(storage, damage):
    """A damaged session store is visible in usage and blocks destructive selection."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    sessions = paths.for_workspace(workspace.id, root).sessions
    if damage == "database":
        _file(sessions, "Not a SQLite database")
        error = "file is not a database"
    else:
        scratch = _bind_external_scratch(paths, workspace)
        with closing(sqlite3.connect(sessions)) as connection, connection:
            connection.execute("UPDATE working_directories SET generation=?", (bytes(scratch),))
        error = "invalid scratch binding"

    size, complete, warnings = StoragePlan.report_usage(paths, root, scope="workspace")

    assert size > 0 and not complete
    assert warnings == (f"Could not inspect session bindings in {str(sessions)!r}.",)
    with pytest.raises(sqlite3.DatabaseError, match=error):
        StoragePlan.build(paths, root, scope="workspace", purge=True)
    if damage == "binding":
        assert (scratch / "draft").read_text() == "saved"


def test_storage_report_counts_independent_storage_if_the_catalog_cannot_be_read(storage):
    """A broken registry leaves independently attributable storage available to status."""
    root, paths, _repository = storage
    catalog = _file(paths.workspace_catalog, "Not a SQLite database")
    settings = _file(paths.user_configuration)
    log = _file(paths.operational_log)
    orphan = _file(paths.data_root / "workspaces" / ("a" * 36) / "unknown")

    size, complete, warnings = StoragePlan.report_usage(paths, root, scope="user")

    assert size == sum(path.stat().st_blocks * 512 for path in (catalog, settings, log))
    assert not complete
    assert warnings == (f"Could not inspect workspace registrations in {str(catalog)!r}.",)
    with pytest.raises(sqlite3.DatabaseError, match="file is not a database"):
        StoragePlan.build(paths, root, scope="user", purge=True)
    assert orphan.read_text() == "saved"


def test_storage_report_survives_a_directory_identity_change(storage, monkeypatch):
    """A parent identity change is an incomplete observation and gives cleanup no authority."""
    root, paths, _repository = storage
    settings = _file(paths.user_configuration)
    lstat = Path.lstat

    def observe(path):
        """Report a different identity for the inspected settings parent."""
        details = lstat(path)
        if path == settings.parent:
            return SimpleNamespace(st_dev=details.st_dev, st_ino=details.st_ino + 1)
        return details

    monkeypatch.setattr(Path, "lstat", observe)

    size, complete, warnings = StoragePlan.report_usage(paths, root, scope="user")
    assert (size, complete) == (0, False)
    assert warnings == ("A storage path changed during inspection.",)
    with pytest.raises(RuntimeError, match="target parent changed"):
        StoragePlan.build(paths, root, scope="user", purge=True)
    assert settings.read_text() == "saved"


@pytest.mark.parametrize("replaced", [True, False])
def test_reviewed_storage_excludes_changed_targets_and_measures_other_files(storage, replaced):
    """A replaced or missing target lowers the estimate and requires a fresh cleanup review."""
    root, paths, _repository = storage
    _file(paths.user_configuration)
    log = _file(paths.operational_log)
    plan = StoragePlan.build(paths, root, scope="user", purge=True)
    paths.user_configuration.rename(paths.configuration_root / "before")
    if replaced:
        _file(paths.user_configuration, "replacement")

    assert plan.usage() == (log.stat().st_blocks * 512, False)
    if not replaced:
        _file(paths.user_configuration, "replacement")
    with pytest.raises(ValueError, match="Storage changed after review"):
        plan.remove()
    assert paths.user_configuration.read_text() == "replacement"
    assert log.read_text() == "saved"


def test_mount_is_refused_and_status_reports_its_bound(storage, monkeypatch):
    """An incomplete scan reports a lower bound and cleanup never crosses a mount."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    owned = paths.for_workspace(workspace.id, root)
    mounted = _file(owned.data / "mount" / "outside")
    monkeypatch.setattr(
        module,
        "find_host_mount_within",
        lambda path: mounted.parent if mounted.is_relative_to(path) else None,
    )
    monkeypatch.setattr(module, "_MAX_STATUS_ENTRIES", 1)

    plan = StoragePlan.build(paths, root, scope="workspace", purge=True)

    assert plan.usage()[1] is False
    with pytest.raises(ValueError, match="filesystem mount"):
        plan.remove()
    assert mounted.exists()


def test_cleanup_refuses_unavailable_mount_inspection(storage, monkeypatch):
    """Keep recursive storage when the host cannot verify its mount boundaries."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    tracked = _file(paths.for_workspace(workspace.id, root).data / "mount" / "keep")

    def unreadable(_path):
        """Report an unavailable host mount inventory."""
        raise OSError("Mount inventory is unavailable")

    monkeypatch.setattr(module, "find_host_mount_within", unreadable)
    plan = StoragePlan.build(paths, root, scope="workspace", purge=True)

    with pytest.raises(OSError, match="Mount inventory is unavailable"):
        plan.remove()
    assert tracked.read_text() == "saved"


def test_invalid_registry_identity_cannot_select_storage(storage):
    """The registry cannot authorize arbitrary paths to remove."""
    root, paths, repository = storage
    registered = repository.initialize(Workspace.discover(root))
    noncanonical = registered.id.upper()
    with closing(sqlite3.connect(paths.workspace_catalog)) as connection, connection:
        connection.execute(
            "UPDATE workspaces SET workspace_id = ? WHERE workspace_id = ?",
            (noncanonical, registered.id),
        )
        connection.execute("UPDATE workspace_locations SET workspace_id = ?", (noncanonical,))

    with pytest.raises(ValueError, match="Unverified workspace identity"):
        StoragePlan.build(paths, root, scope="workspace", purge=True)
    assert StoragePlan.report_usage(paths, root, scope="workspace") == (
        0,
        False,
        ("Could not inspect selected storage (ValueError).",),
    )


@pytest.mark.parametrize(
    ("generation", "allowed"),
    [
        ("legacy/working", True),
        ("/unrelated/" + "a" * 32 + "/files", False),
        ("missing", True),
    ],
)
def test_cleanup_handles_existing_and_stale_scratch_names(storage, generation, allowed):
    """Relative and absent scratch bindings are harmless; an out-of-scope path is refused."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    owned = paths.for_workspace(workspace.id, root)
    owned.data.mkdir(parents=True, mode=0o700)
    if generation == "missing":
        generation = str(paths.session_scratch / ("a" * 32) / "files")
    SQLiteSessionStore(owned.sessions, workspace_id=workspace.id).bind_working_directory(
        "session",
        WorkingDirectoryBinding(generation, 1, 2),
    )

    if allowed:
        StoragePlan.build(paths, root, scope="workspace", purge=True).remove()
        assert not owned.data.exists()
    else:
        with pytest.raises(ValueError, match="outside Loop scratch"):
            StoragePlan.build(paths, root, scope="workspace", purge=True)
        assert owned.data.exists()


@pytest.mark.parametrize("replaced", [True, False])
def test_workspace_cleanup_prunes_shared_records_with_a_reviewed_identity(storage, replaced):
    """Shared audit cleanup reports its steps, preserves other workspaces and checks identity."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    audit = SQLitePermissionAudit(paths.permissions_audit)
    audit.append(workspace.id, "remove", {})
    audit.append("other", "keep", {})
    plan = StoragePlan.build(paths, root, scope="workspace", purge=True)
    progress = []

    if replaced:
        paths.permissions_audit.rename(paths.state_root / "saved.db")
        _file(paths.permissions_audit)
        with pytest.raises(ValueError, match="changed after review"):
            plan.remove()
        assert repository.list()[0].id == workspace.id
    else:
        plan.remove(progress.append)
        export = audit.export_jsonl(root / "audit.jsonl")
        assert [json.loads(line)["event_name"] for line in export.read_text().splitlines()] == [
            "keep",
        ]
        assert progress[-1] == "Removing the workspace registration"
        assert progress[0] == f"Removing workspace records from {str(audit.path)!r}"


def test_workspace_cleanup_finishes_when_audit_initialization_was_interrupted(storage):
    """An audit database created before its schema must not strand workspace cleanup."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    saved = _file(paths.for_workspace(workspace.id, root).data / "verification.json")
    paths.state_root.mkdir()
    with closing(sqlite3.connect(paths.permissions_audit)) as connection:
        connection.execute("PRAGMA journal_mode=WAL").fetchone()
    original = paths.permissions_audit.read_bytes()

    StoragePlan.build(paths, root, scope="workspace", purge=True).remove()

    assert not saved.parent.exists()
    assert repository.list() == ()
    assert paths.permissions_audit.read_bytes() == original


def test_usage_bounds_inaccessible_and_multiply_linked_tree_entries(storage, monkeypatch):
    """Status counts a shared inode once and marks inaccessible trees incomplete."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    owned = paths.for_workspace(workspace.id, root)
    first = _file(owned.data / "first")
    second = owned.data / "second"
    plan = StoragePlan.build(paths, root, scope="workspace", purge=True)
    without_duplicate = plan.usage()
    second.hardlink_to(first)

    assert plan.usage() == without_duplicate

    def inaccessible(_root):
        """Report an underlying traversal failure."""
        raise PermissionError("inaccessible")

    monkeypatch.setattr(module.os, "scandir", inaccessible)
    assert plan.usage()[1] is False


@pytest.mark.parametrize(("budget", "expected"), [(3, False), (4, True)])
def test_usage_budget_counts_hard_link_names_without_counting_their_bytes_twice(
    storage,
    monkeypatch,
    budget,
    expected,
):
    """Repeated inode identities count toward the amount of work performed."""
    root, paths, repository = storage
    workspace = repository.initialize(Workspace.discover(root))
    data = paths.for_workspace(workspace.id, root).data
    first = _file(data / "first")
    (data / "second").hardlink_to(first)
    (data / "third").hardlink_to(first)
    plan = StoragePlan.build(paths, root, scope="workspace", purge=True)
    monkeypatch.setattr(module, "_MAX_STATUS_ENTRIES", budget)

    size, complete = plan.usage()

    assert size == (data.stat().st_blocks + first.stat().st_blocks) * 512
    assert complete is expected
