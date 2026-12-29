"""Tests for progressive Agent Skill discovery and activation."""

from pathlib import Path
from threading import Event, Thread
from typing import get_args, get_origin, get_type_hints
from unittest.mock import Mock

import pytest

from loop.instructions import Skill, SkillManager
from loop.instructions.models import SkillActivationResult


def write_skill(directory: Path, name: str, description: str, body: str = "Instructions") -> Path:
    """Write a minimal skill fixture and return its SKILL.md path."""
    directory.mkdir(parents=True)
    location = directory / "SKILL.md"
    location.write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n",
        encoding="utf-8",
    )
    return location


def test_discovery_and_fingerprints_use_the_bound_workspace_for_linked_skills(tmp_path):
    """Keep ignored target contents out of discovery while preserving visible skill links."""
    project = tmp_path / "workspace"
    working = project / "nested"
    assets = working / ".agents" / "skills"
    assets.mkdir(parents=True)
    (working / ".git").mkdir()
    (project / ".gitignore").write_text("/output/\n/nested/.agents/\n", encoding="utf-8")
    ignored = write_skill(project / "output/.agents/skills/generated", "generated", "Generated")
    visible = write_skill(tmp_path / "shared/skill", "shared", "Shared skill")
    (assets / "generated").symlink_to(ignored.parent, target_is_directory=True)
    (assets / "shared").symlink_to(visible.parent, target_is_directory=True)

    signature = SkillManager.discovery_signature(working, workspace_root=project)
    assert SkillManager.discover(working, workspace_root=project).names == ["shared"]
    ignored.write_text(ignored.read_text() + "\nChanged generated metadata.\n", encoding="utf-8")
    assert SkillManager.discovery_signature(working, workspace_root=project) == signature
    (project / ".gitignore").write_text("/nested/.agents/\n", encoding="utf-8")
    assert SkillManager.discover(working, workspace_root=project).names == ["generated", "shared"]
    assert SkillManager.discovery_signature(working, workspace_root=project) != signature


def test_linked_user_skills_keep_explicit_trust_without_exposing_private_project_targets(
    tmp_path,
    monkeypatch,
):
    """Keep installed user skills available while filtering private project aliases."""
    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: home)
    workspace = tmp_path / "workspace"
    target = write_skill(home / ".config/skills/visible", "visible", "Visible user skill")
    protected = write_skill(workspace / ".loop/private/skill", "private", "Example private data")
    user_scope = home / ".agents/skills"
    user_scope.mkdir(parents=True)
    (user_scope / "visible").symlink_to(target.parent)
    local_scope = workspace / ".agents/skills"
    local_scope.mkdir(parents=True)
    (local_scope / "private").symlink_to(protected.parent)

    assert SkillManager.discover(workspace).names == ["visible"]
    assert SkillManager.discover(workspace, [user_scope]).names == ["visible"]


def test_unresolvable_skill_candidate_is_skipped_during_discovery_and_fingerprinting(
    tmp_path,
    monkeypatch,
):
    """Skip an unavailable definition without preventing other skills from being discovered."""
    directory = tmp_path / ".agents/skills"
    missing = write_skill(directory / "unavailable", "unavailable", "Unavailable")
    write_skill(directory / "visible", "visible", "Visible")
    resolve = Path.resolve

    def resolve_selected(path, **kwargs):
        """Refuse the canonical spelling of one otherwise discoverable file."""
        if path == missing:
            raise PermissionError("Could not resolve skill.")
        return resolve(path, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve_selected)
    manager = SkillManager.discover(tmp_path)
    assert manager.names == ["visible"]
    assert "Could not resolve skill." in manager.list()["diagnostics"][0]
    original = SkillManager.discovery_signature(tmp_path)
    missing.write_text("changed unreadable data", encoding="utf-8")
    assert SkillManager.discovery_signature(tmp_path) == original


def test_command_skill_snapshot_requires_matching_current_activation(tmp_path):
    """Admission rejects missing, rebound, and reactivated skills while unrelated changes pass."""
    first = Skill("first", "First", write_skill(tmp_path / "first", "first", "First"))
    other = Skill("other", "Other", write_skill(tmp_path / "other", "other", "Other"))
    manager = SkillManager([first, other])
    assert manager.command_skill_snapshot(()) == ()
    assert manager.admit_command_skills((), lambda: None)
    expected = (("first", first.location.parent),)
    assert manager.command_skill_snapshot((("missing", tmp_path),)) is None
    assert manager.command_skill_snapshot((("first", tmp_path),)) is None
    assert manager.command_skill_snapshot(expected) is None
    manager.activate("first")
    manager.activate("other")
    snapshot = manager.command_skill_snapshot(expected)
    assert snapshot is not None
    callback = Mock()
    assert not manager.admit_command_skills((("missing", tmp_path, "invalid"),), callback)
    assert not manager.admit_command_skills((("first", tmp_path, "invalid"),), callback)
    assert not manager.admit_command_skills(
        (("first", first.location.parent, "invalid"),),
        callback,
    )
    manager.deactivate("other")
    assert manager.admit_command_skills(snapshot, callback)
    callback.assert_called_once_with()
    manager.deactivate("first")
    manager.activate("first")
    assert not manager.admit_command_skills(snapshot, callback)
    manager.deactivate_all()
    assert manager.command_skill_snapshot(expected) is None


def test_command_skill_admission_serializes_direct_revocation(tmp_path):
    """A direct skill-manager revocation cannot interleave with admission commit."""
    skill = Skill("first", "First", write_skill(tmp_path / "first", "first", "First"))
    manager = SkillManager([skill])
    manager.activate("first")
    snapshot = manager.command_skill_snapshot((("first", skill.location.parent),))
    assert snapshot is not None
    attempting, finished = Event(), Event()

    def deactivate():
        """Attempt revocation while admission holds the activation lock."""
        attempting.set()
        manager.deactivate("first")
        finished.set()

    worker = Thread(target=deactivate)

    def commit():
        """Check that revocation remains blocked at the admission boundary."""
        worker.start()
        assert attempting.wait(5)
        assert not finished.is_set()

    try:
        assert manager.admit_command_skills(snapshot, commit)
        worker.join(5)
        assert finished.is_set()
    finally:
        worker.join(5)


def test_unrelated_stalled_skill_read_does_not_block_revocation(tmp_path, monkeypatch):
    """A blocked direct activation does not delay another skill's revocation or admission."""
    first = Skill("first", "First", write_skill(tmp_path / "first", "first", "First"))
    other = Skill("other", "Other", write_skill(tmp_path / "other", "other", "Other"))
    manager = SkillManager([first, other])
    manager.activate("first")
    snapshot = manager.command_skill_snapshot((("first", first.location.parent),))
    assert snapshot is not None
    entered, release = Event(), Event()
    results = []

    def stalled_read(_path):
        """Pause one independent skill's instruction read until the check settles."""
        entered.set()
        if not release.wait(5):
            raise TimeoutError("Skill read was not released.")
        return "Other body"

    monkeypatch.setattr("loop.instructions.skill_manager._read_skill_instructions", stalled_read)
    worker = Thread(target=lambda: results.append(manager.activate("other")))
    worker.start()
    try:
        assert entered.wait(5)
        manager.deactivate("first")
        manager.deactivate("other")
        assert not manager.admit_command_skills(snapshot, lambda: None)
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    assert results[0].code == "skill.activation_stale"
    assert not manager.is_active("other")


def test_simultaneous_activation_returns_existing_commit(tmp_path, monkeypatch):
    """An activation that finishes after a concurrent commit remains idempotent."""
    skill = Skill("first", "First", write_skill(tmp_path / "first", "first", "First"))
    manager = SkillManager([skill])
    entered, release = Event(), Event()
    results = []

    def stalled_read(_path):
        """Pause the first read while the second activation commits."""
        entered.set()
        if not release.wait(5):
            raise TimeoutError("Skill read was not released.")
        return "Stale body"

    monkeypatch.setattr("loop.instructions.skill_manager._read_skill_instructions", stalled_read)
    worker = Thread(target=lambda: results.append(manager.activate("first")))
    worker.start()
    try:
        assert entered.wait(5)
        assert manager.activate("first", content="Committed body")["instructions_updated"]
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    assert not results[0]["instructions_updated"]
    assert manager.activated_instructions == ((skill, "Committed body"),)


def test_refresh_transfers_only_still_active_matching_skill_tokens(tmp_path):
    """A refresh keeps matching tokens while removing revoked or replaced candidates."""
    same_path = write_skill(tmp_path / "same", "same", "Same")
    other_path = write_skill(tmp_path / "old", "moved", "Old")
    new_path = write_skill(tmp_path / "new", "moved", "New")
    missing_path = write_skill(tmp_path / "missing", "missing", "Missing")
    revoked_path = write_skill(tmp_path / "revoked", "revoked", "Revoked")
    late_path = write_skill(tmp_path / "late", "late", "Late")
    old_only_path = write_skill(tmp_path / "old-only", "old-only", "Old only")
    failed_path = write_skill(tmp_path / "failed", "failed", "Failed")
    old = SkillManager(
        [
            Skill("same", "Same", same_path),
            Skill("moved", "Old", other_path),
            Skill("revoked", "Revoked", revoked_path),
            Skill("late", "Late", late_path),
            Skill("old-only", "Old only", old_only_path),
            Skill("failed", "Failed", failed_path),
        ],
    )
    refreshed = SkillManager(
        [
            Skill("same", "Same", same_path),
            Skill("moved", "New", new_path),
            Skill("missing", "Missing", missing_path),
            Skill("revoked", "Revoked", revoked_path),
            Skill("late", "Late", late_path),
            Skill("failed", "Failed", failed_path),
        ],
    )
    for manager, names in (
        (old, ("same", "moved", "old-only", "failed")),
        (refreshed, ("same", "moved", "missing", "revoked")),
    ):
        for name in names:
            manager.activate(name)
    candidate_ready, activated = Event(), Event()

    def activate_after_discovery():
        """Activate a skill after the replacement candidate has been constructed."""
        if not candidate_ready.wait(5):
            raise TimeoutError("Refresh candidate was not released.")
        old.activate("late")
        activated.set()

    worker = Thread(target=activate_after_discovery)
    worker.start()
    candidate_ready.set()
    assert activated.wait(5)
    worker.join(5)
    assert not worker.is_alive()
    snapshot = old.command_skill_snapshot((("same", same_path.parent),))
    assert snapshot is not None
    late_snapshot = old.command_skill_snapshot((("late", late_path.parent),))
    assert late_snapshot is not None
    captured = tuple(
        (name, str(old_path))
        for name, old_path in (
            ("same", same_path),
            ("moved", other_path),
            ("old-only", old_only_path),
            ("failed", failed_path),
        )
    )
    with old.transfer_command_skill_tokens(refreshed, captured):
        assert refreshed.admit_command_skills(snapshot, lambda: None)
        assert not refreshed.is_active("moved")
        assert not refreshed.is_active("missing")
        assert not refreshed.is_active("revoked")
        assert not refreshed.is_active("failed")
        assert refreshed.admit_command_skills(late_snapshot, lambda: None)


def test_refresh_changed_skill_body_invalidates_pending_admission(tmp_path):
    """Reloaded instructions create a fresh approval identity even at the same root."""
    location = write_skill(tmp_path / "guide", "guide", "Guide")
    skill = Skill("guide", "Guide", location)
    current, refreshed = SkillManager([skill]), SkillManager([skill])
    current.activate("guide", content="original")
    refreshed.activate("guide", content="changed")
    expected = (("guide", location.parent),)
    snapshot = current.command_skill_snapshot(expected)
    assert snapshot is not None

    with current.transfer_command_skill_tokens(refreshed, (("guide", str(location)),)):
        assert not refreshed.admit_command_skills(snapshot, lambda: None)
        refreshed_snapshot = refreshed.command_skill_snapshot(expected)
        assert refreshed_snapshot is not None
        assert refreshed.admit_command_skills(refreshed_snapshot, lambda: None)


def test_skills_and_names_resolve_precedence_and_return_sorted_snapshots(tmp_path):
    """Skill snapshots retain precedence winners, sort names, and isolate manager state."""
    zebra = Skill("zebra", "Zebra skill.", tmp_path / "zebra" / "SKILL.md")
    winning_alpha = Skill("alpha", "Winning alpha skill.", tmp_path / "first" / "SKILL.md")
    manager = SkillManager(
        [
            zebra,
            winning_alpha,
            Skill("alpha", "Shadowed alpha skill.", tmp_path / "second" / "SKILL.md"),
        ],
    )

    names = manager.names
    skills = manager.skills

    assert names == ["alpha", "zebra"]
    assert skills == [winning_alpha, zebra]
    names.clear()
    skills.clear()
    assert manager.names == ["alpha", "zebra"]
    assert manager.skills == [winning_alpha, zebra]


def test_discovery_reads_metadata_and_activation_lazily_loads_and_caches_body(
    tmp_path,
    monkeypatch,
):
    """Discovery omits the body while activation reads complete instructions only once."""
    location = write_skill(
        tmp_path / "skills" / "review",
        "review",
        "Review changes & report issues.",
        "Follow the review workflow.",
    )
    manager = SkillManager.discover(tmp_path, [tmp_path / "skills"])
    original_read_text = Path.read_text
    reads = []

    def tracked_read_text(path, *args, **kwargs):
        reads.append(path)
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", tracked_read_text)

    assert manager.skills[0].description == "Review changes & report issues."
    assert "Follow the review workflow." not in manager.catalog()
    first = manager.activate("review")
    second = manager.activate("review")

    assert first["skill_root"] == str(location.parent.resolve())
    assert "instructions" not in first
    assert manager.activated_instructions == ((manager.skills[0], "Follow the review workflow."),)
    assert second["status"] == "activated"
    assert reads == [location.resolve()]


def test_prepared_skill_instructions_can_be_applied_without_a_second_file_read(
    tmp_path,
    monkeypatch,
):
    """Prepared instruction bodies can be applied once while preserving lazy loading."""
    location = write_skill(tmp_path / "skills" / "review", "review", "Review skill.")
    manager = SkillManager.discover(tmp_path, [tmp_path / "skills"])
    original_read_text = Path.read_text
    reads = []

    def tracked_read_text(path, *args, **kwargs):
        """Record skill body reads while preserving normal path behavior."""
        if path == location:
            reads.append(path)
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", tracked_read_text)

    instructions = manager.read_instructions("review")
    result = manager.activate("review", content=instructions)

    assert instructions == "Instructions"
    assert result["instructions_updated"] is True
    assert manager.activated_instructions == ((manager.skills[0], "Instructions"),)
    assert reads == [location]
    assert manager.read_instructions("missing").code == "skill.unknown"


def test_activated_skills_returns_immutable_discovery_ordered_snapshot(tmp_path):
    """Activated skills are returned as an immutable snapshot in discovery order."""
    skills_directory = tmp_path / "skills"
    write_skill(skills_directory / "first", "first", "First skill.")
    write_skill(skills_directory / "second", "second", "Second skill.")
    manager = SkillManager.discover(tmp_path, [skills_directory])

    assert not manager.activated_skills
    assert not manager.activated_locations

    manager.activate("second")
    manager.activate("first")

    assert tuple(skill.name for skill in manager.activated_skills) == ("first", "second")
    assert tuple(skill.name for skill, _ in manager.activated_instructions) == ("first", "second")
    assert tuple(body for _, body in manager.activated_instructions) == (
        "Instructions",
        "Instructions",
    )
    assert manager.activated_locations == {
        "first": (skills_directory / "first").resolve(),
        "second": (skills_directory / "second").resolve(),
    }
    assert manager.active_identities == (
        ("first", str((skills_directory / "first" / "SKILL.md").resolve())),
        ("second", str((skills_directory / "second" / "SKILL.md").resolve())),
    )


def test_counts_and_deactivate_manage_activated_skill_lifecycle(tmp_path):
    """Counts reflect discovery and deactivation releases cached instructions."""
    skills_directory = tmp_path / "skills"
    location = write_skill(skills_directory / "first", "first", "First skill.")
    write_skill(skills_directory / "second", "second", "Second skill.")
    manager = SkillManager.discover(tmp_path, [skills_directory])

    assert manager.count == 2
    assert manager.activated == 0
    assert manager.is_active("first") is False
    assert manager.is_active("missing") is False

    assert manager.activate("first")["instructions_updated"] is True
    assert manager.activate("first")["instructions_updated"] is False
    assert manager.is_active("first") is True
    assert manager.activated == 1
    assert manager.deactivate("first")["instructions_updated"] is True
    assert manager.deactivate("first")["instructions_updated"] is False
    assert manager.activated == 0
    assert not manager.list()["skills"][0]["activated"]

    location.write_text(
        "---\nname: first\ndescription: First skill.\n---\n\nNew instructions.\n",
        encoding="utf-8",
    )
    result = manager.activate("first")
    assert "instructions" not in result
    assert manager.activated_instructions == ((manager.skills[0], "New instructions."),)


def test_deactivate_reports_unknown_names_and_deactivate_all_clears_every_skill(tmp_path):
    """Deactivation rejects unknown names and bulk deactivation clears cached instructions."""
    skills_directory = tmp_path / "skills"
    write_skill(skills_directory / "unique", "unique", "Unique definition.")
    manager = SkillManager.discover(tmp_path, [skills_directory])

    manager.activate("unique")

    assert manager.deactivate("missing").code == "skill.unknown"
    assert manager.deactivate("unique")["status"] == "deactivated"
    assert manager.deactivate("unique")["status"] == "deactivated"

    manager.activate("unique")
    assert manager.deactivate_all() == 1
    assert manager.deactivate_all() == 0

    assert manager.activated == 0
    assert not manager.activated_skills
    assert not manager.activated_locations


def test_restore_return_annotation_resolves_to_builtin_list():
    """The restore return type stays inspectable despite the manager's list method."""
    annotation = get_type_hints(SkillManager.restore)["return"]

    assert get_origin(annotation) is list
    assert get_args(annotation) == (SkillActivationResult,)


def test_restore_owns_identity_matching_and_lifecycle_diagnostics(tmp_path):
    """Restoration accepts exact identities and diagnoses missing or shadowed definitions."""
    skills_directory = tmp_path / "skills"
    location = write_skill(skills_directory / "review", "review", "Review changes.")
    manager = SkillManager.discover(tmp_path, [skills_directory])

    results = manager.restore(
        [
            ("review", str(tmp_path / "stale" / "SKILL.md")),
            ("missing", str(tmp_path / "missing" / "SKILL.md")),
            ("review", str(location.resolve())),
        ],
    )

    assert [result["name"] for result in results] == ["review"]
    assert manager.is_active("review") is True
    assert manager.lifecycle_diagnostics == (
        "Could not restore 'review': its definition was removed or shadowed.",
        "Could not restore 'missing': its definition was removed or shadowed.",
    )


def test_rediscovery_preserves_only_exact_valid_active_definitions(tmp_path, monkeypatch):
    """Rediscovery reloads exact identities and contains refresh failures as diagnostics."""
    (tmp_path / ".git").mkdir()
    location = write_skill(
        tmp_path / ".agents" / "skills" / "review",
        "review",
        "Review changes.",
    )
    identity = ("review", str(location.resolve()))

    refreshed = SkillManager.rediscover(tmp_path, [identity, ("missing", "/missing/SKILL.md")])

    assert refreshed.active_identities == (identity,)
    assert refreshed.lifecycle_diagnostics == (
        "Deactivated 'missing' during refresh: its definition was removed or shadowed.",
    )

    def fail_activation(name):
        raise ValueError("changed skill is invalid")

    invalid = SkillManager.discover(tmp_path)
    monkeypatch.setattr(invalid, "activate", fail_activation)
    invalid.restore([identity], refresh=True)

    assert invalid.active_identities == ()
    assert "changed skill is invalid" in invalid.lifecycle_diagnostics[0]

    restoring = SkillManager.discover(tmp_path)
    monkeypatch.setattr(restoring, "activate", fail_activation)
    with pytest.raises(ValueError, match="changed skill is invalid"):
        restoring.restore([identity])


def test_resources_are_listed_and_loaded_only_for_active_skills(tmp_path):
    """References, scripts, and assets load on demand without entering skill instructions."""
    skill_root = tmp_path / "skills" / "resourceful"
    write_skill(skill_root, "resourceful", "Uses resources.")
    reference = skill_root / "references" / "guide.md"
    script = skill_root / "scripts" / "run.py"
    asset = skill_root / "assets" / "image.bin"
    reference.parent.mkdir()
    script.parent.mkdir()
    asset.parent.mkdir()
    reference.write_text("Detailed guide.", encoding="utf-8")
    script.write_text("print('ok')", encoding="utf-8")
    asset.write_bytes(b"\xff\x00")
    outside = tmp_path / "outside.txt"
    outside.write_text("Outside.", encoding="utf-8")
    (reference.parent / "outside.txt").symlink_to(outside)
    manager = SkillManager.discover(tmp_path, [tmp_path / "skills"])

    assert manager.list_resources("missing").code == "skill.unknown"
    assert manager.list_resources("resourceful").code == "skill.not_active"
    manager.activate("resourceful")

    listed = manager.list_resources("resourceful")
    assert [resource["path"] for resource in listed["resources"]] == [
        "references/guide.md",
        "scripts/run.py",
        "assets/image.bin",
    ]
    text = manager.read_resource("resourceful", "references/guide.md")
    binary = manager.read_resource("resourceful", "assets/image.bin")
    assert text["content"] == "Detailed guide."
    assert text["encoding"] == "utf-8"
    assert binary["content"] == "/wA="
    assert binary["encoding"] == "base64"
    assert "Detailed guide." not in manager.activated_instructions[0][1]


def test_resource_loading_rejects_escapes_and_bounds_oversized_content(tmp_path):
    """Resource loading confines paths and returns resumable oversized content."""
    skill_root = tmp_path / "skills" / "safe"
    write_skill(skill_root, "safe", "Safe resources.")
    assets = skill_root / "assets"
    assets.mkdir()
    (assets / "large.bin").write_bytes(b"x" * (64 * 1024 + 1))
    manager = SkillManager.discover(tmp_path, [tmp_path / "skills"])
    manager.activate("safe")

    assert manager.read_resource("missing", "assets/a").code == "skill.unknown"
    assert manager.read_resource("safe", "../SKILL.md").code == "skill.invalid_resource"
    assert manager.read_resource("safe", "assets/missing").code == "skill.invalid_resource"
    oversized = manager.read_resource("safe", "assets/large.bin")
    assert oversized["size_bytes"] == 64 * 1024 + 1
    assert oversized["included_bytes"] == 6 * 1024
    assert oversized["tail"]["content"] == "x" * (2 * 1024)
    assert oversized["truncated"] is True
    assert oversized["next_start_byte"] == oversized["included_bytes"]


def test_text_resource_automatically_completes_small_utf8_page(tmp_path):
    """An oversized character advances the resource offset with an explicit adjustment."""
    skill_root = tmp_path / "skills" / "safe"
    write_skill(skill_root, "safe", "Safe resources.")
    assets = skill_root / "assets"
    assets.mkdir()
    (assets / "text.txt").write_text("€z", encoding="utf-8")
    manager = SkillManager.discover(tmp_path, [tmp_path / "skills"])
    manager.activate("safe")

    first = manager.read_resource("safe", "assets/text.txt", max_bytes=1)
    assert first["content"] == "€"
    assert first["requested_max_bytes"] == 1
    assert first["effective_max_bytes"] == len("€".encode())
    resumed = manager.read_resource(
        "safe",
        "assets/text.txt",
        start_byte=first["next_start_byte"],
        start_line=None,
        max_bytes=1,
    )
    assert resumed["content"] == "z"


@pytest.mark.parametrize("directory", ["references", "%72eferences"])
def test_text_resource_follows_section_and_keeps_continuations_inside_it(tmp_path, directory):
    """An active skill reads a linked section on demand within its permitted resource tree."""
    skill_root = tmp_path / "skills" / "example"
    write_skill(skill_root, "example", "Uses a resource.")
    guide = skill_root / "references" / "reference docs" / "user guide.md"
    guide.parent.mkdir(parents=True)
    guide.write_text(
        "## Before\nFirst.\n\n## Résumé\nSelected.\n\n## After\nLast.\n",
        encoding="utf-8",
    )
    manager = SkillManager.discover(tmp_path, [tmp_path / "skills"])
    manager.activate("example")
    path = f"{directory}/reference%20docs/user%20guide.md#r%C3%A9sum%C3%A9"

    first = manager.read_resource("example", path, max_lines=1)
    second = manager.read_resource("example", path, start_line=first["next_start_line"])

    assert first["content"] == "## Résumé\n"
    assert first["path"] == "references/reference docs/user guide.md"
    assert second["content"] == "Selected.\n\n"
    assert second["truncated"] is False
    assert "Selected." not in manager.activated_instructions[0][1]
    assert manager.read_resource("example", "references/guide%FF.md#setup").code == (
        "skill.invalid_resource"
    )


@pytest.mark.parametrize("exists", [False, True])
def test_present_invalid_literal_resource_does_not_select_a_section(tmp_path, exists):
    """A blocked or dangling literal resource cannot select a different document."""
    skill_root = tmp_path / "skills" / "example"
    write_skill(skill_root, "example", "Uses a resource.")
    references = skill_root / "references"
    references.mkdir()
    (references / "guide.md").write_text("# Setup\nLinked.\n", encoding="utf-8")
    outside = tmp_path / "fixture.md"
    if exists:
        outside.write_text("Fixture.", encoding="utf-8")
    (references / "guide.md#setup").symlink_to(outside)
    manager = SkillManager.discover(tmp_path, [tmp_path / "skills"])
    manager.activate("example")

    assert manager.read_resource("example", "references/guide.md#setup").code == (
        "skill.invalid_resource"
    )


def test_resource_sections_cannot_follow_escaped_roots_or_fall_back_to_binary(tmp_path):
    """Selecting a section preserves active-skill containment and text-only semantics."""
    skill_root = tmp_path / "skills" / "example"
    write_skill(skill_root, "example", "Uses a resource.")
    reference = skill_root / "references"
    reference.mkdir()
    (reference / "linked.md").symlink_to(tmp_path / "outside.md")
    (reference / "linked-directory").symlink_to(tmp_path, target_is_directory=True)
    (tmp_path / "outside.md").write_text("# Setup\nOutside.", encoding="utf-8")
    (reference / "binary.md").write_bytes(b"# Setup\n\0")
    manager = SkillManager.discover(tmp_path, [tmp_path / "skills"])
    manager.activate("example")

    assert manager.read_resource("example", "references/linked.md#setup").code == (
        "skill.invalid_resource"
    )
    assert manager.read_resource("example", "//host/guide.md#setup").code == (
        "skill.invalid_resource"
    )
    assert manager.read_resource(
        "example",
        "references/linked-directory/outside.md#setup",
    ).code == ("skill.invalid_resource")
    with pytest.raises(ValueError, match="binary"):
        manager.read_resource("example", "references/binary.md#setup")


def test_binary_resource_loading_is_bounded_and_validates_ranges(tmp_path):
    """Binary resources use bounded base64 pages and reject incompatible line access."""
    skill_root = tmp_path / "skills" / "binary"
    write_skill(skill_root, "binary", "Binary resources.")
    assets = skill_root / "assets"
    assets.mkdir()
    payload = b"\0" + b"x" * (16 * 1024)
    (assets / "payload.bin").write_bytes(payload)
    manager = SkillManager.discover(tmp_path, [tmp_path / "skills"])
    manager.activate("binary")

    first = manager.read_resource("binary", "assets/payload.bin")
    second = manager.read_resource(
        "binary",
        "assets/payload.bin",
        start_byte=first["next_start_byte"],
        start_line=None,
    )

    assert first["encoding"] == "base64"
    assert first["truncated"] is True
    assert first["next_start_byte"] == 12 * 1024
    assert second["included_bytes"] == 4 * 1024 + 1
    with pytest.raises(ValueError, match="binary"):
        manager.read_resource("binary", "assets/payload.bin", start_line=2)
    with pytest.raises(ValueError, match="start_byte"):
        manager.read_resource("binary", "assets/payload.bin", start_byte=-1, start_line=None)


def test_discovery_skips_invalid_skills_and_reports_diagnostics(tmp_path):
    """Malformed metadata does not prevent valid skills from loading."""
    skills_directory = tmp_path / "skills"
    write_skill(skills_directory / "valid", "valid", "A valid skill.")
    invalid = skills_directory / "invalid"
    invalid.mkdir(parents=True)
    (invalid / "SKILL.md").write_text("No frontmatter", encoding="utf-8")

    manager = SkillManager.discover(tmp_path, [skills_directory])

    assert [skill.name for skill in manager.skills] == ["valid"]
    assert "must start with YAML frontmatter" in manager.diagnostics[0]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("---\nname: broken\n", "frontmatter is not terminated"),
        ("---\n- item\n---\n", "frontmatter must be a mapping"),
        ("---\nname: 1\ndescription: Valid\n---\n", "non-empty name"),
        ("---\nname: '  '\ndescription: Valid\n---\n", "non-empty name"),
        ("---\nname: valid\ndescription: 1\n---\n", "non-empty description"),
        ("---\nname: valid\ndescription: '  '\n---\n", "non-empty description"),
    ],
)
def test_discovery_reports_each_invalid_frontmatter_shape(tmp_path, content, message):
    """Every invalid metadata shape is skipped with a useful diagnostic."""
    location = tmp_path / "skills" / "broken" / "SKILL.md"
    location.parent.mkdir(parents=True)
    location.write_text(content, encoding="utf-8")

    manager = SkillManager.discover(tmp_path, [tmp_path / "skills"])

    assert manager.skills == []
    assert message in manager.diagnostics[0]


def test_default_discovery_prefers_the_closest_project_scope_then_user_skills(
    tmp_path,
    monkeypatch,
):
    """Default discovery gives closer project scopes precedence over broader and user scopes."""
    project = tmp_path / "project"
    working_directory = project / "packages" / "app"
    home = tmp_path / "home"
    working_directory.mkdir(parents=True)
    (project / ".git").mkdir()
    root = write_skill(project / ".agents" / "skills" / "root", "root", "Root skill.")
    local = write_skill(working_directory / ".agents" / "skills" / "local", "local", "Local skill.")
    write_skill(home / ".agents" / "skills" / "user", "user", "User skill.")
    write_skill(project / ".agents" / "skills" / "shared", "shared", "Root definition.")
    winner = write_skill(
        working_directory / ".agents" / "skills" / "shared",
        "shared",
        "Local definition.",
    )
    shadowed = write_skill(home / ".agents" / "skills" / "shared", "shared", "User definition.")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))

    manager = SkillManager.discover(working_directory)

    assert [skill.name for skill in manager.skills] == ["local", "root", "shared", "user"]
    assert manager.activate("shared")["location"] == str(winner.resolve())
    assert any(str(shadowed.resolve()) in diagnostic for diagnostic in manager.diagnostics)
    assert all(str(local.resolve()) not in diagnostic for diagnostic in manager.diagnostics)
    assert all(str(root.resolve()) not in diagnostic for diagnostic in manager.diagnostics)


def test_explicit_directory_order_resolves_duplicate_names_and_reports_shadowing(tmp_path):
    """The first explicit directory wins while shadowed definitions remain diagnosable."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    winner = write_skill(first / "same", "same", "First definition.", "First instructions.")
    shadowed = write_skill(second / "same", "same", "Second definition.")
    manager = SkillManager.discover(tmp_path, [first, second])

    listing = manager.list()

    assert len(listing["skills"]) == 1
    assert not listing["skills"][0]["activated"]
    assert manager.activate("missing").code == "skill.unknown"
    result = manager.activate("same")
    assert "instructions" not in result
    assert manager.activated_instructions == ((manager.skills[0], "First instructions."),)
    assert manager.deactivate("same")["location"] == str(winner.resolve())
    assert str(shadowed.resolve()) in listing["diagnostics"][0]
    assert listing["diagnostics"][0].endswith(f"overridden by '{winner.resolve()}'.")
    assert manager.catalog().count("<name>same</name>") == 1


def test_constructor_enforces_unique_names_in_input_order(tmp_path):
    """Directly injected skills use the same first-definition-wins invariant."""
    first = Skill("same", "First definition.", tmp_path / "first" / "SKILL.md")
    second = Skill("same", "Second definition.", tmp_path / "second" / "SKILL.md")

    manager = SkillManager([first, second], ["Existing diagnostic."])

    assert manager.skills == [first]
    assert manager.count == 1
    assert manager.diagnostics[0] == "Existing diagnostic."
    assert str(second.location) in manager.diagnostics[1]


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        ("Instructions without frontmatter", "must start with YAML frontmatter"),
        ("---\nname: changed", "frontmatter is not terminated"),
    ],
)
def test_activation_reports_skill_files_that_become_malformed(tmp_path, replacement, message):
    """Activation validates the complete file even when valid metadata was discovered earlier."""
    location = write_skill(tmp_path / "skills" / "changing", "changing", "Changes later.")
    manager = SkillManager.discover(tmp_path, [tmp_path / "skills"])
    location.write_text(replacement, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        manager.activate("changing")


def test_catalog_is_metadata_only_escaped_and_bounded(tmp_path):
    """Catalog output contains only bounded escaped discovery metadata."""
    skills_directory = tmp_path / "skills"
    write_skill(skills_directory / "one", "one", "Use for <special> work.")
    write_skill(skills_directory / "two", "two", "Use for other work.")
    manager = SkillManager.discover(tmp_path, [skills_directory])

    catalog = manager.catalog(max_chars=600)

    assert len(catalog) <= 600
    assert "&lt;special&gt;" in catalog
    assert "Instructions" not in catalog
    assert str(skills_directory) not in catalog
    assert "<location>" not in catalog


def test_catalog_returns_none_without_skills_and_warns_when_entries_are_omitted(tmp_path):
    """An empty catalog is absent and a constrained catalog reports omitted entries."""
    assert SkillManager().catalog() is None
    skills_directory = tmp_path / "skills"
    write_skill(skills_directory / "one", "one", "First skill.")
    write_skill(skills_directory / "two", "two", "Second skill.")
    manager = SkillManager.discover(tmp_path, [skills_directory])

    catalog = manager.catalog(max_chars=180)

    assert len(catalog) <= 180
    assert "2 skill(s) omitted. Request the full list if needed." in catalog


def test_catalog_prioritizes_referenced_skills_without_loading_instructions(tmp_path):
    """Requested catalog names are retained first while catalog output stays metadata-only."""
    skills_directory = tmp_path / "skills"
    write_skill(skills_directory / "first", "first", "Follow first body.")
    write_skill(skills_directory / "second", "second", "Follow second body.")
    manager = SkillManager.discover(tmp_path, [skills_directory])

    catalog = manager.catalog(max_chars=300, preferred_names=("second", "unknown"))

    assert "<name>second</name>" in catalog
    assert catalog.index("<name>second</name>") < catalog.index("<name>first</name>")
    assert "unknown" not in catalog


def test_catalog_preserves_the_source_order_of_referenced_skills(tmp_path):
    """Referenced skills retain their mention order rather than alphabetical order."""
    manager = SkillManager(
        [
            Skill("zebra", "Follow zebra body.", tmp_path / "zebra" / "SKILL.md"),
            Skill("alpha", "Follow alpha body.", tmp_path / "alpha" / "SKILL.md"),
        ],
    )

    catalog = manager.catalog(preferred_names=("zebra", "alpha"))

    assert catalog.index("<name>zebra</name>") < catalog.index("<name>alpha</name>")


def test_catalog_retains_a_referenced_skill_when_a_warning_would_exhaust_the_limit(tmp_path):
    """A requested skill's metadata takes precedence over an omission warning under pressure."""
    skills_directory = tmp_path / "skills"
    write_skill(skills_directory / "first", "first", "First.")
    write_skill(skills_directory / "second", "second", "Second.")
    manager = SkillManager.discover(tmp_path, [skills_directory])

    catalog = manager.catalog(max_chars=180, preferred_names=("second",))

    assert "<name>second</name>" in catalog
    assert "<name>first</name>" not in catalog


def test_catalog_suggestion_requires_a_unique_match_to_visible_metadata(tmp_path):
    """Suggest a description from the rendered catalog without activating any skill."""
    archive = Skill("archive", "Investigate failed archive compression.", tmp_path / "a.md")
    calendar = Skill("calendar", "Schedule calendar events.", tmp_path / "c.md")
    duplicate = Skill("recovery", archive.description, tmp_path / "r.md")
    manager = SkillManager([archive, calendar])
    catalog = manager.catalog()
    request = "Why did the archives fail to compress?"

    assert manager.suggest_catalog_skill(request, catalog) == "archive"
    assert manager.suggest_catalog_skill("Which archive?", catalog) is None
    assert manager.suggest_catalog_skill(request, SkillManager([calendar]).catalog()) is None
    manager = SkillManager([archive, calendar, duplicate])
    assert manager.suggest_catalog_skill(request, manager.catalog()) is None
    assert manager.activated == 0


def test_catalog_drops_entries_to_keep_an_omission_warning_within_its_limit(tmp_path):
    """A tight limit retains valid catalog framing and an accurate omission warning."""
    skills_directory = tmp_path / "skills"
    write_skill(skills_directory / "first", "first", "First.")
    write_skill(skills_directory / "second", "second", "Second.")
    manager = SkillManager.discover(tmp_path, [skills_directory])

    catalog = manager.catalog(max_chars=180)

    assert len(catalog) <= 180
    assert "2 skill(s) omitted. Request the full list if needed." in catalog
    assert catalog.endswith("</available_skills>")


def test_catalog_omits_an_oversized_preferred_entry_without_truncating_markup(tmp_path):
    """An oversized preferred skill leaves a complete, bounded catalog document."""
    manager = SkillManager([Skill("long", "x" * 500, tmp_path / "long" / "SKILL.md")])

    catalog = manager.catalog(max_chars=120, preferred_names=("long",))

    assert catalog == (
        "<available_skills>\nActivate skills required by the current task.\n</available_skills>"
    )


def test_catalog_returns_none_when_framing_cannot_fit(tmp_path):
    """A limit smaller than the catalog framing produces no malformed catalog."""
    manager = SkillManager([Skill("one", "One.", tmp_path / "one" / "SKILL.md")])

    assert manager.catalog(max_chars=10) is None
