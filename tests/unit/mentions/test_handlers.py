"""Tests for built-in mention capabilities."""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import get_ident
from unittest.mock import AsyncMock, Mock

import pytest
from prompt_toolkit.document import Document

import loop.mentions.handlers as handlers_module
from loop import (
    CompletionManager,
    ContextReference,
    InstructionsManager,
    PermissionManager,
    Problem,
    ProjectPathMentionHandler,
    Skill,
    SkillManager,
    SkillMentionHandler,
    constants,
)
from loop.mentions.handlers import MentionHandler
from loop.permissions import PermissionNamespaceError
from loop.utils import (
    PathHolder,
    cached_path,
    content_identity,
    decode_content_cursor,
)


def complete(handler, text):
    """Return completion text produced by one mention handler."""
    manager = CompletionManager((handler.completion_adapter,))
    return [item.text for item in manager.get_completions(Document(text), Mock())]


def project_paths(root):
    """Bind mention resolution to the fixture's real file permission authority."""
    return ProjectPathMentionHandler(PathHolder(root), permission_manager=PermissionManager(root))


def test_base_handler_rejects_markdown_links_by_default():
    """Handlers inherit disabled Markdown-link resolution unless they opt in."""
    callback_threads = []

    class DefaultMentionHandler(MentionHandler):
        """Provide the minimum public behavior needed to test base defaults."""

        @property
        def marker(self):
            return "?"

        @property
        def completion_adapter(self):
            return Mock()

        def candidates(self):
            callback_threads.append(get_ident())
            return ()

        def resolve(self, values):
            del values
            callback_threads.append(get_ident())
            return ()

        def resolve_optional(self, values):
            del values
            callback_threads.append(get_ident())
            return ()

    handler = DefaultMentionHandler()
    assert handler.accepts_markdown_links is False
    assert handler.accepts_path_fragments is False
    assert asyncio.run(handler.candidates_async()) == ()
    assert asyncio.run(handler.resolve_async(("target",))) == ()
    assert asyncio.run(handler.resolve_optional_async(("target",))) == ()
    assert callback_threads and all(thread != get_ident() for thread in callback_threads)


def test_async_project_path_resolution_reads_on_a_worker_and_preserves_snapshot(
    tmp_path,
    monkeypatch,
):
    """Async path resolution returns the same immutable content snapshot off the event loop."""
    source = tmp_path / "source.txt"
    source.write_text("review me", encoding="utf-8")
    handler = project_paths(tmp_path)
    original_open_read = PermissionManager.open_read_file
    original_resolve = Path.resolve
    worker_threads = []
    root_threads = []

    def open_read(manager, path, *args, **kwargs):
        """Record the thread that opens the admitted attachment."""
        if path == source:
            worker_threads.append(get_ident())
        return original_open_read(manager, path, *args, **kwargs)

    def resolve(path, *args, **kwargs):
        """Record where the detached workspace root is canonicalized."""
        if path == tmp_path:
            root_threads.append(get_ident())
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(PermissionManager, "open_read_file", open_read)
    monkeypatch.setattr(Path, "resolve", resolve)
    owner = get_ident()

    references = asyncio.run(handler.resolve_async(("source.txt",)))

    assert len(references) == 1
    assert references[0].content == "review me"
    assert references[0].path == "source.txt"
    assert worker_threads and worker_threads[0] != owner
    assert root_threads and root_threads[0] != owner
    assert asyncio.run(handler.resolve_optional_async(("missing.txt",))) == ()


def test_async_project_path_resolution_rejects_results_after_root_change(tmp_path):
    """A workspace change while reading cannot return references from the previous root."""
    old_root = tmp_path / "old"
    new_root = tmp_path / "new"
    old_root.mkdir()
    new_root.mkdir()
    (old_root / "source.txt").write_text("old", encoding="utf-8")
    directory = PathHolder(old_root)

    async def switch_root_after_read(function, *args):
        """Finish the detached read, then replace the active workspace root."""
        result = function(*args)
        directory.set(new_root)
        return result

    handler = ProjectPathMentionHandler(
        directory,
        permission_manager=PermissionManager(old_root),
        async_blocking_runner=switch_root_after_read,
    )

    with pytest.raises(ValueError, match="Working directory changed"):
        asyncio.run(handler.resolve_async(("source.txt",)))


def test_async_project_path_resolution_uses_injected_bounded_worker(tmp_path):
    """Async mention reads use the application worker while returning references on the owner."""
    source = tmp_path / "source.txt"
    source.write_text("review me", encoding="utf-8")
    executor = ThreadPoolExecutor(max_workers=1)
    worker_threads = []

    async def run_blocking_async(function, *args):
        """Run detached path reads in the supplied worker pool."""

        def invoke():
            """Record the worker thread and execute the detached filesystem operation."""
            worker_threads.append(get_ident())
            return function(*args)

        return await asyncio.get_running_loop().run_in_executor(executor, invoke)

    handler = ProjectPathMentionHandler(
        PathHolder(tmp_path),
        permission_manager=PermissionManager(tmp_path),
        async_blocking_runner=run_blocking_async,
    )
    owner_thread = get_ident()

    try:
        references = asyncio.run(handler.resolve_async(("source.txt",)))
    finally:
        executor.shutdown(wait=True)

    assert [reference.content for reference in references] == ["review me"]
    assert worker_threads and worker_threads[0] != owner_thread


def test_project_paths_complete_after_cache_expiry_and_resolve_unique_snapshots(
    monkeypatch,
    tmp_path,
):
    """Path completion refreshes after its TTL and resolution deduplicates references."""
    now = [10.0]
    monkeypatch.setattr("loop.completion.adapters.project_path.time.monotonic", lambda: now[0])
    current = [tmp_path]
    directory = PathHolder(current[0])
    handler = ProjectPathMentionHandler(directory, permission_manager=PermissionManager(tmp_path))
    assert handler.marker == "@"
    assert handler.accepts_markdown_links is True
    assert complete(handler, "@") == []
    (tmp_path / "code.py").write_text("print('ok')\n", encoding="utf-8")
    now[0] += 5.0

    assert complete(handler, "@code") == ["@code.py"]
    assert handler.candidates() == ("code.py",)
    resolved = handler.resolve(("code.py", "code.py"))
    assert len(resolved) == 1
    assert resolved[0].model_dump(exclude={"handle"}) == ContextReference(
        kind="file",
        path="code.py",
        file_sources=(str((tmp_path / "code.py").resolve()),),
        content="print('ok')\n",
        size_bytes=12,
        included_bytes=12,
        truncated=False,
        version=content_identity("print('ok')\n")[1],
        media_type="text/x-python",
    ).model_dump(exclude={"handle"})
    assert resolved[0].handle and resolved[0].handle != content_identity("print('ok')\n")[0]

    directory.set(tmp_path / "missing")
    assert complete(handler, "@") == []


def test_directory_paths_attach_only_a_visible_bounded_listing(tmp_path):
    """Directory context lists immediate visible children without recursive expansion."""
    folder = tmp_path / "src"
    folder.mkdir()
    (folder / "main.py").write_text("pass", encoding="utf-8")
    (folder / "nested").mkdir()
    (folder / "nested" / "deep.py").write_text("pass", encoding="utf-8")

    context = project_paths(tmp_path).resolve(("src/",))

    assert set(context[0].content.splitlines()) == {"main.py", "nested/"}
    assert set(context[0].file_sources) == {
        str(path.resolve()) for path in (folder, folder / "main.py", folder / "nested")
    }


def test_directory_attachment_inherits_workspace_ignores_inside_nested_checkout(tmp_path):
    """An inner Git root cannot reset the ignore rules for attached directory names."""
    (tmp_path / ".agentignore").write_text("*.local\n", encoding="utf-8")
    folder = tmp_path / "component"
    (folder / ".git").mkdir(parents=True)
    (folder / "settings.local").touch()
    (folder / "source.txt").touch()

    references = project_paths(tmp_path).resolve(("component/",))

    assert references[0].content == "source.txt"


def test_project_path_attachments_exclude_private_files(tmp_path):
    """Required and optional attachments respect the private-file read boundary."""
    (tmp_path / ".env").write_text("local data only\n", encoding="utf-8")
    (tmp_path / "guide.txt").write_text("public guide\n", encoding="utf-8")
    handler = project_paths(tmp_path)

    with pytest.raises(PermissionError):
        handler.resolve((".env",))

    assert [item.path for item in handler.resolve_optional((".env", "guide.txt"))] == ["guide.txt"]
    assert handler.resolve((".",))[0].content == "guide.txt"


def test_project_path_attachments_refuse_a_private_directory(tmp_path):
    """Explicit directory attachments apply the same guard as file discovery."""
    (tmp_path / ".ssh").mkdir()

    with pytest.raises(PermissionError, match="Cannot attach directory"):
        project_paths(tmp_path).resolve((".ssh/",))


def test_project_path_attachments_refuse_a_revoked_directory_listing(tmp_path, monkeypatch):
    """An attachment cannot publish a listing when the directory grant changes."""
    folder = tmp_path / "folder"
    folder.mkdir()
    monkeypatch.setattr(
        PermissionManager,
        "authorized_inspection_paths",
        Mock(side_effect=((folder.resolve(),), ())),
    )

    with pytest.raises(PermissionError, match="Cannot attach directory"):
        project_paths(tmp_path).resolve(("folder/",))


def test_project_path_attachments_refuse_changed_read_target(tmp_path, monkeypatch):
    """An attachment cannot retrieve bytes from a different selected target."""
    source = tmp_path / "source.txt"
    alternate = tmp_path / "alternate.txt"
    source.touch()
    alternate.touch()
    original = PermissionManager.open_read_file

    def open_read(manager, path, *args, **kwargs):
        """Return the alternate target as if a symlink changed during selection."""
        return original(manager, alternate if path == source else path, *args, **kwargs)

    monkeypatch.setattr(PermissionManager, "open_read_file", open_read)
    with pytest.raises(PermissionError, match="changed while opening"):
        project_paths(tmp_path).resolve((source.name,))


def test_project_path_attachments_refuse_retargeting_during_a_file_read(tmp_path, monkeypatch):
    """A snapshot from a replaced alias cannot become model context."""
    original = tmp_path / "original.txt"
    replacement = tmp_path / "replacement.txt"
    original.touch()
    replacement.touch()
    alias = tmp_path / "alias.txt"
    alias.symlink_to(original)
    open_read = PermissionManager.open_read_file

    def retarget(manager, path, *args, **kwargs):
        """Replace the requested symlink after the original inode is open."""
        result = open_read(manager, path, *args, **kwargs)
        if path == alias:
            alias.unlink()
            alias.symlink_to(replacement)
        return result

    monkeypatch.setattr(PermissionManager, "open_read_file", retarget)
    with pytest.raises(PermissionError, match="Cannot attach file"):
        project_paths(tmp_path).resolve((alias.name,))


def test_project_path_attachments_refuse_a_revoked_file_read(tmp_path, monkeypatch):
    """A file read that loses permission contributes no attachment."""
    source = tmp_path / "source.txt"
    source.touch()
    monkeypatch.setattr(PermissionManager, "authorized_inspection_paths", Mock(return_value=()))

    with pytest.raises(PermissionError, match="Cannot attach file"):
        project_paths(tmp_path).resolve((source.name,))


def test_project_path_attachments_require_an_available_permission_policy(tmp_path, monkeypatch):
    """A failed trusted policy check produces a local resolution error."""
    source = tmp_path / "source.txt"
    source.touch()
    monkeypatch.setattr(
        PermissionManager,
        "open_read_file",
        Mock(side_effect=PermissionNamespaceError(tmp_path, "changed authority")),
    )

    with pytest.raises(PermissionError, match="Workspace file permissions are unavailable"):
        project_paths(tmp_path).resolve((source.name,))


def test_project_paths_deduplicate_aliases_by_resolved_resource(tmp_path):
    """Different visible paths to the same resource contribute only one snapshot."""
    source = tmp_path / "source.txt"
    source.write_text("content", encoding="utf-8")
    (tmp_path / "alias.txt").symlink_to(source)

    context = project_paths(tmp_path).resolve(("alias.txt", "source.txt"))

    assert len(context) == 1
    assert context[0].path == "alias.txt"
    assert context[0].file_sources == (str(tmp_path / "alias.txt"), str(source.resolve()))


def test_project_paths_preserve_binary_changed_escaping_and_special_files(tmp_path, monkeypatch):
    """Binary files retain exact bytes while unsafe and special paths remain unavailable."""
    binary = tmp_path / "data.bin"
    binary.write_bytes(b"binary\0data")
    handler = project_paths(tmp_path)
    binary_reference = handler.resolve(("data.bin",))[0]
    assert binary_reference.content == b"binary\0data"
    assert binary_reference.media_type == "application/octet-stream"

    invalid_text = tmp_path / "invalid.txt"
    invalid_text.write_bytes(b"\xff")
    invalid_text_reference = handler.resolve(("invalid.txt",))[0]
    assert invalid_text_reference.content == b"\xff"
    assert invalid_text_reference.media_type == "application/octet-stream"
    invalid_utf8 = tmp_path / "invalid-utf8.bin"
    invalid_utf8.write_bytes(b"\xff")
    invalid_reference = handler.resolve(("invalid-utf8.bin",))[0]
    assert invalid_reference.content == b"\xff"
    assert invalid_reference.included_bytes == 1
    assert invalid_reference.truncated is False

    binary.write_text("text", encoding="utf-8")
    original_exists = Path.exists
    monkeypatch.setattr(
        Path,
        "exists",
        lambda candidate: False if candidate == binary else original_exists(candidate),
    )
    with pytest.raises(ValueError, match="unavailable"):
        handler.resolve(("data.bin",))
    monkeypatch.undo()

    outside = tmp_path.parent / "outside-mention.txt"
    outside.write_text("outside", encoding="utf-8")
    (tmp_path / "escape").symlink_to(outside)
    os.mkfifo(tmp_path / "pipe")
    with pytest.raises(ValueError, match="escapes the project"):
        handler.resolve(("escape",))
    with pytest.raises(ValueError, match="not a file or directory"):
        handler.resolve(("pipe",))


def test_project_paths_preview_both_ends_of_large_text_snapshots(tmp_path):
    """Large mentions allocate one bounded preview between the two snapshot edges."""
    size = constants.MAX_REFERENCE_PREVIEW_BYTES + 1
    (tmp_path / "first.txt").write_text("a" * size, encoding="utf-8")
    (tmp_path / "second.txt").write_text("b" * size, encoding="utf-8")
    handler = project_paths(tmp_path)

    first, second = handler.resolve(("first.txt", "second.txt"))

    assert first.included_bytes == second.included_bytes == 3072
    assert first.tail_start_byte == second.tail_start_byte == size - 1024
    assert first.truncated is second.truncated is True
    assert first.handle and first.next_cursor
    assert decode_content_cursor(first.next_cursor, first.handle) == first.included_bytes
    assert cached_path(first.handle) is None
    assert first.content == "a" * size
    assert first.version


def test_project_paths_reject_binary_snapshots_that_cannot_be_eagerly_attached(tmp_path):
    """Binary mentions fail instead of advertising an unusable text continuation."""
    path = tmp_path / "large.bin"
    path.write_bytes(b"\0" * (constants.MAX_REFERENCE_PREVIEW_BYTES + 1))

    with pytest.raises(ValueError, match="binary paths must fit the eager attachment budget"):
        project_paths(tmp_path).resolve((path.name,))


def test_optional_project_paths_skip_binary_snapshots_that_cannot_be_eagerly_attached(tmp_path):
    """Optional links ignore binary snapshots that would require a text-only continuation."""
    (tmp_path / "large.bin").write_bytes(b"\0" * (constants.MAX_REFERENCE_PREVIEW_BYTES + 1))
    (tmp_path / "guide.txt").write_text("guide", encoding="utf-8")

    references = project_paths(tmp_path).resolve_optional(("large.bin", "guide.txt"))

    assert [reference.path for reference in references] == ["guide.txt"]


def test_project_paths_inline_small_files_with_a_large_neighbor(tmp_path):
    """A large neighbor's preview coexists with the complete small file."""
    size = constants.MAX_REFERENCE_PREVIEW_BYTES + 1
    (tmp_path / "small.txt").write_text("small", encoding="utf-8")
    (tmp_path / "large.txt").write_text("x" * size, encoding="utf-8")

    small, large = project_paths(tmp_path).resolve(("small.txt", "large.txt"))

    assert small.content == "small"
    assert small.handle and small.handle != content_identity("small")[0]
    assert (
        large.included_bytes + size - large.tail_start_byte == constants.MAX_REFERENCE_PREVIEW_BYTES
    )
    assert large.truncated is True


def test_project_paths_inline_small_files_within_the_total_budget(tmp_path):
    """Multiple small files fit in the aggregate attachment allowance."""
    for name in ("one.txt", "two.txt", "three.txt"):
        (tmp_path / name).write_text(name, encoding="utf-8")

    references = project_paths(tmp_path).resolve(("one.txt", "two.txt", "three.txt"))

    assert all(reference.included_bytes == reference.size_bytes for reference in references)
    assert all(reference.handle and reference.next_cursor is None for reference in references)


def test_project_text_previews_share_budget_at_character_boundaries(monkeypatch, tmp_path):
    """A small remaining share can omit a suffix whose final character is too wide."""
    monkeypatch.setattr(constants, "MAX_REFERENCE_TOTAL_PREVIEW_BYTES", 12)
    names = ("one.txt", "two.txt", "three.txt")
    for name in names:
        (tmp_path / name).write_text("a" * 10 + "💡")
    references = project_paths(tmp_path).resolve(names)

    assert [ref.included_bytes for ref in references] == [4, 4, 4]
    assert all(ref.tail_start_byte is None and ref.truncated for ref in references)


def test_project_paths_bound_aggregate_directory_overviews(monkeypatch, tmp_path):
    """Directory previews share one aggregate budget while retaining lazy snapshots."""
    monkeypatch.setattr(constants, "MAX_REFERENCE_TOTAL_PREVIEW_BYTES", 8)
    values = []
    for index in range(3):
        folder = tmp_path / f"folder-{index}"
        folder.mkdir()
        (folder / "child.txt").write_text("content", encoding="utf-8")
        values.append(folder.name)

    references = project_paths(tmp_path).resolve(values)

    assert [reference.included_bytes for reference in references] == [8, 0, 0]
    assert [reference.truncated for reference in references] == [True, True, True]
    assert all(reference.media_type == "text/plain" for reference in references)


def test_project_paths_reclaim_unused_directory_preview_capacity(monkeypatch, tmp_path):
    """Short directory listings leave the aggregate preview budget available to later mentions."""
    monkeypatch.setattr(constants, "MAX_REFERENCE_TOTAL_PREVIEW_BYTES", 8)
    first = tmp_path / "first"
    first.mkdir()
    (first / "a").write_text("", encoding="utf-8")
    second = tmp_path / "second"
    second.mkdir()
    (second / "abcdefghi").write_text("", encoding="utf-8")

    first_reference, second_reference = project_paths(tmp_path).resolve(("first", "second"))

    assert first_reference.included_bytes == 1
    assert second_reference.included_bytes == 7


def test_project_paths_reject_snapshots_above_the_hard_source_limit(monkeypatch, tmp_path):
    """Mentions reject files and listings too large for immutable local snapshots."""
    path = tmp_path / "huge.txt"
    with path.open("wb") as stream:
        stream.truncate(constants.MAX_FETCH_BYTES + 1)
    folder = tmp_path / "folder"
    folder.mkdir()

    with pytest.raises(ValueError, match="snapshot limit"):
        project_paths(tmp_path).resolve(("huge.txt",))
    child = Mock()
    child.relative_to.return_value.as_posix.return_value = "x" * (constants.MAX_FETCH_BYTES + 1)
    child.is_dir.return_value = False

    def list_child(_folder, *, allowed, **_options):
        """Present an oversized entry through the standard inspection callback."""
        if allowed(child):
            yield child

    monkeypatch.setattr("loop.mentions.handlers.iter_visible_paths", list_child)
    monkeypatch.setattr(
        PermissionManager,
        "authorized_inspection_paths",
        lambda _manager, path, **_options: (folder / "child",) if path is child else (path,),
    )
    with pytest.raises(ValueError, match="snapshot limit"):
        project_paths(tmp_path).resolve(("folder",))


def test_project_paths_gracefully_resolve_valid_markdown_link_destinations(tmp_path):
    """Optional links attach safe project files and ignore invalid or unsupported destinations."""
    (tmp_path / "guide.md").write_text("Guide", encoding="utf-8")
    (tmp_path / "binary.bin").write_bytes(b"binary\0data")
    handler = project_paths(tmp_path)

    context = handler.resolve_optional(
        ("https://my-host.local", "missing.md", "binary.bin", "guide.md"),
    )

    assert [reference.path for reference in context] == ["binary.bin", "guide.md"]
    assert [reference.version for reference in context] == [
        content_identity(b"binary\0data")[1],
        content_identity("Guide")[1],
    ]
    assert all(reference.handle for reference in context)


def test_project_paths_attach_distinct_sections_and_keep_literal_paths(tmp_path):
    """Section links snapshot only their headings and deduplicate by path and fragment."""
    guide = tmp_path / "guide.md"
    guide.write_text(
        "# Overview\nIntro.\n\n## Setup\nFirst.\n\n## Setup\nSecond.\n",
        encoding="utf-8",
    )
    (tmp_path / "guide.md#setup").write_text("Literal filename.", encoding="utf-8")
    (tmp_path / "alias.md").symlink_to(guide)
    handler = project_paths(tmp_path)

    literal = handler.resolve(("guide.md#setup",))
    sections = handler.resolve_optional(("guide.md#setup", "alias.md#setup", "guide.md#setup-1"))

    assert literal[0].content == "Literal filename."
    assert literal[0].fragment is None
    assert [(ref.path, ref.fragment, ref.content) for ref in sections] == [
        ("guide.md", "setup", "## Setup\nFirst.\n\n"),
        ("guide.md", "setup-1", "## Setup\nSecond.\n"),
    ]


def test_explicit_section_mention_probes_the_literal_entry_in_its_bound_parent(
    tmp_path,
    monkeypatch,
):
    """An explicit mention checks the exact basename in the selected directory."""
    guide = tmp_path / "guide.md"
    guide.write_text("# Setup\nVisible.\n", encoding="utf-8")
    parent = tmp_path.stat()
    entry_exists = handlers_module.path_entry_exists

    def inspect(name, *, dir_fd=None):
        """Check that the literal lookup uses the admitted directory descriptor."""
        assert name == Path("guide.md#setup")
        assert dir_fd is not None
        status = os.fstat(dir_fd)
        assert (status.st_dev, status.st_ino) == (parent.st_dev, parent.st_ino)
        return entry_exists(name, dir_fd=dir_fd)

    monkeypatch.setattr(handlers_module, "path_entry_exists", inspect)

    (reference,) = project_paths(tmp_path).resolve(("guide.md#setup",))

    assert reference.content == "# Setup\nVisible.\n"


def test_explicit_section_mention_follows_a_link_with_an_encoded_parent(tmp_path):
    """An absent literal directory allows an explicit mention to use its decoded link."""
    directory = tmp_path / "reference docs"
    directory.mkdir()
    (directory / "guide.md").write_text("# Setup\nVisible.\n", encoding="utf-8")

    (reference,) = project_paths(tmp_path).resolve(("reference%20docs/guide.md#setup",))

    assert reference.path == "reference docs/guide.md"
    assert reference.content == "# Setup\nVisible.\n"


def test_explicit_section_mention_denies_a_changed_parent(tmp_path, monkeypatch):
    """A failed directory binding cannot redirect an explicit mention to its alternate path."""
    (tmp_path / "guide.md").write_text("# Setup\nVisible.\n", encoding="utf-8")
    monkeypatch.setattr(handlers_module, "open_selected_parent", Mock(side_effect=RuntimeError))

    with pytest.raises(PermissionError, match="parent changed while opening"):
        project_paths(tmp_path).resolve(("guide.md#setup",))


def test_section_mentions_follow_only_permitted_files_and_never_fall_back(tmp_path):
    """Fragment parsing applies the original read, ignore, and containment checks."""
    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("# Setup\nOutside.\n", encoding="utf-8")
    (root / "linked.md").symlink_to(outside)
    (root / ".env").write_text("# Setup\nPrivate.\n", encoding="utf-8")
    (root / ".agentignore").write_text("ignored.md\n", encoding="utf-8")
    (root / "ignored.md").write_text("# Setup\nIgnored.\n", encoding="utf-8")
    (root / "guide.md").write_text("# Setup\nVisible.\n", encoding="utf-8")
    (root / "folder").mkdir()
    handler = project_paths(root)

    references = handler.resolve_optional(
        (
            "%2e%2e/outside.md#setup",
            "linked.md#setup",
            ".env#setup",
            "ignored.md#setup",
            "guide.md#missing",
            "folder#setup",
            "guide.md#setup",
        ),
    )

    assert [ref.label for ref in references] == ["guide.md#setup"]
    assert handler.resolve(("guide.md#setup",))[0].content == "# Setup\nVisible.\n"
    with pytest.raises(ValueError, match="heading anchor 'missing' was not found"):
        handler.resolve(("guide.md#missing",))
    with pytest.raises(PermissionError):
        handler.resolve((".env#setup",))


def test_dangling_literal_mention_does_not_select_a_section(tmp_path):
    """An explicit mention keeps a dangling literal entry distinct from a missing name."""
    (tmp_path / "guide.md").write_text("# Setup\nLinked.\n", encoding="utf-8")
    (tmp_path / "guide.md#setup").symlink_to(tmp_path / "missing.md")
    handler = project_paths(tmp_path)

    with pytest.raises(ValueError, match="is unavailable"):
        handler.resolve(("guide.md#setup",))


def test_skill_handler_exposes_live_candidates_and_rolls_back_failed_activation(tmp_path):
    """Skill completion is live and a multi-skill activation is atomic."""
    skills = [
        Skill("first", "First.", tmp_path / "first" / "SKILL.md"),
        Skill("second", "Second.", tmp_path / "second" / "SKILL.md"),
    ]
    instructions = Mock(spec=InstructionsManager)
    instructions.skill_manager = SkillManager(skills)
    instructions.active_skill_identities = []
    instructions.activate_skill.side_effect = [
        {"name": "first", "status": "activated", "instructions_updated": True},
        Problem(
            code="skill.instruction_budget_exceeded",
            title="Instruction budget exceeded",
            detail="Too much skill context.",
        ),
    ]
    handler = SkillMentionHandler(instructions)

    assert handler.marker == "$"
    assert handler.accepts_markdown_links is False
    assert handler.candidates() == ("first", "second")
    assert asyncio.run(handler.candidates_async()) == ("first", "second")
    assert complete(handler, "$fir") == ["$first"]
    with pytest.raises(ValueError, match="Too much skill context"):
        handler.resolve(("first", "second"))
    instructions.deactivate_skill.assert_called_once_with("first")


def test_skill_handler_preserves_already_active_skills(tmp_path):
    """Mentioning an active skill remains idempotent and contributes no attachment."""
    location = tmp_path / "SKILL.md"
    location.write_text(
        "---\nname: review\ndescription: Review.\n---\nReview carefully.\n",
        encoding="utf-8",
    )
    instructions = InstructionsManager(
        skill_manager=SkillManager([Skill("review", "Review.", location)]),
    )
    instructions.activate_skill("review")

    handler = SkillMentionHandler(instructions)

    assert not handler.resolve(("review", "review"))
    assert not handler.resolve_optional(("review",))
    assert instructions.active_skill_identities == [("review", str(location))]


def test_async_skill_mention_keeps_activation_on_the_session_owner(tmp_path):
    """Async mention handling applies skill activation on the owning event-loop thread."""
    skill = Skill("review", "Review.", tmp_path / "review" / "SKILL.md")
    instructions = Mock(spec=InstructionsManager)
    instructions.skill_manager = SkillManager([skill])
    instructions.active_skill_identities = []
    owner = get_ident()
    activation_threads = []

    def activate(name):
        """Record skill activation ownership and return its successful result."""
        activation_threads.append(get_ident())
        return {"name": name, "status": "activated", "instructions_updated": True}

    instructions.activate_skill_async = AsyncMock(side_effect=activate)

    assert asyncio.run(SkillMentionHandler(instructions).resolve_async(("review",))) == ()
    assert activation_threads == [owner]
    instructions.activate_skill_async.assert_awaited_once_with("review")


def test_async_skill_mention_rolls_back_completed_activations_on_read_failure(tmp_path):
    """A failed later skill read removes earlier skills activated by the same mention."""
    first = tmp_path / "first" / "SKILL.md"
    first.parent.mkdir()
    first.write_text(
        "---\nname: first\ndescription: First.\n---\nFirst instructions.\n",
        encoding="utf-8",
    )
    instructions = InstructionsManager(
        skill_manager=SkillManager(
            [
                Skill("first", "First.", first),
                Skill("missing", "Missing.", tmp_path / "missing" / "SKILL.md"),
            ],
        ),
    )

    with pytest.raises(FileNotFoundError):
        asyncio.run(SkillMentionHandler(instructions).resolve_async(("first", "missing")))

    assert instructions.active_skill_identities == []


def test_async_skill_mention_keeps_previously_active_skills(tmp_path):
    """Mentioning an already active skill never schedules it for rollback."""
    location = tmp_path / "review" / "SKILL.md"
    instructions = Mock(spec=InstructionsManager)
    instructions.active_skill_identities = [("review", str(location))]
    instructions.activate_skill_async = AsyncMock(
        return_value={"name": "review", "instructions_updated": False},
    )

    result = asyncio.run(SkillMentionHandler(instructions).resolve_async(("review",)))

    assert result == ()
    instructions.deactivate_skill_async.assert_not_awaited()


def test_async_skill_mention_reports_structured_activation_errors():
    """Structured activation failures retain the mention handler's ValueError contract."""
    instructions = Mock(spec=InstructionsManager)
    instructions.active_skill_identities = []
    instructions.activate_skill_async = AsyncMock(
        return_value=Problem(
            code="skill.unknown",
            title="Skill unavailable",
            detail="Skill 'missing' is not available.",
        ),
    )

    with pytest.raises(ValueError, match="not available"):
        asyncio.run(SkillMentionHandler(instructions).resolve_async(("missing",)))
