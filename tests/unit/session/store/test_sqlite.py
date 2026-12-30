"""Tests for SQLite session persistence."""

import json
import sqlite3
import stat
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from loop import (
    ContextReference,
    Message,
    Reasoning,
    RunCompletedEvent,
    RunMetrics,
    Session,
    SessionManager,
    SessionNotFoundError,
    SessionRevisionConflictError,
    SessionWorkspaceMismatchError,
    SQLiteSessionStore,
    ToolCall,
    ToolResult,
)
from loop.session import InvalidSessionSnapshotError
from loop.session.store import WorkingDirectoryBinding
from loop.utils import PathHolder, content_identity


def test_sqlite_store_leaves_an_empty_snapshot_unsaved(tmp_path):
    """Staged session metadata stays in memory until there is history to save."""
    path = tmp_path / "sessions" / "sessions.db"
    store = SQLiteSessionStore(path, workspace_id="workspace")
    session = Session(name="Draft", name_source="user", model="model-a")

    def reject():
        """Refuse storage for this snapshot."""
        raise ValueError("Rejected before save")

    assert store.save(session) == session.id
    with pytest.raises(ValueError, match="Rejected before save"):
        store.save(session, validate=reject)
    assert session.revision == 0
    assert not path.parent.exists()

    session.add_message(Message(role="user", content="First prompt"))
    store.save(session)

    assert store.load(session.id) == session
    assert store.list()[0].name == "Draft"


def test_sqlite_store_repairs_private_database_permissions(tmp_path):
    """Session storage and its containing directory remain accessible only to the owner."""
    parent = tmp_path / "sessions"
    parent.mkdir(mode=0o755)
    path = parent / "sessions.db"
    store = SQLiteSessionStore(path, workspace_id="workspace")
    store.save(Session(messages=[Message(role="user", content="Saved prompt")]))
    path.chmod(0o644)

    assert store.list()
    assert stat.S_IMODE(parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_store_snapshots_its_database_path(tmp_path):
    """A store keeps the immutable database destination selected at construction."""
    path = PathHolder(tmp_path / "first.db")
    store = SQLiteSessionStore(path, workspace_id="workspace")
    path.set(tmp_path / "second.db")
    session = Session(workspace_id="workspace", messages=[Message(role="user", content="Saved")])

    store.save(session)

    assert store.path == tmp_path / "first.db"
    assert store.load(session.id).id == session.id
    assert not (tmp_path / "second.db").exists()


def function_call() -> ToolCall:
    """Build a completed local function-tool call."""
    return ToolCall(
        call_id="call_123",
        name="get_current_datetime",
        arguments="{}",
        id="fc_123",
    )


def test_store_stays_absent_until_save_and_reports_missing_sessions(tmp_path):
    """Read operations do not create storage and missing identifiers fail clearly."""
    store = SQLiteSessionStore(tmp_path / ".loop" / "sessions.db", workspace_id="workspace")

    assert store.path == tmp_path / ".loop" / "sessions.db"
    assert store.list() == []
    with pytest.raises(SessionNotFoundError, match="missing"):
        store.load("missing")
    assert not (tmp_path / ".loop").exists()
    assert store.collect_unreferenced() == 0


def test_store_persists_content_addressed_references_across_instances(tmp_path):
    """Immutable reference blobs survive process-local store replacement and deduplicate."""
    path = tmp_path / "sessions.db"
    first = SQLiteSessionStore(path, workspace_id="workspace")

    assert first.load_reference("missing") is None

    handle, digest = content_identity(b"content")
    reference = ContextReference(
        kind="file",
        path="source.txt",
        content="content",
        size_bytes=7,
        included_bytes=7,
        truncated=False,
        handle=handle,
        version=digest,
    )
    session = Session(
        workspace_id="workspace",
        messages=[Message(role="user", content="review", context=(reference,))],
    )
    first.save(session)
    restored = SQLiteSessionStore(path, workspace_id="workspace")

    assert restored.load_reference(digest) == b"content"
    assert restored.load_reference("missing") is None

    with closing(sqlite3.connect(path)) as connection:
        artifact_row = connection.execute(
            "SELECT digest, handle, size_bytes FROM reference_artifacts",
        ).fetchone()
        link_row = connection.execute(
            "SELECT session_id, digest FROM session_reference_artifacts",
        ).fetchone()
    assert artifact_row == (digest, handle, len(b"content"))
    assert link_row == (session.id, digest)


def test_store_persists_a_verified_unowned_reference(tmp_path):
    """Reference seeding retains valid bytes without creating a session."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    content = b"content"
    handle, digest = content_identity(content)

    store.store_reference(content, handle=handle, digest=digest)

    assert store.load_reference(digest) == content
    assert store.list() == []
    with pytest.raises(ValueError, match="integrity"):
        store.store_reference(b"changed", handle=handle, digest=digest)


def test_store_rejects_a_capability_reused_for_different_content(tmp_path):
    """Reference capability collisions fail with the store's validation contract."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    handle, first_digest = content_identity(b"first")
    _, second_digest = content_identity(b"second")
    store.store_reference(b"first", handle=handle, digest=first_digest)

    with pytest.raises(ValueError, match="integrity"):
        store.store_reference(b"second", handle=handle, digest=second_digest)

    assert store.load_reference(first_digest) == b"first"
    assert store.load_reference(second_digest) is None


def test_store_rolls_back_artifacts_and_collects_released_content(tmp_path):
    """Artifact ownership shares session atomicity and supports explicit mark-and-sweep."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    session = Session(workspace_id="workspace", messages=[Message(role="user", content="Start")])
    store.save(session)
    stale = store.load(session.id)
    winner = store.load(session.id)
    winner.add_message(Message(role="user", content="winner"))
    store.save(winner)
    handle, digest = content_identity(b"orphan")
    orphan_reference = ContextReference(
        kind="file",
        path="orphan.txt",
        content="orphan",
        size_bytes=6,
        included_bytes=6,
        truncated=False,
        handle=handle,
        version=digest,
    )
    stale.messages.append(Message(role="user", content="review", context=(orphan_reference,)))
    with pytest.raises(SessionRevisionConflictError):
        store.save(stale)

    assert store.load_reference(digest) is None

    owned_handle, owned_digest = content_identity(b"owned")
    reference = ContextReference(
        kind="file",
        path="owned.txt",
        content="owned",
        size_bytes=5,
        included_bytes=5,
        truncated=False,
        handle=owned_handle,
        version=owned_digest,
    )
    winner.add_message(Message(role="user", content="review", context=(reference,)))
    store.save(winner)
    assert store.collect_unreferenced() == 0
    winner.messages[-1] = Message(role="user", content="review")
    store.save(winner)
    assert store.collect_unreferenced() == 1


def test_store_rejects_invalid_and_unavailable_reference_artifacts(tmp_path):
    """SQLite rolls back malformed staged bytes and dangling session ownership."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    handle, digest = content_identity(b"content")
    with pytest.raises(ValueError, match="integrity"):
        store.store_reference(b"content", handle="invalid", digest=digest)
    invalid = ContextReference(
        kind="file",
        path="invalid.txt",
        content="changed",
        size_bytes=7,
        included_bytes=7,
        truncated=False,
        handle=handle,
        version=digest,
    )
    with pytest.raises(ValueError, match="integrity"):
        store.save(
            Session(
                workspace_id="workspace",
                messages=[Message(role="user", content="review", context=(invalid,))],
            ),
        )

    store.save(Session(messages=[Message(role="user", content="Saved prompt")]))
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute(
            "INSERT INTO reference_artifacts VALUES (?, ?, ?, ?)",
            (digest, handle, 7, b"changed"),
        )
    valid = ContextReference(
        kind="file",
        path="valid.txt",
        content="content",
        size_bytes=7,
        included_bytes=7,
        truncated=False,
        handle=handle,
        version=digest,
    )
    with pytest.raises(ValueError, match="integrity"):
        store.save(
            Session(
                workspace_id="workspace",
                messages=[Message(role="user", content="review", context=(valid,))],
            ),
        )
    corrupt_reference = ContextReference(
        kind="file",
        path="corrupt.txt",
        size_bytes=7,
        included_bytes=7,
        truncated=False,
        handle=handle,
        version=digest,
    )
    corrupt_session = Session(
        workspace_id="workspace",
        messages=[Message(role="user", content="review", context=(corrupt_reference,))],
    )
    with pytest.raises(ValueError, match="integrity"):
        store.save(corrupt_session)
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute("DELETE FROM reference_artifacts")

    reference = ContextReference(
        kind="file",
        path="missing.txt",
        size_bytes=7,
        included_bytes=7,
        truncated=False,
        handle=handle,
        version=digest,
    )
    session = Session(
        workspace_id="workspace",
        messages=[Message(role="user", content="review", context=(reference,))],
    )
    with pytest.raises(ValueError, match="unavailable"):
        store.save(session)

    incomplete = Session(
        workspace_id="workspace",
        messages=[
            Message(
                role="user",
                content="review",
                context=(
                    ContextReference(
                        kind="file",
                        path="incomplete.txt",
                        size_bytes=1,
                        included_bytes=0,
                        truncated=True,
                    ),
                ),
            ),
        ],
    )
    with pytest.raises(ValueError, match="artifact identity"):
        store.save(incomplete)


def test_legacy_import_refuses_to_replace_an_existing_session_database(tmp_path):
    """A completed legacy import is idempotent at the session-store boundary."""
    source = tmp_path / "legacy.db"
    destination = tmp_path / "sessions.db"
    sqlite3.connect(source).close()
    destination.touch()

    assert not SQLiteSessionStore(destination, workspace_id="workspace").import_legacy(source)


def test_store_round_trips_complete_typed_contexts_and_updates_metadata(tmp_path):
    """SQLite snapshots preserve every item type, tokens, model, and stable identity."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    session = Session(
        messages=[
            Message(role="user", content="hello"),
            Reasoning(content="thinking", id="reasoning"),
            function_call(),
            ToolResult(call_id="call_123", output="done"),
        ],
        tokens=12,
        model="model-a",
    )

    session_id = store.save(session)
    session.add_message(Message(role="assistant", content="answer"))
    session.tokens = 18
    session.model = "model-b"
    assert store.save(session) == session_id

    loaded = store.load(session_id)
    listings = store.list()
    assert loaded == session
    assert listings[0].id == session_id
    assert listings[0].message_count == 5
    assert listings[0].updated_at.tzinfo == UTC


def test_store_rejects_stale_snapshots_without_losing_newer_history(tmp_path):
    """Independent loads share a base revision and stale history cannot overwrite a winner."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    original = Session(messages=[Message(role="user", content="start")])
    store.save(original)
    writer_a = store.load(original.id)
    writer_b = store.load(original.id)

    assert writer_a.revision == writer_b.revision == 1
    writer_a.add_message(Message(role="assistant", content="winner"))
    store.save(writer_a)

    assert writer_a.revision == 2
    writer_b.add_message(Message(role="assistant", content="stale"))
    with pytest.raises(SessionRevisionConflictError) as conflict:
        store.save(writer_b)

    assert conflict.value.expected_revision == 1
    assert conflict.value.current_revision == 2
    preserved = store.load(original.id)
    assert [message.content for message in preserved.messages] == ["start", "winner"]

    rebased = store.load(original.id)
    rebased.add_message(Message(role="assistant", content="rebased"))
    store.save(rebased)
    assert rebased.revision == 3
    assert [message.content for message in store.load(original.id).messages] == [
        "start",
        "winner",
        "rebased",
    ]


def test_store_advances_snapshot_and_revision_in_one_transaction(tmp_path):
    """Each committed snapshot exposes exactly its matching advanced revision."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    session = Session(messages=[Message(role="user", content="one")])

    store.save(session)
    session.add_message(Message(role="assistant", content="two"))
    store.save(session)

    with closing(sqlite3.connect(store.path)) as connection:
        row = connection.execute(
            "SELECT revision, message_count, session FROM sessions WHERE id = ?",
            (session.id,),
        ).fetchone()
    assert row[:2] == (2, 2)
    assert len(Session.deserialize(row[2]).messages) == 2


def test_store_rejects_duplicate_new_and_deleted_loaded_snapshots(tmp_path):
    """Revision conflicts distinguish duplicate identities and vanished persisted bases."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    session = Session(messages=[Message(role="user", content="Saved prompt")])
    store.save(session)

    with pytest.raises(SessionRevisionConflictError) as duplicate:
        store.save(Session(id=session.id, messages=session.messages))
    assert duplicate.value.current_revision == 1

    loaded = store.load(session.id)
    with (
        closing(sqlite3.connect(store.path)) as connection,
        connection,
        closing(connection.execute("DELETE FROM sessions WHERE id = ?", (session.id,))),
    ):
        pass
    with pytest.raises(SessionRevisionConflictError) as deleted:
        store.save(loaded)
    assert deleted.value.current_revision == 0


def test_store_preserves_session_ownership_after_the_workspace_moves(tmp_path):
    """A relocated workspace reopens sessions through durable identity rather than its path."""
    original = tmp_path / "original"
    store = SQLiteSessionStore(original / ".loop" / "sessions.db", workspace_id="workspace")
    session_id = store.save(Session(messages=[Message(role="user", content="Saved prompt")]))
    moved = tmp_path / "moved"
    original.rename(moved)

    restored = SQLiteSessionStore(moved / ".loop" / "sessions.db", workspace_id="workspace").load(
        session_id,
    )

    assert restored.workspace_id == "workspace"


def test_store_lists_most_recent_sessions_first(tmp_path, monkeypatch):
    """An unchanged save preserves chronology while a changed snapshot advances it."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    first = Session(messages=[Message(role="user", content="First prompt")])
    second = Session(messages=[Message(role="user", content="Second prompt")])
    now = datetime(2026, 1, 1, tzinfo=UTC)
    monkeypatch.setattr("loop.session.store.sqlite.utc_now", lambda: now)
    store.save(first)
    now = datetime(2026, 1, 2, tzinfo=UTC)
    store.save(second)
    before = store.list()

    now = datetime(2026, 1, 3, tzinfo=UTC)
    store.save(store.load(first.id))

    assert store.list() == before
    assert [item.id for item in before] == [second.id, first.id]

    updated = store.load(first.id)
    updated.add_message(Message(role="user", content="Follow-up"))
    store.save(updated)

    assert [item.id for item in store.list()] == [first.id, second.id]
    assert store.list()[0].updated_at == now
    with pytest.raises(SessionNotFoundError, match="unknown"):
        store.load("unknown")


def test_store_isolates_sessions_with_unreadable_timestamps(tmp_path):
    """Keep healthy sessions discoverable when a saved row has malformed dates."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    healthy = store.save(Session(messages=[Message(role="user", content="Healthy")]))
    created = store.save(Session(messages=[Message(role="user", content="Bad creation")]))
    updated = store.save(Session(messages=[Message(role="user", content="Bad update")]))
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute("UPDATE sessions SET created_at = 'unknown' WHERE id = ?", (created,))
        connection.execute("UPDATE sessions SET updated_at = 'unknown' WHERE id = ?", (updated,))

    listed = {info.id for info in store.list()}

    assert listed == {healthy, created}
    for session_id in (created, updated):
        with pytest.raises(InvalidSessionSnapshotError, match="Invalid saved session timestamp"):
            store.load(session_id, migrate=False)
    assert store.load(healthy, migrate=False).id == healthy


def test_store_skips_legacy_empty_sessions_but_lists_durable_queued_input(tmp_path):
    """Old metadata-only rows stay accessible by ID and queued prompts stay discoverable."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    manager = SessionManager(session_store=store, workspace_id="workspace")
    queued = manager.queue_input("Already accepted", priority=1)
    legacy = Session(id="legacy-empty", name="Draft", name_source="user", workspace_id="workspace")
    date = "2026-01-01T00:00:00+00:00"
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute(
            "INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (legacy.id, legacy.name, "user", date, date, 0, legacy.serialize(), 1),
        )

    assert [item.id for item in store.list()] == [queued.session_id]
    assert store.load(legacy.id) == legacy
    assert store.load(queued.session_id).pending_inputs == (queued,)


def test_store_migrates_and_names_existing_sessions(tmp_path):
    """Legacy metadata migration names readable sessions and isolates unreadable snapshots."""
    path = tmp_path / "sessions.db"
    session = Session(messages=[Message(role="user", content="Recover legacy sessions")])
    payload = session.serialize()
    activity = "2026-01-01T00:00:00+00:00"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            """CREATE TABLE sessions (
                    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                    message_count INTEGER NOT NULL, session TEXT NOT NULL
                )""",
        )
        connection.executemany(
            "INSERT INTO sessions VALUES (?, ?, ?, ?, ?)",
            [
                (session_id, activity, activity, 1, snapshot)
                for session_id, snapshot in (
                    ("legacy", payload),
                    ("invalid", "{"),
                    ("unsupported", '{"version":999}'),
                )
            ],
        )

    store = SQLiteSessionStore(path, workspace_id="workspace")

    listed = {info.id: info for info in store.list()}
    assert listed["legacy"].name == "Recover legacy sessions"
    assert listed["invalid"].name == listed["unsupported"].name == "Untitled session"
    assert listed["legacy"].updated_at == datetime(2026, 1, 1, tzinfo=UTC)
    for session_id, diagnostic in (
        ("invalid", "Invalid serialized session"),
        ("unsupported", "Unsupported session version 999"),
    ):
        with pytest.raises(InvalidSessionSnapshotError, match=diagnostic):
            store.load(session_id, migrate=False)
    restored = store.load("legacy")
    assert restored.name == "Recover legacy sessions"
    assert restored.revision == 2
    store.save(restored)
    with closing(sqlite3.connect(path)) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(sessions)").fetchall()}
        revision = connection.execute(
            "SELECT revision FROM sessions WHERE id = 'legacy'",
        ).fetchone()[0]
        unreadable = connection.execute(
            "SELECT name, name_source, session, revision FROM sessions "
            "WHERE id <> 'legacy' ORDER BY id",
        ).fetchall()
    assert "revision" in columns
    assert revision == 3
    assert unreadable == [(None, None, "{", 1), (None, None, '{"version":999}', 1)]


def test_store_upgrades_path_owned_snapshots_once_on_load(tmp_path):
    """Loading replaces legacy path ownership with this database's durable workspace ID."""
    path = tmp_path / "sessions.db"
    session = Session(messages=[Message(role="user", content="question")])
    payload = json.loads(session.serialize())
    payload["version"] = 9
    payload["workspace_root"] = "/old/location"
    payload.pop("workspace_id")
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            """CREATE TABLE sessions (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, name_source TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                message_count INTEGER NOT NULL, session TEXT NOT NULL
            )""",
        )
        connection.execute(
            "INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "legacy",
                "Legacy",
                "user",
                "2026-08-20T00:00:00+00:00",
                "2026-08-20T00:00:00+00:00",
                1,
                json.dumps(payload),
            ),
        )

    restored = SQLiteSessionStore(path, workspace_id="workspace").load("legacy")

    assert restored.workspace_id == "workspace"
    with closing(sqlite3.connect(path)) as connection:
        stored = json.loads(
            connection.execute("SELECT session FROM sessions WHERE id = 'legacy'").fetchone()[0],
        )
    assert stored["version"] == 21
    assert stored["workspace_id"] == "workspace"
    assert "workspace_root" not in stored
    assert restored.revision == 2


@pytest.mark.parametrize("legacy_version", [4, 11])
def test_store_migrates_legacy_references_atomically_on_load(tmp_path, legacy_version):
    """Storage externalizes inline snapshots before returning a canonical session."""
    path = tmp_path / "sessions.db"
    store = SQLiteSessionStore(path, workspace_id="workspace")
    session = Session(
        workspace_id="workspace",
        messages=[Message(role="user", content="review")],
    )
    store.save(session)
    payload = json.loads(session.serialize())
    payload["version"] = legacy_version
    payload["messages"][0]["data"]["context"] = [
        {
            "kind": "file",
            "path": "same.txt",
            "content": "same",
            "size_bytes": 4,
            "included_bytes": 4,
            "truncated": False,
            "handle": None,
            "next_cursor": None,
            "snapshot_content": None,
        },
        {
            "kind": "file",
            "path": "copy.txt",
            "content": "same",
            "size_bytes": 4,
            "included_bytes": 4,
            "truncated": False,
            "handle": None,
            "next_cursor": None,
            "snapshot_content": None,
        },
        {
            "kind": "file",
            "path": "large.txt",
            "content": "pre",
            "size_bytes": 7,
            "included_bytes": 3,
            "truncated": True,
            "handle": "legacy-random-handle",
            "next_cursor": "legacy-cursor",
            "snapshot_content": "preview",
        },
    ]
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "UPDATE sessions SET session = ? WHERE id = ?",
            (json.dumps(payload), session.id),
        )

    restored = store.load(session.id)
    revision = restored.revision
    references = restored.messages[0].context
    _, same_digest = content_identity(b"same")
    _, large_digest = content_identity(b"preview")

    assert revision == 2
    assert [reference.version for reference in references] == [
        same_digest,
        same_digest,
        large_digest,
    ]
    assert all(reference.handle for reference in references)
    assert references[0].handle != references[1].handle
    assert [reference.content for reference in references] == ["same", "same", "preview"]
    assert store.load_reference(same_digest) == b"same"
    assert store.load_reference(large_digest) == b"preview"
    assert store.load(session.id).revision == revision
    with closing(sqlite3.connect(path)) as connection:
        stored = json.loads(
            connection.execute(
                "SELECT session FROM sessions WHERE id = ?",
                (session.id,),
            ).fetchone()[0],
        )
        artifact_count = connection.execute("SELECT COUNT(*) FROM reference_artifacts").fetchone()[
            0
        ]
        link_count = connection.execute(
            "SELECT COUNT(*) FROM session_reference_artifacts",
        ).fetchone()[0]
    assert stored["version"] == 21
    assert "content" not in stored["messages"][0]["data"]["context"][0]
    assert artifact_count == link_count == 2


def test_store_rejects_incomplete_shipped_v11_snapshots_without_partial_migration(tmp_path):
    """An unavailable shipped snapshot leaves its session and artifact tables unchanged."""
    path = tmp_path / "sessions.db"
    store = SQLiteSessionStore(path, workspace_id="workspace")
    session = Session(
        workspace_id="workspace",
        messages=[Message(role="user", content="review")],
    )
    store.save(session)
    payload = json.loads(session.serialize())
    payload["version"] = 11
    payload["messages"][0]["data"]["context"] = [
        {
            "kind": "file",
            "path": "lost.txt",
            "content": "pre",
            "size_bytes": 7,
            "included_bytes": 3,
            "truncated": True,
            "handle": "legacy-handle",
            "next_cursor": "legacy-cursor",
            "snapshot_content": None,
        },
    ]
    serialized = json.dumps(payload)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("UPDATE sessions SET session = ? WHERE id = ?", (serialized, session.id))

    with pytest.raises(ValueError, match="Invalid serialized session"):
        store.load(session.id)

    with closing(sqlite3.connect(path)) as connection:
        stored, revision = connection.execute(
            "SELECT session, revision FROM sessions WHERE id = ?",
            (session.id,),
        ).fetchone()
        artifact_count = connection.execute("SELECT COUNT(*) FROM reference_artifacts").fetchone()[
            0
        ]
        link_count = connection.execute(
            "SELECT COUNT(*) FROM session_reference_artifacts",
        ).fetchone()[0]
    assert stored == serialized
    assert revision == 1
    assert artifact_count == link_count == 0


@pytest.mark.parametrize(
    "updates",
    [
        {"included_bytes": 8},
        {"truncated": True},
        {"next_cursor": "malformed"},
        {"handle": None},
        {"handle": None, "version": None},
        {"handle": None, "version": None, "next_cursor": "malformed"},
    ],
)
def test_store_rejects_invalid_current_reference_metadata_without_mutation(tmp_path, updates):
    """Current snapshots fail closed when an occurrence manifest is malformed."""
    path = tmp_path / "sessions.db"
    store = SQLiteSessionStore(path, workspace_id="workspace")
    handle, digest = content_identity(b"content")
    session = Session(
        workspace_id="workspace",
        messages=[
            Message(
                role="user",
                content="review",
                context=(
                    ContextReference(
                        kind="file",
                        path="source.txt",
                        content="content",
                        size_bytes=7,
                        included_bytes=7,
                        truncated=False,
                        handle=handle,
                        version=digest,
                    ),
                ),
            ),
        ],
    )
    store.save(session)
    payload = json.loads(session.serialize())
    payload["messages"][0]["data"]["context"][0].update(updates)
    serialized = json.dumps(payload)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("UPDATE sessions SET session = ? WHERE id = ?", (serialized, session.id))

    with pytest.raises(ValueError, match="Invalid serialized session"):
        store.load(session.id)

    with closing(sqlite3.connect(path)) as connection:
        assert (
            connection.execute(
                "SELECT session FROM sessions WHERE id = ?",
                (session.id,),
            ).fetchone()[0]
            == serialized
        )


def test_store_rejects_invalid_shipped_v11_reference_shapes(tmp_path):
    """Malformed shipped fields are rejected before any durable normalization occurs."""
    path = tmp_path / "sessions.db"
    store = SQLiteSessionStore(path, workspace_id="workspace")
    session = Session(workspace_id="workspace", messages=[Message(role="user", content="x")])
    store.save(session)
    base = json.loads(session.serialize())
    base["version"] = 11
    valid_reference = {
        "kind": "file",
        "path": "file.txt",
        "content": "text",
        "size_bytes": 4,
        "included_bytes": 4,
        "truncated": False,
        "handle": None,
        "next_cursor": None,
        "snapshot_content": None,
    }
    invalid_payloads = []
    for messages in (None, [1]):
        payload = json.loads(json.dumps(base))
        payload["messages"] = messages
        invalid_payloads.append(payload)
    for context in (None, [{}]):
        payload = json.loads(json.dumps(base))
        payload["messages"][0]["data"]["context"] = context
        invalid_payloads.append(payload)
    for key, value in (
        ("content", None),
        ("truncated", "false"),
        ("path", None),
        ("size_bytes", 5),
    ):
        payload = json.loads(json.dumps(base))
        reference = {**valid_reference, key: value}
        if key == "truncated":
            reference["snapshot_content"] = "text"
        payload["messages"][0]["data"]["context"] = [reference]
        invalid_payloads.append(payload)

    for payload in invalid_payloads:
        serialized = json.dumps(payload)
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute(
                "UPDATE sessions SET session = ? WHERE id = ?",
                (serialized, session.id),
            )
        with pytest.raises(ValueError):
            store.load(session.id)
        with closing(sqlite3.connect(path)) as connection:
            assert (
                connection.execute(
                    "SELECT session FROM sessions WHERE id = ?",
                    (session.id,),
                ).fetchone()[0]
                == serialized
            )


def test_store_rejects_foreign_shipped_v11_sessions(tmp_path):
    """Session upcasting preserves workspace isolation at the storage boundary."""
    path = tmp_path / "sessions.db"
    store = SQLiteSessionStore(path, workspace_id="workspace")
    session = Session(workspace_id="workspace", messages=[Message(role="user", content="x")])
    store.save(session)
    payload = json.loads(session.serialize())
    payload["version"] = 11
    payload["workspace_id"] = "another"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "UPDATE sessions SET session = ? WHERE id = ?",
            (json.dumps(payload), session.id),
        )
    with pytest.raises(SessionWorkspaceMismatchError, match="another"):
        store.load(session.id)


def test_store_rejects_a_concurrent_write_during_workspace_upgrade(tmp_path, monkeypatch):
    """Legacy adoption uses revision CAS and cannot overwrite a concurrent writer."""
    path = tmp_path / "sessions.db"
    store = SQLiteSessionStore(path, workspace_id="workspace")
    session = Session(messages=[Message(role="user", content="Saved prompt")])
    store.save(session)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "UPDATE sessions SET session = ? WHERE id = ?",
            (Session(id=session.id, messages=session.messages).serialize(), session.id),
        )

    connect = sqlite3.connect

    class RacingConnection(sqlite3.Connection):
        """Advance the durable revision immediately before legacy adoption CAS."""

        def execute(self, sql, parameters=()):
            """Inject one competing revision update at the migration boundary."""
            if "UPDATE sessions SET" in sql and "revision = :revision" in sql:
                with closing(connect(path)) as competing, competing:
                    competing.execute(
                        "UPDATE sessions SET revision = revision + 1 WHERE id = ?",
                        (session.id,),
                    )
            return super().execute(sql, parameters)

    def competing_connection(database):
        """Inject the competing writer only for the session store under test."""
        return connect(database, factory=RacingConnection)

    monkeypatch.setattr(
        "loop.session.store.sqlite.sqlite3",
        SimpleNamespace(**vars(sqlite3) | {"connect": competing_connection}),
    )

    with pytest.raises(SessionRevisionConflictError) as conflict:
        store.load(session.id)

    assert conflict.value.expected_revision == 1
    assert conflict.value.current_revision == 2


def test_store_upgrades_version_four_compactions_on_load(tmp_path):
    """Loading preserves legacy checkpoints while durably adopting workspace identity."""
    path = tmp_path / "sessions.db"
    session = Session(messages=[Message(role="user", content="question")])
    payload = json.loads(session.serialize())
    payload["version"] = 4
    payload.pop("events")
    payload["compactions"] = [
        {
            "id": "checkpoint",
            "boundary": 1,
            "created_at": "2026-08-20T00:00:00Z",
            "provider": "test",
            "model": "model",
            "context": [{"provider": "test", "data": {}}],
            "instructions": {
                "working_directory": "/project",
                "content": None,
                "digest": "digest",
                "active_skills": [],
            },
            "input_tokens_before": 10,
            "input_tokens_after": 5,
        },
    ]
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            """CREATE TABLE sessions (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, name_source TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                message_count INTEGER NOT NULL, session TEXT NOT NULL
            )""",
        )
        connection.execute(
            "INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "legacy",
                "Legacy",
                "user",
                "2026-08-20T00:00:00+00:00",
                "2026-08-20T00:00:00+00:00",
                1,
                json.dumps(payload),
            ),
        )

    restored = SQLiteSessionStore(path, workspace_id="workspace").load("legacy")

    assert [event.type for event in restored.events] == ["conversation_item", "compaction"]
    assert restored.workspace_id == "workspace"


def test_store_upgrades_version_eight_sessions_on_load(tmp_path):
    """Loading a pre-workspace-identity session remains compatible."""
    path = tmp_path / "sessions.db"
    session = Session(messages=[Message(role="user", content="question")])
    payload = json.loads(session.serialize())
    payload["version"] = 8
    payload.pop("workspace_id")

    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            """CREATE TABLE sessions (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, name_source TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                message_count INTEGER NOT NULL, session TEXT NOT NULL
            )""",
        )
        connection.execute(
            "INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                session.id,
                "Legacy",
                "user",
                "2026-08-20T00:00:00+00:00",
                "2026-08-20T00:00:00+00:00",
                1,
                json.dumps(payload),
            ),
        )

    restored = SQLiteSessionStore(path, workspace_id="workspace").load(session.id)

    assert restored.workspace_id == "workspace"


def test_store_preserves_version_eight_completion_events_on_load(tmp_path):
    """Loading a completed pre-workspace session does not trigger recovery."""
    path = tmp_path / "sessions.db"
    session = Session(messages=[Message(role="user", content="question")])
    session.events.append(
        RunCompletedEvent(
            id="run",
            created_at=datetime(2026, 8, 20, tzinfo=UTC),
            started_at=datetime(2026, 8, 20, tzinfo=UTC),
            stop_reason="completed",
            metrics=RunMetrics(
                active_duration_seconds=0,
                model_duration_seconds=0,
                tool_duration_seconds=0,
                message_count=1,
                item_count=1,
            ),
        ),
    )
    payload = json.loads(session.serialize())
    payload["version"] = 8
    payload.pop("workspace_id")

    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            """CREATE TABLE sessions (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, name_source TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                message_count INTEGER NOT NULL, session TEXT NOT NULL
            )""",
        )
        connection.execute(
            "INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                session.id,
                "Legacy",
                "user",
                "2026-08-20T00:00:00+00:00",
                "2026-08-20T00:00:00+00:00",
                1,
                json.dumps(payload),
            ),
        )

    restored = SQLiteSessionStore(path, workspace_id="workspace").load(session.id)

    assert restored.recovery_state() is None


@pytest.mark.parametrize(
    "payload",
    [
        "not-json",
        '{"version":9,"messages":[],"tokens":0,"model":null}',
        '{"version":1,"messages":[{"type":"unknown","data":{}}],"tokens":0,"model":null}',
        '{"version":1,"messages":[],"tokens":true,"model":null}',
        '{"version":1,"messages":[],"tokens":0,"model":42}',
        '{"version":1,"messages":null,"tokens":0,"model":null}',
        '{"version":4,"messages":[],"compactions":[1],"tokens":0,"model":null}',
    ],
)
def test_store_rejects_invalid_or_unsupported_persisted_data(tmp_path, payload):
    """Invalid snapshots stay discoverable and report errors when loaded."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    session_id = store.save(Session(messages=[Message(role="user", content="Saved prompt")]))
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute("UPDATE sessions SET message_count = 0, session = ?", (payload,))

    assert [item.id for item in store.list()] == [session_id]
    with pytest.raises(ValueError):
        store.load(session_id)


def test_store_rejects_an_empty_workspace_identifier(tmp_path):
    """Workspace-scoped storage requires a non-empty durable identity."""
    with pytest.raises(ValueError, match="must not be empty"):
        SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="")


def test_store_binds_unowned_sessions_and_rejects_other_workspaces(tmp_path):
    """Storage stamps new sessions and refuses snapshots owned by another workspace."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    session = Session()

    store.save(session)

    assert session.workspace_id == "workspace"
    with pytest.raises(SessionWorkspaceMismatchError, match="belongs to workspace"):
        store.save(Session(workspace_id="another"))


def test_store_rejects_loaded_sessions_from_another_workspace(tmp_path):
    """Loading detects a snapshot whose durable owner does not match its database."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    session = Session(messages=[Message(role="user", content="Saved prompt")])
    session_id = store.save(session)
    session.workspace_id = "another"
    payload = session.serialize()
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute("UPDATE sessions SET session = ? WHERE id = ?", (payload, session_id))

    with pytest.raises(SessionWorkspaceMismatchError, match="belongs to workspace"):
        store.load(session_id)


def test_working_storage_is_isolated_by_database_and_workspace(tmp_path):
    """Equal session IDs cannot share files through adjacent databases or different workspaces."""
    first = SQLiteSessionStore(tmp_path / "first.db", workspace_id="first")
    adjacent = SQLiteSessionStore(tmp_path / "second.db", workspace_id="first")
    other_workspace = SQLiteSessionStore(tmp_path / "first.db", workspace_id="second")
    reopened = SQLiteSessionStore(tmp_path / "first.db", workspace_id="first")

    assert first.temporary_root == reopened.temporary_root
    assert len({first.temporary_root, adjacent.temporary_root, other_workspace.temporary_root}) == 3


def test_working_storage_rejects_an_unsafe_namespace_parent(tmp_path):
    """Saved storage validates its private parent without repairing broader access."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    root = store.temporary_root
    root.parent.mkdir(mode=0o755)
    root.parent.chmod(0o755)
    with pytest.raises(ValueError, match="private real directory"):
        store.working_binding("session")
    assert root.parent.stat().st_mode & 0o777 == 0o755
    assert not root.exists()


def test_sqlite_working_bindings_persist_independently_of_snapshots(tmp_path):
    """Creation, retirement and replacement commit without changing conversation revisions."""
    path = tmp_path / "sessions.db"
    store = SQLiteSessionStore(path, workspace_id="workspace")
    assert store.working_binding("session") is None
    binding = WorkingDirectoryBinding("generation/files", 1, 2, volume_uuid="scratch-volume")
    store.bind_working_directory("session", binding)
    reopened = SQLiteSessionStore(path, workspace_id="workspace")
    assert reopened.working_binding("session") == binding
    assert reopened.working_binding("other") is None
    retired = replace(binding, retired=True)
    reopened.bind_working_directory("session", retired)
    assert store.working_binding("session") == retired
    assert store.list() == []


def test_working_bindings_are_scoped_to_database_workspace(tmp_path):
    """Equal logical identities in different workspace namespaces retain independent bindings."""
    first = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="first")
    second = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="second")
    binding = WorkingDirectoryBinding("first/files", 1, 2)
    first.bind_working_directory("same-id", binding)
    assert second.working_binding("same-id") is None
    second.bind_working_directory("same-id", WorkingDirectoryBinding("second/files", 1, 3))
    assert first.working_binding("same-id") == binding
    assert second.working_binding("same-id").inode == 3
    assert first.working_directory_bindings() == (("same-id", binding),)


def test_reviewed_working_directory_replacement_requires_exact_current_identity(tmp_path):
    """A rejected compare-and-swap cannot overwrite a binding or insert an absent one."""
    store = SQLiteSessionStore(tmp_path / "sessions.db", workspace_id="workspace")
    binding = WorkingDirectoryBinding("old/files", 1, 2)
    repaired = WorkingDirectoryBinding("new/files", 3, 4, volume_uuid="volume")
    original = replace(binding, device=3, volume_uuid="volume")
    store.bind_working_directory("session", binding)

    replaced = store.replace_working_directory("session", binding, repaired, source=original)
    replaced_again = store.replace_working_directory("session", binding, binding, source=original)
    inserted = store.replace_working_directory("absent", binding, repaired, source=original)

    assert replaced and not replaced_again and not inserted
    assert store.working_binding("session") == repaired
    assert store.working_binding("absent") is None
    assert store.working_directory_bindings(include_recovery_sources=True) == (
        ("session", repaired),
        ("session", replace(original, retired=True)),
    )


def test_working_directory_inventory_does_not_initialize_old_stores(tmp_path):
    """Maintenance can inventory pre-scratch stores without writing the current schema."""
    path = tmp_path / "sessions.db"
    store = SQLiteSessionStore(path, workspace_id="workspace")

    assert store.working_directory_bindings() == ()
    assert not path.exists()
    with closing(sqlite3.connect(path)), path.open("rb") as stream:
        before = stream.read()
    assert store.working_directory_bindings() == ()
    assert path.read_bytes() == before


def test_working_directory_reads_reject_malformed_volume_ids(tmp_path):
    """Both lookup and inventory refuse an undecodable volume identity."""
    path = tmp_path / "sessions.db"
    store = SQLiteSessionStore(path, workspace_id="workspace")
    store.bind_working_directory("session", WorkingDirectoryBinding("files", 1, 2))
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("UPDATE working_directories SET volume_uuid=?", (b"invalid",))

    with pytest.raises(sqlite3.DatabaseError, match="invalid scratch binding"):
        store.working_binding("session")
    with pytest.raises(sqlite3.DatabaseError, match="invalid scratch binding"):
        store.working_directory_bindings()


def test_working_directory_inventory_rejects_nontext_session_ids(tmp_path):
    """Maintenance cannot associate a scratch directory with an undecodable session identity."""
    path = tmp_path / "sessions.db"
    store = SQLiteSessionStore(path, workspace_id="workspace")
    store.bind_working_directory("session", WorkingDirectoryBinding("files", 1, 2))
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("UPDATE working_directories SET id=?", (b"session",))

    with pytest.raises(sqlite3.DatabaseError, match="invalid session identifier"):
        store.working_directory_bindings()


def test_working_binding_migration_preserves_restricted_legacy_generations(tmp_path):
    """Old database bindings stay restricted and fresh-data classification persists separately."""
    path = tmp_path / "sessions.db"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(
            "CREATE TABLE working_directories (workspace_id TEXT, id TEXT, generation TEXT, "
            "device INTEGER, inode INTEGER, retired INTEGER, PRIMARY KEY(workspace_id, id))",
        )
        connection.execute(
            "INSERT INTO working_directories VALUES ('workspace','old','files',1,2,0)",
        )
        connection.commit()
    store = SQLiteSessionStore(path, workspace_id="workspace")
    assert store.working_directory_bindings() == (("old", WorkingDirectoryBinding("files", 1, 2)),)
    assert store.working_binding("old") == WorkingDirectoryBinding("files", 1, 2)
    binding = WorkingDirectoryBinding("fresh/files", 3, 4, ordinary_names=True)
    store.bind_working_directory("fresh", binding)
    assert SQLiteSessionStore(path, workspace_id="workspace").working_binding("fresh") == binding
    assert not store.working_binding("old").ordinary_names
