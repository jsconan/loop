"""Persist session snapshots in a local SQLite database."""

import sqlite3
from collections.abc import Callable
from contextlib import closing, suppress
from datetime import datetime
from pathlib import Path

from ...models import Message
from ...utils import (
    as_utc,
    content_digest,
    ensure_private_directory,
    sha256_digest,
    utc_now,
    validate_content_handle,
)
from ..models import (
    SESSION_NAME_SOURCE_INITIAL,
    InvalidSessionSnapshotError,
    SessionInfo,
    SessionNotFoundError,
    SessionRevisionConflictError,
    SessionWorkspaceMismatchError,
)
from ..naming import initial_session_name
from ..session import Session
from .adapter import WorkingDirectoryBinding


def _working_directory_binding(row: tuple[object, ...]) -> WorkingDirectoryBinding:
    """Decode scratch ownership fields without coercing malformed SQLite values."""
    generation, device, inode, retired, ordinary_names, volume_uuid = row
    if (
        not isinstance(generation, str)
        or not isinstance(device, int)
        or not isinstance(inode, int)
        or retired not in (0, 1)
        or ordinary_names not in (0, 1)
        or (volume_uuid is not None and not isinstance(volume_uuid, str))
    ):
        raise sqlite3.DatabaseError("Session storage contains an invalid scratch binding.")
    return WorkingDirectoryBinding(
        generation,
        device,
        inode,
        bool(retired),
        bool(ordinary_names),
        volume_uuid,
    )


class SQLiteSessionStore:
    """Store complete session snapshots in SQLite.

    Args:
        path (Path | str): SQLite database path. Its parent is created on the first save.
        workspace_id (str): Durable identity of the workspace owning the database.
        scratch_roots (tuple[Path, ...]): Trusted private namespaces in preference order.
            An empty tuple uses the database's own namespace.

    Raises:
        ValueError: If the workspace identifier is empty.
    """

    _path: Path
    _scratch_roots: tuple[Path, ...]
    _workspace_id: str

    def __init__(
        self,
        path: Path | str,
        *,
        workspace_id: str,
        scratch_roots: tuple[Path, ...] = (),
    ) -> None:
        self._path = Path(path).resolve()
        if not workspace_id:
            raise ValueError("Workspace identifier must not be empty.")
        self._workspace_id = workspace_id
        self._scratch_roots = scratch_roots

    @property
    def temporary_root(self) -> Path:
        """Return the durable namespace for ownership locks and legacy working storage.

        Returns:
            Path: Database- and workspace-specific root preserved across store instances and
                process restarts. Existing directories outside this namespace remain untouched.
        """
        identity = (self._path.name + "\x00" + self._workspace_id).encode(
            "utf-8",
            errors="surrogatepass",
        )
        return self._path.parent / "scratch" / sha256_digest(identity)

    @property
    def scratch_roots(self) -> tuple[Path, ...]:
        """Return the trusted namespaces in preference order for new working generations.

        Returns:
            tuple[Path, ...]: Private namespaces or an empty tuple for database-adjacent storage.
        """
        return self._scratch_roots

    def working_binding(self, session_id: str) -> WorkingDirectoryBinding | None:
        """Validate the existing namespace and read identity without changing the conversation.

        Args:
            session_id (str): Opaque session identifier.

        Returns:
            WorkingDirectoryBinding | None: Current binding or retirement tombstone, if present.

        Raises:
            ValueError: The existing namespace parent is not a private real directory.
            OSError: The namespace parent cannot be inspected.
            sqlite3.DatabaseError: The stored scratch binding cannot be decoded.
        """
        parent = self.temporary_root.parent
        if parent.exists() or parent.is_symlink():
            ensure_private_directory(parent, create=False)
        if not self._path.exists():
            return None
        with closing(sqlite3.connect(self._path)) as connection:
            self._create_schema(connection)
            row = connection.execute(
                "SELECT generation, device, inode, retired, ordinary_names, volume_uuid "
                "FROM working_directories "
                "WHERE workspace_id = ? AND id = ?",
                (self._workspace_id, session_id),
            ).fetchone()
        return _working_directory_binding(row) if row is not None else None

    def working_directory_bindings(
        self,
        *,
        include_recovery_sources: bool = False,
    ) -> tuple[tuple[str, WorkingDirectoryBinding], ...]:
        """Read stored scratch identities without creating or migrating a session database.

        Args:
            include_recovery_sources (bool): Include reviewed originals retained for cleanup.

        Returns:
            tuple[tuple[str, WorkingDirectoryBinding], ...]: Session IDs and bindings for this
                workspace, including retained retired bindings. Databases predating durable
                bindings return an empty tuple.

        Raises:
            sqlite3.DatabaseError: A stored scratch binding or its session identifier is invalid.
        """
        if not self.path.exists():
            return ()
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as connection:
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(working_directories)")
            }
            if not columns:
                return ()
            ordinary_names = "ordinary_names" if "ordinary_names" in columns else "0"
            volume_uuid = "volume_uuid" if "volume_uuid" in columns else "NULL"
            query = (
                f"SELECT id, generation, device, inode, retired, {ordinary_names}, {volume_uuid} "
                "FROM working_directories WHERE workspace_id = ?"
            )
            parameters = (self._workspace_id,)
            if (
                include_recovery_sources
                and connection.execute(
                    "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='recovery_sources'",
                ).fetchone()
            ):
                query += (
                    " UNION ALL SELECT id, generation, device, inode, 1, 0, volume_uuid "
                    "FROM recovery_sources WHERE workspace_id = ?"
                )
                parameters *= 2
            bindings = []
            for row in connection.execute(query, parameters):
                session_id = row[0]
                if not isinstance(session_id, str):
                    raise sqlite3.DatabaseError(
                        "Scratch storage has an invalid session identifier.",
                    )
                bindings.append((session_id, _working_directory_binding(row[1:])))
            return tuple(bindings)

    def replace_working_directory(
        self,
        session_id: str,
        expected: WorkingDirectoryBinding,
        binding: WorkingDirectoryBinding,
        *,
        source: WorkingDirectoryBinding,
    ) -> bool:
        """Commit a replacement only while the reviewed binding is still current.

        Args:
            session_id (str): Opaque session identifier.
            expected (WorkingDirectoryBinding): Binding selected before the repair.
            binding (WorkingDirectoryBinding): Independently verified replacement.
            source (WorkingDirectoryBinding): Current identity of the owner-reviewed original.
                Retained for scoped cleanup and never used to open a session.

        Returns:
            bool: Whether this workspace's matching binding was replaced.

        Raises:
            OSError: The existing database namespace cannot be inspected.
            ValueError: The database namespace is unsafe.
            sqlite3.Error: The existing database cannot be opened, migrated or written.
        """
        ensure_private_directory(self._path.parent, create=False)
        with (
            closing(sqlite3.connect(self._path.as_uri() + "?mode=rw", uri=True)) as connection,
            connection,
        ):
            self._enforce_private_modes()
            self._create_schema(connection)
            cursor = connection.execute(
                "UPDATE working_directories SET generation=?, device=?, inode=?, retired=?, "
                "ordinary_names=?, volume_uuid=? WHERE workspace_id=? AND id=? "
                "AND generation=? AND device=? AND inode=? AND retired=? AND ordinary_names=? "
                "AND volume_uuid IS ?",
                (
                    binding.generation,
                    binding.device,
                    binding.inode,
                    binding.retired,
                    binding.ordinary_names,
                    binding.volume_uuid,
                    self._workspace_id,
                    session_id,
                    expected.generation,
                    expected.device,
                    expected.inode,
                    expected.retired,
                    expected.ordinary_names,
                    expected.volume_uuid,
                ),
            )
            if cursor.rowcount != 1:
                return False
            connection.execute(
                "CREATE TABLE IF NOT EXISTS recovery_sources ("
                "workspace_id TEXT NOT NULL, id TEXT NOT NULL, generation TEXT NOT NULL, "
                "device INTEGER NOT NULL, inode INTEGER NOT NULL, volume_uuid TEXT NOT NULL, "
                "PRIMARY KEY (workspace_id, generation))",
            )
            connection.execute(
                "INSERT INTO recovery_sources VALUES (?, ?, ?, ?, ?, ?)",
                (
                    self._workspace_id,
                    session_id,
                    source.generation,
                    source.device,
                    source.inode,
                    source.volume_uuid,
                ),
            )
            return True

    def bind_working_directory(self, session_id: str, binding: WorkingDirectoryBinding) -> None:
        """Commit a validated generation before filesystem tools can use it.

        Args:
            session_id (str): Opaque session identifier.
            binding (WorkingDirectoryBinding): Validated generation or retirement tombstone.
        """
        ensure_private_directory(self._path.parent, create=False)
        with closing(sqlite3.connect(self._path)) as connection:
            self._enforce_private_modes()
            with connection:
                self._create_schema(connection)
                connection.execute(
                    "INSERT INTO working_directories "
                    "(workspace_id, id, generation, device, inode, retired, ordinary_names, "
                    "volume_uuid) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(workspace_id, id) DO UPDATE SET "
                    "generation=excluded.generation, device=excluded.device, "
                    "inode=excluded.inode, retired=excluded.retired, "
                    "ordinary_names=excluded.ordinary_names, volume_uuid=excluded.volume_uuid",
                    (
                        self._workspace_id,
                        session_id,
                        binding.generation,
                        binding.device,
                        binding.inode,
                        binding.retired,
                        binding.ordinary_names,
                        binding.volume_uuid,
                    ),
                )

    def import_legacy(self, source: Path | str) -> bool:
        """Import a legacy database when this store does not yet exist.

        Args:
            source (Path | str): Legacy session database copied through SQLite backup.

        Returns:
            bool: Whether the legacy database was imported.
        """
        legacy = Path(source).resolve()
        if not legacy.is_file() or self.path.exists():
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.parent.chmod(0o700)
        temporary = self.path.with_name(f".{self.path.name}.migration.tmp")
        try:
            with (
                closing(sqlite3.connect(legacy)) as source_connection,
                closing(sqlite3.connect(temporary)) as destination_connection,
            ):
                source_connection.backup(destination_connection)
            temporary.chmod(0o600)
            temporary.replace(self.path)
            self._enforce_private_modes()
        finally:
            temporary.unlink(missing_ok=True)
        return True

    @property
    def path(self) -> Path:
        """Return the configured database path.

        Returns:
            Path: SQLite database path.
        """
        return self._path

    def save(
        self,
        session: Session,
        *,
        validate: Callable[[], None] | None = None,
        preserve_updated_at: bool = False,
    ) -> str:
        """Persist a session snapshot atomically.

        Fresh sessions without history stay in memory. Unchanged snapshots retain their date.

        Args:
            session (Session): Session to persist.
            validate (Callable[[], None] | None): Guard invoked before completing the save,
                inside the transaction when writing. An exception aborts the operation.
            preserve_updated_at (bool): Keep the previously recorded update time for bookkeeping.

        Returns:
            str: The session's stable identifier.

        Raises:
            SessionRevisionConflictError: If the snapshot is based on a stale revision.
            SessionWorkspaceMismatchError: If the session belongs to another workspace.
            ValueError: If an artifact is invalid or the session references missing content.
        """
        if session.workspace_id is None:
            session.workspace_id = self._workspace_id
        self._validate_workspace(session)
        if session.revision == 0 and not session.has_history:
            if validate is not None:
                validate()
            return session.id
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.parent.chmod(0o700)
        if session.name is None:
            session.name = initial_session_name()
            session.name_source = SESSION_NAME_SOURCE_INITIAL

        now = utc_now()
        snapshot = session.persistence_snapshot()
        new_revision = session.revision + 1
        with closing(sqlite3.connect(self._path)) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            self._enforce_private_modes()
            with connection:
                self._create_schema(connection)
                for artifact in snapshot.reference_artifacts:
                    self._store_reference(
                        connection,
                        artifact.content,
                        handle=artifact.handle,
                        digest=artifact.digest,
                    )
                if session.revision == 0:
                    with closing(
                        connection.execute(
                            """
                            INSERT INTO sessions
                                (id, name, name_source, created_at, updated_at,
                                 message_count, session, revision)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(id) DO NOTHING
                            """,
                            (
                                session.id,
                                session.name,
                                session.name_source or SESSION_NAME_SOURCE_INITIAL,
                                as_utc(session.created_at or now).isoformat(),
                                now.isoformat(),
                                len(session.messages),
                                snapshot.payload,
                                new_revision,
                            ),
                        ),
                    ) as cursor:
                        inserted = cursor.rowcount
                    if inserted != 1:
                        current_revision = self._current_revision(connection, session.id)
                        raise SessionRevisionConflictError(
                            session.id,
                            session.revision,
                            current_revision if current_revision is not None else 0,
                        )
                else:
                    with closing(
                        connection.execute(
                            """
                            UPDATE sessions SET
                                name = :name, name_source = :name_source,
                                updated_at = CASE
                                    WHEN NOT :preserve_updated_at AND session <> :payload THEN :now
                                    ELSE updated_at
                                END,
                                message_count = :message_count, session = :payload,
                                revision = :new_revision
                            WHERE id = :id AND revision = :revision
                            """,
                            {
                                "name": session.name,
                                "name_source": session.name_source or SESSION_NAME_SOURCE_INITIAL,
                                "preserve_updated_at": preserve_updated_at,
                                "now": now.isoformat(),
                                "message_count": len(session.messages),
                                "payload": snapshot.payload,
                                "new_revision": new_revision,
                                "id": session.id,
                                "revision": session.revision,
                            },
                        ),
                    ) as cursor:
                        updated = cursor.rowcount
                    if updated != 1:
                        current_revision = self._current_revision(connection, session.id)
                        raise SessionRevisionConflictError(
                            session.id,
                            session.revision,
                            current_revision if current_revision is not None else 0,
                        )
                references = set()
                for message in session.messages:
                    if not isinstance(message, Message):
                        continue
                    for reference in message.context:
                        references.add((reference.version, reference.handle, reference.size_bytes))
                digests = {version for version, _, _ in references}
                for digest, handle, size_bytes in references:
                    stored = connection.execute(
                        "SELECT handle, size_bytes, content FROM reference_artifacts "
                        "WHERE digest = ?",
                        (digest,),
                    ).fetchone()
                    if stored is None:
                        raise ValueError("Session references an unavailable artifact.")
                    _, stored_size, stored_content = stored
                    if stored_size != size_bytes or content_digest(stored_content) != digest:
                        raise ValueError("Reference artifact failed integrity validation.")
                connection.execute(
                    "DELETE FROM session_reference_artifacts WHERE session_id = ?",
                    (session.id,),
                )
                connection.executemany(
                    """
                    INSERT INTO session_reference_artifacts (session_id, digest)
                    VALUES (?, ?)
                    """,
                    ((session.id, digest) for digest in digests),
                )
                with closing(
                    connection.execute(
                        "SELECT created_at, updated_at FROM sessions WHERE id = ?",
                        (session.id,),
                    ),
                ) as cursor:
                    created_at, updated_at = (
                        as_utc(datetime.fromisoformat(value)) for value in cursor.fetchone()
                    )
                if validate is not None:
                    validate()
        self._enforce_private_modes()
        session.revision = new_revision
        session.created_at = created_at
        session.updated_at = updated_at
        return session.id

    def load_reference(self, digest: str) -> bytes | None:
        """Load immutable referenced content when available.

        Args:
            digest (str): Algorithm-qualified full content digest.

        Returns:
            bytes | None: Complete immutable content, or ``None``.
        """
        if not self._path.is_file():
            return None
        self._enforce_private_modes()
        with closing(sqlite3.connect(self._path)) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            self._create_schema(connection)
            row = connection.execute(
                "SELECT content FROM reference_artifacts WHERE digest = ?",
                (digest,),
            ).fetchone()
        return bytes(row[0]) if row is not None else None

    def store_reference(self, content: bytes, *, handle: str, digest: str) -> None:
        """Persist one verified immutable reference without changing a session snapshot.

        Args:
            content (bytes): Complete immutable reference content.
            handle (str): Opaque content-read capability associated with the reference.
            digest (str): Algorithm-qualified digest of ``content``.

        Raises:
            ValueError: If the supplied identity does not match the content or conflicts with an
                existing artifact.
        """
        try:
            validate_content_handle(handle)
        except ValueError as error:
            raise ValueError("Reference artifact failed integrity validation.") from error
        if content_digest(content) != digest:
            raise ValueError("Reference artifact failed integrity validation.")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.parent.chmod(0o700)
        with closing(sqlite3.connect(self._path)) as connection, connection:
            connection.execute("PRAGMA foreign_keys = ON")
            self._create_schema(connection)
            self._store_reference(connection, content, handle=handle, digest=digest)
        self._enforce_private_modes()

    def collect_unreferenced(self) -> int:
        """Delete artifacts not owned by any persisted session.

        Returns:
            int: Number of artifacts deleted.
        """
        if not self._path.is_file():
            return 0
        with closing(sqlite3.connect(self._path)) as connection, connection:
            connection.execute("PRAGMA foreign_keys = ON")
            self._create_schema(connection)
            cursor = connection.execute(
                """
                DELETE FROM reference_artifacts
                WHERE NOT EXISTS (
                    SELECT 1 FROM session_reference_artifacts
                    WHERE session_reference_artifacts.digest = reference_artifacts.digest
                )
                """,
            )
            deleted = cursor.rowcount
        self._enforce_private_modes()
        return deleted

    @staticmethod
    def _store_reference(
        connection: sqlite3.Connection,
        content: bytes,
        *,
        handle: str,
        digest: str,
    ) -> None:
        """Insert one artifact and verify any pre-existing durable identity."""
        try:
            connection.execute(
                """
                INSERT INTO reference_artifacts (digest, handle, size_bytes, content)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(digest) DO NOTHING
                """,
                (digest, handle, len(content), content),
            )
        except sqlite3.IntegrityError as error:
            raise ValueError("Reference artifact failed integrity validation.") from error
        stored = connection.execute(
            "SELECT handle, size_bytes, content FROM reference_artifacts WHERE digest = ?",
            (digest,),
        ).fetchone()
        if stored is None or stored[1:] != (len(content), content):
            raise ValueError("Reference artifact failed integrity validation.")

    def load(self, session_id: str, *, migrate: bool = True) -> Session:
        """Load a persisted session snapshot.

        Args:
            session_id (str): Identifier of the session to load.
            migrate (bool): Persist required storage updates for legacy snapshots. Defaults to
                true. A false value leaves the persisted snapshot unchanged.

        Returns:
            Session: Reconstructed session state.

        Raises:
            SessionNotFoundError: If the database or requested session does not exist.
            SessionWorkspaceMismatchError: If the session belongs to another workspace.
            UnsupportedConversationItemError: If a serialized conversation item type is not
                supported.
            ValueError: If the persisted session has an unsupported or invalid format.
        """
        if not self._path.is_file():
            raise SessionNotFoundError(f"Session '{session_id}' was not found.")

        self._enforce_private_modes()
        with closing(sqlite3.connect(self._path)) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            self._create_schema(connection)
            with closing(
                connection.execute(
                    "SELECT name, name_source, session, revision, created_at, updated_at "
                    "FROM sessions WHERE id = ?",
                    (session_id,),
                ),
            ) as cursor:
                row = cursor.fetchone()
            if row is None:
                raise SessionNotFoundError(f"Session '{session_id}' was not found.")
            needs_migration = migrate and Session.requires_migration(row[2])
            session = Session.deserialize(row[2])
            session.id = session_id
            session.name = row[0]
            session.name_source = row[1]
            session.revision = row[3]
            try:
                session.created_at = as_utc(datetime.fromisoformat(row[4]))
                session.updated_at = as_utc(datetime.fromisoformat(row[5]))
            except (TypeError, ValueError, OverflowError) as error:
                raise InvalidSessionSnapshotError("Invalid saved session timestamp.") from error
        needs_workspace = session.workspace_id is None
        if needs_workspace:
            session.workspace_id = self._workspace_id
        self._validate_workspace(session)
        if migrate and (needs_migration or needs_workspace):
            self.save(session, preserve_updated_at=True)
        return session

    def _validate_workspace(self, session: Session) -> None:
        """Reject a session not owned by this workspace's storage."""
        if session.workspace_id != self._workspace_id:
            raise SessionWorkspaceMismatchError(
                f"Session '{session.id}' belongs to workspace '{session.workspace_id}', "
                f"not '{self._workspace_id}'.",
            )

    def list(self) -> list[SessionInfo]:
        """List persisted session history from most to least recently updated.

        Omit legacy rows with only session metadata and rows without a valid activity date.
        Unreadable snapshots remain discoverable for an explicit loading diagnostic.

        Returns:
            list[SessionInfo]: Lightweight persisted-session descriptions.
        """
        if not self._path.is_file():
            return []
        self._enforce_private_modes()
        with closing(sqlite3.connect(self._path)) as connection:
            self._create_schema(connection)
            with closing(
                connection.execute(
                    """
                    SELECT id, name, updated_at, message_count,
                           CASE WHEN message_count = 0 THEN session END
                    FROM sessions
                    ORDER BY updated_at DESC, id DESC
                    """,
                ),
            ) as cursor:
                rows = cursor.fetchall()
        sessions = []
        for session_id, name, updated_at, message_count, payload in rows:
            try:
                activity = datetime.fromisoformat(updated_at)
            except TypeError, ValueError:
                continue
            if payload is not None:
                # Keep invalid snapshots discoverable so loading can report the error.
                with suppress(ValueError):
                    if not Session.deserialize(payload).has_history:
                        continue
            sessions.append(
                SessionInfo(
                    session_id,
                    name or initial_session_name(),
                    activity,
                    message_count,
                ),
            )
        return sessions

    def _enforce_private_modes(self) -> None:
        """Repair the database directory and every SQLite sidecar to owner-only access."""
        self._path.parent.chmod(0o700)
        for path in (
            self._path,
            self._path.with_name(f"{self._path.name}-wal"),
            self._path.with_name(f"{self._path.name}-shm"),
            self._path.with_name(f"{self._path.name}-journal"),
        ):
            if path.exists():
                path.chmod(0o600)

    @staticmethod
    def _create_schema(connection: sqlite3.Connection) -> None:
        """Create session tables and migrate retained bindings conservatively."""
        with closing(connection.execute("BEGIN IMMEDIATE")):
            pass
        with closing(
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS working_directories (
                    workspace_id TEXT NOT NULL,
                    id TEXT NOT NULL,
                    generation TEXT NOT NULL,
                    device INTEGER NOT NULL,
                    inode INTEGER NOT NULL,
                    retired INTEGER NOT NULL CHECK (retired IN (0, 1)),
                    ordinary_names INTEGER NOT NULL DEFAULT 0 CHECK (ordinary_names IN (0, 1)),
                    volume_uuid TEXT,
                    PRIMARY KEY (workspace_id, id)
                )
                """,
            ),
        ):
            pass
        with closing(
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    name_source TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    message_count INTEGER NOT NULL,
                    session TEXT NOT NULL,
                    revision INTEGER NOT NULL
                )
                """,
            ),
        ):
            pass
        with closing(
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS reference_artifacts (
                    digest TEXT PRIMARY KEY,
                    handle TEXT NOT NULL UNIQUE,
                    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
                    content BLOB NOT NULL
                )
                """,
            ),
        ):
            pass
        with closing(
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS session_reference_artifacts (
                    session_id TEXT NOT NULL,
                    digest TEXT NOT NULL,
                    PRIMARY KEY (session_id, digest),
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE,
                    FOREIGN KEY (digest) REFERENCES reference_artifacts(digest) ON DELETE RESTRICT
                )
                """,
            ),
        ):
            pass
        connection.execute(
            "CREATE INDEX IF NOT EXISTS session_reference_artifacts_digest_idx "
            "ON session_reference_artifacts(digest)",
        )
        with closing(connection.execute("PRAGMA table_info(sessions)")) as cursor:
            columns = {row[1] for row in cursor.fetchall()}
        with closing(connection.execute("PRAGMA table_info(working_directories)")) as cursor:
            working_columns = {row[1] for row in cursor.fetchall()}
        if "ordinary_names" not in working_columns:
            connection.execute(
                "ALTER TABLE working_directories ADD COLUMN ordinary_names "
                "INTEGER NOT NULL DEFAULT 0 CHECK (ordinary_names IN (0, 1))",
            )
        if "volume_uuid" not in working_columns:
            connection.execute("ALTER TABLE working_directories ADD COLUMN volume_uuid TEXT")
        if "name" not in columns:
            with closing(connection.execute("ALTER TABLE sessions ADD COLUMN name TEXT")):
                pass
        if "name_source" not in columns:
            with closing(connection.execute("ALTER TABLE sessions ADD COLUMN name_source TEXT")):
                pass
        if "revision" not in columns:
            with closing(
                connection.execute(
                    "ALTER TABLE sessions ADD COLUMN revision INTEGER NOT NULL DEFAULT 1",
                ),
            ):
                pass
        with closing(
            connection.execute(
                "SELECT id, session FROM sessions WHERE name IS NULL OR name_source IS NULL",
            ),
        ) as cursor:
            rows = cursor.fetchall()
        for session_id, payload in rows:
            try:
                session = Session.deserialize(payload)
            except InvalidSessionSnapshotError:
                # An unreadable snapshot cannot supply display metadata for its row.
                continue
            first_message = next(
                (
                    message.content
                    for message in session.messages
                    if isinstance(message, Message) and message.role == "user"
                ),
                "",
            )
            name = session.name or initial_session_name(first_message)
            with closing(
                connection.execute(
                    "UPDATE sessions SET name = ?, name_source = ? WHERE id = ?",
                    (name, session.name_source or SESSION_NAME_SOURCE_INITIAL, session_id),
                ),
            ):
                pass
        with closing(
            connection.execute(
                "CREATE INDEX IF NOT EXISTS sessions_name_idx ON sessions(name COLLATE NOCASE)",
            ),
        ):
            pass
        connection.commit()

    @staticmethod
    def _current_revision(connection: sqlite3.Connection, session_id: str) -> int | None:
        """Return the current persisted revision without opening another connection."""
        with closing(
            connection.execute("SELECT revision FROM sessions WHERE id = ?", (session_id,)),
        ) as cursor:
            row = cursor.fetchone()
        return row[0] if row is not None else None
