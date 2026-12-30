"""Persist and export centralized permission audit records."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import time
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from .. import constants
from ..utils import is_sqlite_storage_path, sha256_digest


class SQLitePermissionAudit:
    """Store permission audit records for every workspace in one SQLite database.

    Args:
        path (Path | str): Central audit database path.
        busy_timeout_ms (int): Maximum milliseconds to wait for a database lock.
    """

    def __init__(
        self,
        path: Path | str,
        *,
        busy_timeout_ms: int = constants.DEFAULT_TELEMETRY_SQLITE_BUSY_TIMEOUT_MS,
    ) -> None:
        if busy_timeout_ms <= 0:
            raise ValueError("SQLite busy timeout must be positive.")
        self._path = Path(path).resolve()
        self._busy_timeout_ms = busy_timeout_ms
        self._initialize()

    @property
    def path(self) -> Path:
        """Return the audit database path.

        Returns:
            Path: Central audit database path.
        """
        return self._path

    def append(self, workspace_id: str, event_name: str, payload: dict[str, object]) -> None:
        """Append one minimized workspace-correlated audit record.

        Args:
            workspace_id (str): Stable workspace identifier.
            event_name (str): Audit event name.
            payload (dict[str, object]): Sanitized audit attributes.

        Raises:
            ValueError: If the workspace identifier or event name is empty.
        """
        self.append_batch(workspace_id, ((time.time_ns(), event_name, payload),))

    def append_batch(
        self,
        workspace_id: str,
        records: Iterable[tuple[int, str, dict[str, object]]],
    ) -> None:
        """Append minimized audit records in one transaction.

        Args:
            workspace_id (str): Stable workspace identifier.
            records (Iterable[tuple[int, str, dict[str, object]]]): Event timestamps in Unix
                nanoseconds, names, and sanitized attributes.

        Raises:
            ValueError: If the workspace identifier or any event name is empty.
        """
        if not workspace_id:
            raise ValueError("Audit workspace and event name must be non-empty.")
        pid = os.getpid()
        rows = []
        for timestamp_ns, event_name, payload in records:
            if not event_name:
                raise ValueError("Audit workspace and event name must be non-empty.")
            rows.append(
                (
                    str(uuid4()),
                    timestamp_ns,
                    workspace_id,
                    pid,
                    event_name,
                    json.dumps(payload, sort_keys=True, separators=(",", ":")),
                    1,
                ),
            )
        if rows:
            with closing(self._connect()) as connection, connection:  # pylint: disable=confusing-with-statement
                connection.executemany(
                    "INSERT INTO permission_audit_records("
                    "record_id, timestamp_ns, workspace_id, process_id, event_name, payload_json, "
                    "schema_version) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    rows,
                )

    @staticmethod
    def purge_workspace(path: Path, workspace_id: str) -> None:
        """Remove one workspace's audit records from an existing shared store.

        A database whose schema initialization has not finished has no audit records to remove.

        Args:
            path (Path): Existing application-owned audit database.
            workspace_id (str): Workspace whose records were explicitly selected for removal.

        Raises:
            sqlite3.Error: The existing database cannot be opened or updated.
        """
        with (
            closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)) as connection,
            connection,
        ):
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute("PRAGMA table_info(permission_audit_records)").fetchone():
                connection.execute(
                    "DELETE FROM permission_audit_records WHERE workspace_id = ?",
                    (workspace_id,),
                )

    def import_legacy_jsonl(self, source: Path | str, *, workspace_id: str) -> int:
        """Import a legacy JSONL audit stream into centralized storage.

        Args:
            source (Path | str): Legacy permission audit JSONL path.
            workspace_id (str): Workspace identity assigned to imported records.

        Returns:
            int: Number of newly imported audit records.

        Raises:
            ValueError: If the workspace is empty or a source line is malformed.
        """
        if not workspace_id:
            raise ValueError("Audit workspace must be non-empty.")
        legacy = Path(source).resolve()
        if not legacy.is_file():
            return 0
        imported = 0
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                with legacy.open(encoding="utf-8") as input_file:
                    for line_number, line in enumerate(input_file, 1):
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError as error:
                            raise ValueError(
                                f"Malformed legacy audit record at line {line_number}.",
                            ) from error
                        identity = record.get("record_id") or sha256_digest(line)
                        cursor = connection.execute(
                            "INSERT OR IGNORE INTO permission_audit_records VALUES (?,?,?,?,?,?,?)",
                            (
                                identity,
                                record.get("timestamp_ns", 0),
                                workspace_id,
                                record.get("process_id", 0),
                                record.get("event_name", "permission.legacy"),
                                json.dumps(
                                    record.get("payload", {}),
                                    sort_keys=True,
                                    separators=(",", ":"),
                                ),
                                record.get("schema_version", 1),
                            ),
                        )
                        imported += cursor.rowcount
                connection.commit()
            except BaseException:
                connection.rollback()
                raise
        return imported

    def export_jsonl(
        self,
        destination: Path | str,
        *,
        workspace_id: str | None = None,
        session_id: str | None = None,
        start_ns: int | None = None,
        end_ns: int | None = None,
        decision: str | None = None,
        event_name: str | None = None,
        force: bool = False,
    ) -> Path:
        """Export a stable, ordered JSONL audit snapshot.

        Args:
            destination (Path | str): New export file path.
            workspace_id (str | None): Optional workspace filter.
            session_id (str | None): Optional session identifier stored in the payload.
            start_ns (int | None): Inclusive lower timestamp bound.
            end_ns (int | None): Inclusive upper timestamp bound.
            decision (str | None): Optional decision value stored in the payload.
            event_name (str | None): Optional exact event-name filter.
            force (bool): Whether an existing destination may be replaced.

        Returns:
            Path: Created export file path.

        Raises:
            FileExistsError: If the destination already exists.
            ValueError: If the destination is part of the audit database.
        """
        target = Path(destination)
        target = target.parent.resolve() / target.name
        if is_sqlite_storage_path(target, self.path):
            raise ValueError("Audit export destination must not be part of the audit database.")
        if target.is_dir(follow_symlinks=False):
            raise ValueError("Audit export destination must be a file.")
        if target.exists(follow_symlinks=False) and not force:
            raise FileExistsError(f"Audit export already exists: {target}")
        query = (
            "SELECT record_id, timestamp_ns, workspace_id, process_id, event_name, payload_json, "
            "schema_version FROM permission_audit_records"
        )
        clauses = []
        parameters = []
        for clause, value in (
            ("workspace_id = ?", workspace_id),
            ("timestamp_ns >= ?", start_ns),
            ("timestamp_ns <= ?", end_ns),
            ("event_name = ?", event_name),
        ):
            if value is not None:
                clauses.append(clause)
                parameters.append(value)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY timestamp_ns, record_id"
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as directory:
            staged = Path(directory) / "audit.jsonl"
            staged.touch(mode=constants.PRIVATE_FILE_MODE, exist_ok=False)
            with (
                closing(self._connect()) as connection,
                staged.open("w", encoding="utf-8") as output,
            ):
                for row in connection.execute(query, parameters):
                    payload = json.loads(row[5])
                    if session_id is not None and payload.get("session_id") != session_id:
                        continue
                    if decision is not None and payload.get("decision") != decision:
                        continue
                    record = {
                        "record_id": row[0],
                        "timestamp_ns": row[1],
                        "workspace_id": row[2],
                        "process_id": row[3],
                        "event_name": row[4],
                        "payload": payload,
                        "schema_version": row[6],
                    }
                    output.write(json.dumps(record, sort_keys=True) + "\n")
                output.flush()
                os.fsync(output.fileno())
            if force:
                os.replace(staged, target)
            else:
                os.link(staged, target)
        return target

    def _connect(self) -> sqlite3.Connection:
        """Open a configured audit connection."""
        connection = sqlite3.connect(self.path)
        connection.execute(f"PRAGMA busy_timeout={self._busy_timeout_ms}")
        return connection

    def _initialize(self) -> None:
        """Create the private audit database and schema when absent."""
        self.path.parent.mkdir(mode=constants.PRIVATE_DIRECTORY_MODE, parents=True, exist_ok=True)
        self.path.parent.chmod(constants.PRIVATE_DIRECTORY_MODE)
        with closing(self._connect()) as connection:  # noqa: SIM117
            with connection:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS permission_audit_records (
                        record_id TEXT PRIMARY KEY,
                        timestamp_ns INTEGER NOT NULL,
                        workspace_id TEXT NOT NULL,
                        process_id INTEGER NOT NULL,
                        event_name TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        schema_version INTEGER NOT NULL
                    )
                    """,
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS permission_audit_workspace_time "
                    "ON permission_audit_records(workspace_id, timestamp_ns)",
                )
        self.path.chmod(constants.PRIVATE_FILE_MODE)
