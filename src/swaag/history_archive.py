from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager

import json
import os
import shutil
import sqlite3
import stat
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

from swaag.sqlite_schema import apply_sqlite_migrations, managed_sqlite_connection
from swaag.types import HistoryEvent
from swaag.events import HISTORY_DELETION_GAP, verify_event_integrity
from swaag.history_quarantine import DeletionCandidateGuard
from swaag.utils import validate_storage_identifier


_ARCHIVE_CATALOG_MIGRATIONS = (
    (
        """
        CREATE TABLE IF NOT EXISTS archived_sessions (
            session_id TEXT PRIMARY KEY,
            session_name TEXT NOT NULL,
            shard_path TEXT NOT NULL,
            event_count INTEGER NOT NULL,
            archived_at TEXT NOT NULL
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS archived_sessions_name
        ON archived_sessions(session_name)
        """,
    ),
)


# Preserve the exact existing v1 schema, including the SQL stored by SQLite.
_ARCHIVE_FTS_DDL = (
    "CREATE VIRTUAL TABLE events_fts USING fts5(sequence UNINDEXED, event_type, content, tokenize='unicode61')"
)
_ARCHIVE_SHARD_SCHEMA = f"""
                CREATE TABLE events (
                    session_id TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    event_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    prev_hash TEXT,
                    event_hash TEXT NOT NULL,
                    PRIMARY KEY(session_id, sequence)
                );
                {_ARCHIVE_FTS_DDL};
                """


@dataclass(slots=True, frozen=True)
class ArchiveEntry:
    session_id: str
    session_name: str
    shard_path: str
    event_count: int
    archived_at: str


class ArchiveStorageError(RuntimeError):
    """An archive locator or filesystem observation is not authoritative."""


def _direct_directory(path: Path) -> None:
    try:
        mode = path.lstat().st_mode
    except OSError:
        raise ArchiveStorageError("Archive directory is unverified") from None
    if not stat.S_ISDIR(mode):
        raise ArchiveStorageError("Archive directory is not a direct directory")


def _direct_file(path: Path, *, allow_missing: bool = False) -> None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        if allow_missing:
            return
        raise ArchiveStorageError("Archive file is absent") from None
    except OSError:
        raise ArchiveStorageError("Archive file is unverified") from None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ArchiveStorageError("Archive file must be a direct single-link regular file")


def _event_from_row(row) -> HistoryEvent:
    return HistoryEvent(
        id=str(row["event_id"]), sequence=int(row["sequence"]),
        session_id=str(row["session_id"]), timestamp=str(row["timestamp"]),
        type=str(row["event_type"]), version=1,
        payload=json.loads(str(row["payload_json"])),
        metadata=json.loads(str(row["metadata_json"])),
        prev_hash=row["prev_hash"], hash=str(row["event_hash"]),
    )


class HistoryArchiveStore:
    """Immutable per-session SQLite shards. Exact source events remain authoritative."""

    def __init__(self, root: Path):
        self.root = Path(root).expanduser()
        self.archive_root = self.root / "archives"
        self.catalog_path = self.archive_root / "catalog.sqlite3"
        self._deletion_guard = DeletionCandidateGuard(self.root)
        self._require_not_deletion_candidate()
        # Do not let an archive-root link redirect catalog initialization.
        try:
            self.archive_root.lstat()
        except FileNotFoundError:
            self.archive_root.mkdir(parents=True, exist_ok=True)
        _direct_directory(self.archive_root)
        self._init_catalog()

    def _require_not_deletion_candidate(self) -> None:
        self._deletion_guard.require()

    def _require_catalog_path(self) -> None:
        self._require_not_deletion_candidate()
        _direct_directory(self.archive_root)
        _direct_file(self.catalog_path, allow_missing=True)

    def _catalog(self) -> AbstractContextManager[sqlite3.Connection]:
        self._require_catalog_path()
        return managed_sqlite_connection(
            self.catalog_path,
            before_open=self._require_catalog_path,
            pragmas=('PRAGMA journal_mode=WAL',),
        )

    def _init_catalog(self) -> None:
        with self._catalog() as connection:
            apply_sqlite_migrations(
                connection,
                store_name="history archive catalog",
                migrations=_ARCHIVE_CATALOG_MIGRATIONS,
            )

    def archive_events(self, session_id: str, session_name: str, events: Iterable[HistoryEvent]) -> ArchiveEntry:
        self._require_not_deletion_candidate()
        session_id = validate_storage_identifier(session_id, label="session_id")
        events = list(events)
        if not events:
            raise ValueError("Cannot archive a session with no events")
        if any(event.event_type == HISTORY_DELETION_GAP for event in events):
            raise ValueError("A staged deletion candidate cannot be activated as an ordinary archive")
        self._require_not_deletion_candidate()
        now = datetime.now(timezone.utc)
        month_dir = self.archive_root / now.strftime("%Y-%m")
        _direct_directory(self.archive_root)
        try:
            month_dir.lstat()
        except FileNotFoundError:
            month_dir.mkdir(exist_ok=True)
        _direct_directory(month_dir)
        shard = month_dir / f"{session_id}.sqlite3"
        _direct_file(shard, allow_missing=True)
        tmp = shard.with_suffix(".tmp.sqlite3")
        tmp.unlink(missing_ok=True)
        connection = sqlite3.connect(tmp)
        try:
            connection.executescript(_ARCHIVE_SHARD_SCHEMA)
            for event in events:
                payload = json.dumps(event.payload, sort_keys=True, separators=(",", ":"))
                metadata = json.dumps(event.metadata, sort_keys=True, separators=(",", ":"))
                connection.execute(
                    "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (event.session_id, event.sequence, event.id, event.timestamp, event.event_type, payload, metadata, event.prev_hash, event.hash),
                )
                connection.execute(
                    "INSERT INTO events_fts(sequence, event_type, content) VALUES (?, ?, ?)",
                    (event.sequence, event.event_type, json.dumps({"type": event.event_type, "payload": event.payload}, sort_keys=True)),
                )
            # Check the FTS posting structure while this new shard is still
            # private and writable. Do not repair or rewrite an old archive.
            connection.execute("INSERT INTO events_fts(events_fts) VALUES ('integrity-check')")
            connection.execute("PRAGMA user_version=1")
            connection.commit()
        finally:
            connection.close()
        os.replace(tmp, shard)
        os.chmod(shard, 0o444)
        archived_at = now.isoformat()
        entry = ArchiveEntry(session_id, session_name, str(shard), len(events), archived_at)
        with self._catalog() as catalog:
            catalog.execute(
                """INSERT INTO archived_sessions VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET session_name=excluded.session_name,
                    shard_path=excluded.shard_path,event_count=excluded.event_count,archived_at=excluded.archived_at""",
                (entry.session_id, entry.session_name, entry.shard_path, entry.event_count, entry.archived_at),
            )
        return entry

    def list_entries(self) -> list[ArchiveEntry]:
        with self._catalog() as connection:
            rows = connection.execute("SELECT * FROM archived_sessions ORDER BY archived_at DESC").fetchall()
        return [ArchiveEntry(**dict(row)) for row in rows]

    def _validated_shard(self, entry: ArchiveEntry) -> Path:
        self._require_not_deletion_candidate()
        try:
            sid = validate_storage_identifier(entry.session_id, label="session_id")
            stamp = datetime.fromisoformat(entry.archived_at)
            if stamp.utcoffset() != timezone.utc.utcoffset(stamp):
                raise ValueError("archive time is not UTC")
            if type(entry.event_count) is not int or entry.event_count < 1:
                raise ValueError("invalid event count")
            month = self.archive_root / stamp.strftime("%Y-%m")
            expected = month / f"{sid}.sqlite3"
            # Compare the exact lexical location, not the result of resolving
            # an untrusted catalog path. Legacy relative paths remain valid
            # relative to the same configured working directory.
            if Path(entry.shard_path).absolute() != expected.absolute():
                raise ValueError("catalog locator differs from its session")
        except (ValueError, TypeError, OverflowError):
            raise ArchiveStorageError("Archive catalog locator is unverified") from None
        _direct_directory(self.archive_root)
        _direct_directory(month)
        _direct_file(expected)
        return expected.absolute()

    @contextmanager
    def _shard_connection(self, entry: ArchiveEntry):
        path = self._validated_shard(entry)

        def before_open():
            if self._validated_shard(entry) != path:
                raise ArchiveStorageError("Archive locator changed before opening")

        # Use a literal, escaped file URI, never interpolate catalog text.
        uri = path.as_uri() + "?mode=ro&immutable=1"
        with managed_sqlite_connection(
            uri, uri=True, before_open=before_open,
            pragmas=("PRAGMA query_only=ON", "PRAGMA trusted_schema=OFF"),
        ) as connection:
            if connection.execute(
                "SELECT 1 FROM events WHERE session_id<>? LIMIT 1",
                (entry.session_id,),
            ).fetchone() is not None:
                raise ArchiveStorageError("Archive contains a foreign session")
            yield connection

    def _checked_entry(self, row) -> ArchiveEntry:
        entry = ArchiveEntry(**dict(row))
        self._validated_shard(entry)
        return entry

    def resolve(self, ref: str) -> ArchiveEntry | None:
        with self._catalog() as connection:
            row = connection.execute("SELECT * FROM archived_sessions WHERE session_id=?", (ref,)).fetchone()
            if row is not None:
                return self._checked_entry(row)
            rows = connection.execute("SELECT * FROM archived_sessions WHERE lower(session_name)=lower(?)", (ref,)).fetchall()
        if len(rows) > 1:
            raise ValueError(f"Archived session name is ambiguous: {ref}")
        return self._checked_entry(rows[0]) if rows else None

    def iter_events(self, ref: str, *, start_sequence: int = 1,
                    end_sequence: int | None = None,
                    event_types: Iterable[str] = (), reverse: bool = False,
                    receipt_control_id: str | None = None) -> Iterator[HistoryEvent]:
        entry = self.resolve(ref)
        if entry is None:
            raise FileNotFoundError(f"Unknown archived session: {ref}")
        sql = "SELECT * FROM events WHERE sequence>=?"
        params: list[object] = [start_sequence]
        if end_sequence is not None:
            sql += " AND sequence<=?"
            params.append(end_sequence)
        selected = tuple(dict.fromkeys(event_types))
        if selected:
            sql += " AND event_type IN (" + ",".join("?" for _ in selected) + ")"
            params.extend(selected)
        if receipt_control_id is not None:
            sql += (
                " AND (json_extract(payload_json, '$.control_id')=?"
                " OR (json_type(payload_json, '$.terminal_control_ids')='array'"
                " AND EXISTS (SELECT 1 FROM json_each(payload_json, '$.terminal_control_ids')"
                " WHERE type='text' AND value=?)))"
            )
            params.extend((receipt_control_id, receipt_control_id))
        sql += " ORDER BY sequence DESC" if reverse else " ORDER BY sequence"
        with self._shard_connection(entry) as connection:
            for row in connection.execute(sql, params):
                yield _event_from_row(row)

    def read_events(self, ref: str, *, start_sequence: int = 1,
                    end_sequence: int | None = None) -> list[HistoryEvent]:
        return list(self.iter_events(ref, start_sequence=start_sequence,
                                    end_sequence=end_sequence))

    def verify_lexical_coverage(self, ref: str) -> int:
        """Check exact event/FTS row coverage of a closed archive, read-only.

        This deliberately scans the shard at an explicit integrity or
        publication boundary, not on every bounded search. The supported
        native SQLite integrity pragma checks internal FTS postings against
        stored content, in addition to the exact event and lexical rows.
        It does not repair the archive or fence arbitrary concurrent writers.
        """
        if sqlite3.sqlite_version_info < (3, 51, 3):
            raise ArchiveStorageError("Archive lexical verification requires supported SQLite")
        entry = self.resolve(ref)
        if entry is None:
            raise FileNotFoundError(f"Unknown archived session: {ref}")
        previous = None
        count = 0
        try:
            with self._shard_connection(entry) as connection:
                declaration = connection.execute(
                    "SELECT sql FROM sqlite_schema WHERE type='table' AND name='events_fts'"
                ).fetchone()
                if declaration is None or declaration[0] != _ARCHIVE_FTS_DDL:
                    raise ArchiveStorageError("Archive lexical index schema is unverified")
                # FTS content rows can look exact while the inverted index
                # omits or misdirects hits. Native integrity_check invokes
                # FTS5's integrity hook on our supported SQLite. Unlike the
                # special INSERT command, this is valid on a read-only shard
                # and needs no mutable full-database copy.
                if [tuple(row) for row in connection.execute(
                        "PRAGMA integrity_check(1)")] != [("ok",)]:
                    raise ArchiveStorageError("Archive lexical posting integrity is unverified")
                originals = connection.execute("SELECT * FROM events ORDER BY sequence")
                lexical = connection.execute(
                    "SELECT sequence,event_type,content FROM events_fts ORDER BY sequence,rowid")
                for row in originals:
                    count += 1
                    event = _event_from_row(row)
                    indexed = lexical.fetchone()
                    if (event.session_id != entry.session_id or event.sequence != count
                            or indexed is None or type(indexed["sequence"]) is not int
                            or indexed["sequence"] != count
                            or indexed["event_type"] != event.event_type
                            or indexed["content"] != json.dumps(
                                {"type": event.event_type, "payload": event.payload}, sort_keys=True)):
                        raise ArchiveStorageError("Archive lexical coverage differs from source")
                    verify_event_integrity(event, previous)
                    previous = event.hash
                if count != entry.event_count or lexical.fetchone() is not None:
                    raise ArchiveStorageError("Archive lexical coverage is incomplete or excessive")
        except (sqlite3.Error, ValueError, TypeError, KeyError, OverflowError):
            raise ArchiveStorageError("Archive lexical coverage is unverified") from None
        return count

    def search(self, ref: str, query: str, *, limit: int = 8,
               end_sequence: int | None = None) -> list[dict[str, object]]:
        entry = self.resolve(ref)
        if entry is None:
            raise FileNotFoundError(f"Unknown archived session: {ref}")
        terms = [token for token in query.replace('"', ' ').split() if token]
        if not terms:
            return []
        match = " OR ".join(f'"{term}"' for term in terms)
        with self._shard_connection(entry) as connection:
            sql = "SELECT sequence,event_type,content FROM events_fts WHERE events_fts MATCH ?"
            params: list[object] = [match]
            if end_sequence is not None:
                # The cutoff is part of candidate eligibility, not a filter
                # on an already exhausted ranking budget.
                sql += " AND sequence<=?"
                params.append(end_sequence)
            sql += " ORDER BY bm25(events_fts) LIMIT ?"
            params.append(limit)
            rows = connection.execute(sql, params).fetchall()
            # FTS is a derived index, not the source of historical text.
            # Validate every returned hit against the exact event in this
            # same shard; a lexical mismatch may otherwise select unrelated
            # canonical context even when its full hash chain is valid.
            seen = set()
            for row in rows:
                sequence = row["sequence"]
                if (type(sequence) is not int or not 1 <= sequence <= entry.event_count
                        or sequence in seen):
                    raise ArchiveStorageError("Archive search candidate identity is invalid")
                seen.add(sequence)
                original = connection.execute(
                    "SELECT * FROM events WHERE session_id=? AND sequence=?",
                    (entry.session_id, sequence),
                ).fetchone()
                if original is None:
                    raise ArchiveStorageError("Archive search candidate has no source event")
                try:
                    event = _event_from_row(original)
                    verify_event_integrity(event, event.prev_hash)
                    content = json.dumps({"type": event.event_type, "payload": event.payload}, sort_keys=True)
                except (ValueError, TypeError, KeyError, OverflowError):
                    raise ArchiveStorageError("Archive search candidate source is invalid") from None
                if row["event_type"] != event.event_type or row["content"] != content:
                    raise ArchiveStorageError("Archive search candidate differs from source event")
        return [dict(row) for row in rows]
