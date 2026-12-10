"""Read-only, bounded review of one redundant original archive shard.

An active canonical journal must still exist. A caller-reviewed archived
prefix may be omitted from a fresh quarantined candidate only after its
exact catalog, event rows, lexical index and original file bytes agree.
The original archive is not modified, deleted or restored by this code.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Sequence

from swaag.history import _default_session_name
from swaag.history_archive import _ARCHIVE_CATALOG_MIGRATIONS, _ARCHIVE_SHARD_SCHEMA
from swaag.history_deletion_admission import (
    CompositeDeletionError, _MAX_DB_BYTES, _exact_database_digest, _file_stamp,
    _require_directory_entries, _require_rows, _schema, _timestamp,
)
from swaag.history_deletion_candidate import _MAX_EVENTS
from swaag.history_privacy import PrivacyRestoreError, _snapshot
from swaag.types import HistoryEvent

_MONTH = re.compile(r"[0-9]{4}-(?:0[1-9]|1[0-2])")
_HASH = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True, slots=True)
class ArchiveSourceReview:
    """Transient exact file/prefix commitments, never a post-deletion fence."""

    month: str
    source_sequence: int
    expected_catalog_sha256: str
    expected_shard_sha256: str

    def __post_init__(self):
        if (not isinstance(self.month, str) or _MONTH.fullmatch(self.month) is None
                or type(self.source_sequence) is not int
                or not 1 <= self.source_sequence <= _MAX_EVENTS
                or any(not isinstance(value, str) or _HASH.fullmatch(value) is None
                       for value in (self.expected_catalog_sha256, self.expected_shard_sha256))):
            raise ValueError("invalid original archive review")


def _present(path: Path) -> bool:
    # Only verified absence is absence; inaccessible metadata must fail
    # closed through the caller's source-review exception boundary.
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def scan_archive_sources(root: Path, sid: str, review: ArchiveSourceReview | None):
    archive = root / "archives"
    if not _present(archive):
        if review is not None:
            raise CompositeDeletionError("reviewed original archive is absent")
        return {}
    result = {archive: _file_stamp(archive, directory=True)}
    catalog = archive / "catalog.sqlite3"
    if review is None:
        # Preserve the older empty-catalog-only boundary.
        with os.scandir(archive) as entries:
            for entry in entries:
                if entry.name != catalog.name:
                    raise CompositeDeletionError("archived source requires explicit review")
        if _present(catalog):
            result[catalog] = _file_stamp(catalog, directory=False, max_bytes=_MAX_DB_BYTES)
        return result
    if not isinstance(review, ArchiveSourceReview):
        raise CompositeDeletionError("invalid original archive review")
    month = archive / review.month
    shard = month / f"{sid}.sqlite3"
    _require_directory_entries(archive, {catalog.name, month.name},
                               "original archive inventory differs from review")
    result[catalog] = _file_stamp(catalog, directory=False, max_bytes=_MAX_DB_BYTES)
    result[month] = _file_stamp(month, directory=True)
    _require_directory_entries(month, {shard.name}, "original archive shard inventory differs from review")
    result[shard] = _file_stamp(shard, directory=False, max_bytes=_MAX_DB_BYTES)
    return result


def _event_row(event):
    return (event.session_id, event.sequence, event.id, event.timestamp, event.event_type,
            json.dumps(event.payload, sort_keys=True, separators=(",", ":")),
            json.dumps(event.metadata, sort_keys=True, separators=(",", ":")),
            event.prev_hash, event.hash)


def _fts_row(event):
    return (event.sequence, event.event_type,
            json.dumps({"type": event.event_type, "payload": event.payload}, sort_keys=True))


def require_reviewed_archive_source(
    root: Path, sid: str, stamps: dict, original: Sequence[HistoryEvent],
    review: ArchiveSourceReview | None,
) -> set[str]:
    catalog = root / "archives" / "catalog.sqlite3"
    if catalog not in stamps:
        if review is not None:
            raise CompositeDeletionError("reviewed original archive catalog is absent")
        return set()
    try:
        # The existing closed-file snapshot verifier enforces exact catalog
        # schema, file extent, integrity and the absence of SQLite sidecars.
        with _snapshot(catalog, _ARCHIVE_CATALOG_MIGRATIONS) as db:
            if review is None:
                _require_rows(db, "SELECT * FROM archived_sessions", (), "original archive inventory")
                return set()
            if not isinstance(review, ArchiveSourceReview):
                raise CompositeDeletionError("invalid original archive review")
            if _exact_database_digest(catalog, stamps[catalog]) != review.expected_catalog_sha256:
                raise CompositeDeletionError("original archive catalog review is stale")
            if review.source_sequence > len(original):
                raise CompositeDeletionError("reviewed original archive prefix is absent")
            prefix = original[:review.source_sequence]
            if any(event.version != 1 for event in prefix):
                raise CompositeDeletionError("original archive event version is unsupported")
            name = str(prefix[0].payload.get("session_name") or _default_session_name(sid))
            for event in prefix:
                if event.event_type == "session_renamed":
                    name = str(event.payload["new_name"])
            shard = catalog.parent / review.month / f"{sid}.sqlite3"
            # Do not dereference a path from the archive catalog. Its exact
            # value must identify the already inventoried private shard.
            row = db.execute("SELECT archived_at FROM archived_sessions").fetchone()
            if row is None:
                raise CompositeDeletionError("reviewed original archive entry is absent")
            stamp = row[0]
            _timestamp(stamp)
            archived_at = datetime.fromisoformat(stamp)
            if archived_at.utcoffset() != timedelta(0) or archived_at.strftime("%Y-%m") != review.month:
                raise CompositeDeletionError("original archive month is inconsistent")
            _require_rows(db, "SELECT * FROM archived_sessions",
                          [(sid, name, str(shard), len(prefix), stamp)],
                          "original archive catalog row")
        if _exact_database_digest(shard, stamps[shard]) != review.expected_shard_sha256:
            raise CompositeDeletionError("original archive shard review is stale")
        # Same exact DDL the real archive writer has always used. Comparing
        # schema rejects unknown content tables, triggers, and indexes.
        with closing(sqlite3.connect(shard.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA trusted_schema=OFF")
            with closing(sqlite3.connect(":memory:")) as clean:
                clean.executescript(_ARCHIVE_SHARD_SCHEMA)
                _require_rows(db, "SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY type,name",
                              _schema(clean), "original archive shard schema")
            if (db.execute("PRAGMA user_version").fetchone()[0] != 1
                    or db.execute("PRAGMA page_count").fetchone()[0]
                    * db.execute("PRAGMA page_size").fetchone()[0] != stamps[shard][3]
                    or list(db.execute("PRAGMA integrity_check")) != [("ok",)]):
                raise CompositeDeletionError("original archive shard integrity failed")
            _require_rows(db, "SELECT * FROM events ORDER BY session_id,sequence",
                          map(_event_row, prefix), "original archive event rows")
            _require_rows(db, "SELECT sequence,event_type,content FROM events_fts ORDER BY sequence,rowid",
                          map(_fts_row, prefix), "original archive lexical rows")
            with closing(sqlite3.connect(":memory:")) as copy:
                db.backup(copy)
                copy.execute("INSERT INTO events_fts(events_fts) VALUES ('integrity-check')")
        if (_file_stamp(catalog, directory=False, max_bytes=_MAX_DB_BYTES) != stamps[catalog]
                or _file_stamp(shard, directory=False, max_bytes=_MAX_DB_BYTES) != stamps[shard]):
            raise CompositeDeletionError("original archive changed during review")
        return {review.expected_catalog_sha256, review.expected_shard_sha256}
    except (PrivacyRestoreError, OSError, sqlite3.Error, ValueError, TypeError, KeyError) as exc:
        raise CompositeDeletionError("original archive source is unverified") from None
