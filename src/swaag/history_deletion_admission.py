"""Bounded, quarantined single-session deletion bundle staging/admission.

This deliberately supports only a fresh canonical journal and fresh index,
gap exclusions, and reviewed *terminal retired* receipts. It never imports
an old database or activates execution. The caller must determine exact
authorization and copy closure, including all controls and operations;
retained payload-bearing receipts, embeddings, other sessions and other
stores are outside this narrow format. No physical erasure claim follows.
"""
from __future__ import annotations

from contextlib import contextmanager, closing
from dataclasses import dataclass
from datetime import datetime
import math
import os
import re
from pathlib import Path
import sqlite3
import stat
from typing import Any, Iterator, Sequence

from swaag.control_retirement import RetiredControl
from swaag.embedding_index import _EMBEDDING_INDEX_MIGRATIONS
from swaag.events import DELETION_CANDIDATE_MANIFEST
from swaag.history import _HISTORY_INDEX_MIGRATIONS, HistoryStore
from swaag.history_deletion_candidate import (
    CanonicalDeletionFence, DeletionCandidateError, _read_verified_candidate_events,
    stage_canonical_deletion_candidate, verify_canonical_deletion_candidate,
    _sync_directory,
)
from swaag.history_privacy import RetiredOperation
from swaag.orchestrator_operations import _OPERATION_MIGRATIONS
from swaag.sqlite_schema import apply_sqlite_migrations
from swaag.types import HistoryEvent
from swaag.utils import stable_json_dumps

_STORES = {
    "history.sqlite3": _HISTORY_INDEX_MIGRATIONS,
    "derived_embeddings.sqlite3": _EMBEDDING_INDEX_MIGRATIONS,
    "orchestrator_operations.sqlite3": _OPERATION_MIGRATIONS,
}
_MAX_DB_BYTES = 192 * 1024 * 1024
_MAX_RECEIPTS = 20_000


class CompositeDeletionError(DeletionCandidateError):
    """The isolated bundle does not prove its independently reviewed fence."""


def _timestamp(value: object) -> None:
    if (not isinstance(value, str) or not 1 <= len(value) <= 64
            or re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-9]{2})", value) is None
            or datetime.fromisoformat(value).utcoffset() is None):
        raise ValueError("invalid receipt timestamp")


@dataclass(frozen=True, slots=True)
class RetiredControlRecord:
    receipt: RetiredControl
    created_at: str
    processed_at: str | None
    priority: int

    def __post_init__(self):
        if not isinstance(self.receipt, RetiredControl):
            raise ValueError("retired control identity required")
        _timestamp(self.created_at)
        if self.receipt.status == "processed":
            _timestamp(self.processed_at)
        elif self.processed_at is not None:
            raise ValueError("canceled control has a processing timestamp")
        if type(self.priority) is not int or not -(2**63) <= self.priority < 2**63:
            raise ValueError("invalid control priority")

    def to_payload(self):
        return {"session_id": self.receipt.session_id, "control_id": self.receipt.control_id,
                "status": self.receipt.status, "created_at": self.created_at,
                "processed_at": self.processed_at, "priority": self.priority}

    @classmethod
    def from_payload(cls, row):
        if not isinstance(row, dict) or set(row) != {
            "session_id", "control_id", "status", "created_at", "processed_at", "priority",
        }:
            raise ValueError("invalid retired control record")
        return cls(RetiredControl(row["session_id"], row["control_id"], row["status"]),
                   row["created_at"], row["processed_at"], row["priority"])


@dataclass(frozen=True, slots=True)
class RetiredOperationRecord:
    receipt: RetiredOperation
    created: float
    updated: float

    def __post_init__(self):
        if not isinstance(self.receipt, RetiredOperation):
            raise ValueError("retired operation identity required")
        for value in (self.created, self.updated):
            if (type(value) not in (int, float) or not 0 <= value <= 2**53
                    or not math.isfinite(value)):
                raise ValueError("invalid operation timestamp")
        object.__setattr__(self, "created", float(self.created))
        object.__setattr__(self, "updated", float(self.updated))

    def to_payload(self):
        return {"operation_id": self.receipt.operation_id,
                "session_id": self.receipt.session_id, "status": self.receipt.status,
                "cancel_requested": self.receipt.cancel_requested,
                "created": self.created, "updated": self.updated}

    @classmethod
    def from_payload(cls, row):
        if not isinstance(row, dict) or set(row) != {
            "operation_id", "session_id", "status", "cancel_requested", "created", "updated",
        }:
            raise ValueError("invalid retired operation record")
        return cls(RetiredOperation(row["operation_id"], row["session_id"], row["status"],
                                   row["cancel_requested"]), row["created"], row["updated"])


@dataclass(frozen=True, slots=True)
class CompositeDeletionFence:
    """Independent reviewed generation and exact content-free terminal records.

    All canonical gaps are excluded from the empty semantic index. The
    supplied lists describe every receipt permitted in this candidate, not
    a selection to silently apply to a larger unreviewed live store.
    """
    canonical: CanonicalDeletionFence
    controls: tuple[RetiredControlRecord, ...]
    operations: tuple[RetiredOperationRecord, ...]

    def __post_init__(self):
        if not isinstance(self.canonical, CanonicalDeletionFence):
            raise ValueError("canonical generation fence required")
        for values, typ, key in (
            (self.controls, RetiredControlRecord, "control_id"),
            (self.operations, RetiredOperationRecord, "operation_id"),
        ):
            if (type(values) is not tuple or len(values) > _MAX_RECEIPTS
                    or any(not isinstance(item, typ) for item in values)):
                raise ValueError("invalid bounded terminal receipt inventory")
            ids = [getattr(item.receipt, key) for item in values]
            if (len(set(ids)) != len(ids)
                    or any(item.receipt.session_id != self.canonical.session_id for item in values)):
                raise ValueError("mixed or duplicate terminal receipt identity")
        object.__setattr__(self, "controls", tuple(sorted(
            self.controls, key=lambda x:x.receipt.control_id)))
        object.__setattr__(self, "operations", tuple(sorted(
            self.operations, key=lambda x:x.receipt.operation_id)))

    def to_payload(self) -> dict[str, Any]:
        return {"version": 1, "canonical": self.canonical.to_payload(),
                "controls": [row.to_payload() for row in sorted(
                    self.controls, key=lambda x:x.receipt.control_id)],
                "operations": [row.to_payload() for row in sorted(
                    self.operations, key=lambda x:x.receipt.operation_id)]}

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> CompositeDeletionFence:
        if (not isinstance(payload, dict) or set(payload) != {
                "version", "canonical", "controls", "operations"}
                or type(payload["version"]) is not int or payload["version"] != 1
                or any(not isinstance(payload[key], list) or len(payload[key]) > _MAX_RECEIPTS
                       for key in ("controls","operations"))):
            raise ValueError("invalid combined deletion manifest")
        try:
            return cls(CanonicalDeletionFence.from_payload(payload["canonical"]),
                       tuple(RetiredControlRecord.from_payload(row) for row in payload["controls"]),
                       tuple(RetiredOperationRecord.from_payload(row) for row in payload["operations"]))
        except (ValueError, TypeError, KeyError, OverflowError):
            raise ValueError("invalid combined deletion manifest") from None


def _event_row(event: HistoryEvent):
    return (event.session_id, event.sequence, event.id, event.timestamp,
            event.event_type, stable_json_dumps(event.payload),
            stable_json_dumps(event.metadata), event.prev_hash, event.hash)


def _fts_row(event: HistoryEvent):
    return (event.session_id, event.sequence, event.event_type,
            HistoryStore._event_search_content(event))


def _control_rows(expected: CompositeDeletionFence):
    for record in sorted(expected.controls, key=lambda item:item.receipt.control_id):
        receipt = record.receipt
        yield (receipt.control_id, receipt.session_id, "", "", record.created_at,
               record.priority, receipt.status, record.processed_at, "[]", 1)


def _operation_rows(expected: CompositeDeletionFence):
    for record in sorted(expected.operations, key=lambda item:item.receipt.operation_id):
        receipt = record.receipt
        yield (receipt.operation_id, "", "", receipt.status, receipt.session_id, None,
               int(receipt.cancel_requested), record.created, record.updated, 1)


def _exclusion_rows(expected: CompositeDeletionFence):
    for sequence in expected.canonical.gap_sequences:
        yield (expected.canonical.session_id, sequence)


@contextmanager
def _new_database(path: Path):
    # Exclusive creation; SQLite must not overwrite an unexpected file.
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=DELETE")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("PRAGMA secure_delete=ON")
        with db:
            apply_sqlite_migrations(db, store_name=path.name, migrations=_STORES[path.name])
            yield db
    _sync_directory(path.parent)


def stage_composite_deletion_candidate(
    destination: Path, events: Sequence[HistoryEvent], expected: CompositeDeletionFence,
) -> None:
    """Build fresh, bounded stores from reviewed *sanitized* input only.

    The caller must first verify the original per-record disposition and
    terminal evidence, and must preserve every unsupported or unaffected
    source outside this single-session staging operation. This function
    deliberately has no source-root argument and performs no live deletion.
    A failed stage is never admitted as complete.
    """
    if not isinstance(expected, CompositeDeletionFence):
        raise TypeError("independently reviewed composite deletion fence required")
    verify_canonical_deletion_candidate(events, expected.canonical)
    root = Path(destination).absolute()
    if root.parent.resolve() != root.parent or root.parent.is_symlink():
        raise CompositeDeletionError("candidate parent is indirect")
    stage_canonical_deletion_candidate(root, events, expected.canonical)
    with _new_database(root / "history.sqlite3") as db:
        db.executemany("INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?)", map(_event_row, events))
        db.executemany("INSERT INTO events_fts(session_id,sequence,event_type,content) VALUES (?,?,?,?)",
                       map(_fts_row, events))
        db.execute("INSERT INTO indexed_sessions VALUES (?,?)",
                   (expected.canonical.session_id, expected.canonical.event_count))
        # Initialize sanitized empty terminal records, then use the same
        # permanent retirement write fence as the ordinary derived store.
        db.executemany("INSERT INTO control_messages VALUES (?,?,?,?,?,?,?,?,?,0)",
                       (row[:-1] for row in _control_rows(expected)))
        db.execute("UPDATE control_messages SET payload_retired=1")
    with _new_database(root / "derived_embeddings.sqlite3") as db:
        db.executemany("INSERT INTO excluded_history_sequences VALUES (?,?)",
                       _exclusion_rows(expected))
    with _new_database(root / "orchestrator_operations.sqlite3") as db:
        db.executemany("INSERT INTO operations VALUES (?,?,?,?,?,?,?,?,?,0)",
                       (row[:-1] for row in _operation_rows(expected)))
        db.execute("UPDATE operations SET payload_retired=1")
    require_composite_deletion_candidate(root, expected)


def _file_stamp(path: Path, *, directory: bool, max_bytes: int = 0):
    st = path.lstat()
    if (st.st_uid != os.getuid() or st.st_mode & 0o077
            or (not stat.S_ISDIR(st.st_mode) if directory
                else (not stat.S_ISREG(st.st_mode) or st.st_nlink != 1
                      or st.st_size > max_bytes))):
        raise CompositeDeletionError("candidate contains unsafe or unsupported storage")
    return (st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _require_directory_entries(path: Path, expected: set[str], error: str):
    remaining = set(expected)
    # Reject an unknown child immediately instead of allocating an unbounded
    # list of directory entries on an unsupported candidate.
    with os.scandir(path) as entries:
        for entry in entries:
            if entry.name not in remaining:
                raise CompositeDeletionError(error)
            remaining.remove(entry.name)
    if remaining:
        raise CompositeDeletionError(error)


def _snapshot_tree(root: Path, expected: CompositeDeletionFence):
    """Exact minimal tree: unsupported copies and SQLite sidecars fail closed."""
    session = root / expected.canonical.session_id
    if root.resolve() != root:
        raise CompositeDeletionError("candidate root is indirect")
    stamps = {root: _file_stamp(root, directory=True)}
    _require_directory_entries(root, {
        DELETION_CANDIDATE_MANIFEST, expected.canonical.session_id, *_STORES,
    }, "candidate has missing or unsupported root entries")
    stamps[session] = _file_stamp(session, directory=True)
    _require_directory_entries(session, {"complete_history.jsonl"},
                               "candidate contains incomplete or unsupported session copies")
    for path, bound in (
        (root / DELETION_CANDIDATE_MANIFEST, 512 * 1024),
        (session / "complete_history.jsonl", 64 * 1024 * 1024),
        *((root / name, _MAX_DB_BYTES) for name in _STORES),
    ):
        stamps[path] = _file_stamp(path, directory=False, max_bytes=bound)
    return stamps


def _schema(db):
    return [tuple(row) for row in db.execute(
        "SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY type,name")]


@contextmanager
def _checked_snapshot(path: Path) -> Iterator[sqlite3.Connection]:
    """Verify an immutable, quiescent file without touching its bytes/sidecars.

    The memory copy is only needed for FTS integrity-check, which uses a
    virtual-table INSERT command even though it checks rather than edits.
    The input must be a closed snapshot; concurrent writers are unsupported.
    """
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as source:
        source.execute("PRAGMA query_only=ON")
        source.execute("PRAGMA trusted_schema=OFF")
        migrations = _STORES[path.name]
        if source.execute("PRAGMA user_version").fetchone()[0] != len(migrations):
            raise CompositeDeletionError("candidate store schema version differs")
        with closing(sqlite3.connect(":memory:")) as clean:
            apply_sqlite_migrations(clean, store_name=path.name, migrations=migrations)
            _require_rows(source, "SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY type,name",
                          _schema(clean), "store schema or write fences")
        pages = source.execute("PRAGMA page_count").fetchone()[0]
        page_size = source.execute("PRAGMA page_size").fetchone()[0]
        if pages * page_size != path.stat().st_size:
            raise CompositeDeletionError("candidate database file extent is inconsistent")
        if list(source.execute("PRAGMA integrity_check")) != [("ok",)]:
            raise CompositeDeletionError("candidate database integrity failed")
        if path.name == "history.sqlite3":
            with closing(sqlite3.connect(":memory:")) as copy:
                source.backup(copy)
                copy.execute("INSERT INTO events_fts(events_fts,rank) VALUES ('integrity-check',1)")
        yield source


def _require_rows(db, sql, expected, label):
    """Compare every row including exact raw JSON encoding, no sampling."""
    from itertools import zip_longest
    missing = object()
    for actual, wanted in zip_longest(db.execute(sql), expected, fillvalue=missing):
        if (actual is missing or wanted is missing or tuple(actual) != wanted
                or any(type(a) is not type(b) for a,b in zip(actual,wanted))):
            raise CompositeDeletionError("candidate " + label + " differs from the trusted fence")


def require_composite_deletion_candidate(root: Path, expected: CompositeDeletionFence) -> None:
    """Admit only the exact reviewed offline bundle; no repair or activation.

    Independently supplied expected data is mandatory. This verifies logical
    source, index/FTS, known receipt outcomes, absence of embedding payloads
    and a strict supported file inventory. It is not a full deletion closure
    or physical-media proof, nor a concurrent live restore procedure.
    """
    if not isinstance(expected, CompositeDeletionFence):
        raise TypeError("independently trusted composite deletion fence required")
    root = Path(root).absolute()
    try:
        before = _snapshot_tree(root, expected)
        events = _read_verified_candidate_events(root, expected.canonical)
        with _checked_snapshot(root / "history.sqlite3") as db:
            _require_rows(db, "SELECT * FROM events ORDER BY session_id,sequence",
                          map(_event_row, events), "canonical event index")
            _require_rows(db, "SELECT session_id,sequence,event_type,content FROM events_fts ORDER BY session_id,sequence",
                          map(_fts_row, events), "lexical index")
            _require_rows(db, "SELECT * FROM indexed_sessions ORDER BY session_id",
                          [(expected.canonical.session_id, expected.canonical.event_count)], "history cursor")
            _require_rows(db, "SELECT * FROM control_messages ORDER BY control_id",
                          _control_rows(expected), "control receipt inventory")
        with _checked_snapshot(root / "derived_embeddings.sqlite3") as db:
            _require_rows(db, "SELECT * FROM excluded_history_sequences ORDER BY session_id,sequence",
                          _exclusion_rows(expected), "embedding exclusions")
            _require_rows(db, "SELECT * FROM embeddings", (), "embedding payloads")
            _require_rows(db, "SELECT * FROM indexed_sessions", (), "embedding cursor")
        with _checked_snapshot(root / "orchestrator_operations.sqlite3") as db:
            _require_rows(db, "SELECT * FROM operations ORDER BY operation_id",
                          _operation_rows(expected), "operation receipt inventory")
        if before != _snapshot_tree(root, expected):
            raise CompositeDeletionError("candidate changed during verification")
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, RecursionError) as exc:
        raise CompositeDeletionError("candidate could not be verified") from None
