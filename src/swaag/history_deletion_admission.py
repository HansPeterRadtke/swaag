"""Bounded, quarantined single-session deletion bundle staging/admission.

This deliberately supports only a fresh canonical journal and fresh index,
gap exclusions, and reviewed terminal retired or explicitly retained
receipts. It never imports an old database or activates execution. The
caller must determine exact authorization and copy closure; other sessions,
embedding payloads and unsupported stores remain outside this format.
No physical erasure claim follows.
"""
from __future__ import annotations

from contextlib import contextmanager, closing
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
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
from swaag.history import _HISTORY_INDEX_MIGRATIONS, _CONTROL_ACCEPTANCE_EVENT_TYPES, HistoryStore
from swaag.history_deletion_candidate import (
    CanonicalDeletionFence, DeletionCandidateError, _read_verified_candidate_events,
    stage_canonical_deletion_candidate, verify_canonical_deletion_candidate,
    _sync_directory, _MAX_BYTES,
)
from swaag.history_privacy import RetiredOperation
from swaag.orchestrator_operations import _OPERATION_MIGRATIONS
from swaag.sqlite_schema import apply_sqlite_migrations
from swaag.types import HistoryEvent
from swaag.utils import stable_json_dumps, validate_storage_identifier

_STORES = {
    "history.sqlite3": _HISTORY_INDEX_MIGRATIONS,
    "derived_embeddings.sqlite3": _EMBEDDING_INDEX_MIGRATIONS,
    "orchestrator_operations.sqlite3": _OPERATION_MIGRATIONS,
}
_MAX_DB_BYTES = 192 * 1024 * 1024
_MAX_RECEIPTS = 20_000
_MAX_RECEIPT_BYTES = 16 * 1024 * 1024
_CONTROL_KEYS = (
    "control_id","session_id","message","source","created_at","priority",
    "status","processed_at","authority_json","payload_retired",
)
_OPERATION_KEYS = (
    "operation_id","content_sha256","message","status","session_id",
    "result_json","cancel_requested","created","updated","payload_retired",
)
_RECEIPT_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,159}")
_ROW_HASH = re.compile(r"[0-9a-f]{64}")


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


def _receipt_digest(row: dict) -> str:
    return hashlib.sha256(stable_json_dumps(row).encode("utf-8")).hexdigest()


def _strict_receipt_json(raw):
    if not isinstance(raw, str):
        raise ValueError("receipt JSON must be stored as text")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate receipt JSON field")
            result[key] = value
        return result

    def finite(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("nonfinite receipt JSON number")
        return result

    def invalid_constant(value):
        raise ValueError("nonfinite receipt JSON constant")

    return json.loads(raw, object_pairs_hook=unique, parse_float=finite,
                      parse_constant=invalid_constant)


@dataclass(frozen=True, slots=True)
class RetainedReceiptCommitment:
    """An exact digest of an explicitly unrelated, retained original row.

    Never construct this commitment for a retired row. Raw payloads are
    carried separately as transient staging input and stored only in their
    normal ledger columns, not in the independently trusted manifest.
    """
    receipt_id: str
    row_sha256: str

    def __post_init__(self):
        if (not isinstance(self.receipt_id, str)
                or _RECEIPT_ID.fullmatch(self.receipt_id) is None
                or not isinstance(self.row_sha256, str)
                or _ROW_HASH.fullmatch(self.row_sha256) is None):
            raise ValueError("invalid retained receipt commitment")

    def to_payload(self):
        return {"receipt_id": self.receipt_id, "row_sha256": self.row_sha256}

    @classmethod
    def from_payload(cls, row):
        if not isinstance(row, dict) or set(row) != {"receipt_id", "row_sha256"}:
            raise ValueError("invalid retained receipt commitment")
        return cls(**row)


def _validated_retained_row(row, keys, sid):
    """Check exact ordinary terminal schema; return immutable SQL values.

    A digest alone is insufficient if a malformed or executable row was
    mistakenly reviewed. Preserve raw JSON encodings; do not normalize them.
    """
    if (type(row) is not dict or set(row) != set(keys) or row["session_id"] != sid
            or type(row["payload_retired"]) is not int or row["payload_retired"] != 0
            or not isinstance(row["message"], str)):
        raise ValueError("invalid retained terminal row")
    if keys == _CONTROL_KEYS:
        RetiredControlRecord(RetiredControl(sid, row["control_id"], row["status"]),
                                      row["created_at"], row["processed_at"], row["priority"])
        authority = _strict_receipt_json(row["authority_json"])
        if (not isinstance(row["source"], str) or not isinstance(authority, list)
                or any(not isinstance(item, dict)
                       or not isinstance(item.get("message"), str)
                       or item.get("source_session_id") != sid for item in authority)):
            raise ValueError("retained control authority is invalid or outside the reviewed session")
        # Typed revision requests have their own acceptance representation;
        # until exact revision equivalence is qualified, refuse retention.
        if row["source"] == "question_revision":
            raise ValueError("retained typed revision controls are unsupported")
    elif keys == _OPERATION_KEYS:
        if type(row["cancel_requested"]) is not int or row["cancel_requested"] not in (0, 1):
            raise ValueError("invalid retained operation cancellation")
        RetiredOperationRecord(
            RetiredOperation(row["operation_id"], sid, row["status"], bool(row["cancel_requested"])),
            row["created"], row["updated"])
        if (type(row["created"]) is not float or type(row["updated"]) is not float
                or row["content_sha256"] != hashlib.sha256(row["message"].encode()).hexdigest()):
            raise ValueError("invalid retained operation content identity")
        if row["result_json"] is not None:
            _strict_receipt_json(row["result_json"])
        elif row["status"] == "completed":
            raise ValueError("retained completed operation lacks result")
    else:
        raise ValueError("unsupported receipt table")
    return tuple(row[key] for key in keys)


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
    retained_controls: tuple[RetainedReceiptCommitment, ...] = ()
    retained_operations: tuple[RetainedReceiptCommitment, ...] = ()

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
        for name, retired, key in (
            ("retained_controls", self.controls, "control_id"),
            ("retained_operations", self.operations, "operation_id"),
        ):
            values = getattr(self, name)
            if (type(values) is not tuple or len(values) + len(retired) > _MAX_RECEIPTS
                    or any(not isinstance(item, RetainedReceiptCommitment) for item in values)):
                raise ValueError("invalid retained receipt inventory")
            ids = [row.receipt_id for row in values]
            if (len(ids) != len(set(ids)) or set(ids) & {
                    getattr(row.receipt, key) for row in retired}):
                raise ValueError("duplicate or conflicting receipt disposition")
            for identity in ids:
                if key == "control_id":
                    validate_storage_identifier(identity, label=key)
                elif re.fullmatch(r"[A-Za-z0-9_-]{1,160}", identity) is None:
                    raise ValueError("invalid retained operation identity")
            object.__setattr__(self, name, tuple(sorted(values, key=lambda row:row.receipt_id)))

    def to_payload(self) -> dict[str, Any]:
        payload = {"version": 1, "canonical": self.canonical.to_payload(),
                   "controls": [row.to_payload() for row in self.controls],
                   "operations": [row.to_payload() for row in self.operations]}
        if self.retained_controls or self.retained_operations:
            payload.update(version=2,
                           retained_controls=[row.to_payload() for row in self.retained_controls],
                           retained_operations=[row.to_payload() for row in self.retained_operations])
        return payload

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> CompositeDeletionFence:
        if not isinstance(payload, dict) or type(payload.get("version")) is not int:
            raise ValueError("invalid combined deletion manifest")
        version = payload["version"]
        fields = {"version", "canonical", "controls", "operations"}
        lists = ("controls", "operations")
        if version == 2:
            lists += ("retained_controls", "retained_operations")
            fields.update(lists)
        if (version not in (1, 2) or set(payload) != fields
                or any(not isinstance(payload[key], list) or len(payload[key]) > _MAX_RECEIPTS
                       for key in lists)
                or (version == 2 and not (payload["retained_controls"] or payload["retained_operations"]))):
            raise ValueError("invalid combined deletion manifest")
        try:
            return cls(CanonicalDeletionFence.from_payload(payload["canonical"]),
                       tuple(RetiredControlRecord.from_payload(row) for row in payload["controls"]),
                       tuple(RetiredOperationRecord.from_payload(row) for row in payload["operations"]),
                       tuple(RetainedReceiptCommitment.from_payload(row)
                             for row in payload.get("retained_controls", ())),
                       tuple(RetainedReceiptCommitment.from_payload(row)
                             for row in payload.get("retained_operations", ())))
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


def _retained_input(rows, commitments, keys, sid):
    """Validate all retained input before writing any destination bytes."""
    if len(rows) != len(commitments) or len(rows) > _MAX_RECEIPTS:
        raise CompositeDeletionError("retained input inventory is incomplete")
    wanted = {item.receipt_id: item.row_sha256 for item in commitments}
    result = []
    total = 0
    try:
        for row in rows:
            values = _validated_retained_row(row, keys, sid)
            # Copy immutable scalar values before hashing to avoid retaining
            # any caller-owned mutable mapping in the staged SQL input.
            encoded = stable_json_dumps(dict(zip(keys, values))).encode("utf-8")
            total += len(encoded)
            if (len(encoded) > _MAX_RECEIPT_BYTES or total > _MAX_BYTES
                    or wanted.pop(values[0], None) != hashlib.sha256(encoded).hexdigest()):
                raise CompositeDeletionError("retained input differs from its reviewed commitment")
            result.append(values)
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        raise CompositeDeletionError("retained input is invalid") from None
    if wanted:
        raise CompositeDeletionError("retained input inventory is incomplete")
    return tuple(sorted(result, key=lambda row:row[0]))


def _check_receipt_references(value, controls, operations):
    """Known typed receipt references must not point into retired payloads."""
    if isinstance(value, list):
        for item in value:
            _check_receipt_references(item, controls, operations)
    elif isinstance(value, dict):
        for kind, retired in (("control", controls), ("operation", operations)):
            for key in (kind + "_id", "source_" + kind + "_id"):
                identity = value.get(key)
                if isinstance(identity, str) and identity in retired:
                    raise CompositeDeletionError("retained data refers to a retired receipt")
            for key in (kind + "_ids", "source_" + kind + "_ids"):
                identities = value.get(key)
                if isinstance(identities, list) and any(
                        isinstance(identity, str) and identity in retired for identity in identities):
                    raise CompositeDeletionError("retained data refers to retired receipts")
        for item in value.values():
            _check_receipt_references(item, controls, operations)


def _validate_mixed_receipt_relationships(events, expected, controls, operations):
    """Check relationships independently of individual row commitments.

    The legacy all-retired v1 format remains an exact independently reviewed
    terminal inventory. In v2, surviving acceptance events and linked
    operations must agree with the retained and retired receipt dispositions.
    This checks known internal relationships, not the completeness of the
    original review or semantic copy closure outside the candidate.
    """
    if not (expected.retained_controls or expected.retained_operations):
        return
    sid = expected.canonical.session_id
    kept_controls = {row[0]:dict(zip(_CONTROL_KEYS,row)) for row in controls}
    kept_operations = {row[0]:dict(zip(_OPERATION_KEYS,row)) for row in operations}
    retired_controls = {row.receipt.control_id:row.receipt.status for row in expected.controls}
    retired_operations = {row.receipt.operation_id:row.receipt.status for row in expected.operations}
    accepted = set()

    for event in events:
        _check_receipt_references(event.payload, retired_controls, retired_operations)
        _check_receipt_references(event.metadata, retired_controls, retired_operations)
        if event.event_type not in _CONTROL_ACCEPTANCE_EVENT_TYPES:
            continue
        identity = event.payload.get("control_id")
        row = kept_controls.get(identity) if isinstance(identity,str) else None
        if (row is None or identity in accepted or row["status"]!="processed"
                or event.event_type!="control_message_processed"
                or event.payload.get("session_id")!=sid
                or event.payload.get("message")!=row["message"]):
            raise CompositeDeletionError("surviving control acceptance conflicts with reviewed receipts")
        accepted.add(identity)
    if accepted != {identity for identity,row in kept_controls.items() if row["status"]=="processed"}:
        raise CompositeDeletionError("retained processed control lacks surviving exact acceptance")

    for rows,field in ((kept_controls,"authority_json"),(kept_operations,"result_json")):
        for row in rows.values():
            _check_receipt_references(row, retired_controls, retired_operations)
            if row[field] is not None:
                _check_receipt_references(_strict_receipt_json(row[field]),
                                          retired_controls, retired_operations)

    def linked_control(operation_id):
        return "voiceop-"+hashlib.sha256(operation_id.encode("utf-8")).hexdigest()

    for identity,row in kept_operations.items():
        linked = linked_control(identity)
        if linked in retired_controls:
            raise CompositeDeletionError("retained operation links to retired control")
        control = kept_controls.get(linked)
        if control is not None and control["message"]!=row["message"]:
            raise CompositeDeletionError("retained operation and linked control payload differ")
        if row["status"]=="completed" and (control is None or control["status"]!="processed"):
            raise CompositeDeletionError("retained completed operation lacks processed control")
    for identity,status in retired_operations.items():
        linked = linked_control(identity)
        if linked in kept_controls:
            raise CompositeDeletionError("retired operation links to retained control")
        if status=="completed" and retired_controls.get(linked)!="processed":
            raise CompositeDeletionError("retired completed operation lacks retired processed control")


def stage_composite_deletion_candidate(
    destination: Path, events: Sequence[HistoryEvent], expected: CompositeDeletionFence,
    *, retained_controls: Sequence[dict] = (), retained_operations: Sequence[dict] = (),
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
    controls = _retained_input(retained_controls, expected.retained_controls,
                               _CONTROL_KEYS, expected.canonical.session_id)
    operations = _retained_input(retained_operations, expected.retained_operations,
                                 _OPERATION_KEYS, expected.canonical.session_id)
    try:
        _validate_mixed_receipt_relationships(events, expected, controls, operations)
    except (ValueError,TypeError,KeyError,RecursionError):
        raise CompositeDeletionError("candidate receipt relationships are unverified") from None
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
        db.executemany("INSERT INTO control_messages VALUES (?,?,?,?,?,?,?,?,?,?)", controls)
    with _new_database(root / "derived_embeddings.sqlite3") as db:
        db.executemany("INSERT INTO excluded_history_sequences VALUES (?,?)",
                       _exclusion_rows(expected))
    with _new_database(root / "orchestrator_operations.sqlite3") as db:
        db.executemany("INSERT INTO operations VALUES (?,?,?,?,?,?,?,?,?,0)",
                       (row[:-1] for row in _operation_rows(expected)))
        db.execute("UPDATE operations SET payload_retired=1")
        db.executemany("INSERT INTO operations VALUES (?,?,?,?,?,?,?,?,?,?)", operations)
    require_composite_deletion_candidate(root, expected)


def _file_stamp(path: Path, *, directory: bool, max_bytes: int = 0):
    st = path.lstat()
    if (st.st_uid != os.getuid() or st.st_mode & 0o077
            or (not stat.S_ISDIR(st.st_mode) if directory
                else (not stat.S_ISREG(st.st_mode) or st.st_nlink != 1
                      or st.st_size > max_bytes))):
        raise CompositeDeletionError("candidate contains unsafe or unsupported storage")
    return (st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _exact_database_digest(path: Path, expected_stamp):
    """Stream a closed bounded database, without following a file symlink."""
    if _file_stamp(path,directory=False,max_bytes=_MAX_DB_BYTES)!=expected_stamp:
        raise CompositeDeletionError("original database changed")
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,"rb") as stream:
        def identity():
            st=os.fstat(stream.fileno())
            if (not stat.S_ISREG(st.st_mode) or st.st_uid!=os.getuid()
                    or st.st_nlink!=1 or st.st_mode & 0o077):
                raise CompositeDeletionError("unsafe original database")
            return (st.st_dev,st.st_ino,st.st_mode,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
        if identity()!=expected_stamp:
            raise CompositeDeletionError("original database changed during open")
        h=hashlib.sha256()
        total=0
        while chunk:=stream.read(1024*1024):
            total+=len(chunk)
            if total>expected_stamp[3]:
                raise CompositeDeletionError("original database grew during review")
            h.update(chunk)
        if total!=expected_stamp[3] or identity()!=expected_stamp:
            raise CompositeDeletionError("original database changed during read")
    if _file_stamp(path,directory=False,max_bytes=_MAX_DB_BYTES)!=expected_stamp:
        raise CompositeDeletionError("original database changed after read")
    return h.hexdigest()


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


def _require_receipt_rows(db, table, keys, retired_rows, commitments, sid):
    """Verify every retired and retained row exactly, without repair."""
    retired = {row[0]:row for row in retired_rows}
    retained = {row.receipt_id:row.row_sha256 for row in commitments}
    total = 0
    verified = []
    sql = "SELECT " + ",".join(keys) + " FROM " + table + " ORDER BY " + keys[0]
    for actual in db.execute(sql):
        actual = tuple(actual)
        identity = actual[0]
        if identity in retired:
            wanted = retired.pop(identity)
            if actual != wanted or any(type(a) is not type(b) for a,b in zip(actual,wanted)):
                raise CompositeDeletionError("candidate retired receipt differs from trusted fence")
        elif identity in retained:
            row = dict(zip(keys, actual))
            _validated_retained_row(row, keys, sid)
            encoded = stable_json_dumps(row).encode("utf-8")
            total += len(encoded)
            if (len(encoded) > _MAX_RECEIPT_BYTES or total > _MAX_BYTES
                    or hashlib.sha256(encoded).hexdigest() != retained.pop(identity)):
                raise CompositeDeletionError("candidate retained receipt differs from trusted fence")
            verified.append(actual)
        else:
            raise CompositeDeletionError("candidate contains unreviewed receipt")
    if retired or retained:
        raise CompositeDeletionError("candidate receipt inventory is incomplete")
    return tuple(verified)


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
            controls = _require_receipt_rows(db, "control_messages", _CONTROL_KEYS, _control_rows(expected),
                                             expected.retained_controls, expected.canonical.session_id)
        with _checked_snapshot(root / "derived_embeddings.sqlite3") as db:
            _require_rows(db, "SELECT * FROM excluded_history_sequences ORDER BY session_id,sequence",
                          _exclusion_rows(expected), "embedding exclusions")
            _require_rows(db, "SELECT * FROM embeddings", (), "embedding payloads")
            _require_rows(db, "SELECT * FROM indexed_sessions", (), "embedding cursor")
        with _checked_snapshot(root / "orchestrator_operations.sqlite3") as db:
            operations = _require_receipt_rows(db, "operations", _OPERATION_KEYS, _operation_rows(expected),
                                               expected.retained_operations, expected.canonical.session_id)
        _validate_mixed_receipt_relationships(events, expected, controls, operations)
        if before != _snapshot_tree(root, expected):
            raise CompositeDeletionError("candidate changed during verification")
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, RecursionError) as exc:
        raise CompositeDeletionError("candidate could not be verified") from None
