"""Offline restore admission for the two deletion-aware derived stores.

This is deliberately not a complete history deletion coordinator. The
manifest contains only identities and terminal outcomes, never message text,
content hashes or embeddings. A trusted current copy must be retained
independently of the snapshot being considered for restoration. The caller
must quiesce writers and coordinate all other source/derivative stores.
"""
from __future__ import annotations

import sqlite3
import stat
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Iterator

from swaag.control_retirement import (
    RetiredControl, ControlRetirementIncomplete, require_no_control_projections,
)
from swaag.embedding_index import _EMBEDDING_INDEX_MIGRATIONS
from swaag.history import _HISTORY_INDEX_MIGRATIONS
from swaag.orchestrator_operations import _OPERATION_MIGRATIONS, _TERMINAL_STATUSES
from swaag.sqlite_schema import apply_sqlite_migrations
from swaag.utils import validate_storage_identifier


class PrivacyRestoreError(RuntimeError):
    """The candidate does not prove preservation of the known deletion fence."""


@dataclass(frozen=True, order=True, slots=True)
class ExcludedHistorySequence:
    session_id: str
    sequence: int

    def __post_init__(self):
        validate_storage_identifier(self.session_id, label="session_id")
        if type(self.sequence) is not int or not 1 <= self.sequence < 2**63:
            raise ValueError("invalid excluded event sequence")


@dataclass(frozen=True, order=True, slots=True)
class RetiredOperation:
    operation_id: str
    session_id: str
    status: str
    cancel_requested: bool

    def __post_init__(self):
        if not isinstance(self.operation_id, str) or not re.fullmatch(
                r"[A-Za-z0-9_-]{1,160}", self.operation_id):
            raise ValueError("invalid retired operation identity")
        if not isinstance(self.session_id, str):
            raise ValueError("invalid retired operation session")
        if self.session_id:
            validate_storage_identifier(self.session_id, label="session_id")
        if (not isinstance(self.status, str) or self.status not in _TERMINAL_STATUSES
                or type(self.cancel_requested) is not bool):
            raise ValueError("invalid retired operation outcome")


@dataclass(frozen=True, slots=True)
class HistoryPrivacyFence:
    embedding_exclusions: tuple[ExcludedHistorySequence, ...]
    retired_operations: tuple[RetiredOperation, ...]

    def __post_init__(self):
        if (type(self.embedding_exclusions) is not tuple
                or any(not isinstance(item, ExcludedHistorySequence)
                       for item in self.embedding_exclusions)
                or len(set(self.embedding_exclusions)) != len(self.embedding_exclusions)):
            raise ValueError("invalid embedding exclusions")
        if (type(self.retired_operations) is not tuple
                or any(not isinstance(item, RetiredOperation) for item in self.retired_operations)
                or len({item.operation_id for item in self.retired_operations})
                   != len(self.retired_operations)):
            raise ValueError("invalid retired operation identities")

    def to_payload(self) -> dict[str, Any]:
        return {
            "version": 1,
            "embedding_exclusions": [
                {"session_id": row.session_id, "sequence": row.sequence}
                for row in sorted(self.embedding_exclusions)
            ],
            "retired_operations": [
                {"operation_id": row.operation_id, "session_id": row.session_id,
                 "status": row.status, "cancel_requested": row.cancel_requested}
                for row in sorted(self.retired_operations)
            ],
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> HistoryPrivacyFence:
        if (not isinstance(payload, dict)
                or set(payload) != {"version", "embedding_exclusions", "retired_operations"}
                or type(payload["version"]) is not int or payload["version"] != 1
                or not isinstance(payload["embedding_exclusions"], list)
                or not isinstance(payload["retired_operations"], list)):
            raise ValueError("invalid history privacy manifest")
        try:
            return cls(
                tuple(ExcludedHistorySequence(**row) for row in payload["embedding_exclusions"]),
                tuple(RetiredOperation(**row) for row in payload["retired_operations"]),
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid history privacy manifest") from exc


# Bound verification of an offline derivative-store snapshot. Larger stores
# require a separately designed bounded verification path, not implicit admission.
_MAX_SNAPSHOT_BYTES = 192 * 1024 * 1024


def _snapshot_stamp(path: Path) -> tuple:
    if path.resolve() != path:
        raise PrivacyRestoreError("candidate deletion-aware store is indirect")
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or not 0 < info.st_size <= _MAX_SNAPSHOT_BYTES):
        raise PrivacyRestoreError("candidate deletion-aware store has unsupported extent or links")
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = path.with_name(path.name + suffix)
        # Even an empty or dangling sidecar is outside the closed-file
        # snapshot contract. Never checkpoint, repair, or ignore it here.
        try:
            sidecar.lstat()
        except FileNotFoundError:
            continue
        raise PrivacyRestoreError("candidate deletion-aware store has an SQLite sidecar")
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink,
            info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _schema_rows(db: sqlite3.Connection) -> tuple:
    return tuple(tuple(row) for row in db.execute(
        "SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY type,name"
    ))


@contextmanager
def _snapshot(path: Path, migrations: tuple) -> Iterator[sqlite3.Connection]:
    """Admit a bounded, closed SQLite snapshot without writing or creating sidecars.

    The caller must independently quiesce all writers. These checks do not
    establish cross-store atomicity, physical erasure, or general restore
    authority. An unknown schema is not silently interpreted as safe.
    """
    path = path.absolute()
    try:
        before = _snapshot_stamp(path)
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only=ON")
            connection.execute("PRAGMA trusted_schema=OFF")
            connection.execute("BEGIN")
            if connection.execute("PRAGMA user_version").fetchone()[0] != len(migrations):
                raise PrivacyRestoreError("unsupported deletion-aware candidate schema")
            with closing(sqlite3.connect(":memory:")) as clean:
                apply_sqlite_migrations(clean, store_name=path.name, migrations=migrations)
                if _schema_rows(connection) != _schema_rows(clean):
                    raise PrivacyRestoreError("candidate store schema or write fences differ")
            pages = connection.execute("PRAGMA page_count").fetchone()[0]
            page_size = connection.execute("PRAGMA page_size").fetchone()[0]
            if pages * page_size != before[4]:
                raise PrivacyRestoreError("candidate database file extent is inconsistent")
            if [tuple(row) for row in connection.execute("PRAGMA integrity_check")] != [("ok",)]:
                raise PrivacyRestoreError("candidate database integrity failed")
            if path.name == "history.sqlite3":
                # FTS integrity-check uses a virtual-table command. Run it
                # only against a private in-memory copy, never the source.
                with closing(sqlite3.connect(":memory:")) as copy:
                    connection.backup(copy)
                    copy.execute("INSERT INTO events_fts(events_fts,rank) VALUES ('integrity-check',1)")
            yield connection
        if _snapshot_stamp(path) != before:
            raise PrivacyRestoreError("candidate deletion-aware store changed during verification")
    except (sqlite3.Error, OSError) as exc:
        raise PrivacyRestoreError("candidate deletion fence could not be verified") from exc


def capture_history_privacy_fence(root: Path) -> HistoryPrivacyFence:
    """Capture a content-free fence from quiescent, independently trusted stores."""
    root = Path(root)
    with _snapshot(root / "derived_embeddings.sqlite3", _EMBEDDING_INDEX_MIGRATIONS) as db:
        if db.execute("""SELECT 1 FROM embeddings e JOIN excluded_history_sequences x
            ON x.session_id=e.session_id AND x.sequence=e.sequence LIMIT 1""").fetchone():
            raise PrivacyRestoreError("an excluded history sequence retains an embedding")
        exclusions = tuple(ExcludedHistorySequence(row["session_id"], row["sequence"])
                           for row in db.execute(
                               "SELECT session_id,sequence FROM excluded_history_sequences "
                               "ORDER BY session_id,sequence"))
    with _snapshot(root / "orchestrator_operations.sqlite3", _OPERATION_MIGRATIONS) as db:
        if db.execute("""SELECT 1 FROM operations WHERE payload_retired=1 AND
            (message<>'' OR content_sha256<>'' OR result_json IS NOT NULL
             OR status NOT IN ('completed','canceled','outcome_unknown')
             OR cancel_requested NOT IN (0,1)) LIMIT 1""").fetchone():
            raise PrivacyRestoreError("a retired operation retains payload or invalid outcome")
        operations = tuple(RetiredOperation(
            row["operation_id"], row["session_id"], row["status"], bool(row["cancel_requested"]))
            for row in db.execute(
                "SELECT operation_id,session_id,status,cancel_requested FROM operations "
                "WHERE payload_retired=1 ORDER BY operation_id"))
    return HistoryPrivacyFence(exclusions, operations)


def require_history_privacy_fence(root: Path, expected: HistoryPrivacyFence) -> None:
    """Reject candidate rollback of known fences; perform no restore or deletion.

    The expected manifest must come from an independently trusted, current
    source outside this candidate. An old whole-root snapshot and old
    manifest together cannot establish freshness.
    """
    if not isinstance(expected, HistoryPrivacyFence):
        raise TypeError("independently trusted history privacy fence required")
    try:
        candidate = capture_history_privacy_fence(root)
    except (ValueError, TypeError) as exc:
        raise PrivacyRestoreError("invalid candidate deletion marker") from exc
    if not set(expected.embedding_exclusions) <= set(candidate.embedding_exclusions):
        raise PrivacyRestoreError("candidate would restore excluded history derivatives")
    if not set(expected.retired_operations) <= set(candidate.retired_operations):
        raise PrivacyRestoreError("candidate would restore retired operation payloads or outcomes")


@dataclass(frozen=True, slots=True)
class ControlRetirementFence:
    """Independent content-free receipt fence for the history/control store."""
    retired_controls: tuple[RetiredControl, ...]

    def __post_init__(self):
        if (type(self.retired_controls) is not tuple
                or any(not isinstance(item, RetiredControl) for item in self.retired_controls)
                or len({item.control_id for item in self.retired_controls})
                   != len(self.retired_controls)):
            raise ValueError("invalid retired control identities")

    def to_payload(self) -> dict[str, Any]:
        return {"version": 1, "retired_controls": [
            {"session_id": row.session_id, "control_id": row.control_id, "status": row.status}
            for row in sorted(self.retired_controls)]}

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> ControlRetirementFence:
        if (not isinstance(payload, dict) or set(payload) != {"version", "retired_controls"}
                or type(payload["version"]) is not int or payload["version"] != 1
                or not isinstance(payload["retired_controls"], list)):
            raise ValueError("invalid control retirement manifest")
        try:
            return cls(tuple(RetiredControl(**row) for row in payload["retired_controls"]))
        except (TypeError, ValueError):
            raise ValueError("invalid control retirement manifest") from None


def capture_control_retirement_fence(root: Path) -> ControlRetirementFence:
    """Verify quiescent receipt rows and absence of their known legacy copies.

    This checks the control ledger and two exact projection locations only.
    It does not admit a restored conversation for execution, erase storage
    media, or verify canonical and other cross-store deletion closure.
    """
    root = Path(root).absolute()
    if root.resolve() != root or root.is_symlink() or not root.is_dir():
        raise PrivacyRestoreError("control retirement candidate root is unavailable or indirect")
    try:
        with _snapshot(root / "history.sqlite3", _HISTORY_INDEX_MIGRATIONS) as db:
            if db.execute("""SELECT 1 FROM control_messages WHERE payload_retired=1 AND (
                message<>'' OR source<>'' OR authority_json<>'[]'
                OR status NOT IN ('processed','canceled')
                OR (status='processed' AND (processed_at IS NULL OR processed_at=''))
                OR (status='canceled' AND processed_at IS NOT NULL)) LIMIT 1""").fetchone():
                raise PrivacyRestoreError("retired control retains payload or invalid outcome")
            controls = tuple(RetiredControl(row["session_id"], row["control_id"], row["status"])
                             for row in db.execute(
                                 "SELECT session_id,control_id,status FROM control_messages "
                                 "WHERE payload_retired=1 ORDER BY control_id"))
            for receipt in controls:
                require_no_control_projections(root, receipt)
        return ControlRetirementFence(controls)
    except (ValueError, TypeError, ControlRetirementIncomplete, OSError):
        raise PrivacyRestoreError("candidate terminal control retirement is incomplete") from None


def require_control_retirement_fence(root: Path, expected: ControlRetirementFence) -> None:
    """Reject rollback of known retired receipt identities and outcomes.

    Use this in addition to the embedding/operation and canonical fences,
    with an independently retained trusted current manifest, never the
    candidate's own potentially obsolete copy.
    """
    if not isinstance(expected, ControlRetirementFence):
        raise TypeError("independently trusted control retirement fence required")
    actual = capture_control_retirement_fence(root)
    if not set(expected.retired_controls) <= set(actual.retired_controls):
        raise PrivacyRestoreError("candidate would restore retired controls or change their outcomes")
