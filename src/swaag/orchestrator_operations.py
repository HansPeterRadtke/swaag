"""Durable transport identity for the single authoritative orchestrator.

A started operation with an uncertain outcome is never replayed automatically.
Cancellation is a request, not a claim that a completed external effect was undone.
Payload retirement is a component of authorized deletion, never an authorization
or proof that all controlled copies of the original request have been erased.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from pathlib import Path

from swaag.events import DELETION_CANDIDATE_MANIFEST
from swaag.sqlite_schema import apply_sqlite_migrations, managed_sqlite_connection


_TERMINAL_STATUSES = frozenset({"completed", "canceled", "outcome_unknown"})
_OPERATION_MIGRATIONS = (
    (
        """CREATE TABLE IF NOT EXISTS operations (
            operation_id TEXT PRIMARY KEY, content_sha256 TEXT NOT NULL,
            message TEXT NOT NULL, status TEXT NOT NULL,
            session_id TEXT NOT NULL DEFAULT '', result_json TEXT,
            cancel_requested INTEGER NOT NULL DEFAULT 0,
            created REAL NOT NULL, updated REAL NOT NULL)""",
    ),
    (
        """ALTER TABLE operations ADD COLUMN payload_retired INTEGER NOT NULL
            DEFAULT 0 CHECK(payload_retired IN (0, 1))""",
        """CREATE TRIGGER retired_operation_shape
            BEFORE UPDATE ON operations
            WHEN NEW.payload_retired=1 AND (
                NEW.message<>'' OR NEW.content_sha256<>'' OR NEW.result_json IS NOT NULL
                OR OLD.status NOT IN ('completed','canceled','outcome_unknown')
                OR NEW.status IS NOT OLD.status OR NEW.session_id IS NOT OLD.session_id
                OR NEW.operation_id IS NOT OLD.operation_id
                OR NEW.cancel_requested IS NOT OLD.cancel_requested
                OR NEW.created IS NOT OLD.created)
            BEGIN SELECT RAISE(ABORT, 'retired operation cannot retain payload or change outcome'); END""",
        """CREATE TRIGGER retired_operation_immutable_update
            BEFORE UPDATE ON operations WHEN OLD.payload_retired=1 AND (
                NEW.payload_retired<>1 OR NEW.operation_id IS NOT OLD.operation_id
                OR NEW.status IS NOT OLD.status OR NEW.session_id IS NOT OLD.session_id
                OR NEW.cancel_requested IS NOT OLD.cancel_requested
                OR NEW.message<>'' OR NEW.content_sha256<>'' OR NEW.result_json IS NOT NULL
                OR NEW.created IS NOT OLD.created OR NEW.updated IS NOT OLD.updated)
            BEGIN SELECT RAISE(ABORT, 'retired operation is immutable'); END""",
        """CREATE TRIGGER retired_operation_immutable_delete
            BEFORE DELETE ON operations WHEN OLD.payload_retired=1
            BEGIN SELECT RAISE(ABORT, 'retired operation is immutable'); END""",
        """CREATE TRIGGER retired_operation_immutable_insert
            BEFORE INSERT ON operations
            WHEN NEW.payload_retired=1 OR EXISTS (
                SELECT 1 FROM operations
                WHERE operation_id=NEW.operation_id AND payload_retired=1)
            BEGIN SELECT RAISE(ABORT, 'retired operation cannot be inserted or replaced'); END""",
    ),
)


class OperationCanceled(RuntimeError):
    pass


class OperationPayloadRetired(RuntimeError):
    """The operation identity remains authoritative but its payload was removed."""


class OrchestratorOperations:
    def __init__(self, root: Path):
        self.path = Path(root) / "orchestrator_operations.sqlite3"
        self._candidate_quarantined = False
        self._require_not_deletion_candidate()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            apply_sqlite_migrations(
                db, store_name="orchestrator operations", migrations=_OPERATION_MIGRATIONS)

    def _require_not_deletion_candidate(self) -> None:
        if os.path.lexists(self.path.parent / DELETION_CANDIDATE_MANIFEST):
            self._candidate_quarantined = True
        if self._candidate_quarantined:
            raise RuntimeError("Staged history deletion candidate is quarantined")

    def connect(self):
        self._require_not_deletion_candidate()
        return managed_sqlite_connection(
            self.path, pragmas=("PRAGMA journal_mode=WAL", "PRAGMA synchronous=FULL"),
            before_open=self._require_not_deletion_candidate)

    @staticmethod
    def _validate_key(key: str) -> None:
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", key):
            raise ValueError("invalid operation_id")

    @staticmethod
    def _require_payload(row) -> None:
        if row["payload_retired"]:
            raise OperationPayloadRetired("operation payload retired; original outcome must not be replayed")

    @staticmethod
    def _row(db, key):
        row = db.execute("SELECT * FROM operations WHERE operation_id=?", (key,)).fetchone()
        if row is None:
            raise RuntimeError("operation ledger missing")
        return row

    def claim(self, key: str, message: str):
        self._validate_key(key)
        digest = hashlib.sha256(message.encode()).hexdigest()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM operations WHERE operation_id=?", (key,)).fetchone()
            if row:
                self._require_payload(row)
                if row["content_sha256"] and row["content_sha256"] != digest:
                    raise ValueError("operation_id content conflict")
                return False, self.decode(row)
            now = time.time()
            db.execute(
                """INSERT INTO operations(operation_id,content_sha256,message,status,created,updated)
                   VALUES(?,?,?,?,?,?)""",
                (key, digest, message, "accepted", now, now))
            return True, self.decode(self._row(db, key))

    @staticmethod
    def decode(row):
        if row is None:
            return None
        retired = bool(row["payload_retired"])
        result = {
            "operation_id": row["operation_id"], "status": row["status"],
            "session_id": row["session_id"], "cancel_requested": bool(row["cancel_requested"]),
            "result": None if retired else json.loads(row["result_json"]) if row["result_json"] else None,
        }
        if retired:
            result["payload_retired"] = True
        return result

    def get(self, key):
        with self.connect() as db:
            return self.decode(db.execute("SELECT * FROM operations WHERE operation_id=?", (key,)).fetchone())

    def activate(self, key, session_id):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._row(db, key)
            self._require_payload(row)
            if row["cancel_requested"]:
                raise OperationCanceled("orchestrator interruption requested")
            if row["status"] != "accepted":
                raise RuntimeError("operation cannot be activated again")
            if row["session_id"] and row["session_id"] != session_id:
                raise ValueError("operation is already bound to a different session")
            db.execute("UPDATE operations SET status=?,session_id=?,updated=? WHERE operation_id=?",
                       ("running", session_id, time.time(), key))
        self.check_cancellation(key)

    def bind_session(self, key, session_id):
        """Remember queued receipt ownership before an execution worker is free."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._row(db, key)
            self._require_payload(row)
            if row["session_id"] and row["session_id"] != session_id:
                raise ValueError("operation is already bound to a different session")
            if row["status"] in _TERMINAL_STATUSES:
                if row["session_id"] == session_id:
                    return
                raise RuntimeError("terminal operation cannot acquire a new session")
            db.execute("UPDATE operations SET session_id=?,updated=? WHERE operation_id=?",
                       (session_id, time.time(), key))

    def check_cancellation(self, key):
        with self.connect() as db:
            row = self._row(db, key)
            self._require_payload(row)
            if row["cancel_requested"]:
                raise OperationCanceled("orchestrator interruption requested")

    def finish(self, key, status, result=None):
        if status not in _TERMINAL_STATUSES:
            raise ValueError("invalid terminal operation status")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._row(db, key)
            self._require_payload(row)
            if row["status"] in _TERMINAL_STATUSES:
                if row["status"] == status and self.decode(row)["result"] == result:
                    return
                raise RuntimeError("terminal operation outcome cannot be overwritten")
            db.execute("UPDATE operations SET status=?,result_json=?,updated=? WHERE operation_id=?",
                       (status, json.dumps(result, ensure_ascii=False) if result is not None else None,
                        time.time(), key))

    def cancel(self, key):
        self._validate_key(key)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM operations WHERE operation_id=?", (key,)).fetchone()
            if row is not None and row["status"] in _TERMINAL_STATUSES:
                return self.decode(row)
            now = time.time()
            db.execute("""INSERT OR IGNORE INTO operations
                (operation_id,content_sha256,message,status,cancel_requested,created,updated)
                VALUES(?,?,?,'canceled',1,?,?)""", (key, "", "", now, now))
            db.execute("""UPDATE operations SET cancel_requested=1,updated=?
                WHERE operation_id=? AND status IN ('accepted','running')""", (time.time(), key))
            return self.decode(self._row(db, key))

    def retire_terminal_payload(self, key: str, *, expected_session_id: str,
                                expected_status: str) -> dict:
        """Erase this terminal ledger payload, preserving non-replay authority.

        Internal deletion-coordinator primitive only. The caller must verify
        the owner's exact deletion authorization, the derivative dependency
        closure, and quiescence of all live consumers. This is not a full
        history deletion or secure physical erasure operation.
        """
        self._validate_key(key)
        if expected_status not in _TERMINAL_STATUSES:
            raise ValueError("only a terminal operation payload can be retired")
        with self.connect() as db:
            db.execute("PRAGMA secure_delete=ON")
            db.execute("BEGIN IMMEDIATE")
            row = self._row(db, key)
            if row["session_id"] != expected_session_id or row["status"] != expected_status:
                raise ValueError("operation identity or terminal outcome changed")
            if not row["payload_retired"]:
                db.execute("""UPDATE operations SET message='', content_sha256='',
                    result_json=NULL, payload_retired=1, updated=? WHERE operation_id=?""",
                    (time.time(), key))
            return self.decode(self._row(db, key))
