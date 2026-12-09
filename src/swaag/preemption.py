from __future__ import annotations

from contextlib import AbstractContextManager

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from swaag.history_quarantine import DeletionCandidateGuard
from swaag.sqlite_schema import apply_sqlite_migrations, managed_sqlite_connection
from swaag.utils import new_id, sha256_text, utc_now_iso


_PREEMPTION_STORE_MIGRATIONS = (
    (
        """
        CREATE TABLE IF NOT EXISTS active_calls (
            session_id TEXT PRIMARY KEY,
            call_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            request_json TEXT NOT NULL,
            request_sha256 TEXT NOT NULL,
            started_at TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS preemptions (
            preemption_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            call_id TEXT NOT NULL,
            message TEXT NOT NULL,
            source TEXT NOT NULL,
            status TEXT NOT NULL,
            target_changed INTEGER NOT NULL DEFAULT 0,
            reply TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS preemptions_call_status
        ON preemptions(call_id, status, created_at)
        """,
        """
        CREATE TABLE IF NOT EXISTS run_cancellations (
            session_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            reason TEXT NOT NULL,
            status TEXT NOT NULL,
            requested_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (session_id, run_id)
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS run_cancellations_status
        ON run_cancellations(status, requested_at)
        """,
    ),
)


class ModelCallPreempted(RuntimeError):
    """Raised when a live model request is intentionally cancelled for communication."""


class ModelCallStateChanged(RuntimeError):
    """Raised when communication changed target state, so a stale request must not replay."""


class RunCancellationRequested(RuntimeError):
    """Raised when a durable cancellation request stops the active worker run."""


@dataclass(slots=True, frozen=True)
class ActiveModelCall:
    session_id: str
    call_id: str
    kind: str
    request_json: str
    request_sha256: str
    started_at: str

    @property
    def request(self) -> dict[str, Any]:
        value = json.loads(self.request_json)
        if not isinstance(value, dict):
            raise ValueError("active model request must be a JSON object")
        return value


@dataclass(slots=True, frozen=True)
class PreemptionRequest:
    preemption_id: str
    session_id: str
    call_id: str
    message: str
    source: str
    status: str
    target_changed: bool
    reply: str | None
    created_at: str
    updated_at: str


@dataclass(slots=True, frozen=True)
class RunCancellation:
    session_id: str
    run_id: str
    reason: str
    status: str
    requested_at: str
    updated_at: str


class ModelPreemptionCoordinator:
    """Durable cross-process coordinator for main-call preemption and exact replay."""

    def __init__(self, root: Path):
        self.path = Path(root).expanduser() / "model_preemption.sqlite3"
        self._deletion_guard = DeletionCandidateGuard(self.path.parent)
        self._deletion_guard.require()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            apply_sqlite_migrations(
                connection,
                store_name="model preemption store",
                migrations=_PREEMPTION_STORE_MIGRATIONS,
            )

    def _connect(self) -> AbstractContextManager[sqlite3.Connection]:
        self._deletion_guard.require()
        return managed_sqlite_connection(
            self.path,
            before_open=self._deletion_guard.require,
            pragmas=('PRAGMA journal_mode=WAL', 'PRAGMA synchronous=FULL', 'PRAGMA busy_timeout=30000'),
        )

    @staticmethod
    def _request_json(request: dict[str, Any]) -> str:
        # This is the actual outbound request and its exact replay, not a
        # canonicalized comparison. Schema property order affects constrained
        # decoding; sorting it here also defeats the model cache's order guard.
        return json.dumps(request, ensure_ascii=True, separators=(",", ":"))

    def register_active(self, session_id: str, call_id: str, kind: str, request: dict[str, Any]) -> ActiveModelCall:
        request_json = self._request_json(request)
        row = ActiveModelCall(
            session_id=session_id,
            call_id=call_id,
            kind=kind,
            request_json=request_json,
            request_sha256=sha256_text(request_json),
            started_at=utc_now_iso(),
        )
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO active_calls(session_id,call_id,kind,request_json,request_sha256,started_at)
                VALUES(?,?,?,?,?,?)
                ON CONFLICT(session_id) DO UPDATE SET
                    call_id=excluded.call_id,
                    kind=excluded.kind,
                    request_json=excluded.request_json,
                    request_sha256=excluded.request_sha256,
                    started_at=excluded.started_at
                """,
                (row.session_id, row.call_id, row.kind, row.request_json, row.request_sha256, row.started_at),
            )
        return row

    def clear_active(self, session_id: str, call_id: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM active_calls WHERE session_id=? AND call_id=?", (session_id, call_id))

    def active_call(self, session_id: str) -> ActiveModelCall | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM active_calls WHERE session_id=?", (session_id,)).fetchone()
        return ActiveModelCall(**dict(row)) if row else None

    def request_run_cancellation(
        self,
        session_id: str,
        run_id: str,
        *,
        reason: str,
    ) -> RunCancellation:
        if not session_id or not run_id:
            raise ValueError("session_id and run_id are required for cancellation")
        now = utc_now_iso()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO run_cancellations(
                    session_id, run_id, reason, status, requested_at, updated_at
                ) VALUES (?, ?, ?, 'requested', ?, ?)
                ON CONFLICT(session_id, run_id) DO UPDATE SET
                    reason=excluded.reason,
                    status=CASE
                        WHEN run_cancellations.status='completed' THEN run_cancellations.status
                        ELSE 'requested'
                    END,
                    updated_at=excluded.updated_at
                """,
                (session_id, run_id, reason, now, now),
            )
        item = self.run_cancellation(session_id, run_id)
        if item is None:
            raise RuntimeError("failed to persist run cancellation")
        return item

    def run_cancellation(self, session_id: str, run_id: str) -> RunCancellation | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM run_cancellations WHERE session_id=? AND run_id=?",
                (session_id, run_id),
            ).fetchone()
        return RunCancellation(**dict(row)) if row is not None else None

    def cancellation_requested(self, session_id: str, run_id: str) -> bool:
        item = self.run_cancellation(session_id, run_id)
        return item is not None and item.status == "requested"

    def complete_run_cancellation(self, session_id: str, run_id: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE run_cancellations
                SET status='completed', updated_at=?
                WHERE session_id=? AND run_id=? AND status='requested'
                """,
                (utc_now_iso(), session_id, run_id),
            )

    def request_preemption(self, session_id: str, message: str, *, source: str = "communication") -> PreemptionRequest | None:
        active = self.active_call(session_id)
        if active is None:
            return None
        now = utc_now_iso()
        preemption_id = new_id("preemption")
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO preemptions(
                    preemption_id,session_id,call_id,message,source,status,target_changed,reply,created_at,updated_at
                ) VALUES(?,?,?,?,?,'requested',0,NULL,?,?)
                """,
                (preemption_id, session_id, active.call_id, message, source, now, now),
            )
        return self.get(preemption_id)

    def pending_for_call(self, session_id: str, call_id: str) -> PreemptionRequest | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM preemptions
                WHERE session_id=? AND call_id=? AND status='requested'
                ORDER BY created_at, preemption_id LIMIT 1
                """,
                (session_id, call_id),
            ).fetchone()
        return self._row(row)

    def get(self, preemption_id: str) -> PreemptionRequest | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM preemptions WHERE preemption_id=?", (preemption_id,)).fetchone()
        return self._row(row)

    @staticmethod
    def _row(row: sqlite3.Row | None) -> PreemptionRequest | None:
        if row is None:
            return None
        payload = dict(row)
        payload["target_changed"] = bool(payload["target_changed"])
        return PreemptionRequest(**payload)

    def _set(self, preemption_id: str, status: str, *, target_changed: bool | None = None, reply: str | None = None) -> None:
        with self._connect() as connection:
            current = connection.execute("SELECT target_changed,reply FROM preemptions WHERE preemption_id=?", (preemption_id,)).fetchone()
            if current is None:
                raise FileNotFoundError(f"Unknown preemption id: {preemption_id}")
            changed = bool(current["target_changed"]) if target_changed is None else bool(target_changed)
            effective_reply = current["reply"] if reply is None else reply
            connection.execute(
                "UPDATE preemptions SET status=?,target_changed=?,reply=?,updated_at=? WHERE preemption_id=?",
                (status, int(changed), effective_reply, utc_now_iso(), preemption_id),
            )

    def mark_interrupted(self, preemption_id: str) -> None:
        self._set(preemption_id, "interrupted")

    def mark_assistant_running(self, preemption_id: str) -> None:
        self._set(preemption_id, "assistant_running")

    def complete(self, preemption_id: str, *, target_changed: bool, reply: str | None = None) -> None:
        self._set(preemption_id, "completed", target_changed=target_changed, reply=reply)

    def fail(self, preemption_id: str, reply: str) -> None:
        self._set(preemption_id, "failed", reply=reply)

    def fail_if_requested(self, preemption_id: str, reply: str) -> PreemptionRequest:
        """Fail only an unresolved request without clobbering a concurrent interruption."""
        with self._connect() as connection:
            current = connection.execute(
                "SELECT * FROM preemptions WHERE preemption_id=?",
                (preemption_id,),
            ).fetchone()
            if current is None:
                raise FileNotFoundError(f"Unknown preemption id: {preemption_id}")
            if current["status"] == "requested":
                connection.execute(
                    """
                    UPDATE preemptions
                    SET status='failed', reply=?, updated_at=?
                    WHERE preemption_id=? AND status='requested'
                    """,
                    (reply, utc_now_iso(), preemption_id),
                )
        item = self.get(preemption_id)
        if item is None:
            raise FileNotFoundError(f"Unknown preemption id: {preemption_id}")
        return item

    def wait_for_status(self, preemption_id: str, statuses: set[str], *, timeout_seconds: float, poll_seconds: float = 0.02) -> PreemptionRequest:
        deadline = time.monotonic() + max(0.01, timeout_seconds)
        while True:
            item = self.get(preemption_id)
            if item is None:
                raise FileNotFoundError(f"Unknown preemption id: {preemption_id}")
            if item.status in statuses:
                return item
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for preemption {preemption_id} status in {sorted(statuses)}; current={item.status}")
            time.sleep(max(0.005, poll_seconds))
