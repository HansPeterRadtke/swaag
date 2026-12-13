from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager, nullcontext

import contextvars
import json
import math
import os
import sqlite3
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from swaag.progress import worker_progress
from swaag.session_lock import (
    SessionExecutionReservation,
    session_control_lock,
    session_execution_lock,
    try_reserve_session_execution,
    worker_lifecycle_lock,
)
from swaag.capacity import positive_capacity, require_capacity
from swaag.delegated_tools import DelegatedToolInputRequired
from swaag.preemption import ModelCallStateChanged, RunCancellationRequested
from swaag.runtime import AgentRuntime
from swaag.history import recorded_model_replay_failure
from swaag.events import HISTORY_DELETION_GAP
from swaag.scheduler import WakeupStore
from swaag.history_quarantine import DeletionCandidateGuard
from swaag.sqlite_schema import apply_sqlite_migrations, managed_sqlite_connection
from swaag.structured_output import (
    CallerOutputSpec,
    merge_caller_output,
    prepare_caller_output_spec,
)
from swaag.telemetry import worker_telemetry_context
from swaag.types import AttachmentReference, HistoryEvent
from swaag.utils import new_id, stable_json_dumps, utc_now_iso


WORKER_TERMINAL_STATES = frozenset({"completed", "failed", "canceled"})
WORKER_RESUMABLE_STATES = frozenset({"failed", "canceled", "input_required", "completed"})
WORKER_ACTIVE_STATES = frozenset({"queued", "working", "cancellation_requested"})
WORKER_COMPLETION_MODES = frozenset({"natural", "continuous"})
WORKER_PRESENTATION_MODES = frozenset({"visual", "audio"})
_CONTINUOUS_WORKER_CONTROL = (
    "This worker has explicit continuous completion mode. Treat the previous cycle's "
    "result as provisional, reassess the original objective and authoritative evidence, "
    "and choose the next materially useful improvement, verification, research step, or "
    "experiment. Do not merely restate the provisional result. The worker remains active "
    "until an explicit cancellation or a genuinely blocking question."
)
WORKER_STREAM_EVENT_TYPES = frozenset(
    {
        "agent_question",
        "agent_question_resolved",
        "agent_question_revised",
        "agent_question_revision_rejected",
        "agent_progress",
        "agent_status",
        "assistant_progress",
        "artifact_created",
        "shared_state_updated",
        "tool_called",
        "tool_error",
        "tool_result",
    }
)
_WORKER_STORE_MIGRATIONS = (
    (
        """
        CREATE TABLE IF NOT EXISTS workers (
            worker_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL UNIQUE,
            objective TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            started_at TEXT,
            completed_at TEXT,
            archived_at TEXT,
            result TEXT,
            error TEXT,
            run_count INTEGER NOT NULL DEFAULT 0
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS workers_status_updated
        ON workers(status, updated_at, worker_id)
        """,
        """
        CREATE TABLE IF NOT EXISTS worker_events (
            worker_id TEXT NOT NULL,
            sequence INTEGER NOT NULL,
            event_id TEXT NOT NULL UNIQUE,
            timestamp TEXT NOT NULL,
            event_type TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            PRIMARY KEY (worker_id, sequence),
            FOREIGN KEY (worker_id) REFERENCES workers(worker_id)
        )
        """,
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS worker_history_cursors (
            worker_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            through_sequence INTEGER NOT NULL,
            FOREIGN KEY (worker_id) REFERENCES workers(worker_id)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS worker_history_links (
            worker_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            history_sequence INTEGER NOT NULL,
            history_event_id TEXT NOT NULL,
            history_event_hash TEXT NOT NULL,
            worker_event_id TEXT NOT NULL UNIQUE,
            PRIMARY KEY (worker_id, session_id, history_sequence),
            FOREIGN KEY (worker_id) REFERENCES workers(worker_id)
        )
        """,
    ),
    (
        """
        ALTER TABLE workers
        ADD COLUMN completion_mode TEXT NOT NULL DEFAULT 'natural'
        """,
    ),
    (
        """
        ALTER TABLE workers
        ADD COLUMN presentation_modes_json TEXT NOT NULL DEFAULT '[]'
        """,
    ),
    (
        """
        ALTER TABLE workers
        ADD COLUMN inference_weight REAL NOT NULL DEFAULT 1.0
        """,
    ),
    (
        """
        ALTER TABLE workers
        ADD COLUMN model_key TEXT NOT NULL DEFAULT 'default'
        """,
    ),
)


@dataclass(slots=True, frozen=True)
class WorkerRecord:
    worker_id: str
    session_id: str
    objective: str
    status: str
    created_at: str
    updated_at: str
    started_at: str | None
    completed_at: str | None
    archived_at: str | None
    result: str | None
    error: str | None
    run_count: int
    completion_mode: str
    presentation_modes: list[str]
    inference_weight: float = 1.0
    model_key: str = "default"


@dataclass(slots=True, frozen=True)
class WorkerEvent:
    event_id: str
    worker_id: str
    sequence: int
    timestamp: str
    event_type: str
    payload: dict[str, Any]


class _WorkerLifecycleChanged(RuntimeError):
    """The startup observation no longer names the current worker lifecycle."""


class _WorkerModelReplayBlocked(ValueError):
    """Canonical evidence explicitly forbids resuming an original request."""


class _WorkerToolReplayBlocked(ValueError):
    """Recorded uncertain original tool effect forbids automatic continuation."""


class WorkerStore:
    """Durable mechanical worker/task state, separate from semantic session history."""

    def __init__(self, root: Path, *, max_active_workers: int = 128):
        self.max_active_workers = positive_capacity(max_active_workers, "max_active_workers")
        self.path = Path(root).expanduser() / "workers.sqlite3"
        self._deletion_guard = DeletionCandidateGuard(self.path.parent)
        self._deletion_guard.require()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            apply_sqlite_migrations(
                connection,
                store_name="worker store",
                migrations=_WORKER_STORE_MIGRATIONS,
            )

    def _connect(self) -> AbstractContextManager[sqlite3.Connection]:
        self._deletion_guard.require()
        return managed_sqlite_connection(
            self.path,
            before_open=self._deletion_guard.require,
            pragmas=('PRAGMA journal_mode=WAL', 'PRAGMA synchronous=FULL', 'PRAGMA foreign_keys=ON', 'PRAGMA busy_timeout=30000'),
        )

    @staticmethod
    def _record(row: sqlite3.Row) -> WorkerRecord:
        payload = dict(row)
        raw_modes = json.loads(str(payload.pop("presentation_modes_json", "[]")))
        if not isinstance(raw_modes, list) or not all(
            isinstance(item, str) and item in WORKER_PRESENTATION_MODES
            for item in raw_modes
        ):
            raise RuntimeError("worker store contains invalid presentation modes")
        payload["presentation_modes"] = list(raw_modes)
        return WorkerRecord(**payload)

    @staticmethod
    def _event(row: sqlite3.Row) -> WorkerEvent:
        payload = dict(row)
        payload["payload"] = json.loads(str(payload.pop("payload_json")))
        return WorkerEvent(**payload)

    def create(
        self,
        session_id: str,
        objective: str,
        *,
        output_spec: CallerOutputSpec | None = None,
        completion_mode: str = "natural",
        presentation_modes: list[str] | None = None,
        inference_weight: float = 1.0,
        model_key: str = "default",
    ) -> WorkerRecord:
        text = objective
        if not text.strip():
            raise ValueError("worker objective must not be empty")
        mode = str(completion_mode).strip()
        if mode not in WORKER_COMPLETION_MODES:
            raise ValueError(
                "worker completion_mode must be one of "
                f"{sorted(WORKER_COMPLETION_MODES)}"
            )
        requested_presentations = sorted(set(presentation_modes or []))
        unknown_presentations = (
            set(requested_presentations) - WORKER_PRESENTATION_MODES
        )
        if unknown_presentations:
            raise ValueError(
                "worker presentation_modes must contain only visual and/or audio"
            )
        inference_weight = self._validate_inference_weight(inference_weight)
        model_key = str(model_key).strip() or "default"
        worker_id = new_id("worker")
        now = utc_now_iso()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                INSERT INTO workers(
                    worker_id, session_id, objective, status, created_at, updated_at,
                    completion_mode, presentation_modes_json, inference_weight, model_key
                ) VALUES (?, ?, ?, 'created', ?, ?, ?, ?, ?, ?)
                """,
                (
                    worker_id,
                    session_id,
                    text,
                    now,
                    now,
                    mode,
                    stable_json_dumps(requested_presentations, indent=None),
                    inference_weight,
                    model_key,
                ),
            )
            self._append_event(
                connection,
                worker_id,
                "worker_created",
                {
                    "session_id": session_id,
                    "objective": text,
                    "status": "created",
                    "completion_mode": mode,
                    "presentation_modes": requested_presentations,
                    "inference_weight": inference_weight,
                    "model_key": model_key,
                    "caller_output_spec": (
                        output_spec.payload() if output_spec is not None else None
                    ),
                },
                timestamp=now,
            )
            connection.commit()
        return self.get(worker_id)

    def get(self, worker_id: str) -> WorkerRecord:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM workers WHERE worker_id=?", (worker_id,)
            ).fetchone()
        if row is None:
            raise FileNotFoundError(f"Unknown worker: {worker_id}")
        return self._record(row)

    def find_by_session(self, session_id: str) -> WorkerRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM workers WHERE session_id=?", (session_id,)
            ).fetchone()
        return None if row is None else self._record(row)

    def snapshot_with_event_cursor(
        self, worker_id: str, *, submission_id: str | None = None,
    ) -> tuple[WorkerRecord, int]:
        """Read state/cursor atomically; optionally require the exact queue admission."""
        with self._connect() as connection:
            connection.execute("BEGIN")
            row = connection.execute(
                "SELECT * FROM workers WHERE worker_id=?", (worker_id,)
            ).fetchone()
            if row is None:
                raise FileNotFoundError(f"Unknown worker: {worker_id}")
            cursor = connection.execute(
                "SELECT COALESCE(MAX(sequence), 0) FROM worker_events WHERE worker_id=?",
                (worker_id,),
            ).fetchone()
            if submission_id is not None:
                latest = connection.execute(
                    "SELECT json_extract(payload_json, '$.submission_id') "
                    "FROM worker_events WHERE worker_id=? "
                    "AND json_type(payload_json, '$.to_status') IS NOT NULL "
                    "ORDER BY sequence DESC LIMIT 1",
                    (worker_id,),
                ).fetchone()
                if latest is None or latest[0] != submission_id:
                    raise _WorkerLifecycleChanged("Worker queue admission was superseded")
            return self._record(row), int(cursor[0])

    def list(
        self,
        *,
        statuses: Iterable[str] | None = None,
        include_archived: bool = False,
    ) -> list[WorkerRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        status_values = sorted({str(item) for item in statuses or () if str(item)})
        if status_values:
            clauses.append("status IN (" + ",".join("?" for _ in status_values) + ")")
            params.extend(status_values)
        if not include_archived:
            clauses.append("archived_at IS NULL")
        sql = "SELECT * FROM workers"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at, worker_id"
        with self._connect() as connection:
            return [self._record(row) for row in connection.execute(sql, params)]

    def events(self, worker_id: str, *, after_sequence: int = 0) -> list[WorkerEvent]:
        self.get(worker_id)
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT event_id, worker_id, sequence, timestamp, event_type, payload_json
                FROM worker_events
                WHERE worker_id=? AND sequence>?
                ORDER BY sequence
                """,
                (worker_id, max(0, int(after_sequence))),
            ).fetchall()
        return [self._event(row) for row in rows]

    def append_event(
        self, worker_id: str, event_type: str, payload: dict[str, Any]
    ) -> WorkerEvent:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute(
                "SELECT 1 FROM workers WHERE worker_id=?", (worker_id,)
            ).fetchone() is None:
                raise FileNotFoundError(f"Unknown worker: {worker_id}")
            event = self._append_event(connection, worker_id, event_type, payload)
            connection.commit()
        return event

    def history_cursor(self, worker_id: str) -> int:
        self.get(worker_id)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT through_sequence FROM worker_history_cursors WHERE worker_id=?",
                (worker_id,),
            ).fetchone()
        return 0 if row is None else int(row[0])

    def sync_history_references(
        self,
        worker_id: str,
        session_id: str,
        events: Iterable[HistoryEvent],
    ) -> list[WorkerEvent]:
        """Project a verified, contiguous canonical slice without skipping events.

        The caller supplies authoritative events from HistoryStore. This
        boundary checks their session, sequence and within-batch linkage,
        not their original payload authority. An overlapping batch is
        permitted for concurrent readers, but already projected references
        must match exactly; an inconsistent cursor is not repaired here.
        """
        source_events = list(events)
        if not source_events:
            return []
        previous = None
        for source in source_events:
            if (not isinstance(source, HistoryEvent)
                    or source.session_id != session_id
                    or type(source.sequence) is not int or source.sequence < 1
                    or source.event_type == HISTORY_DELETION_GAP
                    or (source.sequence == 1 and source.prev_hash is not None)
                    or (previous is not None and (
                        source.sequence != previous.sequence + 1
                        or source.prev_hash != previous.hash))):
                raise ValueError("Worker history slice is mixed, gapped or reordered")
            previous = source
        appended: list[WorkerEvent] = []
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT session_id FROM workers WHERE worker_id=?", (worker_id,)
            ).fetchone()
            if row is None:
                raise FileNotFoundError(f"Unknown worker: {worker_id}")
            if row[0] != session_id:
                raise ValueError(f"Worker {worker_id} does not own session {session_id}")
            cursor_row = connection.execute(
                "SELECT session_id,through_sequence FROM worker_history_cursors WHERE worker_id=?",
                (worker_id,),
            ).fetchone()
            through_sequence = 0 if cursor_row is None else cursor_row["through_sequence"]
            if (type(through_sequence) is not int or through_sequence < 0
                    or cursor_row is not None and cursor_row["session_id"] != session_id):
                raise RuntimeError("Worker history cursor identity is inconsistent")
            if source_events[0].sequence > through_sequence + 1:
                raise ValueError("Worker history slice skips its cursor")
            # Read the existing link range once, rather than issuing a
            # database query for every non-stream event in a large slice.
            existing_by_sequence = {}
            for linked_row in connection.execute(
                """
                SELECT l.history_sequence,l.session_id,l.history_event_id,l.history_event_hash,
                       e.worker_id,e.event_type,e.timestamp,e.payload_json
                FROM worker_history_links l
                LEFT JOIN worker_events e ON e.event_id=l.worker_event_id
                WHERE l.worker_id=? AND l.history_sequence BETWEEN ? AND ?
                """,
                (worker_id, source_events[0].sequence, source_events[-1].sequence),
            ):
                existing_by_sequence.setdefault(linked_row[0], []).append(tuple(linked_row)[1:])
            for source in source_events:
                source_sequence = source.sequence
                expected = {
                    "session_id": session_id,
                    "history_sequence": source_sequence,
                    "history_event_id": source.id,
                    "history_event_hash": source.hash,
                    "history_event_type": source.event_type,
                }
                existing = existing_by_sequence.get(source_sequence, ())
                stream_worthy = source.event_type in WORKER_STREAM_EVENT_TYPES
                if source_sequence <= through_sequence:
                    if not stream_worthy:
                        if existing:
                            raise RuntimeError("Unexpected worker history link within cursor")
                    elif (len(existing) != 1
                            or tuple(existing[0]) != (
                                session_id, source.id, source.hash, worker_id,
                                "worker_history_event", source.timestamp,
                                stable_json_dumps(expected, indent=None))):
                        raise RuntimeError("Existing worker history reference differs from verified slice")
                    continue
                if existing:
                    raise RuntimeError("Worker history link exists beyond cursor")
                if stream_worthy:
                    linked = self._append_event(
                        connection, worker_id, "worker_history_event",
                        expected, timestamp=source.timestamp,
                    )
                    connection.execute(
                        """
                        INSERT INTO worker_history_links(
                            worker_id, session_id, history_sequence,
                            history_event_id, history_event_hash, worker_event_id
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (worker_id, session_id, source_sequence, source.id,
                         source.hash, linked.event_id),
                    )
                    appended.append(linked)
                through_sequence = source_sequence
            connection.execute(
                """
                INSERT INTO worker_history_cursors(worker_id, session_id, through_sequence)
                VALUES (?, ?, ?)
                ON CONFLICT(worker_id) DO UPDATE SET
                    session_id=excluded.session_id,
                    through_sequence=MAX(
                        worker_history_cursors.through_sequence,
                        excluded.through_sequence
                    )
                """,
                (worker_id, session_id, through_sequence),
            )
            connection.commit()
        return appended

    @staticmethod
    def _validate_inference_weight(weight: Any) -> float:
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(weight)
            or weight <= 0
        ):
            raise ValueError("worker inference_weight must be finite and positive")
        return float(weight)

    def set_inference_weight(self, worker_id: str, weight: float) -> WorkerRecord:
        weight = self._validate_inference_weight(weight)
        now = utc_now_iso()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT inference_weight FROM workers WHERE worker_id=?", (worker_id,)
            ).fetchone()
            if row is None:
                raise FileNotFoundError(f"Unknown worker: {worker_id}")
            previous = float(row["inference_weight"])
            if previous == weight:
                return self.get(worker_id)
            connection.execute(
                "UPDATE workers SET inference_weight=?,updated_at=? WHERE worker_id=?",
                (weight, now, worker_id),
            )
            self._append_event(
                connection,
                worker_id,
                "worker_inference_weight_changed",
                {"previous": previous, "current": weight},
                timestamp=now,
            )
        return self.get(worker_id)

    def transition(
        self,
        worker_id: str,
        status: str,
        *,
        expected: Iterable[str] | None = None,
        result: str | None = None,
        error: str | None = None,
        increment_run_count: bool = False,
        event_type: str = "worker_status_changed",
        event_payload: dict[str, Any] | None = None,
        expected_status_cursor: int | None = None,
    ) -> WorkerRecord:
        now = utc_now_iso()
        expected_states = set(expected or ())
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM workers WHERE worker_id=?", (worker_id,)
            ).fetchone()
            if row is None:
                raise FileNotFoundError(f"Unknown worker: {worker_id}")
            current = self._record(row)
            if current.archived_at is not None:
                raise ValueError(f"Worker {worker_id} is archived")
            if expected_status_cursor is not None:
                # A cancel/resume may return to the same status and run count.
                # Compare lifecycle events in this writer transaction; ordinary
                # diagnostics/controls do not invalidate a startup observation.
                changed = connection.execute(
                    "SELECT 1 FROM worker_events WHERE worker_id=? AND sequence>? "
                    "AND json_type(payload_json, '$.to_status') IS NOT NULL LIMIT 1",
                    (worker_id, expected_status_cursor),
                ).fetchone()
                if changed is not None:
                    raise _WorkerLifecycleChanged("Worker lifecycle changed since startup observation")
            if expected_states and current.status not in expected_states:
                raise ValueError(
                    f"Worker {worker_id} is {current.status}; expected one of {sorted(expected_states)}"
                )
            if status in WORKER_ACTIVE_STATES and current.status not in WORKER_ACTIVE_STATES:
                require_capacity(connection,
                    "SELECT COUNT(*) FROM workers WHERE status IN ('queued','working','cancellation_requested')",
                    (), limit=self.max_active_workers, name="active worker queue")
            started_at = current.started_at
            if status == "working" and started_at is None:
                started_at = now
            completed_at = now if status in {"completed", "failed", "canceled"} else None
            run_count = current.run_count + (1 if increment_run_count else 0)
            connection.execute(
                """
                UPDATE workers SET
                    status=?, updated_at=?, started_at=?, completed_at=?, archived_at=?,
                    result=?, error=?, run_count=?
                WHERE worker_id=?
                """,
                (
                    status,
                    now,
                    started_at,
                    completed_at,
                    current.archived_at,
                    result,
                    error,
                    run_count,
                    worker_id,
                ),
            )
            payload = {
                "from_status": current.status,
                "to_status": status,
                "run_count": run_count,
                **dict(event_payload or {}),
            }
            if result is not None:
                payload["result"] = result
            if error is not None:
                payload["error"] = error
            self._append_event(connection, worker_id, event_type, payload, timestamp=now)
            connection.commit()
        return self.get(worker_id)

    def mark_archived(
        self, worker_id: str, *, archive: dict[str, Any],
        expected_status_cursor: int | None = None,
    ) -> WorkerRecord:
        now = utc_now_iso()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM workers WHERE worker_id=?", (worker_id,)
            ).fetchone()
            if row is None:
                raise FileNotFoundError(f"Unknown worker: {worker_id}")
            current = self._record(row)
            if current.archived_at is not None:
                return current
            if current.status in WORKER_ACTIVE_STATES:
                raise _WorkerLifecycleChanged("Worker became active during archive")
            if expected_status_cursor is not None:
                changed = connection.execute(
                    "SELECT 1 FROM worker_events WHERE worker_id=? AND sequence>? "
                    "AND json_type(payload_json, '$.to_status') IS NOT NULL LIMIT 1",
                    (worker_id, expected_status_cursor),
                ).fetchone()
                if changed is not None:
                    raise _WorkerLifecycleChanged("Worker lifecycle changed during archive")
            connection.execute(
                "UPDATE workers SET archived_at=?, updated_at=? WHERE worker_id=?",
                (now, now, worker_id),
            )
            self._append_event(
                connection,
                worker_id,
                "worker_archived",
                {"status": current.status, "archive": archive},
                timestamp=now,
            )
            connection.commit()
        return self.get(worker_id)

    def _append_event(
        self,
        connection: sqlite3.Connection,
        worker_id: str,
        event_type: str,
        payload: dict[str, Any],
        *,
        timestamp: str | None = None,
    ) -> WorkerEvent:
        row = connection.execute(
            "SELECT COALESCE(MAX(sequence), 0) + 1 FROM worker_events WHERE worker_id=?",
            (worker_id,),
        ).fetchone()
        sequence = int(row[0])
        event = WorkerEvent(
            event_id=new_id("worker_event"),
            worker_id=worker_id,
            sequence=sequence,
            timestamp=timestamp or utc_now_iso(),
            event_type=event_type,
            payload=dict(payload),
        )
        connection.execute(
            """
            INSERT INTO worker_events(
                worker_id, sequence, event_id, timestamp, event_type, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                event.worker_id,
                event.sequence,
                event.event_id,
                event.timestamp,
                event.event_type,
                stable_json_dumps(event.payload, indent=None),
            ),
        )
        return event


@dataclass(frozen=True)
class _WorkerSubmission:
    worker_id: str
    reservation: SessionExecutionReservation
    submission_id: str


_worker_submission: contextvars.ContextVar[_WorkerSubmission | None] = (
    contextvars.ContextVar("swaag_worker_submission", default=None)
)


class WorkerManager:
    """Runs simple sequential agents as independently addressable durable workers."""

    def __init__(
        self,
        runtime: AgentRuntime,
        *,
        max_workers: int = 4,
        model_key: str = "default",
    ):
        self.runtime = runtime
        self.model_key = str(model_key).strip() or "default"
        self.store = WorkerStore(runtime.config.sessions.root, max_active_workers=runtime.config.communication.max_active_workers)
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)), thread_name_prefix="swaag-worker"
        )
        self._futures: dict[str, Future[None]] = {}
        self._futures_lock = threading.RLock()
        self._deferred_submissions: set[str] = set()
        self._deferred_contexts: dict[str, contextvars.Context] = {}
        self._execution_reservations: dict[str, SessionExecutionReservation] = {}
        self._shutting_down = False
        self._control_transition_lock = threading.RLock()

    def create(
        self,
        objective: str,
        *,
        name: str | None = None,
        output_schema: dict[str, Any] | None = None,
        mechanical_fields: dict[str, str] | None = None,
        terminal_output: bool = False,
        completion_mode: str = "natural",
        presentation_modes: list[str] | None = None,
        inference_weight: float = 1.0,
    ) -> WorkerRecord:
        output_spec = prepare_caller_output_spec(output_schema, mechanical_fields,
                                                terminal_output=terminal_output)
        if terminal_output and not self.runtime._single_responsibility_mode():
            raise ValueError("terminal_output requires split-responsibility runtime")
        if terminal_output and presentation_modes:
            raise ValueError("terminal_output does not support presentation modes")
        mode = str(completion_mode).strip()
        if mode not in WORKER_COMPLETION_MODES:
            raise ValueError(
                "completion_mode must be one of "
                f"{sorted(WORKER_COMPLETION_MODES)}"
            )
        if mode == "continuous" and output_spec is not None:
            raise ValueError(
                "continuous workers cannot have a terminal output_schema"
            )
        requested_presentations = sorted(set(presentation_modes or []))
        if set(requested_presentations) - WORKER_PRESENTATION_MODES:
            raise ValueError(
                "presentation_modes must contain only visual and/or audio"
            )
        if mode == "continuous" and requested_presentations:
            raise ValueError(
                "continuous workers cannot have terminal response presentations"
            )
        state = self.runtime.create_or_load_session()
        if name and name.strip():
            state = self.runtime.history.rename_session(state.session_id, name.strip())
        return self.store.create(
            state.session_id,
            objective,
            output_spec=output_spec,
            completion_mode=mode,
            presentation_modes=requested_presentations,
            inference_weight=inference_weight,
            model_key=self.model_key,
        )

    @contextmanager
    def _lifecycle_mutation(self, worker_id: str):
        # Do not allocate durable lock metadata for unknown worker IDs.
        self.store.get(worker_id)
        with worker_lifecycle_lock(self.store.path.parent, worker_id) as owned:
            if not owned:
                raise ValueError(f"Worker {worker_id} lifecycle is busy")
            yield

    def _require_active_worker_history(self, record: WorkerRecord) -> None:
        # A crash can occur after verified archival removes the source but
        # before the worker row receives its archive mark. Do not recreate
        # the session directory, enqueue a control or admit a new execution.
        if not self.runtime.history.history_path(record.session_id).is_file():
            raise ValueError(f"Worker {record.worker_id} has no active history")

    def start(self, worker_id: str) -> WorkerRecord:
        current = self.store.get(worker_id)
        if current.archived_at is not None:
            raise ValueError(f"Worker {worker_id} is archived")
        return self._queue_and_submit(
            current, expected={"created"}, event_type="worker_queued",
        )

    def _queue_and_submit(
        self, current: WorkerRecord, *, expected: Iterable[str],
        event_type: str, event_payload: dict[str, Any] | None = None,
        message: str | None = None,
    ) -> WorkerRecord:
        """Reserve the session before publishing a queue admission."""
        worker_id = current.worker_id
        with self._lifecycle_mutation(worker_id), self._futures_lock:
            if self._shutting_down:
                raise RuntimeError("Worker manager is shutting down")
            latest, cursor = self.store.snapshot_with_event_cursor(worker_id)
            states = set(expected)
            if latest.archived_at is not None:
                raise ValueError(f"Worker {worker_id} is archived")
            if latest.status not in states:
                raise ValueError(f"Worker {worker_id} cannot queue from {latest.status}")
            self._require_active_worker_history(latest)
            reservation = self._execution_reservations.get(worker_id)
            if reservation is None:
                reservation = try_reserve_session_execution(
                    self.runtime.history, current.session_id,
                )
                if reservation is None:
                    raise ValueError(f"Worker {worker_id} session is already owned")
                self._execution_reservations[worker_id] = reservation
            submission = _WorkerSubmission(
                worker_id, reservation, new_id("worker_submission"),
            )
            try:
                # Also recheck the original source after acquiring the
                # execution reservation; a missing source never authorizes
                # starting a new history under the existing identity.
                self._require_active_worker_history(latest)
                if message is not None and message.strip():
                    self._queue_message(latest, message, source="worker_resume")
                queued = self.store.transition(
                    worker_id, "queued", expected=states,
                    expected_status_cursor=cursor, event_type=event_type,
                    event_payload={**(event_payload or {}),
                                   "submission_id": submission.submission_id},
                )
                token = _worker_submission.set(submission)
                try:
                    self._submit(worker_id)
                except Exception as exc:
                    self._fail_unstarted_submission(submission, exc)
                    raise
                finally:
                    _worker_submission.reset(token)
                return queued
            finally:
                self._release_idle_reservation(worker_id)

    def _fail_unstarted_submission(
        self, submission: _WorkerSubmission | None, error: Exception,
    ) -> None:
        if submission is None:
            return
        try:
            record, cursor = self.store.snapshot_with_event_cursor(
                submission.worker_id, submission_id=submission.submission_id,
            )
        except _WorkerLifecycleChanged:
            return
        if record.status == "queued":
            self._record_startup_failure(record, cursor, "executor_submission", error)

    def _release_idle_reservation(self, worker_id: str) -> None:
        """Called under _futures_lock; retain the lock across deferred futures."""
        future = self._futures.get(worker_id)
        if ((future is not None and not future.done())
                or worker_id in self._deferred_submissions):
            return
        reservation = self._execution_reservations.pop(worker_id, None)
        if reservation is not None:
            reservation.close()

    def _require_resumable_model_history(self, session_id: str) -> None:
        """Never re-enter a worker after an unresolved original inference POST.

        A `model_request_sent` record is written BEFORE transport dispatch;
        absent a verified response or an explicit *pre-send* failure, the
        backend may have processed it. An explicit uncertain/sent failure
        remains non-replayable even if a later caller retries another action.
        This is independent of an expiring broker lease or worker status.
        """
        history = self.runtime.history
        if history.has_unresolved_tool_effect(session_id):
            raise _WorkerToolReplayBlocked(
                "Worker has an uncertain original tool effect after dispatch or its deadline; "
                "no automatic retry or resume without independent reconciliation"
            )
        if (recorded_model_replay_failure(history, session_id) is not None
                or history.has_unresolved_model_request(session_id)):
            raise _WorkerModelReplayBlocked(
                "Worker has an unverified or uncertain original model request; "
                "no automatic retry or resume is permitted without independent "
                "provider-effect reconciliation"
            )

    def resume(self, worker_id: str, *, message: str | None = None) -> WorkerRecord:
        with self._control_transition_lock:
            current = self.store.get(worker_id)
            if current.archived_at is not None:
                raise ValueError(f"Worker {worker_id} is archived")
            if current.status not in WORKER_RESUMABLE_STATES:
                raise ValueError(f"Worker {worker_id} cannot resume from {current.status}")
            self._require_resumable_model_history(current.session_id)
            pending_tool = self.runtime.delegated_tools.pending_call(
                current.session_id
            )
            if pending_tool is not None:
                raise ValueError(
                    f"Worker {worker_id} awaits delegated tool result "
                    f"{pending_tool.call_id}"
                )
            return self._queue_and_submit(
                current, expected=WORKER_RESUMABLE_STATES,
                event_type="worker_resumed", message=message,
            )

    def message(
        self,
        worker_id: str,
        message: str,
        *,
        source: str = "worker_control",
        resume_if_idle: bool = True,
    ) -> WorkerRecord:
        with self._control_transition_lock, self._lifecycle_mutation(worker_id):
            current = self.store.get(worker_id)
            if current.archived_at is not None:
                raise ValueError(f"Worker {worker_id} is archived")
            self._require_active_worker_history(current)
            if current.status == "cancellation_requested":
                raise ValueError(f"Worker {worker_id} is being canceled")
            if current.status in WORKER_RESUMABLE_STATES:
                # Refuse before enqueueing a control that could otherwise
                # auto-start a failed worker with a sent/uncertain model POST.
                self._require_resumable_model_history(current.session_id)
            pending_tool = self.runtime.delegated_tools.pending_call(
                current.session_id
            )
            if pending_tool is not None:
                raise ValueError(
                    f"Worker {worker_id} awaits delegated tool result "
                    f"{pending_tool.call_id}"
                )
            self._queue_message(current, message, source=source)
            status_at_delivery = current.status
        if status_at_delivery == "working":
            preemption = self.runtime.preemption.request_preemption(
                current.session_id, message, source=source
            )
            if preemption is not None:
                timeout = max(
                    1.0,
                    float(self.runtime.config.model.timeout_seconds),
                    float(self.runtime.config.model.structured_timeout_seconds),
                )
                interrupted = self.runtime.preemption.wait_for_status(
                    preemption.preemption_id,
                    {"interrupted", "failed"},
                    timeout_seconds=timeout,
                )
                if interrupted.status == "failed":
                    raise RuntimeError(interrupted.reply or "worker redirect preemption failed")
                self.runtime.preemption.complete(
                    preemption.preemption_id,
                    target_changed=True,
                    reply="worker control queued",
                )
        elif resume_if_idle and status_at_delivery in WORKER_RESUMABLE_STATES:
            return self.resume(worker_id)
        latest = self.store.get(worker_id)
        if resume_if_idle and latest.status in WORKER_RESUMABLE_STATES:
            return self.resume(worker_id)
        return latest

    def cancel(self, worker_id: str, *, reason: str = "user requested cancellation") -> WorkerRecord:
        with self._lifecycle_mutation(worker_id):
            current = self.store.get(worker_id)
            if current.status == "canceled":
                return current
            if current.status in {"completed", "failed"} or current.archived_at is not None:
                raise ValueError(f"Worker {worker_id} cannot be canceled from {current.status}")
            self._require_active_worker_history(current)
            requested = self.store.transition(
                worker_id,
                "cancellation_requested",
                expected={"created", "queued", "working", "input_required"},
                result=current.result,
                event_type="worker_cancellation_requested",
                event_payload={"reason": reason},
            )
            canceled_tool = self.runtime.delegated_tools.cancel_pending(
                current.session_id, reason=reason
            )
            if canceled_tool is not None:
                self.store.append_event(
                    worker_id,
                    "worker_delegated_tool_canceled",
                    {
                        "call_id": canceled_tool.call_id,
                        "tool_name": canceled_tool.tool_name,
                        "reason": reason,
                    },
                )
            cancelled_wakeups = WakeupStore(
                self.runtime.config.sessions.root
            ).cancel_pending(session_id=current.session_id)
            if cancelled_wakeups:
                self.store.append_event(
                    worker_id,
                    "worker_wakeups_cancelled",
                    {
                        "wakeup_ids": [item.wakeup_id for item in cancelled_wakeups],
                        "reason": "worker_cancellation_requested",
                    },
                )
            active = self.runtime.history.read_active_run(current.session_id)
            if active is None:
                return self.store.transition(
                    worker_id,
                    "canceled",
                    expected={"cancellation_requested"},
                    event_type="worker_canceled",
                    event_payload={"reason": reason, "active_run": False},
                )
            run_id = str(active.get("run_id", ""))
            self.runtime.preemption.request_run_cancellation(
                current.session_id, run_id, reason=reason
            )
            return requested

    def archive(self, worker_id: str) -> WorkerRecord:
        with self._control_transition_lock, self._lifecycle_mutation(worker_id):
            current, cursor = self.store.snapshot_with_event_cursor(worker_id)
            if current.archived_at is not None:
                return current
            if current.status in WORKER_ACTIVE_STATES:
                raise ValueError(f"Worker {worker_id} cannot be archived while {current.status}")
            history = self.runtime.history
            # A terminal status alone does not establish quiescence. A
            # canceled queued future may still own the execution reservation.
            # When recovering an already removed source, do not create a new
            # session directory simply to verify the existing archive.
            with session_control_lock(history, current.session_id):
                lock = (session_execution_lock(history, current.session_id,
                                               blocking=False, reentrant=False)
                        if (history.history_path(current.session_id).exists()
                            or history.active_run_path(current.session_id).with_name("execution.lock").exists())
                        else nullcontext(True))
                with lock as owned:
                    if not owned:
                        raise ValueError(f"Worker {worker_id} session is already owned")
                    current, cursor = self.store.snapshot_with_event_cursor(worker_id)
                    if current.status in WORKER_ACTIVE_STATES:
                        raise ValueError(f"Worker {worker_id} cannot be archived while {current.status}")
                    pending_tool = self.runtime.delegated_tools.pending_call(current.session_id)
                    if pending_tool is not None:
                        raise ValueError(
                            f"Worker {worker_id} cannot be archived while awaiting delegated "
                            f"tool result {pending_tool.call_id}"
                        )
                    if history.list_pending_control_messages(current.session_id):
                        raise ValueError(f"Worker {worker_id} has pending controls; cannot archive")
                    archived = history.archive_session(current.session_id, remove_active=True)
                    return self.store.mark_archived(
                        worker_id, archive=archived, expected_status_cursor=cursor,
                    )

    def add_attachment(
        self,
        worker_id: str,
        data: bytes,
        *,
        original_name: str,
        media_type: str = "",
        source: str = "task_api",
    ) -> AttachmentReference:
        with self._lifecycle_mutation(worker_id):
            current = self.store.get(worker_id)
            if current.archived_at is not None:
                raise ValueError(f"Worker {worker_id} is archived")
            if current.status in WORKER_ACTIVE_STATES:
                raise ValueError(
                    f"Worker {worker_id} is {current.status}; attach raw inputs before starting or after it becomes idle"
                )
            self._require_active_worker_history(current)
            with session_execution_lock(
                self.runtime.history, current.session_id, blocking=False, reentrant=False,
            ) as owned:
                if not owned:
                    raise ValueError(f"Worker {worker_id} session is already owned")
                reference = self.runtime.add_attachment(
                    data,
                    original_name=original_name,
                    media_type=media_type,
                    source=source,
                    session_id=current.session_id,
                )
                self.store.append_event(
                    worker_id,
                    "worker_attachment_added",
                    {
                        "attachment_id": reference.attachment_id,
                        "original_name": reference.original_name,
                        "media_type": reference.media_type,
                        "size_bytes": reference.size_bytes,
                        "sha256": reference.sha256,
                        "source": reference.source,
                    },
                )
                return reference

    def attachments(self, worker_id: str) -> list[AttachmentReference]:
        record = self.store.get(worker_id)
        state = self.runtime.history.rebuild_from_history(
            record.session_id, write_projections=False
        )
        return list(state.attachments)

    def inspect(self, worker_id: str) -> dict[str, Any]:
        record = self.store.get(worker_id)
        self._sync_history_events(record)
        events = self.store.events(worker_id)
        output_spec = self._output_spec(record, events=events)
        active_run = self.runtime.history.read_active_run(record.session_id)
        execution_diagnostics = self._execution_diagnostics(
            record,
            events=events,
            active_run=active_run,
        )
        inference_requests = self.runtime.inference.list(
            session_id=record.session_id
        )
        state = self.runtime.history.rebuild_from_history(
            record.session_id, write_projections=False
        )
        return {
            **asdict(record),
            "open_questions": state.open_questions,
            "progress": worker_progress(record, state),
            "active_run": active_run,
            "execution_diagnostics": execution_diagnostics,
            "inference_requests": [asdict(item) for item in inference_requests],
            "mechanical_status": self.runtime.session_status_payload(state),
            "semantic_status": self.runtime.latest_semantic_status_payload(state),
            "attachments": [
                {
                    key: value
                    for key, value in asdict(item).items()
                    if key != "storage_ref"
                }
                for item in state.attachments
            ],
            "caller_output_spec": (
                output_spec.payload() if output_spec is not None else None
            ),
            "structured_output": self._structured_output_from_events(events),
            "presentations": self._presentations_from_events(events),
            "latest_event_sequence": events[-1].sequence,
        }

    def _execution_diagnostics(
        self,
        record: WorkerRecord,
        *,
        events: list[WorkerEvent],
        active_run: dict[str, Any] | None,
    ) -> dict[str, Any]:
        transition = next(
            (
                event
                for event in reversed(events)
                if "to_status" in event.payload or event.event_type == "worker_created"
            ),
            None,
        )
        future = self._futures.get(record.worker_id)
        if future is None:
            local_run_state = "not_registered"
        elif future.cancelled():
            local_run_state = "cancelled"
        elif future.running():
            local_run_state = "running"
        elif future.done():
            local_run_state = "finished"
        else:
            local_run_state = "queued"
        active_operation = None
        if active_run is not None:
            active_operation = {
                "run_id": str(active_run.get("run_id", "")),
                "phase": str(active_run.get("phase", "unknown")),
                "substate": str(active_run.get("substate", "unknown")),
                "detail": str(active_run.get("detail", "")),
                "active_kind": str(active_run.get("active_kind", "")),
                "active_id": str(active_run.get("active_id", "")),
                "operation_kind": str(active_run.get("operation_kind", "")),
                "activity_sequence": int(
                    active_run.get("activity_sequence", 0)
                ),
                "activity_transition_at": str(
                    active_run.get("activity_transition_at", "")
                ),
                "phase_started_at": str(
                    active_run.get("phase_started_at", "")
                ),
                "substate_started_at": str(
                    active_run.get("substate_started_at", "")
                ),
                "operation_started_at": str(
                    active_run.get("operation_started_at", "")
                ),
                "started_at": str(active_run.get("started_at", "")),
                "updated_at": str(active_run.get("updated_at", "")),
                "heartbeat_at": str(active_run.get("heartbeat_at", "")),
                "heartbeat_age_seconds": _timestamp_age_seconds(
                    active_run.get("heartbeat_at")
                ),
                "pid": active_run.get("pid"),
                "pid_alive": _pid_is_alive(active_run.get("pid")),
            }
        return {
            "observed_at": utc_now_iso(),
            "last_transition": (
                None
                if transition is None
                else {
                    "sequence": transition.sequence,
                    "timestamp": transition.timestamp,
                    "event_type": transition.event_type,
                    "from_status": transition.payload.get("from_status"),
                    "to_status": transition.payload.get(
                        "to_status", transition.payload.get("status")
                    ),
                }
            ),
            "active_operation": active_operation,
            "local_supervisor": {
                "manager_pid": os.getpid(),
                "manager_process_alive": _pid_is_alive(os.getpid()),
                "run_state": local_run_state,
            },
        }

    def list(self, *, include_archived: bool = False) -> list[WorkerRecord]:
        return self.store.list(include_archived=include_archived)

    def dispatch_pending_controls_for_session(
        self, session_id: str, *, waiting_only: bool = False
    ) -> WorkerRecord | None:
        """Dispatch durable controls; ordinary answers only awaken an existing wait.

        Awakening re-enters semantic reconciliation, not automatic approval or
        question resolution. Scheduled wakeups retain their existing lifecycle.
        """
        with self._control_transition_lock:
            current = self.store.find_by_session(session_id)
            if current is None:
                return None
            if waiting_only and (
                current.status != "input_required"
                or self.runtime.delegated_tools.pending_call(session_id) is not None
            ):
                return current
            pending = self.runtime.history.list_pending_control_messages(session_id)
            if waiting_only:
                pending = [item for item in pending if item.get("source") == "agent_control"]
            if not pending:
                return None
            if current.archived_at is not None or current.status in {
                "canceled",
                "cancellation_requested",
            }:
                self.store.append_event(
                    current.worker_id,
                    "worker_control_dispatch_skipped",
                    {
                        "status": current.status,
                        "archived": current.archived_at is not None,
                        "pending_control_ids": [
                            str(item.get("control_id", "")) for item in pending
                        ],
                    },
                )
                return current
            if current.status == "created":
                return self._queue_and_submit(
                    current,
                    expected={"created"},
                    event_type="worker_control_started",
                    event_payload={
                        "pending_control_ids": [
                            str(item.get("control_id", "")) for item in pending
                        ]
                    },
                )
            elif current.status in WORKER_RESUMABLE_STATES:
                self._require_resumable_model_history(current.session_id)
                return self._queue_and_submit(
                    current,
                    expected=WORKER_RESUMABLE_STATES,
                    event_type="worker_control_resumed",
                    event_payload={
                        "pending_control_ids": [
                            str(item.get("control_id", "")) for item in pending
                        ]
                    },
                )
            else:
                return current

    def events(self, worker_id: str, *, after_sequence: int = 0) -> list[WorkerEvent]:
        record = self.store.get(worker_id)
        self._sync_history_events(record)
        events = self.store.events(worker_id, after_sequence=after_sequence)
        return self._hydrate_history_events(record, events)

    def stream_snapshot(self, worker_id: str) -> tuple[WorkerRecord, int]:
        record = self.store.get(worker_id)
        self._sync_history_events(record)
        return self.store.snapshot_with_event_cursor(worker_id)

    def _sync_history_events(self, record: WorkerRecord) -> None:
        cursor = self.store.history_cursor(record.worker_id)
        source_events = self.runtime.history.iter_history(
            record.session_id,
            start_sequence=cursor + 1,
        )
        self.store.sync_history_references(
            record.worker_id,
            record.session_id,
            source_events,
        )

    def _hydrate_history_events(
        self,
        record: WorkerRecord,
        events: list[WorkerEvent],
    ) -> list[WorkerEvent]:
        references = {
            int(event.payload["history_sequence"]): event
            for event in events
            if event.event_type == "worker_history_event"
            and isinstance(event.payload.get("history_sequence"), int)
        }
        if not references:
            return events
        source_by_sequence = {
            event.sequence: event
            for event in self.runtime.history.iter_history(
                record.session_id,
                start_sequence=min(references),
                end_sequence=max(references),
            )
        }
        output: list[WorkerEvent] = []
        for event in events:
            source_sequence = event.payload.get("history_sequence")
            if event.event_type != "worker_history_event" or not isinstance(
                source_sequence, int
            ):
                output.append(event)
                continue
            source = source_by_sequence.get(source_sequence)
            payload = dict(event.payload)
            if source is None:
                payload["canonical_event_unavailable"] = True
            else:
                expected = (
                    payload.get("history_event_id"),
                    payload.get("history_event_hash"),
                    payload.get("history_event_type"),
                )
                actual = (source.id, source.hash, source.event_type)
                if actual != expected:
                    raise RuntimeError(
                        f"Worker {record.worker_id} history reference mismatch at "
                        f"sequence {source_sequence}"
                    )
                payload["canonical_event"] = asdict(source)
            output.append(
                WorkerEvent(
                    event_id=event.event_id,
                    worker_id=event.worker_id,
                    sequence=event.sequence,
                    timestamp=event.timestamp,
                    event_type=event.event_type,
                    payload=payload,
                )
            )
        return output

    @staticmethod
    def event_from_payload(payload: dict[str, Any]) -> WorkerEvent:
        return WorkerEvent(**payload)

    def structured_output(self, worker_id: str) -> dict[str, Any] | None:
        return self._structured_output_from_events(self.store.events(worker_id))

    def presentations(self, worker_id: str) -> dict[str, Any] | None:
        return self._presentations_from_events(self.store.events(worker_id))

    @staticmethod
    def _structured_output_from_events(
        events: list[WorkerEvent],
    ) -> dict[str, Any] | None:
        # Opt-in direct terminal results describe the current durable run,
        # never a prior completed run after a new failure or queued revision.
        spec = events[0].payload.get("caller_output_spec") if events else None
        direct_terminal = isinstance(spec, dict) and spec.get("terminal_output") is True
        for event in reversed(events):
            if direct_terminal and "to_status" in event.payload:
                if event.event_type != "worker_completed":
                    return None
                output = event.payload.get("structured_output")
                return dict(output) if isinstance(output, dict) else None
            output = event.payload.get("structured_output")
            if isinstance(output, dict):
                return dict(output)
        return None

    @staticmethod
    def _presentations_from_events(
        events: list[WorkerEvent],
    ) -> dict[str, Any] | None:
        for event in reversed(events):
            presentations = event.payload.get("presentations")
            if isinstance(presentations, dict):
                return dict(presentations)
        return None

    def wait(
        self,
        worker_id: str,
        *,
        timeout_seconds: float | None = 30.0,
    ) -> WorkerRecord:
        deadline = (
            None
            if timeout_seconds is None
            else time.monotonic() + max(0.0, float(timeout_seconds))
        )
        while True:
            item = self.store.get(worker_id)
            if item.status in WORKER_TERMINAL_STATES or item.status == "input_required":
                return item
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for worker {worker_id}; status={item.status}")
            time.sleep(0.02)

    def _has_pending_local_worker(self, worker_id: str) -> bool:
        with self._futures_lock:
            future = self._futures.get(worker_id)
            return future is not None and not future.done()

    def reconcile_orphans(self) -> list[WorkerRecord]:
        reconciled: list[WorkerRecord] = []
        for candidate in self.store.list(statuses=WORKER_ACTIVE_STATES, include_archived=True):
            # A stale list snapshot cannot authorize creation of a legacy
            # execution.lock under an already removed archived directory.
            # Serialize the refreshed observation with worker admission
            # and archive before attempting the native execution fence.
            with worker_lifecycle_lock(self.store.path.parent, candidate.worker_id) as lifecycle_owned:
                if not lifecycle_owned or self._has_pending_local_worker(candidate.worker_id):
                    continue
                item, cursor = self.store.snapshot_with_event_cursor(candidate.worker_id)
                if (item.session_id != candidate.session_id
                        or item.archived_at is not None
                        or item.status not in WORKER_ACTIVE_STATES):
                    continue
                with session_execution_lock(
                    self.runtime.history, item.session_id, blocking=False,
                    reentrant=False,
                ) as owned:
                    if not owned or self._has_pending_local_worker(item.worker_id):
                        continue
                    item, cursor = self.store.snapshot_with_event_cursor(item.worker_id)
                    if item.archived_at is not None or item.status not in WORKER_ACTIVE_STATES:
                        continue
                    try:
                        recovered = self._reconcile_orphan_owned(item, cursor)
                    except _WorkerLifecycleChanged:
                        continue
                    if recovered is not None:
                        reconciled.append(recovered)
        return reconciled

    def _reconcile_orphan_owned(self, item: WorkerRecord, cursor: int) -> WorkerRecord | None:
        """Reconcile only while holding the existing session execution fence."""
        active = self.runtime.history.read_active_run(item.session_id)
        if active is not None and _pid_is_alive(active.get("pid")):
            return None
        if item.status == "cancellation_requested":
            self.runtime.delegated_tools.cancel_pending(
                item.session_id,
                reason="worker cancellation recovered after supervisor restart",
            )
            status, event_type, error = "canceled", "worker_canceled", None
        else:
            pending_tool = self.runtime.delegated_tools.pending_call(
                item.session_id
            )
            if pending_tool is not None:
                try:
                    self.runtime.ensure_delegated_tool_request_history(
                        pending_tool
                    )
                    self._sync_history_events(item)
                except Exception as exc:
                    status, event_type = "failed", "worker_orphaned"
                    error = (
                        "Delegated tool wait recovery failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                else:
                    self.runtime.history.clear_active_run(item.session_id)
                    return self.store.transition(
                        item.worker_id,
                        "input_required",
                        expected={item.status},
                        expected_status_cursor=cursor,
                        result=item.result,
                        event_type="worker_delegated_tool_input_required",
                        event_payload={
                            "call_id": pending_tool.call_id,
                            "tool_name": pending_tool.tool_name,
                            "arguments": pending_tool.arguments,
                            "arguments_sha256": pending_tool.arguments_sha256,
                            "catalog_revision": pending_tool.catalog_revision,
                            "recovered_orphan": True,
                        },
                    )
            else:
                status, event_type = "failed", "worker_orphaned"
                error = (
                    "Worker process ended before its durable run reached a "
                    "terminal state"
                )
        self.runtime.history.clear_active_run(item.session_id)
        return self.store.transition(
            item.worker_id, status, expected={item.status},
            expected_status_cursor=cursor, error=error,
            event_type=event_type,
            event_payload={"recovered_orphan": True},
        )

    def shutdown(self, *, wait: bool = True) -> None:
        with self._futures_lock:
            self._shutting_down = True
        self._executor.shutdown(wait=wait, cancel_futures=not wait)

    def _submit(self, worker_id: str) -> None:
        submission_context = contextvars.copy_context()
        with self._futures_lock:
            if self._shutting_down:
                raise RuntimeError("Worker manager is shutting down")
            previous = self._futures.get(worker_id)
            if previous is not None and not previous.done():
                self._deferred_contexts[worker_id] = submission_context
                # The single completion callback of this exact future owns
                # dispatch. A stale second callback must not consume a later
                # future's deferred admission.
                self._deferred_submissions.add(worker_id)
                return
            # A completed future's callback may still be waiting for our lock.
            # A newer admission replaces the old deferred context in that case.
            self._deferred_contexts.pop(worker_id, None)
            self._deferred_submissions.discard(worker_id)
            self._launch_submission(worker_id, submission_context)

    def _launch_submission(
        self, worker_id: str, submission_context: contextvars.Context,
    ) -> None:
        submission = submission_context.get(_worker_submission)
        future = self._executor.submit(
            submission_context.run, self._run_worker_with_context, worker_id
        )
        self._futures[worker_id] = future
        future.add_done_callback(
            lambda completed: self._forget_future(worker_id, completed, submission)
        )

    def _forget_future(
        self, worker_id: str, future: Future[None],
        submission: _WorkerSubmission | None = None,
    ) -> None:
        with self._futures_lock:
            if self._futures.get(worker_id) is future:
                self._futures.pop(worker_id, None)
                try:
                    if future.cancelled():
                        self._fail_unstarted_submission(
                            submission, RuntimeError("Executor canceled queued worker"),
                        )
                finally:
                    try:
                        if worker_id in self._deferred_submissions:
                            self._submit_deferred(worker_id)
                    finally:
                        self._release_idle_reservation(worker_id)

    def _submit_deferred(self, worker_id: str) -> None:
        with self._futures_lock:
            existing = self._futures.get(worker_id)
            if existing is not None and not existing.done():
                return
            self._deferred_submissions.discard(worker_id)
            submission_context = self._deferred_contexts.pop(worker_id, None)
            try:
                if submission_context is None:
                    return
                submission = submission_context.get(_worker_submission)
                current = self.store.get(worker_id)
                if current.status != "queued":
                    return
                if self._shutting_down:
                    self._fail_unstarted_submission(
                        submission, RuntimeError("Worker manager is shutting down"),
                    )
                    return
                try:
                    self._launch_submission(worker_id, submission_context)
                except Exception as exc:
                    self._fail_unstarted_submission(submission, exc)
            finally:
                self._release_idle_reservation(worker_id)

    def _run_worker_with_context(self, worker_id: str) -> None:
        with worker_telemetry_context(worker_id):
            self._run_worker(worker_id)

    def _continue_for_pending_controls(
        self,
        worker_id: str,
        working: WorkerRecord,
        *,
        phase: str,
        provisional_result: str,
    ) -> WorkerRecord | None:
        """Atomically keep a local worker active when a delivered control is pending."""
        with self._control_transition_lock:
            pending = self.runtime.history.list_pending_control_messages(
                working.session_id
            )
            if not pending or self.runtime.history.has_unresolved_tool_effect(working.session_id):
                return None
            self._sync_history_events(working)
            return self.store.transition(
                worker_id,
                "working",
                expected={"working"},
                result=provisional_result,
                increment_run_count=True,
                event_type="worker_control_continuation_started",
                event_payload={
                    "phase": phase,
                    "provisional": True,
                    "pending_control_ids": [
                        str(item.get("control_id", "")) for item in pending
                    ],
                },
            )

    def _run_worker(self, worker_id: str) -> None:
        submission = _worker_submission.get()
        if submission is not None and submission.worker_id == worker_id:
            # Wait until submission is registered or failed. The reservation
            # stays open until this future exits, even across deferred runs.
            with self._futures_lock:
                if self._execution_reservations.get(worker_id) is not submission.reservation:
                    return
            with submission.reservation.activate():
                self._run_worker_locked(worker_id, submission_id=submission.submission_id)
            return
        record = self.store.get(worker_id)
        with session_execution_lock(self.runtime.history, record.session_id):
            self._run_worker_locked(worker_id)

    def _record_startup_failure(
        self, record: WorkerRecord, cursor: int, phase: str, error: Exception,
    ) -> None:
        """Terminate only this observed lifecycle; never repair or replay history."""
        replay_blocked = isinstance(error, (_WorkerModelReplayBlocked, _WorkerToolReplayBlocked))
        # A corrupt event may contain private or untrusted content. Do not copy
        # exception text from the history reader into a worker/API error.
        error_type = type(error).__name__
        detail = (str(error) if replay_blocked else
                  f"Worker startup failed during {phase} ({error_type})")
        try:
            self.store.transition(
                record.worker_id, "failed", expected={record.status},
                expected_status_cursor=cursor, error=detail,
                event_type=("worker_original_tool_replay_blocked"
                            if isinstance(error, _WorkerToolReplayBlocked)
                            else "worker_original_model_replay_blocked" if replay_blocked
                            else "worker_failed"),
                event_payload={"startup_phase": phase, "error_type": error_type,
                               "startup_model_dispatch_started": False},
            )
        except _WorkerLifecycleChanged:
            # A newer cancellation or resumed queue owns its own outcome.
            return

    def _run_worker_locked(
        self, worker_id: str, *, submission_id: str | None = None,
    ) -> None:
        try:
            queued, queued_cursor = self.store.snapshot_with_event_cursor(
                worker_id, submission_id=submission_id,
            )
        except _WorkerLifecycleChanged:
            # An earlier future must never start a replacement admission.
            return
        if queued.status == "cancellation_requested":
            try:
                self.store.transition(
                    worker_id, "canceled", expected={"cancellation_requested"},
                    expected_status_cursor=queued_cursor, event_type="worker_canceled",
                )
            except _WorkerLifecycleChanged:
                pass
            return
        if queued.status != "queued":
            return
        try:
            # All worker starts are checked, including queued states revived
            # by a supervisor or another process rather than `resume()`.
            self._require_resumable_model_history(queued.session_id)
        except Exception as exc:
            self._record_startup_failure(queued, queued_cursor, "history_verification", exc)
            return
        try:
            self.store.transition(
                worker_id, "working", expected={"queued"},
                expected_status_cursor=queued_cursor, increment_run_count=True,
                event_type="worker_started",
            )
        except _WorkerLifecycleChanged:
            return
        working, working_cursor = self.store.snapshot_with_event_cursor(worker_id)
        # No other worker can start this session while its execution lock is
        # held, but a cancel or requeue can supersede the newly started state.
        if working.status != "working" or working.run_count != queued.run_count + 1:
            return
        phase = "history_reconstruction"
        try:
            state = self.runtime.history.rebuild_from_history(
                working.session_id, write_projections=False
            )
            phase = "capability_binding"
            self.runtime.bind_tool_runtime_capability(working.session_id, "worker_id", worker_id)
        except Exception as exc:
            self._record_startup_failure(working, working_cursor, phase, exc)
            return
        try:
            output_spec = self._output_spec(working)
            terminal_schema = (output_spec.semantic_schema if output_spec is not None
                               and output_spec.terminal_output else None)
            if terminal_schema is not None and not self.runtime._single_responsibility_mode():
                raise ValueError("Durable terminal_output requires split-responsibility runtime")
            while True:
                latest = self.store.get(worker_id)
                if latest.status == "cancellation_requested":
                    self.store.transition(
                        worker_id,
                        "canceled",
                        expected={"cancellation_requested"},
                        result=latest.result,
                        event_type="worker_canceled",
                        event_payload={"between_continuous_cycles": True},
                    )
                    return
                if latest.status != "working":
                    return
                working = latest
                try:
                    with self.runtime.inference_priority(
                        0,
                        source=f"worker:{worker_id}",
                        weight=working.inference_weight,
                    ):
                        if working.run_count == 1 and not state.messages:
                            result = self.runtime.run_turn_in_session(
                                state, working.objective,
                                **({"caller_terminal_schema": terminal_schema} if terminal_schema is not None else {}),
                            )
                        else:
                            result = self.runtime.resume_turn_in_session(
                                state, working.objective,
                                **({"caller_terminal_schema": terminal_schema} if terminal_schema is not None else {}),
                            )
                except ModelCallStateChanged:
                    # A control message may invalidate any in-flight model call,
                    # including calls made while projecting tool evidence. The
                    # runtime deliberately refuses to replay stale context. A
                    # durable worker must reconcile that authoritative control
                    # instead of treating the safe preemption as worker failure.
                    continued = self._continue_for_pending_controls(
                        worker_id,
                        working,
                        phase="worker_turn_preempted",
                        provisional_result=working.result or "",
                    )
                    if continued is None:
                        raise
                    working = continued
                    state = self.runtime.history.rebuild_from_history(
                        working.session_id, write_projections=False
                    )
                    continue
                latest = self.store.get(worker_id)
                if latest.status == "cancellation_requested":
                    self._sync_history_events(working)
                    self.store.transition(
                        worker_id,
                        "canceled",
                        expected={"cancellation_requested"},
                        result=result.assistant_text,
                        event_type="worker_canceled",
                        event_payload={"completion_raced_cancellation": True},
                    )
                    return
                if latest.status != "working":
                    return
                continued = self._continue_for_pending_controls(
                    worker_id,
                    working,
                    phase="worker_result",
                    provisional_result=result.assistant_text,
                )
                if continued is not None:
                    working = continued
                    continue
                if result.termination_reason is not None:
                    # An explicitly incomplete bounded model/controller turn
                    # emitted a normal assistant fallback for the user, but it
                    # is NOT a successful completed worker. Persist this as a
                    # failed worker with a stable reason so a fresh manager
                    # cannot mistake the original source outcome for success.
                    # Serialize against late owner controls exactly as for
                    # terminal completion, without replaying any model call.
                    with self._control_transition_lock:
                        continued = self._continue_for_pending_controls(
                            worker_id, working,
                            phase="bounded_turn_failure_commit",
                            provisional_result=result.assistant_text,
                        )
                        if continued is None:
                            self._sync_history_events(working)
                            self.store.transition(
                                worker_id,
                                "failed",
                                expected={"working"},
                                result=result.assistant_text,
                                error=f"Incomplete bounded agent turn: {result.termination_reason}",
                                event_type="worker_failed",
                                event_payload={
                                    "termination_reason": result.termination_reason,
                                    "result_not_verified_complete": True,
                                },
                            )
                            return
                    working = continued
                    continue
                question_state = self.runtime.history.rebuild_from_history(
                    working.session_id, write_projections=False
                )
                blocking = any(question.get("criticality") == "blocking"
                               for question in question_state.open_questions)
                if blocking:
                    # Close the delivery-versus-wait race using the same lock as
                    # control dispatch, just as the terminal commit already does.
                    with self._control_transition_lock:
                        continued = self._continue_for_pending_controls(
                            worker_id, working, phase="input_required_commit",
                            provisional_result=result.assistant_text,
                        )
                        if continued is None:
                            self._sync_history_events(working)
                            self.store.transition(
                                worker_id,
                                "input_required",
                                expected={"working"},
                                result=result.assistant_text,
                                event_type="worker_input_required",
                            )
                            return
                    working = continued
                    continue

                if working.completion_mode == "continuous":
                    self._sync_history_events(working)
                    continued = self.store.transition(
                        worker_id,
                        "working",
                        expected={"working"},
                        result=result.assistant_text,
                        event_type="worker_iteration_completed",
                        event_payload={
                            "completion_mode": "continuous",
                            "provisional": True,
                        },
                    )
                    self._queue_message(
                        continued,
                        _CONTINUOUS_WORKER_CONTROL,
                        source="worker_continuous",
                    )
                    latest = self.store.get(worker_id)
                    if latest.status != "working":
                        continue
                    working = self.store.transition(
                        worker_id,
                        "working",
                        expected={"working"},
                        result=continued.result,
                        increment_run_count=True,
                        event_type="worker_continuation_started",
                        event_payload={"completion_mode": "continuous"},
                    )
                    continue

                presentations = None
                if working.presentation_modes:
                    try:
                        presentations = self.runtime.generate_response_presentations(
                            state,
                            original_request=working.objective,
                            assistant_message=result.assistant_text,
                            modes=working.presentation_modes,
                        )
                    except ModelCallStateChanged:
                        continued = self._continue_for_pending_controls(
                            worker_id,
                            working,
                            phase="response_presentation",
                            provisional_result=result.assistant_text,
                        )
                        if continued is None:
                            raise
                        working = continued
                        continue
                    latest = self.store.get(worker_id)
                    if latest.status == "cancellation_requested":
                        self._sync_history_events(working)
                        self.store.transition(
                            worker_id,
                            "canceled",
                            expected={"cancellation_requested"},
                            result=result.assistant_text,
                            event_type="worker_canceled",
                            event_payload={
                                "presentation_raced_cancellation": True
                            },
                        )
                        return
                    continued = self._continue_for_pending_controls(
                        worker_id,
                        working,
                        phase="response_presentation",
                        provisional_result=result.assistant_text,
                    )
                    if continued is not None:
                        working = continued
                        continue

                structured_output = None
                if output_spec is not None:
                    try:
                        if output_spec.terminal_output:
                            semantic_output = result.caller_terminal_output
                            if semantic_output is None:
                                raise ValueError("Durable typed terminal result was not produced")
                        else:
                            semantic_output = self.runtime.generate_caller_structured_output(
                                state,
                                original_request=working.objective,
                                assistant_message=result.assistant_text,
                                tool_results=result.tool_results,
                                semantic_schema=output_spec.semantic_schema,
                            )
                    except ModelCallStateChanged:
                        continued = self._continue_for_pending_controls(
                            worker_id,
                            working,
                            phase="caller_structured_output",
                            provisional_result=result.assistant_text,
                        )
                        if continued is None:
                            raise
                        working = continued
                        continue
                    structured_output = merge_caller_output(
                        output_spec,
                        semantic_output,
                        {
                            "worker_id": working.worker_id,
                            "session_id": working.session_id,
                            "objective": working.objective,
                            "status": "completed",
                            "created_at": working.created_at,
                            "started_at": working.started_at or "",
                            "run_count": working.run_count,
                        },
                    )
                    latest = self.store.get(worker_id)
                    if latest.status == "cancellation_requested":
                        self._sync_history_events(working)
                        self.store.transition(
                            worker_id,
                            "canceled",
                            expected={"cancellation_requested"},
                            result=result.assistant_text,
                            event_type="worker_canceled",
                            event_payload={
                                "structured_output_raced_cancellation": True
                            },
                        )
                        return
                    continued = self._continue_for_pending_controls(
                        worker_id,
                        working,
                        phase="caller_structured_output",
                        provisional_result=result.assistant_text,
                    )
                    if continued is not None:
                        working = continued
                        continue
                with self._control_transition_lock:
                    continued = self._continue_for_pending_controls(
                        worker_id,
                        working,
                        phase="terminal_commit",
                        provisional_result=result.assistant_text,
                    )
                    if continued is None:
                        self._sync_history_events(working)
                        terminal_payload = {}
                        if structured_output is not None:
                            terminal_payload["structured_output"] = structured_output
                        if presentations is not None:
                            terminal_payload["presentations"] = presentations
                        self.store.transition(
                            worker_id,
                            "completed",
                            expected={"working"},
                            result=result.assistant_text,
                            event_type="worker_completed",
                            event_payload=terminal_payload or None,
                        )
                        return
                working = continued
                continue
        except DelegatedToolInputRequired as exc:
            try:
                self._sync_history_events(working)
            except Exception as sync_exc:
                error = (
                    "delegated tool history event sync failed: "
                    f"{type(sync_exc).__name__}: {sync_exc}"
                )
                self.store.transition(
                    worker_id,
                    "failed",
                    expected={"working"},
                    error=error,
                    event_type="worker_failed",
                )
                return
            latest = self.store.get(worker_id)
            if latest.status == "cancellation_requested":
                self.runtime.delegated_tools.cancel_pending(
                    latest.session_id,
                    reason="worker cancellation raced delegated tool request",
                )
                self.store.transition(
                    worker_id,
                    "canceled",
                    expected={"cancellation_requested"},
                    result=latest.result,
                    event_type="worker_canceled",
                    event_payload={"delegated_tool_request_raced_cancellation": True},
                )
                return
            if latest.status != "working":
                return
            self.store.transition(
                worker_id,
                "input_required",
                expected={"working"},
                result=latest.result,
                event_type="worker_delegated_tool_input_required",
                event_payload={
                    "call_id": exc.call.call_id,
                    "tool_name": exc.call.tool_name,
                    "arguments": exc.call.arguments,
                    "arguments_sha256": exc.call.arguments_sha256,
                    "catalog_revision": exc.call.catalog_revision,
                },
            )
        except RunCancellationRequested as exc:
            error = str(exc)
            try:
                self._sync_history_events(working)
            except Exception as sync_exc:
                error += f"; history event sync failed: {type(sync_exc).__name__}: {sync_exc}"
            latest = self.store.get(worker_id)
            if latest.status == "canceled":
                return
            self.store.transition(
                worker_id,
                "canceled",
                expected={"working", "cancellation_requested"},
                result=latest.result,
                error=error,
                event_type="worker_canceled",
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            try:
                self._sync_history_events(working)
            except Exception as sync_exc:
                error += f"; history event sync failed: {type(sync_exc).__name__}: {sync_exc}"
            latest = self.store.get(worker_id)
            if latest.status == "canceled":
                return
            if latest.status == "cancellation_requested":
                self.store.transition(
                    worker_id,
                    "canceled",
                    expected={"cancellation_requested"},
                    result=latest.result,
                    error=error,
                    event_type="worker_canceled",
                    event_payload={"failure_raced_cancellation": True},
                )
                return
            self.store.transition(
                worker_id,
                "failed",
                expected={"working"},
                result=latest.result,
                error=error,
                event_type="worker_failed",
            )

    def _queue_message(self, current: WorkerRecord, message: str, *, source: str) -> None:
        text = message
        if not text.strip():
            raise ValueError("worker message must not be empty")
        control = self.runtime.history.enqueue_control_message(
            current.session_id, text, source=source
        )
        self.store.append_event(
            current.worker_id,
            "worker_message_queued",
            {
                "control_id": control["control_id"],
                "message": text,
                "source": source,
            },
        )

    def _output_spec(
        self,
        record: WorkerRecord,
        *,
        events: list[WorkerEvent] | None = None,
    ) -> CallerOutputSpec | None:
        events = self.store.events(record.worker_id) if events is None else events
        if not events:
            return None
        payload = events[0].payload.get("caller_output_spec")
        if not isinstance(payload, dict):
            return None
        schema = payload.get("schema")
        mechanical_fields = payload.get("mechanical_fields")
        if not isinstance(schema, dict) or not isinstance(mechanical_fields, dict):
            raise RuntimeError(f"Worker {record.worker_id} has an invalid caller output spec")
        return prepare_caller_output_spec(schema, mechanical_fields,
                                          terminal_output=payload.get("terminal_output", False))


def _pid_is_alive(value: Any) -> bool:
    try:
        pid = int(value)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _timestamp_age_seconds(value: Any) -> float | None:
    try:
        timestamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return round(
        max(0.0, (datetime.now(timezone.utc) - timestamp.astimezone(timezone.utc)).total_seconds()),
        3,
    )
