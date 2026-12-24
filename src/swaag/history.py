from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager
from collections import OrderedDict

import hashlib
import json
import struct
import tempfile
import os
import re
import sqlite3
import stat
from dataclasses import asdict, dataclass
from pathlib import Path
from itertools import zip_longest
from threading import Lock
from typing import Any, Callable, Iterable, Iterator
from weakref import WeakValueDictionary

from swaag.capacity import positive_capacity, require_capacity
from swaag.session_lock import exclusive_control_mutation, session_execution_lock, session_control_lock
from swaag.history_quarantine import deletion_candidate_observed
from swaag.control_retirement import (
    CONTROL_RETIREMENT_MIGRATION, ControlPayloadRetired, ControlRetirementIncomplete,
    RetiredControl, projection_paths, inspect_projection, remove_verified_projection,
    require_no_control_projections, sync_control_projection_directories,
)
from swaag.questions import question_record, normalize_question, QUESTION_FIELDS
from swaag.redaction import redact_for_persistence
from swaag.environment.state import EnvironmentState, ProcessRecord, ShellSessionState, WorkspaceState
from swaag.heartbeat import validate_worker_phase, validate_worker_substate
from swaag.history_archive import ArchiveStorageError, HistoryArchiveStore
from swaag.sqlite_schema import apply_sqlite_migrations, managed_sqlite_connection
from swaag.events import (
    ALLOWED_EVENT_TYPES, READABLE_EVENT_TYPES, EventSchemaError, create_event, verify_event_integrity,
    DELETION_CANDIDATE_MANIFEST, HISTORY_DELETION_GAP,
)
from swaag.history_deletion_candidate import (
    CanonicalDeletionFence, DeletionCandidateError,
    read_local_candidate_fence, require_canonical_deletion_candidate,
    _read_verified_candidate_events,
)
from swaag.types import (
    AttachmentReference,
    CodeCheckpoint,
    DeferredTask,
    DerivedFileWrite,
    FileView,
    HistoryEvent,
    Message,
    Note,
    PromptInstruction,
    ReaderState,
    SessionMetrics,
    SessionState,
)
from swaag.fsops import append_text, ensure_dir, write_text as _fsops_write_text
from swaag.utils import (
    is_storage_identifier,
    new_id,
    scoped_storage_path,
    stable_json_dumps,
    to_jsonable,
    utc_now_iso,
)


class HistoryCorruptionError(RuntimeError):
    pass


class HistoryInvariantError(RuntimeError):
    pass


class HistoryDeletionGapError(HistoryInvariantError):
    """A quarantined or unsupported gapped history cannot authorize execution."""


def model_failure_requires_reconciliation(payload: dict[str, Any]) -> bool:
    """A sent/unknown or explicitly suppressed original cannot auto-replay."""
    return (
        payload.get("model_http_request_sent") is True
        or payload.get("model_http_request_sent") == "unknown"
        or payload.get("provider_effect_uncertain") is True
        or payload.get("automatic_retry_suppressed") is True
    )


# Retain a compact, explicitly projected view of the canonical events. A
# projected row is not a HistoryEvent and must never be hashed or exported
# as though it were the original. The source hash identifies that original.
_CONTROL_ACCEPTANCE_EVENT_TYPES = (
    "control_message_processed", "agent_question_revised", "agent_question_revision_rejected",
)

_RECOVERY_EVENT_TYPES = frozenset({
    "model_request_sent", "model_response_received", "model_call_failed",
    "retry", "model_call_preempted", "model_call_replayed",
    "model_call_replay_invalidated", "orchestrator_interaction_unavailable",
    "turn_started", "turn_finished", "turn_cancelled", "control_message_processed",
    "tool_called", "tool_dispatch_intent", "tool_result", "tool_error",
    "tool_effect_verification_failed", "artifact_created",
})
_RECOVERY_KEYS = (
    "call_id", "attempt", "dispatch_attempt", "preemption_id", "request_sha256",
    "operation", "model_http_request_sent", "provider_effect_uncertain",
    "automatic_retry_suppressed", "receipt_no_replay", "terminal_control_ids",
    "control_id", "termination_reason", "booked_failure_no_replay",
    "tool_effect_outcome_uncertain", "tool_name", "tool_kind", "error_type",
    "tool_effect_outcome_reason", "external_provider_id", "executor",
)


@dataclass(frozen=True, slots=True)
class RecoveryEventRef:
    """Identity of one verified source event, not a reconstructed event."""
    sequence: int
    hash: str
    event_type: str


@dataclass(frozen=True, slots=True)
class _RecoveryRow:
    ref: RecoveryEventRef
    fields: tuple[tuple[str, Any], ...]

    def payload(self) -> dict[str, Any]:
        return dict(self.fields)


def _project_recovery_event(event: HistoryEvent) -> _RecoveryRow | None:
    if event.event_type not in _RECOVERY_EVENT_TYPES:
        return None
    fields = []
    for key in _RECOVERY_KEYS:
        value = event.payload.get(key)
        # Keep only necessary primitive values, not model input/output,
        # arbitrary malformed objects or mutable references to an event.
        if key == "terminal_control_ids":
            value = (tuple(item for item in value if isinstance(item, str) and item)
                     if isinstance(value, list) else None)
        elif type(value) not in (str, int, bool, type(None)):
            value = None
        fields.append((key, value))
    return _RecoveryRow(
        RecoveryEventRef(event.sequence, event.hash, event.event_type), tuple(fields)
    )


@dataclass(frozen=True, slots=True)
class _RecoverySnapshot:
    stamp: tuple[int, int, int, int, int]
    sequence: int
    tail_hash: str | None
    rows: tuple[_RecoveryRow, ...]


def recorded_model_replay_failure(history, session_id: str, *,
                                  control_id: str | None = None) -> RecoveryEventRef | None:
    """Find canonical no-replay evidence and return its exact source identity.

    Receipt linkage is scoped to the original. The derived SQLite search
    index is not authority for the absence of a failure. No model payload
    is loaded from that index or retained in the recovery projection.
    """
    for row in reversed(history._canonical_recovery_rows(session_id)):
        event = row.ref
        if event.event_type not in {"model_call_failed", "turn_finished",
                                    "orchestrator_interaction_unavailable"}:
            continue
        payload = row.payload()
        ids = payload.get("terminal_control_ids")
        linked = bool(ids)
        exact = linked and control_id in ids if control_id is not None else linked
        direct = payload.get("control_id")
        if control_id is not None and not (exact or direct == control_id):
            continue
        if event.event_type == "model_call_failed":
            if (model_failure_requires_reconciliation(payload)
                    or linked and payload.get("receipt_no_replay") is True):
                return event
        elif (event.event_type == "turn_finished" and linked
              and payload.get("termination_reason") in
                  {"booked_metadata_failure", "booked_usage_failure"}):
            return event
        elif (event.event_type == "orchestrator_interaction_unavailable"
              and isinstance(direct, str) and direct
              and payload.get("booked_failure_no_replay") is True):
            return event
    return None


CHECKPOINT_FILE_NAME = "checkpoint.json"
ACTIVE_RUN_FILE_NAME = "active_run.json"
CONTROL_INBOX_DIR_NAME = "control_inbox"
CONTROL_PROCESSED_DIR_NAME = "control_processed"

_STATEFUL_REBUILD_EVENT_TYPES = frozenset(
    {
        "agent_question",
        "agent_question_resolved",
        "agent_question_revised",
        "agent_progress",
        "worker_question_inventory",
        "session_created",
        "session_renamed",
        "message_added",
        "history_compacted",
        "history_compressed",
        "history_reprojected",
        "turn_finished",
        "deferred_task_queued",
        "deferred_task_consumed",
        "code_checkpoint_created",
        "code_checkpoint_restored",
        "attachment_added",
        "note_added",
        "note_replaced",
        "note_removed",
        "notes_compacted",
        "prompt_instruction_added",
        "prompt_instruction_replaced",
        "prompt_instruction_removed",
        "reader_opened",
        "reader_chunk_read",
        "environment_initialized",
        "filesystem_listed",
        "filesystem_read",
        "workspace_snapshot",
        "shell_command_completed",
        "process_started",
        "process_polled",
        "process_completed",
        "process_timed_out",
        "process_killed",
        "wait_entered",
        "wait_resumed",
        "wait_completed",
        "file_chunk_read",
        "file_read_for_edit",
        "edit_previewed",
        "edit_applied",
        "file_write_applied",
        "file_write_failed",
    }
)

_IGNORED_REBUILD_EVENT_TYPES = READABLE_EVENT_TYPES - _STATEFUL_REBUILD_EVENT_TYPES
_HISTORY_INDEX_MIGRATIONS = (
    (
        """
        CREATE TABLE IF NOT EXISTS events (
            session_id TEXT NOT NULL,
            sequence INTEGER NOT NULL,
            event_id TEXT NOT NULL UNIQUE,
            timestamp TEXT NOT NULL,
            event_type TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            prev_hash TEXT,
            event_hash TEXT NOT NULL,
            PRIMARY KEY (session_id, sequence)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS indexed_sessions (
            session_id TEXT PRIMARY KEY,
            complete_through INTEGER NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS control_messages (
            control_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            message TEXT NOT NULL,
            source TEXT NOT NULL,
            created_at TEXT NOT NULL,
            priority INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'pending',
            processed_at TEXT
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS events_session_type_sequence
        ON events(session_id, event_type, sequence)
        """,
        """
        CREATE INDEX IF NOT EXISTS control_pending_session
        ON control_messages(session_id, status, priority DESC, created_at, control_id)
        """,
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
            session_id UNINDEXED,
            sequence UNINDEXED,
            event_type,
            content,
            tokenize='unicode61'
        )
        """,
    ),
    ("ALTER TABLE control_messages ADD COLUMN authority_json TEXT NOT NULL DEFAULT '[]'",),
    CONTROL_RETIREMENT_MIGRATION,
)


def _default_session_name(session_id: str) -> str:
    return f"session-{session_id.split('_')[-1][:8]}"


def _slugify_session_name(text: str, *, limit: int = 48) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "-", text.strip().lower()).strip("-")
    if not cleaned:
        return ""
    return cleaned[:limit].strip("-")


def _ensure_directory(path: Path) -> Path:
    ensure_dir(path)
    return path


def _bounded_search_preview(
    text: str,
    *,
    query_phrase: str,
    exact_terms: Iterable[str],
    tokens: Iterable[str],
    limit: int,
) -> str:
    """Return a bounded excerpt around the strongest lexical match.

    A prefix-only preview can hide the very field that caused a history event to
    match when large payload fields sort before it. Prefer the complete query
    phrase, then quoted exact terms, then the rarest matching token.
    """
    limit = max(1, int(limit))
    if len(text) <= limit:
        return text
    folded = text.casefold()
    anchor_pos: int | None = None
    anchor_len = 1
    phrase = query_phrase.strip().casefold()
    if phrase:
        found = folded.find(phrase)
        if found >= 0:
            anchor_pos, anchor_len = found, len(phrase)
    if anchor_pos is None:
        for term in exact_terms:
            candidate = str(term).strip().casefold()
            if not candidate:
                continue
            found = folded.find(candidate)
            if found >= 0:
                anchor_pos, anchor_len = found, len(candidate)
                break
    if anchor_pos is None:
        candidates: list[tuple[int, int, int, int]] = []
        for order, term in enumerate(dict.fromkeys(str(item).strip().casefold() for item in tokens)):
            if not term:
                continue
            found = folded.find(term)
            if found >= 0:
                candidates.append((folded.count(term), order, found, len(term)))
        if candidates:
            _, _, anchor_pos, anchor_len = min(candidates)
    if anchor_pos is None:
        return text[:limit]
    midpoint = anchor_pos + anchor_len // 2
    start = max(0, midpoint - limit // 2)
    start = min(start, max(0, len(text) - limit))
    return text[start:start + limit]



# Bound the cache by total identities per live root, not by payload size.
# Histories beyond this bound are still fully verified with streaming reads;
# they simply do not retain an unbounded in-memory identity index.
_SOURCE_IDENTITY_CACHE_LIMIT = 65536


@dataclass(frozen=True, slots=True)
class _SourceEventRef:
    sequence: int
    hash: str
    event_type: str
    receipt_keys: frozenset[bytes]


def _receipt_key(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf-8")).digest()


def _source_event_ref(event: HistoryEvent) -> _SourceEventRef:
    direct = event.payload.get("control_id")
    terminal = event.payload.get("terminal_control_ids")
    ids = {_receipt_key(direct)} if isinstance(direct, str) else set()
    if isinstance(terminal, list):
        ids.update(_receipt_key(value) for value in terminal if isinstance(value, str))
    return _SourceEventRef(event.sequence, event.hash, event.event_type, frozenset(ids))


@dataclass(slots=True)
class _SourceIdentityIndex:
    stamp: tuple[int, int, int, int, int]
    refs: list[_SourceEventRef]
    weight: int


@dataclass(frozen=True, slots=True)
class _TrustedCheckpoint:
    stamp: tuple[int, int, int, int, int]
    digest: bytes


@dataclass(frozen=True, slots=True)
class _VerifiedSourceTail:
    sequence: int
    stamp: tuple[int, int, int, int, int]
    hash: str
    contains_deletion_gap: bool = False


class _VerifiedJsonlStats(dict[str, _VerifiedSourceTail]):
    """Verified file observations shared only by live stores in one process."""

    def __init__(self) -> None:
        super().__init__()
        self.recovery: OrderedDict[str, _RecoverySnapshot] = OrderedDict()
        self.recovery_lock = Lock()
        self.source_indexes: OrderedDict[str, _SourceIdentityIndex] = OrderedDict()
        self.checkpoint_digests: OrderedDict[str, _TrustedCheckpoint] = OrderedDict()

    def checkpoint_get(self, session_id: str) -> _TrustedCheckpoint | None:
        with self.recovery_lock:
            value = self.checkpoint_digests.get(session_id)
            if value is not None:
                self.checkpoint_digests.move_to_end(session_id)
            return value

    def checkpoint_put(self, session_id: str, value: _TrustedCheckpoint) -> None:
        with self.recovery_lock:
            self.checkpoint_digests[session_id] = value
            self.checkpoint_digests.move_to_end(session_id)
            while len(self.checkpoint_digests) > 64:
                self.checkpoint_digests.popitem(last=False)

    def source_snapshot_get(self, session_id: str, stamp, archive_count: int | None):
        with self.recovery_lock:
            index = self.source_indexes.get(session_id)
            if (index is None or index.stamp != stamp or
                    (archive_count is not None and len(index.refs) != archive_count)):
                return None
            self.source_indexes.move_to_end(session_id)
            return tuple(index.refs)

    def _trim_source_indexes(self) -> None:
        while (len(self.source_indexes) > 64 or
               sum(item.weight for item in self.source_indexes.values())
                   > _SOURCE_IDENTITY_CACHE_LIMIT):
            self.source_indexes.popitem(last=False)

    def source_page_get(self, session_id: str, stamp, start: int, limit: int,
                        types: tuple[str, ...], archive_count: int | None):
        with self.recovery_lock:
            index = self.source_indexes.get(session_id)
            if (index is None or index.stamp != stamp or
                    (archive_count is not None and len(index.refs) != archive_count)):
                return None
            self.source_indexes.move_to_end(session_id)
            end = min(len(index.refs), start + limit - 1)
            if end < start:
                return [], start
            # Copy only this exact page under the lock. A later append
            # cannot change its membership or cursor.
            refs = index.refs[start - 1:end]
            return [ref for ref in refs if not types or ref.event_type in types], end + 1

    def source_index_put(self, session_id: str, stamp, refs: list[_SourceEventRef] | None) -> None:
        with self.recovery_lock:
            self.source_indexes.pop(session_id, None)
            if refs is not None:
                weight = sum(1 + len(ref.receipt_keys) for ref in refs)
                if weight <= _SOURCE_IDENTITY_CACHE_LIMIT:
                    self.source_indexes[session_id] = _SourceIdentityIndex(stamp, refs, weight)
                    self._trim_source_indexes()

    def source_index_after_append(self, session_id: str, before, after,
                                  event: HistoryEvent, added_bytes: int) -> None:
        with self.recovery_lock:
            index = self.source_indexes.get(session_id)
            ref = _source_event_ref(event)
            if (before is None and event.sequence == 1 and event.prev_hash is None
                    and after[2] == added_bytes):
                self.source_indexes[session_id] = _SourceIdentityIndex(after, [ref], 1 + len(ref.receipt_keys))
            elif (index is not None and index.stamp == before
                  and len(index.refs) == event.sequence - 1
                  and index.refs and index.refs[-1].hash == event.prev_hash
                  and before[:2] == after[:2]
                  and after[2] == before[2] + added_bytes):
                index.refs.append(ref)
                index.weight += 1 + len(ref.receipt_keys)
                index.stamp = after
            else:
                self.source_indexes.pop(session_id, None)
                return
            self.source_indexes.move_to_end(session_id)
            self._trim_source_indexes()

    def recovery_get(self, session_id: str) -> _RecoverySnapshot | None:
        with self.recovery_lock:
            result = self.recovery.get(session_id)
            if result is not None:
                self.recovery.move_to_end(session_id)
            return result

    def recovery_put(self, session_id: str, value: _RecoverySnapshot | None) -> None:
        with self.recovery_lock:
            if value is None:
                self.recovery.pop(session_id, None)
                return
            self.recovery[session_id] = value
            self.recovery.move_to_end(session_id)
            # Bound only the in-memory cache, never source history coverage.
            while len(self.recovery) > 64:
                self.recovery.popitem(last=False)


_VERIFIED_JSONL_POOLS: WeakValueDictionary[tuple[int, Path], _VerifiedJsonlStats] = WeakValueDictionary()
_VERIFIED_JSONL_POOLS_LOCK = Lock()


def _verified_jsonl_stats_for(root: Path) -> _VerifiedJsonlStats:
    # Stores for the worker runtime, orchestrator and status reader use the
    # same journal. Their own validated appends must not look like unrelated
    # external edits to one another. Weak ownership releases unused roots;
    # process identity avoids inheriting another process's pool after a fork.
    key = (os.getpid(), root.resolve())
    with _VERIFIED_JSONL_POOLS_LOCK:
        stats = _VERIFIED_JSONL_POOLS.get(key)
        if stats is None:
            stats = _VerifiedJsonlStats()
            _VERIFIED_JSONL_POOLS[key] = stats
        return stats


class HistoryStore:
    def __init__(
        self,
        root: Path,
        *,
        write_projections: bool = True,
        event_observer: Callable[[HistoryEvent], None] | None = None,
        secret_values: Iterable[str] = (),
        max_pending_controls: int = 256,
        require_deletion_candidate: bool = False,
    ):
        self.max_pending_controls = positive_capacity(max_pending_controls, "max_pending_controls")
        self.root = Path(root).expanduser()
        self.write_projections = write_projections and not require_deletion_candidate
        self.event_observer = event_observer
        self.secret_values = tuple(str(item) for item in secret_values if str(item))
        # Verified JSONL state within this process. The complete history is
        # hash-chain checked once (or whenever the source file changes), not
        # rescanned from byte zero after *every* durable event. Large SWAAG
        # conversations previously spent minutes rescanning 300+ MB journals.
        # File identity includes mtime_ns, inode, size and device. External
        # edits invalidate this cache and trigger full integrity validation.
        self._verified_jsonl_stats = _verified_jsonl_stats_for(self.root)
        self._candidate_observation = None
        # Explicit inspection never falls back to creating an ordinary store
        # if the marker disappears between the caller probe and this open.
        self._candidate_quarantined = require_deletion_candidate
        if not self.is_deletion_candidate():
            _ensure_directory(self.root)
            self._init_sqlite_history()


    def is_deletion_candidate(self) -> bool:
        # Once observed, removing a marker cannot authorize this instance.
        # This is not a durable external tamper fence for a fresh process.
        if not self._candidate_quarantined and deletion_candidate_observed(self.root):
            self._candidate_quarantined = True
        return self._candidate_quarantined

    def _require_not_deletion_candidate(self) -> None:
        if self.is_deletion_candidate():
            raise HistoryDeletionGapError(
                "Staged history deletion candidate is read-only; execution and recovery are refused")

    def _candidate_fence(self) -> CanonicalDeletionFence:
        """Check local staging consistency, never confer independent restore authority."""
        if not os.path.lexists(self.root / DELETION_CANDIDATE_MANIFEST):
            raise HistoryDeletionGapError("Staged history deletion candidate has lost its quarantine marker")
        try:
            expected = read_local_candidate_fence(self.root)
            manifest = self.root / DELETION_CANDIDATE_MANIFEST
            session = self.root / expected.session_id
            source = session / "complete_history.jsonl"
            if self.root.is_symlink() or session.is_symlink() or source.is_symlink():
                raise DeletionCandidateError("staged source paths are unsafe")
            before = (self._jsonl_file_stamp(manifest), self._jsonl_file_stamp(source))
            observed = (expected, before)
            # A staging file still present means publication was interrupted.
            # Do not let a cached observation hide such a transition.
            staging = source.with_name(".candidate-history-staging")
            if (self._candidate_observation != observed or staging.exists()
                    or staging.is_symlink() or source.is_symlink() or manifest.is_symlink()):
                require_canonical_deletion_candidate(self.root, expected)
                if before != (self._jsonl_file_stamp(manifest), self._jsonl_file_stamp(source)):
                    raise DeletionCandidateError("staged source changed during validation")
                self._candidate_observation = observed
            return expected
        except (DeletionCandidateError, OSError, ValueError, TypeError) as exc:
            self._candidate_observation = None
            raise HistoryCorruptionError("Staged history deletion candidate is unverified") from None

    def _require_candidate_session(self, session_id: str) -> CanonicalDeletionFence | None:
        if not self.is_deletion_candidate():
            return None
        expected = self._candidate_fence()
        if expected.session_id != session_id:
            raise HistoryDeletionGapError("Staged deletion candidate contains only its verified session")
        return expected

    def _read_candidate_events(self, session_id: str) -> tuple[HistoryEvent, ...]:
        expected = self._require_candidate_session(session_id)
        if expected is None:
            raise HistoryInvariantError("Staged candidate reader requires quarantine")
        try:
            manifest = self.root / DELETION_CANDIDATE_MANIFEST
            source = self.root / session_id / "complete_history.jsonl"
            def stamps():
                return (self._jsonl_file_stamp(manifest), self._jsonl_file_stamp(source))
            observed = self._candidate_observation
            if observed is None or observed != (expected, stamps()):
                raise DeletionCandidateError("staged source changed after verification")
            events = _read_verified_candidate_events(self.root, expected)
            if observed != (expected, stamps()):
                raise DeletionCandidateError("staged source changed during read")
            return events
        except (DeletionCandidateError, OSError, ValueError, TypeError) as exc:
            self._candidate_observation = None
            raise HistoryCorruptionError("Staged history deletion candidate is unverified") from None

    def _require_executable_history(self, session_id: str) -> None:
        self._require_not_deletion_candidate()
        # The regular source parser refuses deletion gaps outside an isolated
        # candidate root. Reuse an exact verified file stamp for the warm
        # control/turn path; never trust a derived projection as authority.
        path = self.history_path(session_id)
        if path.exists():
            cached = self._verified_jsonl_stats.get(session_id)
            if cached is None or cached.stamp != self._jsonl_file_stamp(path):
                cached = self._ensure_session_indexed(session_id)
            if cached is not None and cached.contains_deletion_gap:
                raise HistoryDeletionGapError("Staged deletion gaps cannot authorize execution")

    def _require_writable_history(self, session_id: str, *, allow_uncreated: bool = False) -> None:
        """Check exact active identity while the stable mutation fence is held."""
        self._require_not_deletion_candidate()
        if self.history_path(session_id).is_file():
            return
        catalog = self.root / "archives" / "catalog.sqlite3"
        if os.path.lexists(catalog):
            archived = HistoryArchiveStore(self.root).resolve(session_id)
            if archived is not None and archived.session_id == session_id:
                raise HistoryInvariantError("Archived session is immutable")
        # A precreation receipt is supported; missing previously committed
        # history is not a new identity or permission to create it.
        if self._sqlite_complete_through(session_id):
            raise HistoryCorruptionError("Canonical active history is missing")
        with self._sqlite_connect() as connection:
            if connection.execute(
                "SELECT 1 FROM events WHERE session_id=? LIMIT 1", (session_id,)
            ).fetchone():
                raise HistoryCorruptionError("Canonical active history is missing")
        if not allow_uncreated:
            raise HistoryInvariantError("Canonical active history is missing")

    def sqlite_history_path(self) -> Path:
        return self.root / "history.sqlite3"

    def _sqlite_connect(self) -> AbstractContextManager[sqlite3.Connection]:
        self._require_not_deletion_candidate()
        return managed_sqlite_connection(
            self.sqlite_history_path(),
            before_open=self._require_not_deletion_candidate,
            pragmas=('PRAGMA journal_mode=WAL', 'PRAGMA synchronous=FULL', 'PRAGMA foreign_keys=ON', 'PRAGMA busy_timeout=30000'),
        )

    def _init_sqlite_history(self) -> None:
        version = tuple(int(part) for part in sqlite3.sqlite_version.split(".")[:3])
        if version < (3, 51, 3):
            raise RuntimeError(
                f"SWAAG durable history requires SQLite >= 3.51.3 (found {sqlite3.sqlite_version})"
            )
        with self._sqlite_connect() as connection:
            apply_sqlite_migrations(
                connection,
                store_name="history index",
                migrations=_HISTORY_INDEX_MIGRATIONS,
            )

    @staticmethod
    def _event_search_content(event: HistoryEvent) -> str:
        return stable_json_dumps({"type": event.event_type, "payload": event.payload}, indent=None)

    def _sqlite_insert_event(self, connection: sqlite3.Connection, event: HistoryEvent) -> None:
        payload_json = stable_json_dumps(event.payload, indent=None)
        metadata_json = stable_json_dumps(event.metadata, indent=None)
        inserted = connection.execute(
            """
            INSERT OR IGNORE INTO events(
                session_id, sequence, event_id, timestamp, event_type,
                payload_json, metadata_json, prev_hash, event_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.session_id,
                event.sequence,
                event.id,
                event.timestamp,
                event.event_type,
                payload_json,
                metadata_json,
                event.prev_hash,
                event.hash,
            ),
        )
        # Canonical and search rows are committed in the same transaction. A
        # newly inserted event cannot already have a search row in a valid index.
        # The FTS identity columns are UNINDEXED: checking them for every append
        # scans all prior rows and makes reconstruction quadratic. On duplicate
        # canonical rows, keep the existing missing-search-row repair path.
        exists = None if inserted.rowcount == 1 else connection.execute(
            "SELECT 1 FROM events_fts WHERE session_id=? AND sequence=? LIMIT 1",
            (event.session_id, event.sequence),
        ).fetchone()
        if exists is None:
            connection.execute(
                "INSERT INTO events_fts(session_id, sequence, event_type, content) VALUES (?, ?, ?, ?)",
                (event.session_id, event.sequence, event.event_type, self._event_search_content(event)),
            )

    def _sqlite_complete_through(self, session_id: str) -> int:
        with self._sqlite_connect() as connection:
            row = connection.execute(
                "SELECT complete_through FROM indexed_sessions WHERE session_id=?",
                (session_id,),
            ).fetchone()
            return int(row[0]) if row is not None else 0

    def orchestrator_delivery_anchor(
        self, session_id: str, control_id: str, *, replay_existing: bool = False,
    ) -> int:
        """Locate the first relevant committed event without replaying old turns.

        The caller has durably accepted the finalized control but has NOT yet
        scheduled new execution. For a new receipt, begin immediately after
        the current exact committed event cursor, before any progress can race
        into existence. For a repeat/reconnect, reuse the earliest previously
        committed control/progress event for that exact immutable control ID.
        Integrity verification remains in read_history_event_page: this query
        only chooses a starting sequence and never serves unverified content.
        """
        self._require_not_deletion_candidate()
        if not isinstance(control_id, str) or not control_id:
            raise ValueError("control_id is required")
        self.require_control_payload_available(session_id, control_id)
        if not self.history_path(session_id).exists():
            return 1
        with self._sqlite_connect() as connection:
            first = connection.execute(
                """
                SELECT MIN(sequence) FROM events
                WHERE session_id=?
                  AND event_type IN ('control_message_processed','assistant_progress')
                  AND json_extract(payload_json, '$.control_id')=?
                """, (session_id, control_id),
            ).fetchone()
            indexed = connection.execute(
                "SELECT complete_through FROM indexed_sessions WHERE session_id=?",
                (session_id,),
            ).fetchone()
        if first and first[0] is not None:
            return int(first[0])
        if replay_existing:
            # Legacy completed receipts may not carry a control ID in their
            # events. Retain their old exact full-history replay semantics.
            return 1
        return (int(indexed[0]) if indexed else 0) + 1

    @staticmethod
    def _jsonl_file_stamp(path: Path) -> tuple[int, int, int, int, int]:
        stat = path.stat()
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def _ensure_session_indexed(self, session_id: str) -> _VerifiedSourceTail | None:
        expected_candidate = self._require_candidate_session(session_id)
        path = self.history_path(session_id)
        if not path.exists():
            if expected_candidate is not None:
                raise HistoryCorruptionError("Staged candidate source disappeared")
            return None
        indexed_through = self._sqlite_complete_through(session_id)
        before_stamp = self._jsonl_file_stamp(path)
        cached = self._verified_jsonl_stats.get(session_id)
        if (cached is not None and cached.sequence == indexed_through
                and cached.stamp == before_stamp):
            if cached.contains_deletion_gap and expected_candidate is None:
                raise HistoryDeletionGapError("Staged deletion gap has lost its quarantine marker")
            if expected_candidate is not None and (
                    cached.sequence != expected_candidate.event_count
                    or cached.hash != expected_candidate.tail_hash
                    or not cached.contains_deletion_gap):
                raise HistoryCorruptionError("Cached history differs from the staged deletion fence")
            # Validated local appends keep the exact original tail. No full
            # journal scan is needed on the ordinary warm path.
            return cached

        # A cold/external change requires canonical chain verification. Keep
        # only compact identities and stream missing rows into one transaction;
        # failed verification rolls back all derived inserts. The writer lock
        # also prevents cooperating appenders racing this cold snapshot.
        refs: list[_SourceEventRef] | None = []
        weight = 0
        with self._sqlite_connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            stamp = self._jsonl_file_stamp(path)
            row = connection.execute(
                "SELECT complete_through FROM indexed_sessions WHERE session_id=?",
                (session_id,),
            ).fetchone()
            indexed_through = int(row[0]) if row is not None else 0
            cached = self._verified_jsonl_stats.get(session_id)
            if (cached is not None and cached.sequence == indexed_through
                    and cached.stamp == stamp):
                if cached.contains_deletion_gap and expected_candidate is None:
                    raise HistoryDeletionGapError("Staged deletion gap has lost its quarantine marker")
                if expected_candidate is not None and (
                        cached.sequence != expected_candidate.event_count
                        or cached.hash != expected_candidate.tail_hash
                        or not cached.contains_deletion_gap):
                    raise HistoryCorruptionError("Cached history differs from the staged deletion fence")
                return cached
            tail = None
            contains_gap = False
            for event in self._iter_verified_source_events(
                session_id, path=path, stamp=stamp, archive=None,
                archive_count=None, connection=connection
            ):
                tail = event
                contains_gap = contains_gap or event.event_type == HISTORY_DELETION_GAP
                if refs is not None:
                    ref = _source_event_ref(event)
                    weight += 1 + len(ref.receipt_keys)
                    if weight <= _SOURCE_IDENTITY_CACHE_LIMIT:
                        refs.append(ref)
                    else:
                        refs = None
            assert tail is not None  # The verified scan rejects an empty source.
            if expected_candidate is not None and (
                    tail.sequence != expected_candidate.event_count
                    or tail.hash != expected_candidate.tail_hash or not contains_gap):
                raise HistoryCorruptionError("Canonical source differs from the staged deletion fence")
            verified = _VerifiedSourceTail(tail.sequence, stamp, tail.hash, contains_gap)
        self._verified_jsonl_stats[session_id] = verified
        self._verified_jsonl_stats.source_index_put(session_id, stamp, refs)
        return verified

    def _iter_history_sqlite(
        self,
        session_id: str,
        *,
        start_sequence: int = 1,
        end_sequence: int | None = None,
        event_types: Iterable[str] = (),
        reverse: bool = False,
        receipt_control_id: str | None = None,
    ) -> Iterator[HistoryEvent]:
        sql = (
            "SELECT session_id, sequence, event_id, timestamp, event_type, payload_json, "
            "metadata_json, prev_hash, event_hash FROM events WHERE session_id=? AND sequence>=?"
        )
        params: list[Any] = [session_id, start_sequence]
        if end_sequence is not None:
            sql += " AND sequence<=?"
            params.append(end_sequence)
        selected_types = tuple(dict.fromkeys(event_types))
        if selected_types:
            sql += " AND event_type IN (" + ",".join("?" for _ in selected_types) + ")"
            params.extend(selected_types)
        if receipt_control_id is not None:
            sql += (
                " AND (json_extract(payload_json, '$.control_id')=?"
                " OR (json_type(payload_json, '$.terminal_control_ids')='array'"
                " AND EXISTS (SELECT 1 FROM json_each(payload_json, '$.terminal_control_ids')"
                " WHERE type='text' AND value=?)))"
            )
            params.extend((receipt_control_id, receipt_control_id))
        sql += " ORDER BY sequence DESC" if reverse else " ORDER BY sequence"
        with self._sqlite_connect() as connection:
            for row in connection.execute(sql, params):
                yield HistoryEvent(
                    id=str(row["event_id"]),
                    session_id=str(row["session_id"]),
                    sequence=int(row["sequence"]),
                    timestamp=str(row["timestamp"]),
                    type=str(row["event_type"]),
                    version=1,
                    payload=json.loads(str(row["payload_json"])),
                    metadata=json.loads(str(row["metadata_json"])),
                    prev_hash=row["prev_hash"],
                    hash=str(row["event_hash"]),
                )

    def guard(self, state: SessionState, operation_name: str) -> HistoryGuard:
        return HistoryGuard(self, state, operation_name)

    def _session_dir(self, session_id: str) -> Path:
        return scoped_storage_path(self.root, session_id, label="session_id")

    def history_path(self, session_id: str) -> Path:
        return self._session_dir(session_id) / "complete_history.jsonl"

    def current_state_path(self, session_id: str) -> Path:
        return self._session_dir(session_id) / "current_state.json"

    def notes_path(self, session_id: str) -> Path:
        return self._session_dir(session_id) / "notes.json"

    def reader_state_path(self, session_id: str) -> Path:
        return self._session_dir(session_id) / "reader_state.json"

    def history_index_path(self, session_id: str) -> Path:
        return self._session_dir(session_id) / "history_index.json"

    def checkpoint_path(self, session_id: str) -> Path:
        return self._session_dir(session_id) / CHECKPOINT_FILE_NAME

    def active_run_path(self, session_id: str) -> Path:
        return self._session_dir(session_id) / ACTIVE_RUN_FILE_NAME

    def control_inbox_dir(self, session_id: str) -> Path:
        return self._session_dir(session_id) / CONTROL_INBOX_DIR_NAME

    def control_processed_dir(self, session_id: str) -> Path:
        return self._session_dir(session_id) / CONTROL_PROCESSED_DIR_NAME

    def code_checkpoints_dir(self, session_id: str) -> Path:
        return self._session_dir(session_id) / "code_checkpoints"

    def create(
        self,
        *,
        config_fingerprint: str,
        model_base_url: str,
        session_id: str | None = None,
        session_name: str | None = None,
        session_name_source: str = "placeholder",
    ) -> SessionState:
        self._require_not_deletion_candidate()
        session_id = session_id or new_id("session")
        # A caller of the low-level create API is not allowed to start a new
        # history under an existing or archived identity. Archived originals
        # retain their authority even after active storage has been removed.
        if self.history_path(session_id).exists():
            raise HistoryInvariantError("Existing session identity cannot be recreated")
        archived = HistoryArchiveStore(self.root).resolve(session_id)
        if archived is not None and archived.session_id == session_id:
            raise ValueError("Archived session is immutable; use a distinct new session")
        final_name = (session_name or "").strip() or _default_session_name(session_id)
        state = SessionState(
            session_id=session_id,
            created_at="",
            updated_at="",
            config_fingerprint="",
            model_base_url="",
            session_name=final_name,
            session_name_source=session_name_source if final_name else "placeholder",
        )
        self.record_event(
            state,
            "session_created",
            {
                "session_id": session_id,
                "config_fingerprint": config_fingerprint,
                "model_base_url": model_base_url,
                "created_at": utc_now_iso(),
                "session_name": final_name,
                "session_name_source": session_name_source if final_name else "placeholder",
            },
        )
        return state

    def create_or_load(self, *, config_fingerprint: str, model_base_url: str, session_id: str | None = None) -> SessionState:
        if session_id and self.history_path(session_id).exists():
            return self.rebuild_from_history(session_id, write_projections=False)
        return self.create(config_fingerprint=config_fingerprint, model_base_url=model_base_url, session_id=session_id)

    def create_or_load_user_session(
        self,
        *,
        config_fingerprint: str,
        model_base_url: str,
        session_ref: str | None = None,
        prefer_latest: bool = False,
    ) -> SessionState:
        resolved = self.resolve_session_ref(session_ref, latest_if_none=prefer_latest)
        if resolved is not None:
            return self.rebuild_from_history(resolved, write_projections=False)
        if session_ref is None:
            return self.create(config_fingerprint=config_fingerprint, model_base_url=model_base_url)
        unique_name = self._unique_session_name(session_ref)
        return self.create(
            config_fingerprint=config_fingerprint,
            model_base_url=model_base_url,
            session_name=unique_name,
            session_name_source="explicit",
        )

    def list_sessions(self) -> list[str]:
        return [entry["session_id"] for entry in self.list_session_entries()]

    def list_session_entries(
        self, *, include_internal: bool = False
    ) -> list[dict[str, Any]]:
        if self.is_deletion_candidate():
            return [self._session_entry(self._candidate_fence().session_id)]
        if not self.root.exists():
            return []
        entries: list[dict[str, Any]] = []
        for path in sorted(self.root.iterdir()):
            if (
                not path.is_dir()
                or path.is_symlink()
                or not is_storage_identifier(path.name)
                or not self.history_path(path.name).exists()
                or (not include_internal and path.name.startswith("operation_"))
            ):
                continue
            entries.append(self._session_entry(path.name))
        entries.sort(
            key=lambda item: (
                str(item.get("updated_at", "")),
                str(item.get("created_at", "")),
                str(item.get("session_id", "")),
            ),
            reverse=True,
        )
        return entries

    def latest_session_id(self) -> str | None:
        entries = self.list_session_entries()
        return str(entries[0]["session_id"]) if entries else None

    def resolve_session_ref(self, session_ref: str | None, *, latest_if_none: bool = False) -> str | None:
        if self.is_deletion_candidate():
            expected = self._candidate_fence()
            ref = session_ref.strip() if session_ref is not None else ""
            return expected.session_id if (ref in {expected.session_id, "latest"}
                                          or (not ref and latest_if_none)) else None
        if session_ref is None:
            return self.latest_session_id() if latest_if_none else None
        ref = session_ref.strip()
        if not ref:
            return self.latest_session_id() if latest_if_none else None
        if ref == "latest":
            return self.latest_session_id()
        if is_storage_identifier(ref) and self.history_path(ref).exists():
            return ref
        lowered = ref.casefold()
        matches = [entry for entry in self.list_session_entries() if str(entry.get("session_name", "")).casefold() == lowered]
        if len(matches) > 1:
            raise HistoryInvariantError(f"Session name is ambiguous: {session_ref}")
        if matches:
            return str(matches[0]["session_id"])
        archived = HistoryArchiveStore(self.root).resolve(ref)
        return archived.session_id if archived is not None else None

    def rename_session(self, session_ref: str, new_name: str, *, reason: str = "cli_rename") -> SessionState:
        session_id = self.resolve_session_ref(session_ref, latest_if_none=False)
        if session_id is None:
            raise FileNotFoundError(f"Unknown session: {session_ref}")
        desired_name = new_name.strip()
        if not desired_name:
            raise ValueError("new_name must not be empty")
        collision = self.resolve_session_ref(desired_name, latest_if_none=False)
        if collision is not None and collision != session_id:
            raise ValueError(f"Session name already exists: {desired_name}")
        state = self.rebuild_from_history(session_id, write_projections=False)
        old_name = state.session_name or _default_session_name(session_id)
        if old_name == desired_name:
            return state
        self.record_event(
            state,
            "session_renamed",
            {
                "session_id": session_id,
                "old_name": old_name,
                "new_name": desired_name,
                "reason": reason,
            },
        )
        return state

    def ensure_human_readable_name(self, state: SessionState, seed_text: str) -> str:
        if state.session_name and state.session_name_source != "placeholder":
            return state.session_name
        derived = _slugify_session_name(seed_text) or _default_session_name(state.session_id)
        unique = self._unique_session_name(derived, exclude_session_id=state.session_id)
        old_name = state.session_name or _default_session_name(state.session_id)
        if old_name == unique and state.session_name_source != "placeholder":
            return old_name
        self.record_event(
            state,
            "session_renamed",
            {
                "session_id": state.session_id,
                "old_name": old_name,
                "new_name": unique,
                "reason": "auto_name_from_first_prompt",
            },
        )
        return unique

    def _session_entry(self, session_id: str) -> dict[str, Any]:
        fallback = {
            "session_id": session_id,
            "session_name": _default_session_name(session_id),
            "session_name_source": "placeholder",
            "created_at": "",
            "updated_at": "",
            "turn_count": 0,
            "event_count": 0,
            "active": self.active_run_path(session_id).exists(),
        }
        if self.is_deletion_candidate():
            self._require_candidate_session(session_id)
            expected = self._candidate_fence()
            return {**fallback, "event_count": expected.event_count, "active": False,
                    "deletion_candidate": True}
        index_path = self.history_index_path(session_id)
        if index_path.exists():
            try:
                payload = json.loads(index_path.read_text(encoding="utf-8"))
            except Exception:
                payload = None
            if isinstance(payload, dict):
                return {**fallback, **payload, "active": self.active_run_path(session_id).exists()}
        state_path = self.current_state_path(session_id)
        if state_path.exists():
            try:
                payload = json.loads(state_path.read_text(encoding="utf-8"))
            except Exception:
                payload = None
            if isinstance(payload, dict):
                return {
                    **fallback,
                    "session_name": str(payload.get("session_name") or fallback["session_name"]),
                    "session_name_source": str(payload.get("session_name_source") or "placeholder"),
                    "created_at": str(payload.get("created_at", "")),
                    "updated_at": str(payload.get("updated_at", "")),
                    "turn_count": int(payload.get("turn_count", 0)),
                    "event_count": int(payload.get("event_count", 0)),
                    "active": self.active_run_path(session_id).exists(),
                }
        return fallback

    def _unique_session_name(self, candidate: str, *, exclude_session_id: str | None = None) -> str:
        base = candidate.strip() or "session"
        existing = {
            str(entry.get("session_name", "")).casefold(): str(entry.get("session_id", ""))
            for entry in self.list_session_entries()
        }
        if existing.get(base.casefold()) in {None, exclude_session_id}:
            return base
        suffix = 2
        while True:
            derived = f"{base}-{suffix}"
            owner = existing.get(derived.casefold())
            if owner in {None, exclude_session_id}:
                return derived
            suffix += 1

    @exclusive_control_mutation
    def set_active_run(self, session_id: str, *, run_id: str, user_text: str) -> None:
        self._require_writable_history(session_id)
        self._require_executable_history(session_id)
        now = utc_now_iso()
        payload = {
            "run_id": run_id,
            "session_id": session_id,
            "user_text": user_text,
            "started_at": now,
            "updated_at": now,
            "heartbeat_at": now,
            "phase": "starting",
            "substate": "initializing",
            "detail": "",
            "active_kind": "",
            "active_id": "",
            "operation_kind": "worker_turn",
            "activity_sequence": 0,
            "activity_transition_at": now,
            "phase_started_at": now,
            "substate_started_at": now,
            "operation_started_at": now,
            "pid": os.getpid(),
        }
        self._write_projection(self.active_run_path(session_id), payload)

    @exclusive_control_mutation
    def update_active_run(
        self,
        session_id: str,
        *,
        run_id: str | None = None,
        phase: str | None = None,
        substate: str | None = None,
        detail: str | None = None,
        active_kind: str | None = None,
        active_id: str | None = None,
        operation_kind: str | None = None,
    ) -> dict[str, Any] | None:
        self._require_executable_history(session_id)
        path = self.active_run_path(session_id)
        if not path.exists():
            return None
        self._require_writable_history(session_id)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        if run_id is not None and payload.get("run_id") not in {None, run_id}:
            return None
        now = utc_now_iso()
        previous_phase = str(payload.get("phase", ""))
        previous_substate = str(payload.get("substate", ""))
        previous_operation_kind = str(payload.get("operation_kind", ""))
        current_phase = validate_worker_phase(
            previous_phase if phase is None else str(phase)
        )
        if substate is None and current_phase == previous_phase:
            current_substate = validate_worker_substate(
                current_phase, previous_substate
            )
        else:
            current_substate = validate_worker_substate(
                current_phase, "" if substate is None else str(substate)
            )
        payload["updated_at"] = now
        payload["heartbeat_at"] = now
        payload["phase"] = current_phase
        payload["substate"] = current_substate
        if detail is not None:
            payload["detail"] = str(detail)
        if active_kind is not None:
            payload["active_kind"] = str(active_kind)
        if active_id is not None:
            payload["active_id"] = str(active_id)
        if operation_kind is not None:
            payload["operation_kind"] = str(operation_kind)
        current_operation_kind = str(payload.get("operation_kind", ""))
        if current_phase != previous_phase:
            payload["phase_started_at"] = now
        if (
            current_phase != previous_phase
            or current_substate != previous_substate
        ):
            payload["substate_started_at"] = now
        if current_operation_kind != previous_operation_kind:
            payload["operation_started_at"] = now
        if (
            current_phase != previous_phase
            or current_substate != previous_substate
            or current_operation_kind != previous_operation_kind
        ):
            payload["activity_sequence"] = int(
                payload.get("activity_sequence", 0)
            ) + 1
            payload["activity_transition_at"] = now
        self._write_projection(path, payload)
        return payload

    @exclusive_control_mutation
    def clear_active_run(self, session_id: str, *, run_id: str | None = None) -> None:
        self._require_not_deletion_candidate()
        path = self.active_run_path(session_id)
        if not path.exists():
            return
        if run_id is not None:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                payload = None
            if isinstance(payload, dict) and payload.get("run_id") not in {None, run_id}:
                return
        path.unlink(missing_ok=True)

    def read_active_run(self, session_id: str) -> dict[str, Any] | None:
        if self.is_deletion_candidate():
            self._require_candidate_session(session_id)
            return None
        path = self.active_run_path(session_id)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        return payload if isinstance(payload, dict) else None

    @exclusive_control_mutation
    def enqueue_control_message(self, session_id: str, text: str, *, source: str = "cli", control_id: str | None = None, authority: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        self._require_executable_history(session_id)
        self._require_writable_history(session_id, allow_uncreated=True)
        control_id = control_id or new_id("control")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("control message must not be empty")
        authority = list(authority or [])
        if any(not isinstance(item, dict) or not isinstance(item.get("message"), str)
               or not isinstance(item.get("source_session_id"), str) for item in authority):
            raise ValueError("control authority requires exact messages and source session ids")
        authority_json = stable_json_dumps(authority, indent=None)
        message = text
        priority = 0
        payload = {
            "control_id": control_id,
            "session_id": session_id,
            "message": message,
            "source": source,
            "created_at": utc_now_iso(),
            "priority": priority,
        }
        with self._sqlite_connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute("SELECT session_id,payload_retired FROM control_messages WHERE control_id=?", (control_id,)).fetchone()
            if existing is not None:
                if existing["payload_retired"]:
                    raise ControlPayloadRetired("control payload retired; original receipt cannot be replayed")
                if existing["session_id"] != session_id:
                    raise ValueError("control_id is already bound to a different session")
                # Preserve the established idempotency contract: within one session,
                # the first accepted payload wins even if a retry repeats new text.
            else:
                require_capacity(connection,
                    "SELECT COUNT(*) FROM control_messages WHERE session_id=? AND status='pending'",
                    (session_id,), limit=self.max_pending_controls, name="pending session controls")
            connection.execute(
                """
                INSERT OR IGNORE INTO control_messages(
                    control_id, session_id, message, source, created_at, priority, status, authority_json
                ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (control_id, session_id, message, source, payload["created_at"], priority, authority_json),
            )
            row = connection.execute(
                "SELECT control_id, session_id, message, source, created_at, priority, status, authority_json FROM control_messages WHERE control_id=?",
                (control_id,),
            ).fetchone()
        if row is not None:
            payload = {key: row[key] for key in ("control_id", "session_id", "message", "source", "created_at", "priority")}
            payload["authority"] = json.loads(row["authority_json"])
            payload["status"] = str(row["status"])
            if str(row["status"]) == "pending":
                self._write_projection(self.control_inbox_dir(session_id) / f"{control_id}.json", payload)
        return payload

    def _pending_control_snapshot(self, session_id: str) -> list[dict[str, Any]]:
        with self._sqlite_connect() as connection:
            rows = connection.execute(
                """
                SELECT control_id, session_id, message, source, created_at, priority, authority_json
                FROM control_messages
                WHERE session_id=? AND status='pending' AND payload_retired=0
                ORDER BY created_at, control_id
                """, (session_id,),
            ).fetchall()
        return [{**{k: row[k] for k in row.keys() if k != "authority_json"},
                 "authority": json.loads(row["authority_json"])} for row in rows]

    def list_pending_control_messages(self, session_id: str) -> list[dict[str, Any]]:
        self._require_executable_history(session_id)
        pending = self._pending_control_snapshot(session_id)
        if pending or not self.control_inbox_dir(session_id).exists():
            return pending
        with session_control_lock(self, session_id):
            pending = self._pending_control_snapshot(session_id)
            if pending:
                return pending
            # Compatibility import for control files created before SQLite-backed control state.
            inbox = self.control_inbox_dir(session_id)
            if not inbox.exists():
                return []
            imported: list[dict[str, Any]] = []
            for path in sorted(inbox.glob("*.json")):
                self.require_control_payload_available(session_id, path.stem)
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not isinstance(payload, dict):
                    continue
                control_id = str(payload.get("control_id") or path.stem)
                with self._sqlite_connect() as connection:
                    existing = connection.execute(
                        "SELECT status,payload_retired FROM control_messages WHERE control_id=?",
                        (control_id,),
                    ).fetchone()
                if existing is not None:
                    if existing["payload_retired"]:
                        raise ControlPayloadRetired("retired control has an unreviewed legacy copy")
                    if str(existing["status"]) != "pending":
                        path.unlink(missing_ok=True)
                    continue
                restored = self.enqueue_control_message(
                    session_id,
                    str(payload.get("message", "")),
                    source=str(payload.get("source", "legacy")),
                    control_id=control_id, authority=payload.get("authority", []),
                )
                imported.append(restored)
            return imported

    def list_authoritative_control_messages(self, session_id: str) -> list[dict[str, Any]]:
        """Return durable user controls in delivery order, including already-processed controls.

        Processed controls remain semantically authoritative for later actions in the same
        durable worker/session. Pending-vs-processed is an execution state, not an authority
        boundary.
        """
        self._require_executable_history(session_id)
        with self._sqlite_connect() as connection:
            rows = connection.execute(
                """
                SELECT control_id, session_id, message, source, created_at, priority, status, processed_at, authority_json
                FROM control_messages
                WHERE session_id=? AND status IN ('pending', 'processed') AND payload_retired=0
                ORDER BY created_at, control_id
                """,
                (session_id,),
            ).fetchall()
        return [{**{k: row[k] for k in row.keys() if k != "authority_json"},
                     "authority": json.loads(row["authority_json"])} for row in rows]

    @exclusive_control_mutation
    def mark_control_message_processed(self, session_id: str, control_id: str) -> None:
        self._require_executable_history(session_id)
        with self._sqlite_connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT status,payload_retired FROM control_messages WHERE session_id=? AND control_id=?",
                (session_id, control_id),
            ).fetchone()
            if row is None:
                raise HistoryInvariantError("unknown control receipt cannot be acknowledged")
            if row["payload_retired"]:
                raise ControlPayloadRetired("retired control cannot be acknowledged again")
            if row["status"] == "canceled":
                raise HistoryInvariantError("canceled control cannot become processed")
            if row["status"] == "pending":
                connection.execute(
                    "UPDATE control_messages SET status='processed', processed_at=? WHERE session_id=? AND control_id=?",
                    (utc_now_iso(), session_id, control_id),
                )
            elif row["status"] != "processed":
                raise HistoryInvariantError("unsupported control receipt state")
        # A retry may reconcile a file left by a crash but must preserve
        # the original terminal outcome and acknowledgement timestamp.
        inbox_path = self.control_inbox_dir(session_id) / f"{control_id}.json"
        processed_path = self.control_processed_dir(session_id) / f"{control_id}.json"
        if inbox_path.exists():
            _ensure_directory(processed_path.parent)
            os.replace(inbox_path, processed_path)

    def require_control_payload_available(self, session_id: str, control_id: str) -> None:
        """Reject exact retired receipt reuse, including pre-retirement caller snapshots."""
        self._require_not_deletion_candidate()
        with self._sqlite_connect() as connection:
            row = connection.execute(
                "SELECT session_id,payload_retired FROM control_messages WHERE control_id=?",
                (control_id,),
            ).fetchone()
        if row is not None and row["payload_retired"]:
            raise ControlPayloadRetired("control payload retired; original receipt cannot be replayed")
        if row is not None and row["session_id"] != session_id:
            raise HistoryInvariantError("control identity belongs to a different session")

    def retire_terminal_control_payload(self, session_id: str, control_id: str, *,
                                        expected_status: str) -> RetiredControl:
        """Internal component only; not a deletion API or full erasure.

        The operator must independently establish authorization, exact copy
        closure and quiescence of all consumers. The execution/control locks
        fence cooperating turn/queue writers. Commit the immutable content-free
        identity BEFORE removing the exact legacy file copies. A later retry
        reconciles an interrupted file cleanup without recovering old text.
        """
        receipt = RetiredControl(session_id, control_id, expected_status)
        # Reject indirect paths before any session lock or file mutation.
        tuple(projection_paths(self.root, receipt))
        self._require_executable_history(session_id)
        with session_execution_lock(self, session_id, blocking=False) as acquired:
            if not acquired:
                raise ControlRetirementIncomplete("session execution is not quiescent")
            with session_control_lock(self, session_id):
                if os.path.lexists(self.active_run_path(session_id)):
                    raise ControlRetirementIncomplete("session retains an active run marker")
                with self._sqlite_connect() as connection:
                    row = connection.execute(
                        "SELECT * FROM control_messages WHERE control_id=?", (control_id,)
                    ).fetchone()
                if (row is None or row["session_id"] != session_id
                        or row["status"] != expected_status):
                    raise HistoryInvariantError("terminal control identity or outcome is unverified")
                original = None if row["payload_retired"] else dict(row)
                if original is not None:
                    # A processed queue flag alone is not evidence that the
                    # original was accepted. Do not infer completion of tools.
                    matches = list(self._verified_control_acceptance_events(session_id, control_id))
                    if expected_status == "processed":
                        if original["source"] == "question_revision":
                            valid = (len(matches) == 1 and matches[0].event_type in {
                                "agent_question_revised", "agent_question_revision_rejected"})
                        else:
                            valid = (len(matches) == 1
                                     and matches[0].event_type == "control_message_processed"
                                     and matches[0].payload.get("session_id") == session_id
                                     and matches[0].payload.get("message") == original["message"])
                        if not valid or not original["processed_at"]:
                            raise HistoryInvariantError("processed control lacks exact original acceptance evidence")
                    elif matches or original["processed_at"] is not None:
                        raise HistoryInvariantError("canceled control conflicts with original acceptance evidence")
                copies = [(path, inspect_projection(path, receipt, original))
                          for path in projection_paths(self.root, receipt)]
                with self._sqlite_connect() as connection:
                    connection.execute("PRAGMA secure_delete=ON")
                    connection.execute("BEGIN IMMEDIATE")
                    current = connection.execute(
                        "SELECT * FROM control_messages WHERE control_id=?", (control_id,)
                    ).fetchone()
                    if current is None or dict(current) != dict(row):
                        raise HistoryInvariantError("terminal control changed before retirement")
                    if not current["payload_retired"]:
                        connection.execute(
                            "UPDATE control_messages SET message='',source='',authority_json='[]',payload_retired=1 "
                            "WHERE control_id=?", (control_id,))
                for path, identity in copies:
                    remove_verified_projection(path, receipt, identity)
                sync_control_projection_directories(self.root, receipt)
                require_no_control_projections(self.root, receipt)
                return receipt

    def control_message_status(self, session_id: str, control_id: str) -> str | None:
        """Read the exact durable receipt state, including withdrawn controls.

        Missing or already-processed controls must never be inferred canceled.
        This query is observation only and cannot change command authority.
        """
        with self._sqlite_connect() as connection:
            row = connection.execute(
                "SELECT status FROM control_messages WHERE session_id=? AND control_id=?",
                (session_id, control_id),
            ).fetchone()
        return str(row["status"]) if row is not None else None

    def _verified_control_acceptance_events(self, session_id: str, control_id: str):
        """Check exact original receipt evidence, including typed question controls."""
        path = self.history_path(session_id)
        if not path.exists():
            try:
                archived = HistoryArchiveStore(self.root).resolve(session_id)
            except ArchiveStorageError as exc:
                raise HistoryCorruptionError("original control acceptance source is missing or unverified") from exc
            if archived is None or archived.session_id != session_id:
                # A queue can exist before its original journal is created.
                # Previously indexed data is evidence of a missing source,
                # never proof that no acceptance took place.
                if self._sqlite_complete_through(session_id):
                    raise HistoryCorruptionError("original control acceptance source is missing")
                with self._sqlite_connect() as connection:
                    if connection.execute(
                        "SELECT 1 FROM events WHERE session_id=? LIMIT 1", (session_id,)
                    ).fetchone():
                        raise HistoryCorruptionError("original control acceptance source is missing")
                return
            # A cataloged but missing archive is not an unstarted session.
        try:
            for event in self.iter_history_reverse(
                session_id, event_types=_CONTROL_ACCEPTANCE_EVENT_TYPES,
                receipt_control_id=control_id,
            ):
                if event.payload.get("control_id") == control_id:
                    yield event
        except (FileNotFoundError, ArchiveStorageError) as exc:
            raise HistoryCorruptionError("original control acceptance source is missing or unverified") from exc

    @exclusive_control_mutation
    def cancel_pending_control_message(self, session_id: str, control_id: str) -> bool:
        """Withdraw only a receipt that has not been accepted in its original journal."""
        self._require_executable_history(session_id)
        if self.control_message_status(session_id, control_id) != "pending":
            return False
        # The same control lock protects appending acceptance events. A crash
        # before queue acknowledgement must not allow a false cancellation.
        accepted = self._verified_control_acceptance_events(session_id, control_id)
        try:
            if next(accepted, None) is not None:
                raise HistoryInvariantError(
                    "pending receipt has original acceptance evidence; cancellation outcome requires reconciliation")
        finally:
            accepted.close()
        with self._sqlite_connect() as connection:
            cursor = connection.execute(
                "UPDATE control_messages SET status='canceled' WHERE session_id=? AND control_id=? AND status='pending'",
                (session_id, control_id),
            )
        if cursor.rowcount:
            (self.control_inbox_dir(session_id) / f"{control_id}.json").unlink(missing_ok=True)
        return bool(cursor.rowcount)

    def _iter_history_jsonl(
        self,
        session_id: str,
        *,
        start_sequence: int = 1,
        end_sequence: int | None = None,
    ) -> Iterator[HistoryEvent]:
        path = self.history_path(session_id)
        if not path.exists():
            raise FileNotFoundError(f"Unknown session: {session_id}")
        with path.open("r", encoding="utf-8") as handle:
            seen_ids: set[str] = set()
            prev_hash: str | None = None
            expected_sequence = 1
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise HistoryCorruptionError(f"Invalid history JSON at line {line_number} in {path}") from exc
                try:
                    event = HistoryEvent(**payload)
                except TypeError as exc:
                    raise HistoryCorruptionError(f"Invalid history event shape at line {line_number} in {path}: {payload!r}") from exc
                try:
                    verify_event_integrity(event, prev_hash)
                except EventSchemaError as exc:
                    raise HistoryCorruptionError(f"Invalid history event at line {line_number} in {path}: {exc}") from exc
                if event.event_type == HISTORY_DELETION_GAP and not self.is_deletion_candidate():
                    raise HistoryDeletionGapError(
                        "Deletion gaps are supported only in verified read-only staging roots")
                if event.session_id != session_id or event.sequence != expected_sequence:
                    raise HistoryCorruptionError("Canonical history source is mixed, missing or reordered")
                expected_sequence += 1
                if event.id in seen_ids:
                    raise HistoryCorruptionError(f"Duplicate history event id at line {line_number} in {path}: {event.id}")
                seen_ids.add(event.id)
                prev_hash = event.hash
                if event.sequence < start_sequence:
                    continue
                if end_sequence is not None and event.sequence > end_sequence:
                    break
                yield event

    def iter_history(
        self,
        session_id: str,
        *,
        start_sequence: int = 1,
        end_sequence: int | None = None,
    ) -> Iterator[HistoryEvent]:
        yield from self._iter_verified_history_range(
            session_id, start_sequence=start_sequence, end_sequence=end_sequence)

    def read_history(self, session_id: str) -> list[HistoryEvent]:
        return list(self.iter_history(session_id))

    @staticmethod
    def _message_from_source_event(event: HistoryEvent) -> Message:
        message = Message(**event.payload["message"])
        message.metadata.setdefault("source_message_event_sequence", event.sequence)
        message.metadata.setdefault("source_message_event_hash", event.hash)
        message.metadata.setdefault("source_message_event_type", event.event_type)
        message.metadata.setdefault("source_message_session_id", event.session_id)
        return message

    def read_authoritative_messages(self, session_id: str) -> list[Message]:
        """Rebuild exact conversational source messages without derived summaries."""
        self._require_executable_history(session_id)

        source_events = list(
            self.iter_history_reverse(
                session_id,
                event_types=("message_added",),
            )
        )
        return [
            self._message_from_source_event(event)
            for event in reversed(source_events)
        ]

    def iter_history_reverse(
        self,
        session_id: str,
        *,
        end_sequence: int | None = None,
        event_types: Iterable[str] = (),
        receipt_control_id: str | None = None,
    ) -> Iterator[HistoryEvent]:
        """Read newest events first without imposing an arbitrary history window.

        An optional exact receipt ID filters canonical control linkage fields
        before loading payloads, including large unrelated failed responses.
        The archived/JSONL reader uses the identical membership rule.
        """
        selected_types = tuple(dict.fromkeys(str(item) for item in event_types))
        if receipt_control_id is not None and (
            not isinstance(receipt_control_id, str) or not receipt_control_id
        ):
            raise ValueError("receipt_control_id must be a nonempty string")
        yield from self._iter_verified_history_range(
            session_id, start_sequence=1, end_sequence=end_sequence,
            event_types=selected_types, receipt_control_id=receipt_control_id,
            reverse=True)

    def _canonical_recovery_rows(self, session_id: str) -> tuple[_RecoveryRow, ...]:
        """Read a complete verified canonical source snapshot, never SQL index facts.

        Reuse the compact projection only while the original file stamp is
        identical. A locally validated append advances it below. An external
        writer or edit invalidates it. A changed source during observation is
        an unverified recovery decision, not permission to proceed.
        """
        self._require_not_deletion_candidate()
        path = self.history_path(session_id)
        archived_count = None
        if path.exists():
            stamp = self._jsonl_file_stamp(path)
            cached = self._verified_jsonl_stats.recovery_get(session_id)
            if cached is not None and cached.stamp == stamp:
                return cached.rows
            events = self._iter_history_jsonl(session_id)
        else:
            archive = HistoryArchiveStore(self.root)
            entry = archive.resolve(session_id)
            if entry is None or entry.session_id != session_id:
                raise FileNotFoundError(f"Unknown canonical session: {session_id}")
            path = Path(entry.shard_path)
            stamp = self._jsonl_file_stamp(path)
            events = archive.iter_events(session_id)
            archived_count = entry.event_count

        rows = []
        sequence = 0
        tail = None
        seen_ids = set()
        for event in events:
            if (event.session_id != session_id or event.sequence != sequence + 1
                    or event.id in seen_ids):
                raise HistoryCorruptionError("Canonical recovery source is mixed, missing or reordered")
            if event.event_type == HISTORY_DELETION_GAP:
                raise HistoryDeletionGapError("Gapped history cannot authorize recovery")
            # The active JSONL reader has already verified the full chain.
            # Immutable archive reads must also verify it, not just SQL order.
            if archived_count is not None:
                try:
                    verify_event_integrity(event, tail)
                except EventSchemaError as exc:
                    raise HistoryCorruptionError("Archived recovery source integrity failed") from exc
            sequence = event.sequence
            tail = event.hash
            seen_ids.add(event.id)
            row = _project_recovery_event(event)
            if row is not None:
                rows.append(row)
        if not sequence or (archived_count is not None and sequence != archived_count):
            raise HistoryCorruptionError("Canonical recovery source is incomplete")
        if archived_count is None and self._sqlite_complete_through(session_id) > sequence:
            raise HistoryCorruptionError("Canonical recovery source is shorter than its committed cursor")
        if self._jsonl_file_stamp(path) != stamp:
            raise HistoryCorruptionError("Canonical recovery source changed during observation")
        result = _RecoverySnapshot(stamp, sequence, tail, tuple(rows))
        if archived_count is None:
            self._verified_jsonl_stats.recovery_put(session_id, result)
        return result.rows

    def require_unprocessed_control_ids(self, session_id: str, control_ids: Iterable[str]) -> None:
        """Fence inconsistent pending state against the original commit journal.

        A crash between recording control_message_processed and updating the
        queue, or a stale queue restore, is not a fresh accepted instruction.
        Do not silently rewrite the queue: the action outcome may be unknown.
        Call at the execution/consumption boundary, not during passive status
        reads that may race a legitimate commit.
        """
        wanted = set(control_ids)
        if not wanted:
            return
        with self._sqlite_connect() as connection:
            retired = {row[0] for row in connection.execute(
                "SELECT control_id FROM control_messages WHERE session_id=? AND payload_retired=1",
                (session_id,))}
        if wanted & retired:
            raise ControlPayloadRetired("retired control cannot authorize execution")
        for row in self._canonical_recovery_rows(session_id):
            if (row.ref.event_type == "control_message_processed"
                    and row.payload().get("control_id") in wanted):
                raise HistoryCorruptionError(
                    "Pending receipt contradicts canonical processed evidence; "
                    "automatic replay refused pending reconciliation"
                )

    def iter_verified_receipt_events_reverse(self, session_id: str) -> Iterator[HistoryEvent]:
        """Retrieve exact receipt lifecycle events, with canonical identity checks.

        The index still makes selected full payload retrieval efficient.
        However, omission, substitution or alteration of a lifecycle event
        must never make an already finished receipt look resumable.
        """
        types = ("turn_started", "turn_finished", "turn_cancelled",
                 "control_message_processed")
        expected = [row.ref for row in self._canonical_recovery_rows(session_id)
                    if row.ref.event_type in types]
        actual = self.iter_history_reverse(session_id, event_types=types)
        for ref in reversed(expected):
            event = next(actual, None)
            if (event is None or event.sequence != ref.sequence
                    or event.hash != ref.hash or event.event_type != ref.event_type
                    or event.session_id != session_id):
                raise HistoryCorruptionError("Receipt index differs from canonical recovery evidence")
            try:
                verify_event_integrity(event, event.prev_hash)
            except EventSchemaError as exc:
                raise HistoryCorruptionError("Receipt index payload integrity failed") from exc
            yield event
        if next(actual, None) is not None:
            raise HistoryCorruptionError("Receipt index contains noncanonical recovery evidence")

    def _model_recovery_metadata(self, session_id: str) -> Iterator[tuple[str, dict[str, Any]]]:
        for row in self._canonical_recovery_rows(session_id):
            yield row.ref.event_type, row.payload()

    def has_unresolved_tool_deadline(self, session_id: str) -> bool:
        """A recorded effectful deadline is not cleared by late thread exit.

        Read the verified original, not the derived SQL index. No automatic
        reconciliation or inference from legacy generic TimeoutError records.
        """
        return any(row.ref.event_type == "tool_error"
                   and row.payload().get("error_type") == "ToolDeadlineExceeded"
                   and row.payload().get("tool_effect_outcome_reason") != "exception_after_side_effect_dispatch_intent"
                   and row.payload().get("tool_effect_outcome_uncertain") is True
                   for row in self._canonical_recovery_rows(session_id))

    def has_unresolved_tool_effect(self, session_id: str) -> bool:
        """Fence new effectful dispatch intents without an exact later receipt.

        The explicit local threaded or runtime-external dispatch intent is
        a write-ahead boundary.
        A legacy tool_called event can precede permission or input validation
        and must not be reinterpreted as proof of execution. A matching
        ordinary terminal error is an observed error receipt, not proof of
        no side effect. Explicit uncertain deadline or effect verification
        evidence stays blocked. Newly recorded uncertain exceptions after
        a declared side-effect dispatch intent are also fenced. A negative
        verifier linked to an earlier exact threaded intent is not cleared
        by a later ordinary error.
        """
        rows = self._canonical_recovery_rows(session_id)
        intents: dict[str, tuple[int, str, str, str | None]] = {}
        for row in rows:
            kind, payload = row.ref.event_type, row.payload()
            if (kind in {"tool_error", "tool_effect_verification_failed"}
                    and payload.get("tool_effect_outcome_uncertain") is True):
                return True
            if kind != "tool_dispatch_intent":
                continue
            call_id, name = payload.get("call_id"), payload.get("tool_name")
            tool_kind = payload.get("tool_kind")
            provider = payload.get("external_provider_id")
            if (not isinstance(call_id, str) or not call_id
                    or not isinstance(name, str) or not name
                    or tool_kind not in {"stateful", "side_effect", "external"}
                    or call_id in intents):
                return True
            if tool_kind == "external" and (
                not isinstance(provider, str) or not provider.strip()
                or payload.get("executor") != "external_runtime"
            ):
                return True
            intents[call_id] = (row.ref.sequence, name, tool_kind, provider)
        if not intents:
            # Older caller-managed tools had no write-ahead intent. A
            # tool_called record alone is not evidence of dispatch: permission
            # and input validation may still reject it. However, an artifact
            # produced after an unmatched call proves the tool crossed into
            # execution. Fail closed rather than silently replaying that
            # historical effect when its terminal receipt was lost.
            dangling: set[str] = set()
            for row in rows:
                kind, payload = row.ref.event_type, row.payload()
                if kind == "tool_called":
                    call_id = payload.get("call_id")
                    if isinstance(call_id, str) and call_id:
                        dangling.add(call_id)
                elif kind in {"tool_result", "tool_error"}:
                    dangling.discard(payload.get("call_id"))
                elif kind == "artifact_created" and dangling:
                    return True
            return False
        called: set[str] = set()
        resolved: set[str] = set()
        for row in rows:
            kind = row.ref.event_type
            if kind not in {"tool_called", "tool_result", "tool_error",
                            "tool_effect_verification_failed"}:
                continue
            payload = row.payload()
            call_id = payload.get("call_id")
            if not isinstance(call_id, str) or call_id not in intents:
                continue
            sequence, name, tool_kind, provider = intents[call_id]
            if payload.get("tool_name") != name:
                return True
            if tool_kind == "external":
                if (payload.get("external_provider_id") != provider
                        or payload.get("executor") != "external_runtime"):
                    return True
                # A generic adapter error never proves that the original
                # external invocation was not received or had no effect.
                if kind == "tool_error":
                    return True
            if kind == "tool_effect_verification_failed":
                # A recorded negative verifier for this original intent is
                # unresolved even if old code also wrote a terminal error.
                return True
            if kind == "tool_called":
                if call_id in called or row.ref.sequence >= sequence:
                    return True
                called.add(call_id)
            else:
                if call_id not in called or call_id in resolved or row.ref.sequence <= sequence:
                    return True
                resolved.add(call_id)
        return called != intents.keys() or resolved != intents.keys()

    def has_unresolved_model_request(self, session_id: str) -> bool:
        """An original dispatch must have an exact, durable resolution.

        Pair calls AND attempts, not just model name, a later answer, or a
        finished local inference slot. A write-ahead send record without a
        matching result is uncertain after a process exit. Explicit no-send
        failures may resolve their own attempt. A coordinated preemption
        resolution abandons exactly the recorded stale attempt under the
        existing cancellation protocol; it is not proof the provider never
        received that request. Explicit uncertain/rejected effects stay
        blocked even if later rows claim a response. Older retries without
        sufficient resolution evidence are deliberately not guessed safe.
        """
        outstanding: set[tuple[str, int]] = set()
        seen: set[tuple[str, int]] = set()
        preempted: dict[tuple[str, str, str], tuple[str, int]] = {}
        for kind, payload in self._model_recovery_metadata(session_id):
            call_id = payload.get("call_id")
            attempt = payload.get("dispatch_attempt" if kind == "retry" else "attempt")
            valid = (isinstance(call_id, str) and bool(call_id)
                     and type(attempt) is int and attempt > 0)
            key = (call_id, attempt) if valid else None
            if kind in {"model_response_received", "model_call_failed"} and key is None:
                # Legacy identity-free results cannot establish an exact resolution.
                return True
            if kind == "model_request_sent":
                if key is None or key in seen:
                    return True
                seen.add(key)
                outstanding.add(key)
            elif kind == "model_response_received" and key is not None:
                outstanding.discard(key)
            elif kind == "model_call_failed":
                if model_failure_requires_reconciliation(payload):
                    return True
                if key is not None and payload.get("model_http_request_sent") is False:
                    outstanding.discard(key)
            elif (kind == "retry" and key is not None
                  and payload.get("operation") == "model_unavailable"
                  and payload.get("model_http_request_sent") is False):
                outstanding.discard(key)
            elif kind in {"model_call_preempted", "model_call_replayed",
                          "model_call_replay_invalidated"}:
                preemption_id = payload.get("preemption_id")
                digest = payload.get("request_sha256")
                if not all(isinstance(value, str) and value
                           for value in (call_id, preemption_id, digest)):
                    continue
                token = (call_id, preemption_id, digest)
                if kind == "model_call_preempted":
                    if key is not None and key in outstanding:
                        preempted[token] = key
                else:
                    previous = preempted.pop(token, None)
                    if previous is not None:
                        outstanding.discard(previous)
        return bool(outstanding)

    def latest_communication_status(
        self, target_session_id: str
    ) -> HistoryEvent | None:
        """Read the newest independent status without touching target history."""
        return self.latest_communication_statuses().get(target_session_id)

    def latest_communication_statuses(self) -> dict[str, HistoryEvent]:
        """One fresh cross-session observation, shared by a worker inventory.

        Reconcile external journals once per inventory, not once per worker.
        Do not retain this mapping across snapshots: newly rejected statuses
        and new independent operation sessions must be observed next time.
        """
        self._require_not_deletion_candidate()
        for entry in self.list_session_entries(include_internal=True):
            self._ensure_session_indexed(str(entry["session_id"]))
        latest: dict[str, HistoryEvent] = {}
        with self._sqlite_connect() as connection:
            rows = connection.execute(
                """
                SELECT session_id, sequence, event_id, timestamp, event_type,
                       payload_json, metadata_json, prev_hash, event_hash
                FROM events AS candidate
                WHERE event_type='communication_status_generated'
                  AND NOT EXISTS (
                      SELECT 1 FROM events AS rejected
                      WHERE rejected.session_id=candidate.session_id
                        AND rejected.event_type IN (
                            'communication_status_reply_rejected',
                            'communication_status_escalation_requested'
                        )
                        AND rejected.sequence>candidate.sequence
                  )
                ORDER BY timestamp DESC, sequence DESC
                """
            )
            for row in rows:
                payload = json.loads(str(row["payload_json"]))
                target = payload.get("target_session_id")
                if not isinstance(target, str) or target in latest:
                    continue
                latest[target] = HistoryEvent(
                    id=str(row["event_id"]),
                    session_id=str(row["session_id"]),
                    sequence=int(row["sequence"]),
                    timestamp=str(row["timestamp"]),
                    type=str(row["event_type"]),
                    version=1,
                    payload=payload,
                    metadata=json.loads(str(row["metadata_json"])),
                    prev_hash=row["prev_hash"],
                    hash=str(row["event_hash"]),
                )
        return latest

    def _history_source(self, session_id: str):
        self._require_candidate_session(session_id)
        path = self.history_path(session_id)
        archive = None
        archive_count = None
        if path.exists():
            self._ensure_session_indexed(session_id)
        else:
            archive = HistoryArchiveStore(self.root)
            entry = archive.resolve(session_id)
            if entry is None or entry.session_id != session_id:
                raise FileNotFoundError(f"Unknown canonical session: {session_id}")
            path = Path(entry.shard_path)
            archive_count = entry.event_count
        return path, self._jsonl_file_stamp(path), archive, archive_count

    @contextmanager
    def _locked_source_scan(self, *, path: Path, stamp,
                            archive: HistoryArchiveStore | None):
        """Freeze an active cold identity scan against cooperating appenders.

        The preceding optimistic observation can become stale before cache
        lookup. Refresh only under the same writer lock used for appends.
        Archive verification retains its immutable-shard trust boundary.
        """
        if archive is not None:
            yield stamp, None
            return
        with self._sqlite_connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            yield self._jsonl_file_stamp(path), connection

    def _iter_verified_source_events(self, session_id: str, *, path: Path, stamp,
                                     archive: HistoryArchiveStore | None,
                                     archive_count: int | None,
                                     connection: sqlite3.Connection | None = None):
        candidate = self._require_candidate_session(session_id)
        if candidate is not None and (archive is not None
                or self._candidate_observation[1][1] != stamp):
            raise HistoryCorruptionError("Staged candidate source changed before verification")
        gaps = []
        indexed_through = 0
        if archive is None:
            if connection is None or not connection.in_transaction:
                raise HistoryInvariantError("Active source scan requires the writer transaction")
            row = connection.execute(
                "SELECT complete_through FROM indexed_sessions WHERE session_id=?",
                (session_id,),
            ).fetchone()
            indexed_through = int(row[0]) if row is not None else 0
        sequence = 0
        tail = None
        seen_ids = set()
        events = (self._iter_history_jsonl(session_id) if archive is None
                  else archive.iter_events(session_id))
        for event in events:
            if (event.session_id != session_id or event.sequence != sequence + 1
                    or event.id in seen_ids):
                raise HistoryCorruptionError("Canonical history source is mixed, missing or reordered")
            if archive is not None:
                if event.event_type == HISTORY_DELETION_GAP:
                    raise HistoryDeletionGapError("Gapped archived source requires a supported staging workflow")
                try:
                    verify_event_integrity(event, tail)
                except EventSchemaError as exc:
                    raise HistoryCorruptionError("Archived history source integrity failed") from exc
            sequence = event.sequence
            tail = event.hash
            seen_ids.add(event.id)
            if candidate is not None and event.event_type == HISTORY_DELETION_GAP:
                gaps.append(event.sequence)
                if event.payload != {"deletion_id": candidate.deletion_id}:
                    raise HistoryCorruptionError("Staged gap identity changed")
            # If a writer failed after the durable JSONL append but before
            # the SQL commit, repair its exact verified tail in this same
            # transaction. A later source failure rolls back every insertion.
            if archive is None and sequence > indexed_through:
                self._sqlite_insert_event(connection, event)
            yield event
        if (not sequence or (archive_count is not None and sequence != archive_count)
                or (archive is None and indexed_through > sequence)):
            raise HistoryCorruptionError("Canonical history source is incomplete")
        if self._jsonl_file_stamp(path) != stamp:
            raise HistoryCorruptionError("Canonical history source changed during verification")
        if candidate is not None and (
                sequence != candidate.event_count or tail != candidate.tail_hash
                or tuple(gaps) != candidate.gap_sequences
                or self._require_candidate_session(session_id) != candidate):
            raise HistoryCorruptionError("Staged canonical generation changed during verification")
        if archive is None and sequence > indexed_through:
            connection.execute(
                """
                INSERT INTO indexed_sessions(session_id, complete_through) VALUES (?, ?)
                ON CONFLICT(session_id) DO UPDATE SET complete_through=excluded.complete_through
                """,
                (session_id, sequence),
            )

    def _source_page_identities(self, session_id: str, *, path: Path, stamp,
                                start_sequence: int, limit: int,
                                event_types: tuple[str, ...],
                                archive: HistoryArchiveStore | None = None,
                                archive_count: int | None = None):
        cached = self._verified_jsonl_stats.source_page_get(
            session_id, stamp, start_sequence, limit, event_types, archive_count)
        if cached is not None:
            return cached
        selected = []
        refs: list[_SourceEventRef] | None = []
        sequence = weight = 0
        with self._locked_source_scan(path=path, stamp=stamp, archive=archive) as (stamp, connection):
            for event in self._iter_verified_source_events(
                session_id, path=path, stamp=stamp, archive=archive,
                archive_count=archive_count, connection=connection
            ):
                sequence = event.sequence
                ref = _source_event_ref(event)
                weight += 1 + len(ref.receipt_keys)
                if refs is not None:
                    if weight <= _SOURCE_IDENTITY_CACHE_LIMIT:
                        refs.append(ref)
                    else:
                        refs = None
                if (start_sequence <= sequence < start_sequence + limit
                        and (not event_types or event.event_type in event_types)):
                    selected.append(ref)
        self._verified_jsonl_stats.source_index_put(session_id, stamp, refs)
        end = min(sequence, start_sequence + limit - 1)
        return selected, end + 1 if end >= start_sequence else start_sequence

    def _iter_verified_history_range(self, session_id: str, *,
                                     start_sequence: int, end_sequence: int | None,
                                     event_types: tuple[str, ...] = (),
                                     receipt_control_id: str | None = None,
                                     reverse: bool = False):
        """One fixed source snapshot, checked against the selected index rows.

        Cache only compact identities and receipt-membership keys. A cold
        oversized scan spills only sequence/hash pairs, never message bodies,
        to an automatically closed scratch file. This avoids repeated full
        scans for reverse reads and protects callers that stop after one row
        from forged or omitted newer matches.
        """
        if self.is_deletion_candidate():
            events = self._read_candidate_events(session_id)
            key = _receipt_key(receipt_control_id) if receipt_control_id is not None else None
            for event in reversed(events) if reverse else events:
                if (event.sequence >= start_sequence
                        and (end_sequence is None or event.sequence <= end_sequence)
                        and (not event_types or event.event_type in event_types)
                        and (key is None or key in _source_event_ref(event).receipt_keys)):
                    yield event
            return
        path, stamp, archive, archive_count = self._history_source(session_id)
        cached = self._verified_jsonl_stats.source_snapshot_get(
            session_id, stamp, archive_count)
        key = _receipt_key(receipt_control_id) if receipt_control_id is not None else None

        def selected(ref: _SourceEventRef) -> bool:
            return (ref.sequence >= start_sequence
                    and (end_sequence is None or ref.sequence <= end_sequence)
                    and (not event_types or ref.event_type in event_types)
                    and (key is None or key in ref.receipt_keys))

        # Fixed-size, content-free expected identities; spill only if needed.
        record = struct.Struct(">Q32s")
        with tempfile.SpooledTemporaryFile(max_size=record.size * _SOURCE_IDENTITY_CACHE_LIMIT,
                                           dir=self.root) as scratch:
            if cached is not None:
                tail = len(cached)
                order = reversed(cached) if reverse else iter(cached)
                expected = ((ref.sequence, bytes.fromhex(ref.hash))
                            for ref in order if selected(ref))
            else:
                refs: list[_SourceEventRef] | None = []
                tail = weight = matched = 0
                with self._locked_source_scan(path=path, stamp=stamp, archive=archive) as (stamp, connection):
                    for event in self._iter_verified_source_events(
                        session_id, path=path, stamp=stamp, archive=archive,
                        archive_count=archive_count, connection=connection
                    ):
                        tail = event.sequence
                        ref = _source_event_ref(event)
                        weight += 1 + len(ref.receipt_keys)
                        if refs is not None:
                            if weight <= _SOURCE_IDENTITY_CACHE_LIMIT:
                                refs.append(ref)
                            else:
                                refs = None
                        if selected(ref):
                            scratch.write(record.pack(ref.sequence, bytes.fromhex(ref.hash)))
                            matched += 1
                self._verified_jsonl_stats.source_index_put(session_id, stamp, refs)

                def read_expected():
                    for offset in (range(matched - 1, -1, -1) if reverse else range(matched)):
                        scratch.seek(offset * record.size)
                        yield record.unpack(scratch.read(record.size))
                expected = read_expected()

            end = tail if end_sequence is None else min(tail, end_sequence)
            reader = self._iter_history_sqlite if archive is None else archive.iter_events
            # The complete canonical tail bounds the index, even on a racing
            # valid append. A selected missing tail is an error, not EOF.
            actual = reader(session_id, start_sequence=start_sequence,
                            end_sequence=end, event_types=event_types,
                            reverse=reverse, receipt_control_id=receipt_control_id)
            try:
                for ref, event in zip_longest(expected, actual):
                    if (ref is None or event is None or event.session_id != session_id
                            or event.sequence != ref[0] or event.hash != ref[1].hex()):
                        raise HistoryCorruptionError("History range index differs from canonical source")
                    try:
                        verify_event_integrity(event, event.prev_hash)
                    except EventSchemaError as exc:
                        raise HistoryCorruptionError("History range payload integrity failed") from exc
                    yield event
            except (json.JSONDecodeError, sqlite3.DatabaseError) as exc:
                raise HistoryCorruptionError("History range index could not be decoded") from exc
            finally:
                actual.close()

    def _read_verified_history_page(self, session_id: str, *, start_sequence: int,
                                    limit: int, event_types: tuple[str, ...]):
        if self.is_deletion_candidate():
            events = self._read_candidate_events(session_id)
            end = min(len(events), start_sequence + limit - 1)
            if end < start_sequence:
                return [], start_sequence
            return [event for event in events[start_sequence-1:end]
                    if not event_types or event.event_type in event_types], end + 1
        path, stamp, archive, archive_count = self._history_source(session_id)
        expected, following = self._source_page_identities(
            session_id, path=path, stamp=stamp, start_sequence=start_sequence,
            limit=limit, event_types=event_types, archive=archive,
            archive_count=archive_count)
        if following == start_sequence:
            return [], following
        # The exact page is fixed before the SQL read. A concurrent valid
        # append is left for the next page, not silently included or skipped.
        reader = self._iter_history_sqlite if archive is None else archive.iter_events
        actual = list(reader(session_id, start_sequence=start_sequence,
                             end_sequence=following - 1, event_types=event_types))
        if len(actual) != len(expected):
            raise HistoryCorruptionError("History page index omits or adds canonical events")
        for event, ref in zip(actual, expected):
            if (event.session_id != session_id or event.sequence != ref.sequence
                    or event.hash != ref.hash or event.event_type != ref.event_type):
                raise HistoryCorruptionError("History page index differs from canonical source")
            try:
                verify_event_integrity(event, event.prev_hash)
            except EventSchemaError as exc:
                raise HistoryCorruptionError("History page payload integrity failed") from exc
        return actual, following

    def read_history_window(self, session_id: str, *, start_sequence: int, limit: int) -> list[HistoryEvent]:
        if start_sequence <= 0:
            raise ValueError("start_sequence must be positive")
        if limit <= 0:
            raise ValueError("limit must be positive")
        events, _ = self._read_verified_history_page(
            session_id, start_sequence=start_sequence, limit=limit, event_types=())
        return events

    def read_history_event_page(self, session_id: str, *, start_sequence: int,
                                limit: int, event_types: Iterable[str]) -> tuple[list[HistoryEvent], int]:
        """Return a verified selected page and exact canonical continuation cursor.

        Warm reads filter before decoding unrelated large payloads. Both
        membership and returned payload hashes are checked against the
        verified original source, not a possibly damaged lookup index.
        """
        if start_sequence <= 0 or limit <= 0:
            raise ValueError("start_sequence and limit must be positive")
        selected_types = tuple(dict.fromkeys(event_types))
        if not selected_types:
            raise ValueError("event_types must not be empty")
        return self._read_verified_history_page(
            session_id, start_sequence=start_sequence, limit=limit, event_types=selected_types)

    def has_history_at_or_after(self, session_id: str, sequence: int) -> bool:
        """Check a live cursor without loading an unrelated event payload."""
        if sequence <= 0:
            raise ValueError("sequence must be positive")
        if self.is_deletion_candidate() or not self.history_path(session_id).exists():
            return bool(self.read_history_window(session_id, start_sequence=sequence, limit=1))
        self._ensure_session_indexed(session_id)
        return self._sqlite_complete_through(session_id) >= sequence

    def _latest_verified_projection(
        self, session_id: str, event_type: str, reusable: Callable[[HistoryEvent], bool],
    ) -> HistoryEvent | None:
        """Check exact canonical membership and payload before reusing a reduction.

        The verified reverse reader checks even omitted/retyped newer events
        before an older match can be accepted. Filter by event type before
        decoding payloads and close the read transaction on an early match.
        """
        self._require_executable_history(session_id)
        events = self.iter_history_reverse(session_id, event_types=(event_type,))
        try:
            for event in events:
                if reusable(event):
                    return event
            return None
        finally:
            events.close()

    def latest_tool_result_projection(
        self,
        session_id: str,
        *,
        objective_sha256: str,
        source_event_sequence: int,
        source_event_hash: str,
        max_projected_tokens: int,
    ) -> HistoryEvent | None:
        """Find a canonical objective/source-bound durable tool reduction."""
        def reusable(event: HistoryEvent) -> bool:
            payload = event.payload
            projected_tokens = payload.get("projected_tokens")
            return (
                payload.get("objective_sha256") == objective_sha256
                and payload.get("source_event_sequence") == source_event_sequence
                and (not source_event_hash
                     or str(payload.get("source_event_hash", "")) == source_event_hash)
                and isinstance(projected_tokens, int)
                and not isinstance(projected_tokens, bool)
                and 0 < projected_tokens <= max_projected_tokens
            )
        return self._latest_verified_projection(session_id, "tool_result_projected", reusable)

    def latest_runtime_context_projection(
        self,
        session_id: str,
        *,
        source_name: str,
        source_sha256: str,
        objective_sha256: str,
        max_projected_tokens: int,
    ) -> HistoryEvent | None:
        """Find a canonical objective-specific projection of unchanged raw state."""
        def reusable(event: HistoryEvent) -> bool:
            payload = event.payload
            projected_tokens = payload.get("projected_tokens")
            return (
                payload.get("source_name") == source_name
                and payload.get("source_sha256") == source_sha256
                and payload.get("objective_sha256") == objective_sha256
                and isinstance(projected_tokens, int)
                and not isinstance(projected_tokens, bool)
                and 0 < projected_tokens <= max_projected_tokens
                and bool(str(payload.get("projection", "")).strip())
            )
        return self._latest_verified_projection(session_id, "runtime_context_projected", reusable)

    def iter_history_chunks(
        self,
        session_id: str,
        *,
        chunk_size: int,
        start_sequence: int = 1,
        end_sequence: int | None = None,
    ) -> Iterator[list[HistoryEvent]]:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        batch: list[HistoryEvent] = []
        for event in self.iter_history(session_id, start_sequence=start_sequence, end_sequence=end_sequence):
            batch.append(event)
            if len(batch) >= chunk_size:
                yield batch
                batch = []
        if batch:
            yield batch

    def rebuild_from_history(
        self,
        session_id: str,
        *,
        write_projections: bool = False,
        prefer_checkpoint: bool = True,
        end_sequence: int | None = None,
        chunk_size: int | None = None,
    ) -> SessionState:
        self._require_executable_history(session_id)
        if write_projections:
            raise HistoryInvariantError("rebuild_from_history does not write projections directly; record a follow-up event instead")
        if end_sequence is not None and end_sequence <= 0:
            raise ValueError("end_sequence must be positive")
        if chunk_size is not None and chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        use_checkpoint = prefer_checkpoint and end_sequence is None
        path = self.history_path(session_id)
        initial_stamp = self._jsonl_file_stamp(path) if path.exists() else None
        state = self._load_checkpoint(session_id, initial_stamp) if use_checkpoint else None
        used_checkpoint = state is not None
        if state is None:
            state = SessionState(
                session_id=session_id,
                created_at="",
                updated_at="",
                config_fingerprint="",
                model_base_url="",
            )
        next_sequence = state.event_count + 1
        saw_event = state.event_count > 0
        chunk_iterator: Iterable[list[HistoryEvent]] | Iterable[HistoryEvent]
        if chunk_size is None:
            chunk_iterator = self.iter_history(session_id, start_sequence=next_sequence, end_sequence=end_sequence)
            for expected_sequence, event in enumerate(chunk_iterator, start=next_sequence):
                saw_event = True
                if event.sequence != expected_sequence:
                    raise HistoryCorruptionError(
                        f"History sequence gap for session {session_id}: expected {expected_sequence}, got {event.sequence}"
                    )
                self._apply_event(state, event)
        else:
            expected_sequence = next_sequence
            for batch in self.iter_history_chunks(session_id, chunk_size=chunk_size, start_sequence=next_sequence, end_sequence=end_sequence):
                for event in batch:
                    saw_event = True
                    if event.sequence != expected_sequence:
                        raise HistoryCorruptionError(
                            f"History sequence gap for session {session_id}: expected {expected_sequence}, got {event.sequence}"
                        )
                    self._apply_event(state, event)
                    expected_sequence += 1
        if not saw_event:
            raise HistoryCorruptionError(f"History is empty for session: {session_id}")
        final_stamp = self._jsonl_file_stamp(path) if path.exists() else None
        if used_checkpoint and final_stamp != initial_stamp:
            # Do not combine a trusted old projection with a different source
            # snapshot. Reconstruct once without any projection.
            return self.rebuild_from_history(session_id, prefer_checkpoint=False,
                                             end_sequence=end_sequence, chunk_size=chunk_size)
        if (end_sequence is None and final_stamp is not None
                and final_stamp == initial_stamp):
            self._verified_jsonl_stats.checkpoint_put(
                session_id, _TrustedCheckpoint(final_stamp, self._state_digest(state)))
        return state

    def replay_window(self, session_id: str, *, end_sequence: int, chunk_size: int | None = None) -> SessionState:
        return self.rebuild_from_history(
            session_id,
            write_projections=False,
            prefer_checkpoint=False,
            end_sequence=end_sequence,
            chunk_size=chunk_size,
        )

    def record_event(
        self,
        state: SessionState,
        event_type: str,
        payload: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
        derived_writes: Iterable[DerivedFileWrite] = (),
    ) -> HistoryEvent:
        with session_control_lock(self, state.session_id):
            self._require_writable_history(
                state.session_id, allow_uncreated=event_type == "session_created",
            )
            payload = redact_for_persistence(
                to_jsonable(payload), secret_values=self.secret_values
            )
            metadata = redact_for_persistence(
                to_jsonable(dict(metadata or {})), secret_values=self.secret_values
            )
            event = self._next_event(state, event_type, payload, metadata)
            self._append_marshaled_event(state, event)
            for write_plan in derived_writes:
                self._apply_derived_write(state, write_plan, cause_event=event.event_type)
            return event

    def _next_event(self, state: SessionState, event_type: str, payload: dict[str, Any], metadata: dict[str, Any]) -> HistoryEvent:
        return create_event(
            session_id=state.session_id,
            sequence=state.event_count + 1,
            event_type=event_type,
            payload=payload,
            metadata=metadata,
            prev_hash=state.last_event_hash,
            timestamp=utc_now_iso(),
        )

    def _append_marshaled_event(self, state: SessionState, event: HistoryEvent) -> None:
        if (event.event_type in _CONTROL_ACCEPTANCE_EVENT_TYPES
                and isinstance(event.payload.get("control_id"), str)
                and event.payload["control_id"]):
            with session_control_lock(self, state.session_id):
                self._append_event(state, event)
        else:
            self._append_event(state, event)

    def _append_event(self, state: SessionState, event: HistoryEvent) -> None:
        self._require_not_deletion_candidate()
        if event.event_type == HISTORY_DELETION_GAP:
            raise HistoryDeletionGapError("Ordinary history writers cannot create deletion gaps")
        _ensure_directory(self._session_dir(state.session_id))
        verified_before = self._ensure_session_indexed(state.session_id)
        history_file = self.history_path(state.session_id)
        recovery_before = self._verified_jsonl_stats.recovery_get(state.session_id)
        source_before = verified_before.stamp if verified_before is not None else None
        checkpoint_before = self._verified_jsonl_stats.checkpoint_get(state.session_id)
        trusted_prior = (self.write_projections and checkpoint_before is not None
                         and checkpoint_before.stamp == source_before
                         and checkpoint_before.digest == self._state_digest(state))
        with self._sqlite_connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if event.event_type in _CONTROL_ACCEPTANCE_EVENT_TYPES:
                control = event.payload.get("control_id")
                if isinstance(control, str) and control:
                    receipt = connection.execute(
                        "SELECT session_id,status,payload_retired FROM control_messages WHERE control_id=?",
                        (control,),
                    ).fetchone()
                    if receipt is not None:
                        if receipt["payload_retired"]:
                            raise ControlPayloadRetired("retired control cannot append an acknowledgement")
                        if receipt["session_id"] != state.session_id or receipt["status"] == "canceled":
                            raise HistoryInvariantError("control acknowledgement conflicts with durable receipt")
            actual_stamp = self._jsonl_file_stamp(history_file) if history_file.exists() else None
            if actual_stamp != source_before:
                raise HistoryInvariantError("Canonical history changed after writer verification")
            source_sequence = verified_before.sequence if verified_before is not None else 0
            source_hash = verified_before.hash if verified_before is not None else None
            row = connection.execute(
                "SELECT sequence,event_hash FROM events WHERE session_id=? ORDER BY sequence DESC LIMIT 1",
                (state.session_id,),
            ).fetchone()
            cursor = connection.execute(
                "SELECT complete_through FROM indexed_sessions WHERE session_id=?",
                (state.session_id,),
            ).fetchone()
            index_sequence = int(row["sequence"]) if row is not None else 0
            index_hash = str(row["event_hash"]) if row is not None else None
            if (index_sequence != source_sequence or index_hash != source_hash
                    or (int(cursor[0]) if cursor is not None else 0) != source_sequence):
                raise HistoryCorruptionError("History index tail differs from the verified original")
            expected = source_sequence + 1
            if (event.session_id != state.session_id or event.sequence != expected
                    or event.prev_hash != source_hash):
                raise HistoryInvariantError(
                    f"Concurrent/stale history writer for {state.session_id}: "
                    "next sequence or previous canonical hash differs"
                )
            self._sqlite_insert_event(connection, event)
            encoded = stable_json_dumps(asdict(event)) + "\n"
            append_text(history_file, encoded, encoding="utf-8")
            # Observe our own append while still holding the index writer
            # lock; another cooperating writer cannot extend it yet.
            now_stamp = self._jsonl_file_stamp(history_file)
            connection.execute(
                """
                INSERT INTO indexed_sessions(session_id, complete_through) VALUES (?, ?)
                ON CONFLICT(session_id) DO UPDATE SET complete_through=excluded.complete_through
                """,
                (state.session_id, event.sequence),
            )
            connection.commit()
        if ((verified_before is None and event.sequence == 1
                and now_stamp[2] == len(encoded.encode("utf-8")))
                or (verified_before is not None
                    and verified_before.sequence == event.sequence - 1
                    and verified_before.hash == event.prev_hash
                    and verified_before.stamp[:2] == now_stamp[:2]
                    and now_stamp[2] == verified_before.stamp[2] + len(encoded.encode("utf-8")))):
            self._verified_jsonl_stats[state.session_id] = _VerifiedSourceTail(
                event.sequence, now_stamp, event.hash)
        else:
            self._verified_jsonl_stats.pop(state.session_id, None)
        self._verified_jsonl_stats.source_index_after_append(
            state.session_id, source_before, now_stamp, event, len(encoded.encode("utf-8")))
        # Do not let a stale derived state certify a new recovery snapshot:
        # only an exact append to the already verified canonical tail qualifies.
        if recovery_before is not None:
            if (source_before == recovery_before.stamp
                    and event.sequence == recovery_before.sequence + 1
                    and event.prev_hash == recovery_before.tail_hash
                    and now_stamp[:2] == recovery_before.stamp[:2]
                    and now_stamp[2] == recovery_before.stamp[2] + len(encoded.encode("utf-8"))):
                row = _project_recovery_event(event)
                rows = recovery_before.rows if row is None else recovery_before.rows + (row,)
                self._verified_jsonl_stats.recovery_put(
                    state.session_id, _RecoverySnapshot(now_stamp, event.sequence, event.hash, rows)
                )
            else:
                self._verified_jsonl_stats.recovery_put(state.session_id, None)
        self._apply_event(state, event)
        if self.write_projections:
            self._write_projections(state)
            if (trusted_prior and source_before is not None
                    and source_before[:2] == now_stamp[:2]
                    and now_stamp[2] == source_before[2] + len(encoded.encode("utf-8"))):
                self._verified_jsonl_stats.checkpoint_put(
                    state.session_id, _TrustedCheckpoint(now_stamp, self._state_digest(state)))
        if self.event_observer is not None:
            try:
                self.event_observer(event)
            except Exception:
                # Derived observers must never make canonical history persistence fail.
                pass

    def _apply_derived_write(self, state: SessionState, write_plan: DerivedFileWrite, *, cause_event: str) -> None:
        target = Path(write_plan.path).expanduser()
        try:
            _ensure_directory(target.parent)
            if write_plan.backup_content is not None:
                backup_path = target.with_name(target.name + write_plan.backup_suffix)
                self._atomic_write(backup_path, write_plan.backup_content, encoding=write_plan.encoding)
            self._atomic_write(target, write_plan.content, encoding=write_plan.encoding)
        except Exception as exc:
            failure_event = self._next_event(
                state,
                "file_write_failed",
                {
                    "path": str(target),
                    "cause_event": cause_event,
                    "error": str(exc),
                    "error_type": exc.__class__.__name__,
                },
                {},
            )
            self._append_marshaled_event(state, failure_event)
            raise
        success_event = self._next_event(
            state,
            "file_write_applied",
            {
                "path": str(target),
                "cause_event": cause_event,
                "backup_path": str(target.with_name(target.name + write_plan.backup_suffix)) if write_plan.backup_content is not None else None,
                "size_chars": len(write_plan.content),
            },
            {},
        )
        self._append_marshaled_event(state, success_event)

    def _atomic_write(self, path: Path, content: str, *, encoding: str) -> None:
        _fsops_write_text(path, content, encoding=encoding)

    @classmethod
    def _projection_payloads(cls, state: SessionState) -> dict[str, Any]:
        """Render the canonical state projections without filesystem effects."""
        state_payload = cls._state_payload(state)
        return {
            "current_state.json": state_payload,
            CHECKPOINT_FILE_NAME: state_payload,
            "notes.json": to_jsonable([asdict(note) for note in state.notes]),
            "reader_state.json": to_jsonable({key: asdict(value) for key, value in state.reader_states.items()}),
            "history_index.json": {
                "session_id": state.session_id,
                "session_name": state.session_name or _default_session_name(state.session_id),
                "session_name_source": state.session_name_source,
                "created_at": state.created_at,
                "updated_at": state.updated_at,
                "event_count": state.event_count,
                "last_event_hash": state.last_event_hash,
                "turn_count": state.turn_count,
                "compaction_count": state.compaction_count,
                "edit_count": state.edit_count,
                "checkpoint_event_count": state.event_count,
                "deferred_task_count": len(state.deferred_tasks),
                "code_checkpoint_count": len(state.code_checkpoints),
                "latest_user_message": next((message.content for message in reversed(state.messages) if message.role == "user"), ""),
                "metrics": to_jsonable(asdict(state.metrics)),
            },
        }

    def _write_projections(self, state: SessionState) -> None:
        paths = {
            "current_state.json": self.current_state_path,
            CHECKPOINT_FILE_NAME: self.checkpoint_path,
            "notes.json": self.notes_path,
            "reader_state.json": self.reader_state_path,
            "history_index.json": self.history_index_path,
        }
        for name, payload in self._projection_payloads(state).items():
            self._write_projection(paths[name](state.session_id), payload)

    def _write_projection(self, path: Path, payload: Any) -> None:
        self._require_not_deletion_candidate()
        _ensure_directory(path.parent)
        self._atomic_write(path, stable_json_dumps(payload, indent=2), encoding="utf-8")

    def append_auxiliary_log(self, relative_path: str, payload: Any) -> Path:
        self._require_not_deletion_candidate()
        path = self.root / relative_path
        _ensure_directory(path.parent)
        encoded = stable_json_dumps(to_jsonable(payload)) + "\n"
        append_text(path, encoded, encoding="utf-8")
        return path

    def archive_session(self, session_ref: str, *, remove_active: bool = False) -> dict[str, Any]:
        self._require_not_deletion_candidate()
        session_id = self.resolve_session_ref(session_ref, latest_if_none=False)
        if session_id is None:
            raise FileNotFoundError(f"Unknown session: {session_ref}")
        # Serialize the decision to open the legacy execution inode with
        # other archives and direct mutations. This reverse-order acquisition
        # is deliberately nonblocking: a live turn holding execution and
        # waiting for control wins, never a lock-order deadlock.
        with session_control_lock(self, session_id):
            lock_path = self.active_run_path(session_id).with_name("execution.lock")
            if self.history_path(session_id).exists() or lock_path.exists():
                with session_execution_lock(self, session_id, blocking=False) as owned:
                    if not owned:
                        raise RuntimeError(f"Cannot archive owned session: {session_id}")
                    return self._archive_session_locked(session_id, remove_active=remove_active)
            # Missing active source is only an idempotent verified readback.
            return self._archive_session_locked(session_id, remove_active=remove_active)

    def _require_archive_removal_inventory(self, session_id: str, events: list[HistoryEvent]) -> None:
        """Refuse retirement of independent or unrecognized session content.

        A journal record is not a copy of a workspace checkpoint. An
        interrupted checkpoint may have bytes even without a journal record.
        Ordinary archive does not relocate or restore these independent files.
        Both cooperating locks are held by the caller.
        """
        if any(event.event_type in {"code_checkpoint_created", "code_checkpoint_restored"}
               for event in events):
            raise HistoryInvariantError("Cannot remove active session with code checkpoint history")
        direct_files = {
            "complete_history.jsonl", "current_state.json", "notes.json",
            "reader_state.json", "history_index.json", CHECKPOINT_FILE_NAME,
            "execution.lock", "controls.lock",
        }
        direct_dirs = {CONTROL_INBOX_DIR_NAME, CONTROL_PROCESSED_DIR_NAME, "artifacts"}
        with os.scandir(self._session_dir(session_id)) as entries:
            for entry in entries:
                info = entry.stat(follow_symlinks=False)
                if entry.name == "code_checkpoints":
                    if not stat.S_ISDIR(info.st_mode):
                        raise HistoryInvariantError("Cannot remove unsupported code checkpoint storage")
                    with os.scandir(entry.path) as checkpoints:
                        if next(checkpoints, None) is not None:
                            raise HistoryInvariantError("Cannot remove active session with code checkpoint files")
                elif entry.name in direct_files:
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        raise HistoryInvariantError("Cannot remove unsupported session file")
                    if entry.name in {"execution.lock", "controls.lock"} and info.st_size:
                        raise HistoryInvariantError("Cannot remove unsupported nonempty session lock")
                elif entry.name in direct_dirs:
                    if not stat.S_ISDIR(info.st_mode):
                        raise HistoryInvariantError("Cannot remove unsupported session directory")
                    # Artifact pairs have their own exact archive verification.
                    # Control projections are flat receipt copies, not a
                    # general-purpose independent storage tree.
                    if entry.name != "artifacts":
                        with os.scandir(entry.path) as receipts:
                            for receipt in receipts:
                                r = receipt.stat(follow_symlinks=False)
                                if (not stat.S_ISREG(r.st_mode) or r.st_nlink != 1
                                        or not receipt.name.endswith(".json")
                                        or not is_storage_identifier(receipt.name[:-5])):
                                    raise HistoryInvariantError("Cannot remove unsupported control projection")
                else:
                    raise HistoryInvariantError("Cannot remove unsupported session file or directory")

    def _archive_session_locked(self, session_id: str, *, remove_active: bool) -> dict[str, Any]:
        if self.read_active_run(session_id) is not None:
            raise RuntimeError(f"Cannot archive active session: {session_id}")
        archive = HistoryArchiveStore(self.root)
        path = self.history_path(session_id)
        # An archive is a replacement source, not a copy of the derived
        # search index. Never remove canonical bytes on the strength of an
        # index cursor or an unverified archive write.
        self._canonical_recovery_rows(session_id)
        if not path.exists():
            existing = archive.resolve(session_id)
            if existing is None or existing.session_id != session_id:
                raise HistoryCorruptionError("Canonical archive identity is unverified")
            # An already archived journal is not a new successful archive
            # result if its derived lexical postings are no longer valid.
            self._require_archive_lexical_coverage(archive, session_id)
            from swaag.environment.artifacts import TextArtifactStore
            artifact_count = TextArtifactStore(self.root, session_id).verify_archived()
            return {**asdict(existing), "artifact_count": artifact_count}
        if remove_active:
            # A previously accepted receipt whose queue acknowledgement was
            # interrupted remains available for independent reconciliation.
            # A fresh/unaccepted pending receipt may not be stranded by
            # removing its active history. Worker archival is stricter and
            # refuses all pending controls before calling this method.
            for receipt in self.list_pending_control_messages(session_id):
                matches = list(self._verified_control_acceptance_events(
                    session_id, receipt["control_id"],
                ))
                if len(matches) != 1:
                    raise HistoryInvariantError("Cannot archive session with unaccepted pending control")
                event = matches[0]
                if receipt["source"] == "question_revision":
                    accepted = event.event_type in {
                        "agent_question_revised", "agent_question_revision_rejected",
                    }
                else:
                    accepted = (
                        event.event_type == "control_message_processed"
                        and event.payload.get("session_id") == session_id
                        and event.payload.get("message") == receipt["message"]
                    )
                if not accepted:
                    raise HistoryInvariantError("Cannot archive session with unverified pending control")
        stamp = self._jsonl_file_stamp(path)
        entry_info = self._session_entry(session_id)
        events = list(self._iter_history_jsonl(session_id))
        if (not events or any(event.session_id != session_id or event.sequence != i
                              for i, event in enumerate(events, 1))
                or self._sqlite_complete_through(session_id) > len(events)
                or self._jsonl_file_stamp(path) != stamp):
            raise HistoryCorruptionError("Canonical source changed or is incomplete before archiving")
        if remove_active:
            self._require_archive_removal_inventory(session_id, events)
        entry = archive.archive_events(
            session_id,
            str(entry_info.get("session_name") or session_id),
            events,
        )
        if archive.read_events(session_id) != events:
            raise HistoryCorruptionError("Archive readback differs from canonical history")
        # A complete canonical event copy is not enough to retire the active
        # source: the new shard must also have one exact lexical row per event.
        self._require_archive_lexical_coverage(archive, session_id)
        artifact_count = 0
        if remove_active:
            if (self._jsonl_file_stamp(path) != stamp
                    or self.read_active_run(session_id) is not None):
                raise HistoryCorruptionError("Canonical source changed or became active during archiving")
            from swaag.environment.artifacts import TextArtifactStore

            artifact_count = TextArtifactStore(self.root, session_id).archive()
            if (self._jsonl_file_stamp(path) != stamp
                    or self.read_active_run(session_id) is not None):
                raise HistoryCorruptionError("Canonical source changed before active archive removal")
            self._require_archive_removal_inventory(session_id, events)
            with self._sqlite_connect() as connection:
                connection.execute("DELETE FROM events_fts WHERE session_id=?", (session_id,))
                connection.execute("DELETE FROM events WHERE session_id=?", (session_id,))
                connection.execute("DELETE FROM indexed_sessions WHERE session_id=?", (session_id,))
            session_dir = self._session_dir(session_id)
            if session_dir.exists():
                import shutil
                shutil.rmtree(session_dir)
            self._verified_jsonl_stats.pop(session_id, None)
            self._verified_jsonl_stats.recovery_put(session_id, None)
            self._verified_jsonl_stats.source_index_put(session_id, None, None)
        return {**asdict(entry), "artifact_count": artifact_count}

    @staticmethod
    def _require_archive_lexical_coverage(archive: HistoryArchiveStore, session_id: str) -> None:
        try:
            archive.verify_lexical_coverage(session_id)
        except ArchiveStorageError as exc:
            raise HistoryCorruptionError("Archive lexical readback differs from canonical history") from exc

    def list_archived_sessions(self) -> list[dict[str, Any]]:
        if self.is_deletion_candidate():
            self._candidate_fence()
            return []
        return [asdict(item) for item in HistoryArchiveStore(self.root).list_entries()]

    def _verify_history_search_candidates(self, session_id: str,
                                          candidates: list[HistoryEvent]) -> None:
        if not candidates:
            return
        path, stamp, archive, archive_count = self._history_source(session_id)
        sequences = {event.sequence for event in candidates}
        cached = self._verified_jsonl_stats.source_snapshot_get(
            session_id, stamp, archive_count)
        if cached is not None:
            refs = {seq: cached[seq - 1] for seq in sequences
                    if 1 <= seq <= len(cached)}
        else:
            refs = {}
            cache: list[_SourceEventRef] | None = []
            weight = 0
            with self._locked_source_scan(path=path, stamp=stamp, archive=archive) as (stamp, connection):
                for event in self._iter_verified_source_events(
                    session_id, path=path, stamp=stamp, archive=archive,
                    archive_count=archive_count, connection=connection
                ):
                    ref = _source_event_ref(event)
                    if event.sequence in sequences:
                        refs[event.sequence] = ref
                    weight += 1 + len(ref.receipt_keys)
                    if cache is not None:
                        if weight <= _SOURCE_IDENTITY_CACHE_LIMIT:
                            cache.append(ref)
                        else:
                            cache = None
            self._verified_jsonl_stats.source_index_put(session_id, stamp, cache)
        for event in candidates:
            ref = refs.get(event.sequence)
            if (ref is None or event.session_id != session_id
                    or event.hash != ref.hash or event.event_type != ref.event_type):
                raise HistoryCorruptionError("History search candidate differs from canonical source")
            try:
                verify_event_integrity(event, event.prev_hash)
            except EventSchemaError as exc:
                raise HistoryCorruptionError("History search candidate payload integrity failed") from exc

    def query_history_details(
        self,
        session_ref: str | None,
        query_text: str,
        *,
        topic_hint: str = "",
        max_results: int = 8,
        token_score: int = 2,
        exact_score: int = 4,
        type_bonus: int = 1,
        preview_chars: int = 320,
        end_sequence: int | None = None,
    ) -> dict[str, Any]:
        session_id = self.resolve_session_ref(session_ref, latest_if_none=True)
        if session_id is None:
            raise FileNotFoundError("No session available")
        staged = self.is_deletion_candidate()
        archive_store = None if staged else HistoryArchiveStore(self.root)
        archived_entry = (archive_store.resolve(session_id)
                          if archive_store is not None and not self.history_path(session_id).exists()
                          else None)
        if archived_entry is not None:
            query = " ".join(part for part in [query_text.strip(), topic_hint.strip()] if part.strip())
            candidate_limit = max(max_results * 4, 16)
            try:
                hits = archive_store.search(session_id, query, limit=candidate_limit + 1,
                                            end_sequence=end_sequence)
            except ArchiveStorageError as exc:
                raise HistoryCorruptionError("Archived search candidate integrity failed") from exc
            candidate_limit_reached = len(hits) > candidate_limit
            hits = hits[:candidate_limit]
            ranking_candidate_count = len(hits)
            result_limit_reached = candidate_limit_reached or len(hits) > max_results
            hits = hits[:max_results]
            sequences = {int(item["sequence"]) for item in hits}
            events = {event.sequence: event for event in self.iter_history(session_id)
                      if event.sequence in sequences}
            if set(events) != sequences:
                raise HistoryCorruptionError("Archived search points to missing canonical events")
            archive_tokens = [
                token for token in re.findall(r"[A-Za-z0-9_./:-]+", query.casefold())
                if len(token) >= 2
            ]
            archive_quoted_groups = re.findall(r'"([^\"]+)"|\'([^\']+)\'', query)
            archive_exact_terms = [
                part.strip() for group in archive_quoted_groups for part in group if part.strip()
            ]
            matches = []
            for hit in hits:
                event = events.get(int(hit["sequence"]))
                if event is None:
                    continue
                preview = _bounded_search_preview(
                    stable_json_dumps(event.payload),
                    query_phrase=query,
                    exact_terms=archive_exact_terms,
                    tokens=archive_tokens,
                    limit=preview_chars,
                )
                matches.append({
                    "sequence": event.sequence,
                    "hash": event.hash,
                    "event_type": event.event_type,
                    "timestamp": event.timestamp,
                    "payload": to_jsonable(event.payload),
                    "preview": preview,
                })
            return {
                "session_id": session_id,
                "session_name": archived_entry.session_name,
                "query": query_text,
                "topic_hint": topic_hint,
                "match_count": len(matches),
                "matches": matches,
                "search_backend": "archive_fts5",
                "result_limit": max_results,
                "result_limit_reached": result_limit_reached,
                "ranking_candidate_count": ranking_candidate_count,
                "ranking_candidate_limit": candidate_limit,
                "ranking_candidate_limit_reached": candidate_limit_reached,
            }
        if not staged:
            self._ensure_session_indexed(session_id)
        query = " ".join(part for part in [query_text.strip(), topic_hint.strip()] if part.strip())
        lowered = query.casefold()
        tokens = [token for token in re.findall(r"[A-Za-z0-9_./:-]+", lowered) if len(token) >= 2]
        quoted_groups = re.findall(r'"([^\"]+)"|\'([^\']+)\'', query)
        exact_terms = [part.strip() for group in quoted_groups for part in group if part.strip()]
        preferred_types = {
            "tool_called",
            "tool_result",
            "shell_command_started",
            "shell_command_completed",
            "process_started",
            "process_completed",
            "process_timed_out",
            "process_killed",
            "file_write_applied",
            "edit_applied",
            "filesystem_read",
            "workspace_snapshot",
            "message_added",
            "assistant_progress",
            "agent_status",
        }
        candidates: list[HistoryEvent] = []
        candidate_limit = max(max_results * 8, 32)
        candidate_limit_reached = False
        if tokens and not staged:
            fts_query = " OR ".join(f'"{token.replace(chr(34), chr(34) * 2)}"' for token in dict.fromkeys(tokens))
            try:
                with self._sqlite_connect() as connection:
                    sql = """
                        SELECT e.session_id, e.sequence, e.event_id, e.timestamp, e.event_type,
                               e.payload_json, e.metadata_json, e.prev_hash, e.event_hash
                        FROM events_fts f
                        JOIN events e ON e.session_id=f.session_id AND e.sequence=CAST(f.sequence AS INTEGER)
                        WHERE events_fts MATCH ? AND e.session_id=?
                    """
                    params: list[Any] = [fts_query, session_id]
                    if end_sequence is not None:
                        sql += " AND e.sequence<=?"
                        params.append(end_sequence)
                    sql += " ORDER BY bm25(events_fts), e.sequence DESC LIMIT ?"
                    params.append(candidate_limit + 1)
                    rows = connection.execute(sql, params).fetchall()
                candidate_limit_reached = len(rows) > candidate_limit
                rows = rows[:candidate_limit]
                candidates = [
                    HistoryEvent(
                        id=str(row["event_id"]),
                        session_id=str(row["session_id"]),
                        sequence=int(row["sequence"]),
                        timestamp=str(row["timestamp"]),
                        type=str(row["event_type"]),
                        version=1,
                        payload=json.loads(str(row["payload_json"])),
                        metadata=json.loads(str(row["metadata_json"])),
                        prev_hash=row["prev_hash"],
                        hash=str(row["event_hash"]),
                    )
                    for row in rows
                ]
            except sqlite3.Error:
                candidates = []
        if candidates:
            self._verify_history_search_candidates(session_id, candidates)
        else:
            candidates = list(self.iter_history(session_id, end_sequence=end_sequence))
        ranked: list[tuple[int, HistoryEvent, str]] = []
        for event in candidates:
            haystack = self._event_search_content(event).casefold()
            score = 0
            for term in tokens:
                if term in haystack:
                    score += token_score
            for term in exact_terms:
                if term.casefold() in haystack:
                    score += exact_score
            if event.event_type in preferred_types:
                score += type_bonus
            if score <= 0:
                continue
            preview = _bounded_search_preview(
                stable_json_dumps(event.payload),
                query_phrase=query,
                exact_terms=exact_terms,
                tokens=tokens,
                limit=preview_chars,
            )
            ranked.append((score, event, preview))
        ranked.sort(key=lambda item: (item[0], item[1].sequence), reverse=True)
        result_limit_reached = candidate_limit_reached or len(ranked) > max_results
        matches = [
            {
                "sequence": event.sequence,
                "hash": event.hash,
                "event_type": event.event_type,
                "timestamp": event.timestamp,
                "payload": to_jsonable(event.payload),
                "preview": preview,
            }
            for _, event, preview in ranked[:max_results]
        ]
        return {
            "session_id": session_id,
            "session_name": self._session_entry(session_id).get("session_name", ""),
            "query": query_text,
            "topic_hint": topic_hint,
            "match_count": len(matches),
            "matches": matches,
            "search_backend": "sqlite_fts5" if tokens and not staged else "exact_replay",
            "result_limit": max_results,
            "result_limit_reached": result_limit_reached,
            "ranking_candidate_count": len(candidates),
            "ranking_candidate_limit": candidate_limit if tokens and not staged else None,
            "ranking_candidate_limit_reached": candidate_limit_reached,
        }

    @staticmethod
    def _state_payload(state: SessionState) -> dict[str, Any]:
        return to_jsonable(asdict(state))

    def _state_digest(self, state: SessionState) -> bytes:
        return hashlib.sha256(stable_json_dumps(self._state_payload(state), indent=2)
                              .encode("utf-8")).digest()

    def _load_checkpoint(self, session_id: str, stamp) -> SessionState | None:
        trusted = self._verified_jsonl_stats.checkpoint_get(session_id)
        if trusted is None or stamp is None or trusted.stamp != stamp:
            return None
        path = self.checkpoint_path(session_id)
        try:
            original = path.read_bytes()
            if hashlib.sha256(original).digest() != trusted.digest:
                return None
            payload = json.loads(original)
            if "open_questions" not in payload:
                return None
            state = _state_from_payload(payload)
            if state.session_id != session_id:
                return None
            return state
        except (OSError, ValueError, TypeError, KeyError):
            return None

    @classmethod
    def _apply_event(cls, state: SessionState, event: HistoryEvent) -> None:
        if event.event_type == HISTORY_DELETION_GAP:
            raise HistoryDeletionGapError("Deletion gap prevents executable state reconstruction")
        payload = event.payload
        state.event_count = event.sequence
        state.updated_at = event.timestamp
        state.last_event_hash = event.hash
        cls._update_metrics(state, event)

        if event.event_type == "agent_question":
            state.open_questions.append(question_record(event))
            return
        if event.event_type == "agent_question_revised":
            for item in state.open_questions:
                if item["question_id"] == payload["question_id"]:
                    item.update({key: payload[key] for key in QUESTION_FIELDS})
                    item.update(revision=payload["revision"], updated_at=event.timestamp)
            return
        if event.event_type == "agent_progress":
            state.progress = {**payload, "updated_at": event.timestamp, "source_event_sequence": event.sequence}
            return
        if event.event_type == "worker_question_inventory":
            state.worker_question_inventory = dict(payload)
            return
        if event.event_type == "agent_question_resolved":
            state.open_questions = [item for item in state.open_questions
                                    if item["question_id"] != payload["question_id"]]
            return
        if event.event_type == "session_created":
            state.session_id = str(payload["session_id"])
            state.created_at = str(payload["created_at"])
            state.config_fingerprint = str(payload["config_fingerprint"])
            state.model_base_url = str(payload["model_base_url"])
            state.session_name = str(payload.get("session_name") or _default_session_name(state.session_id))
            state.session_name_source = str(payload.get("session_name_source") or "placeholder")
            return
        if event.event_type == "session_renamed":
            state.session_name = str(payload["new_name"])
            state.session_name_source = str(payload.get("reason") or "explicit")
            return
        if event.event_type == "message_added":
            state.messages.append(cls._message_from_source_event(event))
            return
        if event.event_type in {"history_compacted", "history_compressed"}:
            source_start = int(payload.get("source_message_start", 0))
            source_count = int(payload["source_message_count"])
            if source_start < 0 or source_count <= 0 or source_start + source_count > len(state.messages):
                raise HistoryInvariantError(
                    "history compression span is outside the projected message list"
                )
            summary_payload = dict(payload["summary_message"])
            summary_metadata = dict(summary_payload.get("metadata", {}))
            # Legacy summaries stored this projection fact beside Message
            # fields. Normalize it into metadata while replaying old histories.
            legacy_source_count = summary_payload.pop("source_message_count", None)
            if legacy_source_count is not None:
                summary_metadata.setdefault("source_message_count", int(legacy_source_count))
            summary_payload["metadata"] = summary_metadata
            summary_message = Message(**summary_payload)
            summary_message.metadata.setdefault("projection_event_sequence", event.sequence)
            summary_message.metadata.setdefault("projection_event_hash", event.hash)
            summary_message.metadata.setdefault("projection_event_type", event.event_type)
            summary_message.metadata.setdefault("projection_session_id", event.session_id)
            state.messages = [
                *state.messages[:source_start],
                summary_message,
                *state.messages[source_start + source_count :],
            ]
            state.compaction_count += 1
            return
        if event.event_type == "history_reprojected":
            projected_messages: list[Message] = []
            for index, raw_message in enumerate(payload["projected_messages"]):
                message_payload = dict(raw_message)
                message_metadata = dict(message_payload.get("metadata", {}))
                if index == int(payload.get("source_message_start", 0)) and message_payload.get("role") == "summary":
                    message_metadata.setdefault(
                        "projection_event_sequence", event.sequence
                    )
                    message_metadata.setdefault("projection_event_hash", event.hash)
                    message_metadata.setdefault(
                        "projection_event_type", event.event_type
                    )
                    message_metadata.setdefault(
                        "projection_session_id", event.session_id
                    )
                message_payload["metadata"] = message_metadata
                projected_messages.append(Message(**message_payload))
            state.messages = projected_messages
            state.compaction_count += 1
            return
        if event.event_type == "turn_finished":
            state.turn_count = int(payload["turn_index"])
            return
        if event.event_type == "deferred_task_queued":
            task = DeferredTask(**payload["task"])
            state.deferred_tasks = [item for item in state.deferred_tasks if item.task_id != task.task_id]
            state.deferred_tasks.append(task)
            return
        if event.event_type == "deferred_task_consumed":
            task_id = str(payload["task_id"])
            state.deferred_tasks = [item for item in state.deferred_tasks if item.task_id != task_id]
            return
        if event.event_type == "code_checkpoint_created":
            checkpoint = CodeCheckpoint(**payload["checkpoint"])
            state.code_checkpoints = [item for item in state.code_checkpoints if item.checkpoint_id != checkpoint.checkpoint_id]
            state.code_checkpoints.append(checkpoint)
            return
        if event.event_type == "code_checkpoint_restored":
            return
        if event.event_type == "attachment_added":
            reference_payload = dict(payload["attachment"])
            reference_metadata = dict(reference_payload.get("metadata", {}))
            reference_metadata.setdefault("source_event_sequence", event.sequence)
            reference_metadata.setdefault("source_event_hash", event.hash)
            reference_metadata.setdefault("source_event_type", event.event_type)
            reference_metadata.setdefault("source_event_session_id", event.session_id)
            reference_payload["metadata"] = reference_metadata
            reference = AttachmentReference(**reference_payload)
            state.attachments = [
                item for item in state.attachments
                if item.attachment_id != reference.attachment_id
            ]
            state.attachments.append(reference)
            return
        if event.event_type == "note_added":
            note_payload = dict(payload["note"])
            note_metadata = dict(note_payload.get("metadata", {}))
            note_metadata.update(
                {
                    "source_event_sequence": event.sequence,
                    "source_event_hash": event.hash,
                    "source_event_type": event.event_type,
                    "source_event_session_id": event.session_id,
                }
            )
            note_payload["metadata"] = note_metadata
            note = Note(**note_payload)
            state.notes = [item for item in state.notes if item.note_id != note.note_id]
            state.notes.append(note)
            return
        if event.event_type == "note_replaced":
            note_payload = dict(payload["note"])
            note_metadata = dict(note_payload.get("metadata", {}))
            note_metadata.update(
                {
                    "source_event_sequence": event.sequence,
                    "source_event_hash": event.hash,
                    "source_event_type": event.event_type,
                    "source_event_session_id": event.session_id,
                }
            )
            note_payload["metadata"] = note_metadata
            note = Note(**note_payload)
            state.notes = [note if item.note_id == note.note_id else item for item in state.notes]
            if not any(item.note_id == note.note_id for item in state.notes):
                state.notes.append(note)
            return
        if event.event_type == "note_removed":
            note_id = str(payload["note_id"])
            state.notes = [
                item for item in state.notes if item.note_id != note_id
            ]
            return
        if event.event_type == "notes_compacted":
            removed = {str(item) for item in payload["removed_note_ids"]}
            compacted_payload = dict(payload["compacted_note"])
            compacted_metadata = dict(compacted_payload.get("metadata", {}))
            compacted_metadata.update(
                {
                    "source_event_sequence": event.sequence,
                    "source_event_hash": event.hash,
                    "source_event_type": event.event_type,
                    "source_event_session_id": event.session_id,
                    "source_note_ids": list(payload["removed_note_ids"]),
                }
            )
            compacted_payload["metadata"] = compacted_metadata
            compacted = Note(**compacted_payload)
            state.notes = [item for item in state.notes if item.note_id not in removed]
            state.notes.append(compacted)
            return
        if event.event_type in {
            "prompt_instruction_added",
            "prompt_instruction_replaced",
        }:
            if payload.get("instruction_store", "session") != "session":
                return
            instruction_payload = dict(payload["instruction"])
            instruction_metadata = dict(instruction_payload.get("metadata", {}))
            instruction_metadata.update(
                {
                    "source_event_sequence": event.sequence,
                    "source_event_hash": event.hash,
                    "source_event_type": event.event_type,
                    "source_event_session_id": event.session_id,
                }
            )
            instruction_payload["metadata"] = instruction_metadata
            instruction = PromptInstruction(**instruction_payload)
            state.prompt_instructions = [
                instruction
                if item.instruction_id == instruction.instruction_id
                else item
                for item in state.prompt_instructions
            ]
            if not any(
                item.instruction_id == instruction.instruction_id
                for item in state.prompt_instructions
            ):
                state.prompt_instructions.append(instruction)
            return
        if event.event_type == "prompt_instruction_removed":
            if payload.get("instruction_store", "session") != "session":
                return
            instruction_id = str(payload["instruction_id"])
            state.prompt_instructions = [
                item
                for item in state.prompt_instructions
                if item.instruction_id != instruction_id
            ]
            return
        if event.event_type in {"reader_opened", "reader_chunk_read"}:
            reader = ReaderState(**payload["reader_state"])
            state.reader_states[reader.reader_id] = reader
            return
        if event.event_type == "environment_initialized":
            cwd = str(payload["cwd"])
            # A new configured root replaces the live workspace projection,
            # not the historical evidence. Never carry known contents or
            # change lists from a previously authorized directory into a new
            # workspace just because the session identity was reused.
            if state.environment.workspace.root != str(payload["workspace_root"]):
                state.environment.workspace.known_files.clear()
                state.environment.workspace.created_files.clear()
                state.environment.workspace.modified_files.clear()
                state.environment.workspace.deleted_files.clear()
                state.environment.workspace.last_snapshot_at = ""
            state.environment.workspace.root = str(payload["workspace_root"])
            state.environment.workspace.cwd = cwd
            state.environment.workspace.listed_files = [str(item) for item in payload.get("listed_files", [])]
            state.environment.workspace.listing_truncated = bool(payload.get("listing_truncated", False))
            state.environment.shell.cwd = cwd
            state.environment.shell.env_overrides = {str(k): str(v) for k, v in payload.get("shell_env_overrides", {}).items()}
            state.environment.shell.unset_vars = [str(item) for item in payload.get("shell_unset_vars", [])]
            state.environment.last_updated = event.timestamp
            return
        if event.event_type == "filesystem_listed":
            listed = [str(item) for item in payload.get("entries", [])]
            state.environment.workspace.cwd = str(payload.get("cwd", state.environment.workspace.cwd))
            state.environment.workspace.listed_files = sorted(set(state.environment.workspace.listed_files) | set(listed))
            if str(payload.get("path", "")) in {".", ""} and str(payload.get("cwd", "")) == state.environment.workspace.root:
                state.environment.workspace.listing_truncated = False
            state.environment.workspace.last_snapshot_at = event.timestamp
            state.environment.last_updated = event.timestamp
            return
        if event.event_type == "filesystem_read":
            rel = str(payload["relative_path"])
            text_value = str(payload["text"])
            state.environment.workspace.cwd = str(payload.get("cwd", state.environment.workspace.cwd))
            state.environment.workspace.known_files[rel] = text_value
            state.environment.workspace.listed_files = sorted(set(state.environment.workspace.listed_files) | {rel})
            state.environment.workspace.last_snapshot_at = event.timestamp
            state.environment.last_updated = event.timestamp
            return
        if event.event_type == "workspace_snapshot":
            files = {str(k): str(v) for k, v in payload.get("files", {}).items()}
            state.environment.workspace.root = str(payload["workspace_root"])
            state.environment.workspace.cwd = str(payload["cwd"])
            if str(payload.get("snapshot_mode") or "full") == "delta":
                known = dict(state.environment.workspace.known_files)
                known.update(files)
                for key in payload.get("deleted_files", []):
                    known.pop(str(key), None)
                state.environment.workspace.known_files = known
                state.environment.workspace.listed_files = sorted(known)
            else:
                state.environment.workspace.known_files = files
                state.environment.workspace.listed_files = sorted(files)
            state.environment.workspace.created_files = [str(item) for item in payload.get("created_files", [])]
            state.environment.workspace.modified_files = [str(item) for item in payload.get("modified_files", [])]
            state.environment.workspace.deleted_files = [str(item) for item in payload.get("deleted_files", [])]
            state.environment.workspace.last_snapshot_at = str(payload.get("captured_at", event.timestamp))
            if any((state.environment.workspace.created_files, state.environment.workspace.modified_files, state.environment.workspace.deleted_files)):
                state.edit_count += 1
            state.environment.last_updated = event.timestamp
            return
        if event.event_type == "shell_command_completed":
            state.environment.shell.cwd = str(payload["cwd_after"])
            state.environment.shell.env_overrides = {str(k): str(v) for k, v in payload.get("env_overrides", {}).items()}
            state.environment.shell.unset_vars = [str(item) for item in payload.get("unset_vars", [])]
            state.environment.shell.command_count += 1
            state.environment.shell.last_command = str(payload["command"])
            state.environment.shell.last_exit_code = int(payload.get("exit_code", 0))
            state.environment.shell.updated_at = event.timestamp
            if payload.get("created_files") or payload.get("modified_files") or payload.get("deleted_files"):
                state.edit_count += 1
            state.environment.last_updated = event.timestamp
            return
        if event.event_type in {"process_started", "process_polled", "process_completed", "process_timed_out", "process_killed"}:
            process_id = str(payload["process_id"])
            fields = ProcessRecord.__dataclass_fields__
            state.environment.processes[process_id] = ProcessRecord(**{k: v for k, v in payload.items() if k in fields})
            state.environment.last_updated = event.timestamp
            return
        if event.event_type == "wait_entered":
            state.environment.waiting = True
            state.environment.waiting_reason = str(payload["reason"])
            state.environment.waiting_process_ids = [str(item) for item in payload.get("process_ids", [])]
            state.environment.last_updated = event.timestamp
            return
        if event.event_type == "wait_resumed":
            state.environment.waiting = False
            state.environment.waiting_reason = ""
            state.environment.waiting_process_ids = []
            state.environment.last_updated = event.timestamp
            return
        if event.event_type == "wait_completed":
            state.environment.waiting = False
            state.environment.waiting_reason = ""
            state.environment.waiting_process_ids = []
            state.environment.last_updated = event.timestamp
            return
        if event.event_type == "file_chunk_read":
            path = str(payload["source_ref"])
            view = state.file_views.get(path) or FileView(path=path)
            view.last_chunk_text = str(payload["text"])
            view.last_start_offset = int(payload["start_offset"])
            view.last_end_offset = int(payload["end_offset"])
            view.last_next_offset = int(payload["next_offset"])
            view.last_operation = "file_chunk_read"
            view.updated_at = event.timestamp
            state.file_views[path] = view
            return
        if event.event_type == "file_read_for_edit":
            path = str(payload["path"])
            text_value = str(payload["text"])
            view = state.file_views.get(path) or FileView(path=path)
            view.content = text_value
            view.last_operation = "file_read_for_edit"
            view.updated_at = event.timestamp
            state.file_views[path] = view
            _update_environment_file(state, path, text_value, event.timestamp)
            return
        if event.event_type == "edit_previewed":
            path = str(payload["path"])
            view = state.file_views.get(path) or FileView(path=path)
            view.last_operation = "edit_previewed"
            view.updated_at = event.timestamp
            view.metadata["last_preview_diff"] = str(payload["diff"])
            view.metadata["last_preview_operation"] = str(payload["operation"])
            state.file_views[path] = view
            return
        if event.event_type == "edit_applied":
            path = str(payload["path"])
            state.pending_file_writes[path] = str(payload["new_text"])
            view = state.file_views.get(path) or FileView(path=path)
            view.last_operation = "edit_applied"
            view.updated_at = event.timestamp
            view.metadata["pending_diff"] = str(payload["diff"])
            view.metadata["pending_operation"] = str(payload["operation"])
            state.file_views[path] = view
            state.edit_count += 1
            return
        if event.event_type == "file_write_applied":
            path = str(payload["path"])
            view = state.file_views.get(path) or FileView(path=path)
            if path in state.pending_file_writes:
                view.content = state.pending_file_writes.pop(path)
            view.last_operation = "file_write_applied"
            view.updated_at = event.timestamp
            view.metadata["backup_path"] = payload.get("backup_path")
            state.file_views[path] = view
            if view.content is not None:
                _update_environment_file(state, path, view.content, event.timestamp)
            return
        if event.event_type == "file_write_failed":
            path = str(payload["path"])
            state.pending_file_writes.pop(path, None)
            view = state.file_views.get(path) or FileView(path=path)
            view.last_operation = "file_write_failed"
            view.updated_at = event.timestamp
            view.metadata["write_error"] = str(payload["error"])
            state.file_views[path] = view
            return
        if event.event_type in _IGNORED_REBUILD_EVENT_TYPES:
            return
        raise HistoryCorruptionError(f"Unknown event type during rebuild: {event.event_type}")

    @staticmethod
    def _update_metrics(state: SessionState, event: HistoryEvent) -> None:
        metrics = state.metrics
        payload = event.payload
        if event.event_type == "model_request_sent" and payload.get("kind") != "doctor_health":
            metrics.model_calls += 1
            if str(payload.get("requested_contract_mode", "")) == "json_schema" and str(payload.get("effective_contract_mode", "")) != "json_schema":
                metrics.unconstrained_contract_violations += 1
            if str(payload.get("effective_contract_mode", "")) == "json_schema":
                metrics.server_schema_requests += 1
        elif event.event_type == "tool_called":
            metrics.tool_calls += 1
        elif event.event_type == "tool_result":
            name = str(payload.get("tool_name", ""))
            metrics.tool_success_counts[name] = metrics.tool_success_counts.get(name, 0) + 1
        elif event.event_type == "tool_error":
            metrics.tool_failures += 1
            name = str(payload.get("tool_name", ""))
            metrics.tool_failure_counts[name] = metrics.tool_failure_counts.get(name, 0) + 1
        elif event.event_type in {"model_request_progress", "model_token_progress"}:
            metrics.model_request_progress_events += 1
        elif event.event_type == "model_retry_scheduled":
            metrics.model_retry_events += 1
        elif event.event_type == "retry_triggered":
            metrics.retries += 1
        elif event.event_type == "budget_rejected":
            metrics.budget_rejections += 1
        elif event.event_type == "token_estimate_used":
            metrics.token_estimate_uses += 1
        elif event.event_type == "agent_action_selected":
            metrics.action_count += 1
        elif event.event_type == "prompt_built":
            report = payload.get("budget_report", {})
            if isinstance(report, dict):
                metrics.input_tokens += int(report.get("input_tokens", 0))
                metrics.reserved_response_tokens += int(report.get("reserved_response_tokens", 0))
        elif event.event_type == "turn_finished":
            if str(payload.get("status", "completed")) == "completed":
                metrics.successful_turns += 1
            else:
                metrics.failed_turns += 1
        if event.event_type in {"tool_error", "error", "tool_preflight_denied"}:
            key = ("native_batch_preflight:" + str(payload.get("denial_code", "unknown"))
                   if event.event_type == "tool_preflight_denied"
                   else str(payload.get("error_type") or event.event_type))
            metrics.failure_counts[key] = metrics.failure_counts.get(key, 0) + 1


class HistoryGuard:
    def __init__(self, store: HistoryStore, state: SessionState, operation_name: str):
        self._store = store
        self._state = state
        self._operation_name = operation_name
        self._start_sequence = state.event_count
        self._recorded_types: list[str] = []

    def record(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
        derived_writes: Iterable[DerivedFileWrite] = (),
    ) -> HistoryEvent:
        event = self._store.record_event(self._state, event_type, payload, metadata=metadata, derived_writes=derived_writes)
        self._recorded_types.append(event.event_type)
        return event

    def require_any(self, *event_types: str) -> None:
        if not any(event_type in self._recorded_types for event_type in event_types):
            expected = ", ".join(event_types)
            raise HistoryInvariantError(
                f"Operation {self._operation_name} completed without required history event(s): {expected}"
            )

    def require_all(self, *event_types: str) -> None:
        missing = [event_type for event_type in event_types if event_type not in self._recorded_types]
        if missing:
            missing_text = ", ".join(missing)
            raise HistoryInvariantError(
                f"Operation {self._operation_name} completed without required history event(s): {missing_text}"
            )

    def ensure_progress(self) -> None:
        if self._state.event_count <= self._start_sequence:
            raise HistoryInvariantError(f"Operation {self._operation_name} completed without recording any history event")


def _state_from_payload(payload: dict[str, Any]) -> SessionState:
    return SessionState(
        session_id=str(payload["session_id"]),
        created_at=str(payload["created_at"]),
        updated_at=str(payload["updated_at"]),
        config_fingerprint=str(payload["config_fingerprint"]),
        model_base_url=str(payload["model_base_url"]),
        session_name=str(payload.get("session_name") or _default_session_name(str(payload["session_id"]))),
        session_name_source=str(payload.get("session_name_source", "placeholder")),
        messages=[Message(**item) for item in payload.get("messages", [])],
        notes=[Note(**item) for item in payload.get("notes", [])],
        open_questions=[normalize_question(item) for item in payload.get("open_questions", [])],
        progress=dict(payload.get("progress", {})),
        worker_question_inventory=dict(payload.get("worker_question_inventory", {})),
        prompt_instructions=[
            PromptInstruction(**item)
            for item in payload.get("prompt_instructions", [])
        ],
        reader_states={key: ReaderState(**value) for key, value in payload.get("reader_states", {}).items()},
        file_views={key: FileView(**value) for key, value in payload.get("file_views", {}).items()},
        pending_file_writes={str(k): str(v) for k, v in payload.get("pending_file_writes", {}).items()},
        environment=_environment_from_payload(payload.get("environment", {})),
        deferred_tasks=[DeferredTask(**item) for item in payload.get("deferred_tasks", [])],
        code_checkpoints=[CodeCheckpoint(**item) for item in payload.get("code_checkpoints", [])],
        attachments=[AttachmentReference(**item) for item in payload.get("attachments", [])],
        metrics=SessionMetrics(**{
            key: value
            for key, value in payload.get("metrics", {}).items()
            if key in SessionMetrics.__dataclass_fields__
        }),
        turn_count=int(payload.get("turn_count", 0)),
        compaction_count=int(payload.get("compaction_count", 0)),
        event_count=int(payload.get("event_count", 0)),
        edit_count=int(payload.get("edit_count", 0)),
        last_event_hash=payload.get("last_event_hash"),
    )


def _environment_from_payload(payload: dict[str, Any]) -> EnvironmentState:
    workspace_payload = payload.get("workspace", {}) if isinstance(payload, dict) else {}
    shell_payload = payload.get("shell", {}) if isinstance(payload, dict) else {}
    processes_payload = payload.get("processes", {}) if isinstance(payload, dict) else {}
    return EnvironmentState(
        workspace=WorkspaceState(
            root=str(workspace_payload.get("root", "")),
            cwd=str(workspace_payload.get("cwd", "")),
            known_files={str(key): str(value) for key, value in workspace_payload.get("known_files", {}).items()},
            listed_files=[str(item) for item in workspace_payload.get("listed_files", [])],
            listing_truncated=bool(workspace_payload.get("listing_truncated", False)),
            modified_files=[str(item) for item in workspace_payload.get("modified_files", [])],
            created_files=[str(item) for item in workspace_payload.get("created_files", [])],
            deleted_files=[str(item) for item in workspace_payload.get("deleted_files", [])],
            last_snapshot_at=str(workspace_payload.get("last_snapshot_at", "")),
        ),
        shell=ShellSessionState(
            cwd=str(shell_payload.get("cwd", "")),
            env_overrides={str(key): str(value) for key, value in shell_payload.get("env_overrides", {}).items()},
            unset_vars=[str(item) for item in shell_payload.get("unset_vars", [])],
            command_count=int(shell_payload.get("command_count", 0)),
            last_command=str(shell_payload.get("last_command", "")),
            last_exit_code=shell_payload.get("last_exit_code"),
            updated_at=str(shell_payload.get("updated_at", "")),
        ),
        processes={
            str(key): ProcessRecord(**value)
            for key, value in processes_payload.items()
            if isinstance(value, dict)
        },
        waiting=bool(payload.get("waiting", False)),
        waiting_reason=str(payload.get("waiting_reason", "")),
        waiting_process_ids=[str(item) for item in payload.get("waiting_process_ids", [])],
        last_updated=str(payload.get("last_updated", "")),
    )


def _relative_environment_path(state: SessionState, path_text: str) -> str:
    workspace_root = state.environment.workspace.root
    try:
        path = Path(path_text).expanduser().resolve()
        if workspace_root:
            return str(path.relative_to(Path(workspace_root).expanduser().resolve()))
    except Exception:
        pass
    return path_text


def _update_environment_file(state: SessionState, path_text: str, content: str, timestamp: str) -> None:
    rel = _relative_environment_path(state, path_text)
    workspace = state.environment.workspace
    existed = rel in workspace.known_files
    workspace.known_files[rel] = content
    workspace.listed_files = sorted(set(workspace.listed_files) | {rel})
    if workspace.root and Path(path_text).expanduser().is_absolute():
        path = Path(path_text).expanduser()
        try:
            path.relative_to(Path(workspace.root).expanduser())
            if not existed:
                workspace.created_files = sorted(set(workspace.created_files) | {rel})
            elif rel not in workspace.created_files:
                workspace.modified_files = sorted(set(workspace.modified_files) | {rel})
        except ValueError:
            pass
    workspace.last_snapshot_at = timestamp
    state.environment.last_updated = timestamp


def replay_history(history_file: str | Path) -> SessionState:
    path = Path(history_file).expanduser()
    if not path.exists():
        raise FileNotFoundError(path)
    session_dir = path.parent
    store = HistoryStore(session_dir.parent, write_projections=False)
    return store.rebuild_from_history(session_dir.name, write_projections=False, prefer_checkpoint=False)
