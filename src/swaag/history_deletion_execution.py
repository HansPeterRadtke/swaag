"""Bounded original review of worker and inference derivatives.

Produces a non-executable, separately fenced offline projection. It is not
a whole-root deletion candidate, an execution store, a restore authorization
or proof of cross-store/semantic copy closure. No original bytes are changed.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Sequence

from swaag.events import DELETION_CANDIDATE_MANIFEST
from swaag.history import ACTIVE_RUN_FILE_NAME, model_failure_requires_reconciliation
from swaag.history_deletion_admission import (
    CompositeDeletionError, _file_stamp, _require_directory_entries, _strict_receipt_json,
)
from swaag.history_deletion_candidate import (
    CanonicalDeletionFence, EventDisposition, _MAX_BYTES, _MAX_EVENTS,
    _check_retained, _sync_directory, _write_new, compile_canonical_deletion_candidate,
    require_canonical_deletion_candidate, stage_canonical_deletion_candidate,
)
from swaag.history_deletion_review import _read_original_events
from swaag.history_privacy import PrivacyRestoreError, _snapshot, _snapshot_stamp
from swaag.inference import INFERENCE_TERMINAL_STATES, _INFERENCE_STORE_MIGRATIONS
from swaag.preemption import _PREEMPTION_STORE_MIGRATIONS
from swaag.types import HistoryEvent
from swaag.utils import stable_json_dumps, validate_storage_identifier
from swaag.workers import (
    WORKER_COMPLETION_MODES, WORKER_PRESENTATION_MODES, WORKER_STREAM_EVENT_TYPES,
    WORKER_TERMINAL_STATES, _WORKER_STORE_MIGRATIONS,
)


PROJECTION_FILE = "execution_deletion_projection.json"
_MAX_SESSIONS = 64
_MAX_ROOT_ENTRIES = 4096
_MAX_ROWS = 20_000
_MAX_ROW_BYTES = 16 * 1024 * 1024
_HASH = re.compile(r"[0-9a-f]{64}")
_TABLE_KEYS = {
    "workers": ("worker_id",),
    "worker_events": ("worker_id", "sequence"),
    "worker_history_cursors": ("worker_id",),
    "worker_history_links": ("worker_id", "session_id", "history_sequence"),
    "inference_requests": ("request_id",),
    "inference_fair_state": ("backend_key", "source"),
}
_PREEMPTION_KEYS = {
    "active_calls": ("session_id",),
    "preemptions": ("preemption_id",),
    "run_cancellations": ("session_id", "run_id"),
}
_BASE_TABLES = frozenset(_TABLE_KEYS)
_TABLE_KEYS.update(_PREEMPTION_KEYS)
_DATABASES = (
    ("workers.sqlite3", _WORKER_STORE_MIGRATIONS, tuple(_TABLE_KEYS)[:4]),
    ("inference_requests.sqlite3", _INFERENCE_STORE_MIGRATIONS, tuple(_TABLE_KEYS)[4:6]),
)
_PREEMPTION_DATABASE = ("model_preemption.sqlite3", _PREEMPTION_STORE_MIGRATIONS,
                        tuple(_PREEMPTION_KEYS))
_PREEMPTION_OBSERVATIONS = frozenset({
    "no_interruption_recorded", "interruption_recorded",
    "replay_recorded", "replay_invalidated", "turn_cancellation_recorded",
})
_PREEMPTION_CONTENT = {
    "preemptions": ("message", "source", "reply"),
    "run_cancellations": ("reason",),
}
_WORKER_STATES = WORKER_TERMINAL_STATES | {
    "created", "queued", "working", "cancellation_requested", "input_required",
}
_INFERENCE_EVENTS = {
    "inference_request_queued", "inference_request_started",
    "inference_request_requeued", "inference_request_finished",
}
_MODEL_EVENTS = {"model_request_sent", "model_response_received", "model_call_failed",
                 "model_token_progress", "model_call_preempted"}
_RETIRED_KEYS = {
    "workers": ("worker_id","session_id","status","created_at","updated_at","started_at","completed_at","run_count"),
    "worker_events": ("worker_id","sequence","event_id","timestamp"),
    "worker_history_links": ("worker_id","session_id","history_sequence","worker_event_id"),
    "inference_requests": ("request_id","session_id","run_id","call_id","status","attempt_count",
                           "queued_at","started_at","completed_at","updated_at","cancellation_requested_at"),
    "preemptions": ("preemption_id","session_id","call_id","status",
                    "target_changed","created_at","updated_at"),
    "run_cancellations": ("session_id","run_id","status","requested_at","updated_at"),
}
_ATTEMPT_OBSERVATIONS = {
    "no_dispatch_recorded", "unresolved_original", "response_recorded",
    "preempted_original", "explicit_no_send_failure",
    "failure_requiring_conservative_reconciliation",
}


def _error(text):
    raise CompositeDeletionError(text)


def _stamp_time(value):
    if (not isinstance(value, str) or len(value) > 64
            or datetime.fromisoformat(value).utcoffset() is None):
        _error("execution review contains an invalid timestamp")


def _opaque(value, prefix):
    if not isinstance(value, str) or re.fullmatch(prefix + r"_[0-9a-f]{12,64}", value) is None:
        _error("execution review contains an unsupported opaque identity")


def _digest(row):
    return hashlib.sha256(stable_json_dumps(row).encode("utf-8")).hexdigest()


def _key(table, row):
    return tuple(row[k] for k in _TABLE_KEYS[table])


def _identity(table, key):
    # Prevent Python bool/int key equivalence, and keep bounded exact PKs.
    if table not in _TABLE_KEYS or type(key) is not tuple or len(key) != len(_TABLE_KEYS[table]):
        raise ValueError("invalid execution row identity")
    for name, value in zip(_TABLE_KEYS[table], key):
        if name in {"sequence", "history_sequence"}:
            if type(value) is not int or not 1 <= value <= _MAX_ROWS:
                raise ValueError("invalid execution row sequence")
        elif not isinstance(value, str) or not 1 <= len(value) <= 4096:
            raise ValueError("invalid execution row key")


@dataclass(frozen=True, slots=True)
class JournalReview:
    session_id: str
    event_count: int
    tail_sha256: str

    def __post_init__(self):
        validate_storage_identifier(self.session_id, label="session_id")
        if (type(self.event_count) is not int or not 1 <= self.event_count <= _MAX_EVENTS
                or not isinstance(self.tail_sha256, str) or _HASH.fullmatch(self.tail_sha256) is None):
            raise ValueError("invalid original journal commitment")


@dataclass(frozen=True, slots=True)
class ExecutionRowReview:
    """Transient exact original row review. Old row digests never authorize restore."""
    table: str
    key: tuple
    expected_sha256: str
    action: str

    def __post_init__(self):
        _identity(self.table, self.key)
        if (not isinstance(self.expected_sha256, str) or _HASH.fullmatch(self.expected_sha256) is None
                or self.action not in {"retain", "retire", "rebind"}):
            raise ValueError("invalid original execution row disposition")


@dataclass(frozen=True, slots=True)
class ExecutionProjectionFence:
    canonical: CanonicalDeletionFence
    projection_sha256: str

    def __post_init__(self):
        if (not isinstance(self.canonical, CanonicalDeletionFence)
                or not isinstance(self.projection_sha256, str)
                or _HASH.fullmatch(self.projection_sha256) is None):
            raise ValueError("invalid execution projection fence")

    def to_payload(self):
        return {"version": 1, "canonical": self.canonical.to_payload(),
                "projection_sha256": self.projection_sha256}

    @classmethod
    def from_payload(cls, payload):
        if (not isinstance(payload, dict) or set(payload) != {"version", "canonical", "projection_sha256"}
                or type(payload["version"]) is not int or payload["version"] != 1):
            raise ValueError("invalid execution projection fence")
        return cls(CanonicalDeletionFence.from_payload(payload["canonical"]), payload["projection_sha256"])


def _source_stamps(root, reviews, include_preemption=False):
    if root.resolve() != root or os.path.lexists(root / DELETION_CANDIDATE_MANIFEST):
        _error("execution source is indirect or already quarantined")
    result = {root: _file_stamp(root, directory=True)}
    reviewed = {r.session_id for r in reviews}
    # Account for every active canonical journal in this root, including
    # ordinary conversations with no worker or inference rows. Archived
    # shards and other independent stores still need separate review.
    with os.scandir(root) as children:
        for i, child in enumerate(children, 1):
            if i > _MAX_ROOT_ENTRIES:
                _error("execution original root inventory exceeds supported bound")
            if child.is_symlink():
                _error("execution original root contains an indirect entry")
            if child.is_dir(follow_symlinks=False):
                path = Path(child.path)
                if (os.path.lexists(path/"complete_history.jsonl")
                        or os.path.lexists(path/ACTIVE_RUN_FILE_NAME)) and child.name not in reviewed:
                    _error("execution original contains an unreviewed active journal")
    databases = (*_DATABASES, _PREEMPTION_DATABASE) if include_preemption else _DATABASES
    for name, _, _ in databases:
        result[root/name] = _snapshot_stamp(root/name)
    total = 0
    for review in reviews:
        session = root/review.session_id
        if os.path.lexists(session/ACTIVE_RUN_FILE_NAME):
            _error("execution source contains an active run")
        result[session] = _file_stamp(session, directory=True)
        path = session/"complete_history.jsonl"
        stamp = _file_stamp(path, directory=False, max_bytes=_MAX_BYTES)
        total += stamp[3]
        if total > _MAX_BYTES:
            _error("execution original journals exceed total byte bound")
        result[path] = stamp
    return result


def _rows(root, dispositions, include_preemption=False):
    if len(dispositions) > _MAX_ROWS:
        _error("execution row review exceeds the supported bound")
    wanted = {}
    for review in dispositions:
        if not isinstance(review, ExecutionRowReview) or (review.table, review.key) in wanted:
            _error("invalid or duplicate execution row review")
        wanted[review.table, review.key] = review
    tables = {}
    actions = {}
    count = size = 0
    databases = (*_DATABASES, _PREEMPTION_DATABASE) if include_preemption else _DATABASES
    for name, migrations, names in databases:
        with _snapshot(root/name, migrations) as db:
            if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
                _error("execution source contains broken foreign keys")
            for table in names:
                table_rows = []
                for item in db.execute("SELECT * FROM " + table + " ORDER BY " + ",".join(_TABLE_KEYS[table])):
                    row = dict(item)
                    count += 1
                    # The exact supported schema may still hold malformed
                    # SQLite values. No BLOB or nonfinite numbers are admitted.
                    if any(type(v) not in (str, int, float, type(None))
                           or type(v) is float and not math.isfinite(v) for v in row.values()):
                        _error("execution row contains an unsupported scalar")
                    raw = stable_json_dumps(row).encode("utf-8")
                    size += len(raw)
                    if count > _MAX_ROWS or len(raw) > _MAX_ROW_BYTES or size > _MAX_BYTES:
                        _error("execution row inventory exceeds supported bound")
                    key = _key(table, row)
                    _identity(table, key)
                    review = wanted.pop((table,key), None)
                    if review is None or hashlib.sha256(raw).hexdigest() != review.expected_sha256:
                        _error("execution row review is missing or stale")
                    table_rows.append(row)
                    actions[table,key] = review.action
                tables[table] = table_rows
    if wanted:
        _error("execution row review includes an absent original")
    return tables, actions


def _worker_relationships(tables, journals):
    workers = {r["worker_id"]: r for r in tables["workers"]}
    events = {key: [] for key in workers}
    for wid,row in workers.items():
        _opaque(wid,"worker")
        if (row["session_id"] not in journals or row["status"] not in WORKER_TERMINAL_STATES
                or row["archived_at"] is not None or not isinstance(row["objective"],str)
                or not row["objective"].strip() or type(row["run_count"]) is not int
                or not 0 <= row["run_count"] <= _MAX_ROWS):
            _error("execution worker is active, archived, malformed or outside the reviewed sessions")
        for field in ("created_at","updated_at","completed_at"):
            _stamp_time(row[field])
        if row["started_at"] is not None:
            _stamp_time(row["started_at"])
        modes = _strict_receipt_json(row["presentation_modes_json"])
        if (row["completion_mode"] not in WORKER_COMPLETION_MODES
                or not isinstance(modes,list) or any(m not in WORKER_PRESENTATION_MODES for m in modes)
                or modes!=sorted(set(modes))
                or type(row["inference_weight"]) not in (int,float) or row["inference_weight"]<=0
                or not isinstance(row["model_key"],str) or not row["model_key"].strip()
                or any(row[k] is not None and not isinstance(row[k],str) for k in ("result","error"))):
            _error("worker record contains unsupported content or routing metadata")
    for row in tables["worker_events"]:
        _opaque(row["event_id"],"worker_event")
        _stamp_time(row["timestamp"])
        payload = _strict_receipt_json(row["payload_json"])
        if row["worker_id"] not in workers or not isinstance(payload,dict):
            _error("worker event is malformed or has no reviewed worker")
        events[row["worker_id"]].append((row,payload))
    for wid,record in workers.items():
        batch=events[wid]
        if not batch or [r["sequence"] for r,_ in batch] != list(range(1,len(batch)+1)):
            _error("worker event sequence is incomplete")
        first,payload=batch[0]
        if (first["event_type"]!="worker_created" or payload.get("session_id")!=record["session_id"]
                or payload.get("objective")!=record["objective"] or payload.get("status")!="created"
                or payload.get("completion_mode")!=record["completion_mode"]
                or payload.get("presentation_modes")!=_strict_receipt_json(record["presentation_modes_json"])
                or payload.get("model_key")!=record["model_key"]):
            _error("worker creation evidence differs from its stored identity")
        weight=payload.get("inference_weight")
        if type(weight) not in (int,float) or weight<=0:
            _error("worker creation weight is invalid")
        status="created"
        count=0
        terminal_result=terminal_error=None
        for row,payload in batch[1:]:
            if row["event_type"]=="worker_inference_weight_changed":
                new_weight=payload.get("current")
                if (type(payload.get("previous")) not in (int,float)
                        or payload["previous"]!=weight
                        or type(new_weight) not in (int,float) or new_weight<=0):
                    _error("worker weight transition differs from its original evidence")
                weight=new_weight
            if "from_status" in payload or "to_status" in payload:
                nxt=payload.get("to_status")
                run_count=payload.get("run_count")
                if (payload.get("from_status")!=status or nxt not in _WORKER_STATES
                        or type(run_count) is not int or run_count not in (count,count+1)):
                    _error("worker lifecycle transitions are unverified")
                status,count=nxt,run_count
                terminal_result,terminal_error=payload.get("result"),payload.get("error")
        if (status!=record["status"] or count!=record["run_count"]
                or terminal_result!=record["result"] or terminal_error!=record["error"]
                or weight!=record["inference_weight"]):
            _error("worker terminal outcome differs from original lifecycle")
    cursors={r["worker_id"]:r for r in tables["worker_history_cursors"]}
    links={r["worker_event_id"]:r for r in tables["worker_history_links"]}
    actual={wid:set() for wid in workers}
    for wid,batch in events.items():
        sid=workers[wid]["session_id"]
        source=journals[sid]
        cursor=cursors.get(wid)
        through=0 if cursor is None else cursor["through_sequence"]
        if (type(through) is not int or not 0<=through<=len(source)
                or cursor is not None and cursor["session_id"]!=sid):
            _error("worker history cursor is unverified")
        for row,payload in batch:
            link=links.pop(row["event_id"],None)
            if row["event_type"]!="worker_history_event":
                if link is not None:
                    _error("non-reference worker event has a canonical link")
                continue
            if link is None:
                _error("worker history event lacks its exact link")
            seq=link["history_sequence"]
            if (link["worker_id"]!=wid or link["session_id"]!=sid
                    or type(seq) is not int or not 1<=seq<=through or seq in actual[wid]):
                _error("worker history reference identity is mixed or outside cursor")
            event=source[seq-1]
            expected={"session_id":sid,"history_sequence":seq,"history_event_id":event.id,
                      "history_event_hash":event.hash,"history_event_type":event.type}
            if (event.type not in WORKER_STREAM_EVENT_TYPES or payload!=expected
                    or type(payload.get("history_sequence")) is not int
                    or link["history_event_id"]!=event.id or link["history_event_hash"]!=event.hash
                    or row["timestamp"]!=event.timestamp):
                _error("worker history link differs from exact original canonical event")
            actual[wid].add(seq)
        if actual[wid]!={e.sequence for e in source[:through] if e.type in WORKER_STREAM_EVENT_TYPES}:
            _error("worker history cursor skips a stream-worthy source")
    if links or set(cursors)-set(workers):
        _error("orphan execution history reference")
    return workers


def _inference_relationships(tables, journals, workers):
    requests={r["request_id"]:r for r in tables["inference_requests"]}
    by_call={r["call_id"]:r for r in requests.values()}
    observed={rid:[] for rid in requests}
    dispatch={rid:[] for rid in requests}
    for rid,row in requests.items():
        _opaque(rid,"inference_request")
        _opaque(row["call_id"],"model_call")
        sid=row["session_id"]
        if (sid not in journals or row["status"] not in INFERENCE_TERMINAL_STATES
                or type(row["attempt_count"]) is not int or not 0<=row["attempt_count"]<=_MAX_EVENTS):
            _error("inference request is nonterminal or outside the reviewed sessions")
        if (not isinstance(row["source"],str) or not row["source"]
                or not isinstance(row["backend_key"],str) or not row["backend_key"]
                or not isinstance(row["call_kind"],str) or not row["call_kind"]
                or type(row["priority"]) is not int
                or type(row["fair_weight"]) not in (int,float) or row["fair_weight"]<=0
                or row["error"] is not None and not isinstance(row["error"],str)):
            _error("inference request contains invalid original metadata")
        if row["source"].startswith("worker:"):
            owner=workers.get(row["source"][len("worker:"):])
            if owner is None or owner["session_id"]!=sid:
                _error("inference source names a worker in another session")
        if row["run_id"]:
            if not isinstance(row["run_id"],str) or not row["run_id"].startswith(sid+":"):
                _error("inference run identity is outside its reviewed session")
            _opaque(row["run_id"][len(sid)+1:],"run")
        elif row["run_id"]!="":
            _error("inference run identity is malformed")
        for field in ("queued_at","updated_at","completed_at"):
            _stamp_time(row[field])
        for field in ("started_at","cancellation_requested_at"):
            if row[field] is not None:
                _stamp_time(row[field])
    for sid,events in journals.items():
        for event in events:
            payload=event.payload
            if event.type in _INFERENCE_EVENTS:
                row=requests.get(payload.get("request_id"))
                if (row is None or row["session_id"]!=sid or row["call_id"]!=payload.get("call_id")
                        or row["call_kind"]!=payload.get("kind")):
                    _error("canonical inference event lacks its exact reviewed request")
                observed[row["request_id"]].append(event)
            elif event.type in _MODEL_EVENTS:
                row=by_call.get(payload.get("call_id"))
                if row is None or row["session_id"]!=sid or row["call_kind"]!=payload.get("kind"):
                    _error("canonical model attempt lacks its exact reviewed inference request")
                dispatch[row["request_id"]].append(event)
    result={}
    for rid,row in requests.items():
        batch=observed[rid]
        queued=[e for e in batch if e.type=="inference_request_queued"]
        finished=[e for e in batch if e.type=="inference_request_finished"]
        starts=[e for e in batch if e.type=="inference_request_started"]
        if (len(queued)!=1 or len(finished)!=1 or batch[0]!=queued[0] or batch[-1]!=finished[0]
                or [e.payload.get("attempt") for e in starts]!=list(range(1,row["attempt_count"]+1))
                or any(type(e.payload.get("attempt")) is not int for e in starts)
                or type(finished[0].payload.get("attempt")) is not int
                or finished[0].payload["attempt"]!=row["attempt_count"]
                or finished[0].payload.get("status")!=row["status"]
                or any(queued[0].payload.get(k)!=row[k] for k in ("source","priority","backend_key"))
                or queued[0].payload.get("fair_weight",1.0)!=row["fair_weight"]
                or (finished[0].payload.get("error") or "")!=(row["error"] or "")
                or not isinstance(finished[0].payload.get("error"),str)
                or any(e.payload.get("source")!=row["source"] or e.payload.get("priority")!=row["priority"]
                       for e in starts)):
            _error("inference lifecycle differs from canonical queue and terminal evidence")
        # A recorded start is local admission, not proof of dispatch.
        # Native successful calls currently record completed inference before
        # model_response_received; older fixtures may record response first.
        # Both orders are valid only for the final completed attempt.
        start_sequences={e.payload["attempt"]:e.sequence for e in starts}
        finish_sequence=finished[0].sequence
        end_sequences={i:start_sequences.get(i+1,finish_sequence) for i in start_sequences}
        requeues={}
        for event in batch:
            if event.type!="inference_request_requeued":
                continue
            attempt=event.payload.get("attempt")
            if (type(attempt) is not int or attempt not in start_sequences
                    or attempt in requeues
                    or not start_sequences[attempt]<event.sequence<end_sequences[attempt]):
                _error("inference requeue is outside its started attempt")
            requeues[attempt]=event.sequence
            end_sequences[attempt]=event.sequence
        if row["status"]=="completed" and (
                not starts or row["attempt_count"] in requeues):
            _error("completed inference lacks a final running attempt")
        queued_intervals=[(queued[0].sequence,start_sequences.get(1,finish_sequence))]
        queued_intervals.extend((seq,start_sequences.get(i+1,finish_sequence))
                                for i,seq in requeues.items())
        attempts={}
        sent_sequences={}
        for event in dispatch[rid]:
            attempt=event.payload.get("attempt")
            if type(attempt) is not int or not 1<=attempt<=_MAX_EVENTS:
                _error("model attempt is outside its reviewed inference lifecycle")
            if (event.type=="model_call_preempted" and attempt not in sent_sequences
                    and any(a<event.sequence<b for a,b in queued_intervals)):
                # The controller can be canceled while waiting for capacity,
                # before its loop attempt obtains a native started attempt.
                # This is local interruption, not provider dispatch evidence.
                continue
            if attempt not in start_sequences:
                _error("model attempt lacks its exact started inference")
            if event.type=="model_request_sent":
                if (attempt in sent_sequences
                        or not start_sequences[attempt]<event.sequence<end_sequences[attempt]):
                    _error("duplicate or misordered original model dispatch")
                sent_sequences[attempt]=event.sequence
                attempts[attempt]=None
                continue
            if (attempt not in sent_sequences or not sent_sequences[attempt]<event.sequence
                    or attempts[attempt] is not None):
                _error("model observation lacks a unique open original dispatch")
            if event.type=="model_response_received":
                if (attempt!=row["attempt_count"] or row["status"]!="completed"
                        or attempt in requeues):
                    _error("model response contradicts its terminal inference outcome")
            elif event.sequence>=end_sequences[attempt]:
                _error("model observation follows its closed inference attempt")
            if event.type=="model_token_progress":
                continue
            if (event.type in {"model_call_failed","model_call_preempted"}
                    and attempt==row["attempt_count"] and row["status"]=="completed"):
                _error("final model failure or interruption contradicts completed inference")
            attempts[attempt]=event
        notes=[]
        for attempt in range(1,row["attempt_count"]+1):
            outcome=attempts.get(attempt)
            # These are observed journal states, NOT external-effect claims.
            # Missing records and explicit no-send are never replay authority.
            if attempt not in attempts:
                state="no_dispatch_recorded"
            elif outcome is None:
                state="unresolved_original"
            elif outcome.type=="model_response_received":
                state="response_recorded"
            elif outcome.type=="model_call_preempted":
                state="preempted_original"
            elif (outcome.payload.get("model_http_request_sent") is False
                  and not model_failure_requires_reconciliation(outcome.payload)
                  and outcome.payload.get("receipt_no_replay") is not True):
                state="explicit_no_send_failure"
            else:
                state="failure_requiring_conservative_reconciliation"
            notes.append({"attempt":attempt,"observation":state})
        result[rid]=notes
    return result


def _preemption_relationships(tables, journals):
    """Review the closed local coordinator; never infer provider quiescence.

    This version supports ordinary canceled turns and exact local
    communication-preemption observations. Other cancellation paths without
    matching canonical terminal evidence are deliberately unsupported.
    """
    if tables["active_calls"]:
        _error("execution preemption store contains an active model call")
    requests = {r["call_id"]: r for r in tables["inference_requests"]}
    if len(requests)!=len(tables["inference_requests"]):
        _error("execution preemption review has ambiguous model call identities")
    preemptions = {r["preemption_id"]: r for r in tables["preemptions"]}
    cancellations = {_key("run_cancellations", r): r for r in tables["run_cancellations"]}
    interrupted = {}
    resolutions = {}
    cancellation_calls = set()
    turns = {}
    for sid, events in journals.items():
        for event in events:
            payload = event.payload
            if event.type in {"turn_started", "turn_cancelled", "turn_finished"}:
                run = payload.get("run_id")
                if isinstance(run, str):
                    turns.setdefault((sid,run), []).append(event)
            if event.type not in {"model_call_preempted", "model_call_replayed",
                                  "model_call_replay_invalidated"}:
                continue
            identity = payload.get("preemption_id")
            call = payload.get("call_id")
            request = requests.get(call)
            if request is None or request["session_id"] != sid or request["call_kind"] != payload.get("kind"):
                _error("preemption event lacks its exact inference identity")
            request_hash=payload.get("request_sha256")
            if (not isinstance(identity, str) or not isinstance(request_hash,str)
                    or _HASH.fullmatch(request_hash) is None):
                _error("preemption event has no supported identity or request commitment")
            if identity.startswith("run_cancellation:"):
                run = identity[len("run_cancellation:"):]
                if (event.type != "model_call_preempted"
                        or payload.get("reason") != "run_cancellation_requested"
                        or (sid,run) not in cancellations or request["run_id"] != run
                        or request["status"] != "cancelled"
                        or (sid,run,call) in cancellation_calls):
                    _error("model interruption differs from reviewed run cancellation")
                cancellation_calls.add((sid,run,call))
                continue
            row = preemptions.get(identity)
            if row is None or row["session_id"] != sid or row["call_id"] != call:
                _error("canonical interruption lacks its exact coordinator row")
            if event.type == "model_call_preempted":
                if identity in interrupted:
                    _error("duplicate original preemption observation")
                interrupted[identity] = event
            else:
                prior = interrupted.get(identity)
                if (prior is None or identity in resolutions
                        or prior.payload.get("request_sha256") != payload.get("request_sha256")):
                    _error("preemption resolution lacks unique matching prior observation")
                if event.type=="model_call_replayed":
                    recorded=payload.get("request")
                    raw=payload.get("request_json")
                    if not isinstance(recorded,dict):
                        _error("recorded replay lacks its original request evidence")
                    if raw is not None and (
                            not isinstance(raw,str)
                            or _strict_receipt_json(raw)!=recorded
                            or hashlib.sha256(raw.encode("utf-8")).hexdigest()!=request_hash):
                        _error("recorded replay bytes differ from their commitment")
                resolutions[identity] = event
    observations = {}
    for identity,row in preemptions.items():
        _opaque(identity,"preemption")
        request = requests.get(row["call_id"])
        if (row["session_id"] not in journals or request is None
                or request["session_id"] != row["session_id"]
                or row["status"] not in {"completed","failed"}
                or type(row["target_changed"]) is not int or row["target_changed"] not in (0,1)
                or not isinstance(row["message"],str) or not row["message"]
                or not isinstance(row["source"],str) or not row["source"]
                or row["reply"] is not None and not isinstance(row["reply"],str)):
            _error("preemption row is nonterminal, malformed or outside exact reviewed inference")
        for field in ("created_at","updated_at"):
            _stamp_time(row[field])
        if datetime.fromisoformat(row["created_at"]) > datetime.fromisoformat(row["updated_at"]):
            _error("preemption row timestamps are reversed")
        prior = interrupted.get(identity)
        resolution = resolutions.get(identity)
        if row["status"]=="completed" and prior is None:
            _error("completed preemption lacks canonical interruption evidence")
        if resolution is not None:
            changed = resolution.type=="model_call_replay_invalidated"
            if row["status"]!="completed" or row["target_changed"]!=int(changed):
                _error("preemption resolution contradicts coordinator outcome")
            state="replay_invalidated" if changed else "replay_recorded"
        else:
            state="interruption_recorded" if prior is not None else "no_interruption_recorded"
        observations["preemptions",(identity,)]=state
    for key,row in cancellations.items():
        sid,run=key
        if (sid not in journals or not run.startswith(sid+":")
                or row["status"]!="completed" or not isinstance(row["reason"],str)
                or not row["reason"]):
            _error("run cancellation is nonterminal or outside the reviewed session")
        _opaque(run[len(sid)+1:],"run")
        for field in ("requested_at","updated_at"):
            _stamp_time(row[field])
        if datetime.fromisoformat(row["requested_at"]) > datetime.fromisoformat(row["updated_at"]):
            _error("run cancellation timestamps are reversed")
        history=turns.get(key, [])
        if ([e.type for e in history]!=["turn_started","turn_cancelled"]
                or not isinstance(history[-1].payload.get("reason"),str)
                or not (datetime.fromisoformat(history[0].timestamp)
                        <=datetime.fromisoformat(row["requested_at"])
                        <=datetime.fromisoformat(history[-1].timestamp)
                        <=datetime.fromisoformat(row["updated_at"]))):
            _error("run cancellation lacks exact original canceled turn evidence")
        observations["run_cancellations",key]="turn_cancellation_recorded"
    return observations


def _cross_check(value, sid, selected, lineage):
    # Sequence numbers are local to a session. Do not interpret an unrelated
    # row's own sequence as the selected session's sequence.
    applicable=dict(lineage)
    if sid!=selected:
        applicable["retired"]=set()
    _check_retained(value,**applicable)
    def walk(v):
        if isinstance(v,dict):
            if any(v.get(k)==selected for k in ("session_id","source_session_id","history_session_id")):
                _check_retained(v,**lineage)
                for k in ("history_sequence","source_history_sequence"):
                    if type(v.get(k)) is int and v[k] in lineage["retired"]:
                        _error("retained execution content references a deleted history sequence")
            for child in v.values():walk(child)
        elif isinstance(v,list):
            for child in v:walk(child)
    walk(value)


def _project(tables,actions,journals,selected,events,fence,workers,inference_notes,
             preemption_notes):
    original=journals[selected]
    retired=set(fence.gap_sequences)
    old_hashes={e.hash for e in original[min(retired)-1:]}
    erased_ids={original[i-1].id for i in retired}
    # Selected visible text and exact known content-bearing derivative
    # copies are checked in both raw and decoded retained rows.
    texts={e.payload["message"]["content"] for e in original if e.sequence in retired
           and e.type=="message_added" and isinstance(e.payload.get("message"),dict)
           and isinstance(e.payload["message"].get("content"),str) and e.payload["message"]["content"]}
    projected={}
    for table,rows in tables.items():
        out=[]
        for row in rows:
            action=actions[table,_key(table,row)]
            sid=(row.get("session_id") if table!="worker_events" else workers[row["worker_id"]]["session_id"])
            if table=="worker_history_cursors" or table=="inference_fair_state" or sid!=selected:
                if action!="retain":
                    _error("unrelated or shared mechanical row must be retained")
            if table in _PREEMPTION_CONTENT and sid==selected and action!="retire":
                _error("selected coordinator payload requires explicit retirement")
            is_ref=(table=="worker_history_links" or table=="worker_events" and row["event_type"]=="worker_history_event")
            if is_ref:
                payload=_strict_receipt_json(row["payload_json"]) if table=="worker_events" else row
                seq=payload["history_sequence"]
                expected="retain"
                if sid==selected:
                    if seq in retired:
                        expected="retire"
                    elif original[seq-1].hash!=events[seq-1].hash:
                        expected="rebind"
                if action!=expected:
                    _error("worker reference disposition does not match the reviewed canonical generation")
            elif action=="rebind":
                _error("only exact worker history references can be rebound")
            item=dict(row)
            if action=="retire":
                keep=_RETIRED_KEYS.get(table)
                if keep is None:
                    _error("unsupported execution retirement")
                if table=="workers":
                    text_fields=("objective","result","error")
                elif table=="worker_events":
                    text_fields=()
                    payload=_strict_receipt_json(row["payload_json"])
                    for k in ("objective","message","result","error","reason","text"):
                        if isinstance(payload.get(k),str) and payload[k]:
                            texts.add(payload[k])
                    old_hashes.add(hashlib.sha256(row["payload_json"].encode()).hexdigest())
                elif table=="inference_requests":
                    text_fields=("error",)
                elif table in _PREEMPTION_CONTENT:
                    # Routing labels are removed with the payload, but are
                    # not a private-text selector (e.g. "communication").
                    text_fields=tuple(k for k in _PREEMPTION_CONTENT[table] if k!="source")
                else:
                    text_fields=()
                for k in text_fields:
                    if isinstance(row[k],str) and row[k]:
                        texts.add(row[k])
                item={k:row[k] for k in keep}
                old_hashes.add(_digest(row))
            elif action=="rebind":
                event=events[seq-1]
                old_hashes.add(_digest(row))
                if table=="worker_history_links":
                    item.update(history_event_id=event.id,history_event_hash=event.hash)
                else:
                    old_hashes.add(hashlib.sha256(row["payload_json"].encode()).hexdigest())
                    payload.update(history_event_id=event.id,history_event_hash=event.hash,history_event_type=event.type)
                    item["payload_json"]=stable_json_dumps(payload)
            entry={"action":action,"row":item}
            if table=="worker_events" and action=="retire":
                payload=_strict_receipt_json(row["payload_json"])
                if row["event_type"]=="worker_created":
                    entry["observed_creation"]=True
                elif "from_status" in payload:
                    entry["status_transition"]={k:payload[k] for k in ("from_status","to_status","run_count")}
            if table=="inference_requests":
                entry["attempt_observations"]=inference_notes[row["request_id"]]
                entry["replay_forbidden"]=True
            if table in _PREEMPTION_CONTENT:
                entry["observation"]=preemption_notes[table,_key(table,row)]
                entry["replay_forbidden"]=True
            out.append((sid,entry))
        projected[table]=out
    old_hashes.update(hashlib.sha256(t.encode()).hexdigest() for t in texts)
    lineage={"retired":retired,"changed_hashes":old_hashes,"retired_ids":erased_ids,"selected_texts":tuple(sorted(texts))}
    for sid,source in journals.items():
        for event in (events if sid==selected else source):
            if sid==selected and event.sequence in retired:
                continue
            _cross_check(event.payload,sid,selected,lineage)
            _cross_check(event.metadata,sid,selected,lineage)
    for table,entries in projected.items():
        for sid,entry in entries:
            row=entry["row"]
            # The known mechanical gap/reference sequence itself is not a
            # private payload. Retired markers contain no old hash or text.
            if entry["action"]=="retire":
                _check_retained(row,**dict(lineage,retired=set()))
            else:
                _cross_check(row,sid,selected,lineage)
                if "payload_json" in row:
                    _cross_check(_strict_receipt_json(row["payload_json"]),sid,selected,lineage)
    return {table:[entry for _,entry in entries] for table,entries in projected.items()}, lineage


def _projection_bytes(projection):
    raw=(stable_json_dumps(projection)+"\n").encode()
    if len(raw)>_MAX_BYTES:
        _error("execution projection exceeds byte bound")
    return raw


def compile_reviewed_execution_projection(
    original_snapshot: Path, *, journals: Sequence[JournalReview], selected_session_id: str,
    deletion_id: str, event_dispositions: Sequence[EventDisposition],
    selected_message_sequences: Sequence[int], row_dispositions: Sequence[ExecutionRowReview],
    include_preemption: bool = False,
):
    """Review all six tables and explicitly named original active journals.

    Complete per-row and source reviews must be supplied by the caller.
    The optional v2 review includes all three model-preemption tables
    and requires explicit row dispositions. Omitting it retains the older
    six-table v1 contract, not evidence that preemption copies are absent.
    Other stores, archived journals, external effects, semantic copies and
    backups remain outside this artifact. Its output cannot execute.
    """
    if type(include_preemption) is not bool:
        raise TypeError("explicit preemption review flag must be boolean")
    root=Path(original_snapshot).expanduser().absolute()
    selected=validate_storage_identifier(selected_session_id,label="session_id")
    if (not 1<=len(journals)<=_MAX_SESSIONS or any(not isinstance(r,JournalReview) for r in journals)
            or len({r.session_id for r in journals})!=len(journals)
            or selected not in {r.session_id for r in journals}):
        _error("execution journal review is incomplete or duplicated")
    try:
        before=_source_stamps(root,journals,include_preemption)
        originals={}
        count=0
        for review in journals:
            source=_read_original_events(root/review.session_id/"complete_history.jsonl",review.session_id)
            count+=len(source)
            if (count>_MAX_EVENTS or len(source)!=review.event_count or source[-1].hash!=review.tail_sha256
                    or any(e.type=="history_entry_deleted" for e in source)):
                _error("execution original journal commitment is stale or unsupported")
            originals[review.session_id]=source
        events,canonical=compile_canonical_deletion_candidate(
            originals[selected],session_id=selected,deletion_id=deletion_id,
            dispositions=event_dispositions,selected_message_sequences=selected_message_sequences)
        tables,actions=_rows(root,row_dispositions,include_preemption)
        workers=_worker_relationships(tables,originals)
        notes=_inference_relationships(tables,originals,workers)
        preemption_notes=_preemption_relationships(tables,originals) if include_preemption else {}
        records,_=_project(tables,actions,originals,selected,events,canonical,workers,notes,preemption_notes)
        if before!=_source_stamps(root,journals,include_preemption):
            _error("execution original snapshot changed during verification")
        projection={"version":2 if include_preemption else 1,"kind":"offline_execution_derivative_projection",
                    "canonical":canonical.to_payload(),
                    "other_journals":[{"session_id":r.session_id,"event_count":r.event_count,
                                       "tail_sha256":r.tail_sha256} for r in sorted(journals,key=lambda r:r.session_id)
                                      if r.session_id!=selected],
                    "records":records}
        expected=ExecutionProjectionFence(canonical,hashlib.sha256(_projection_bytes(projection)).hexdigest())
        return events,projection,expected
    except (OSError,sqlite3.Error,ValueError,TypeError,KeyError,RecursionError,PrivacyRestoreError) as exc:
        raise CompositeDeletionError("execution original snapshot or review is unverified") from None


def _validate_projection_shape(projection, expected):
    if (not isinstance(projection,dict)
            or set(projection)!={"version","kind","canonical","other_journals","records"}
            or type(projection["version"]) is not int or projection["version"] not in (1,2)
            or projection["kind"]!="offline_execution_derivative_projection"
            or projection["canonical"]!=expected.canonical.to_payload()
            or not isinstance(projection["records"],dict)
            or set(projection["records"])!=(set(_TABLE_KEYS) if projection["version"]==2 else _BASE_TABLES)
            or not isinstance(projection["other_journals"],list)
            or len(projection["other_journals"])>=_MAX_SESSIONS):
        _error("unsupported execution projection shape")
    seen=set()
    for raw in projection["other_journals"]:
        review=JournalReview(**raw)
        if review.session_id in seen or review.session_id==expected.canonical.session_id:
            _error("mixed or duplicate retained journal identity")
        seen.add(review.session_id)
    projected_calls={}
    if projection["version"]==2:
        if projection["records"]["active_calls"]!=[]:
            _error("execution projection contains active model calls")
        for entry in projection["records"]["inference_requests"]:
            row=entry["row"]
            call=row["call_id"]
            _opaque(call,"model_call")
            if call in projected_calls or row["session_id"] not in seen|{expected.canonical.session_id}:
                _error("ambiguous projected inference identity")
            projected_calls[call]=row
    total=0
    for table,records in projection["records"].items():
        if not isinstance(records,list):
            _error("unsupported execution projection table")
        keys=set()
        for entry in records:
            total+=1
            if (total>_MAX_ROWS or not isinstance(entry,dict)
                    or entry.get("action") not in {"retain","retire","rebind"}
                    or not isinstance(entry.get("row"),dict)):
                _error("invalid execution projection entry")
            key=_key(table,entry["row"])
            _identity(table,key)
            if key in keys:
                _error("duplicate execution projection identity")
            keys.add(key)
            action=entry["action"]
            fields={"action","row"}
            row=entry["row"]
            if action=="retire":
                if table not in _RETIRED_KEYS or set(row)!=set(_RETIRED_KEYS[table]):
                    _error("retired execution projection contains unsupported payload fields")
                if table=="worker_events":
                    if "observed_creation" in entry:
                        fields.add("observed_creation")
                        if entry["observed_creation"] is not True:
                            _error("invalid retired worker creation observation")
                    elif "status_transition" in entry:
                        fields.add("status_transition")
                        transition=entry["status_transition"]
                        if (not isinstance(transition,dict)
                                or set(transition)!={"from_status","to_status","run_count"}
                                or transition["from_status"] not in _WORKER_STATES
                                or transition["to_status"] not in _WORKER_STATES
                                or type(transition["run_count"]) is not int
                                or not 0<=transition["run_count"]<=_MAX_ROWS):
                            _error("invalid retired worker lifecycle observation")
            elif action=="rebind" and (table not in {"worker_history_links","worker_events"}
                    or table=="worker_events" and row.get("event_type")!="worker_history_event"):
                _error("unsupported rebound execution row")
            if table=="inference_requests":
                fields|={"attempt_observations","replay_forbidden"}
                count=row.get("attempt_count")
                notes=entry.get("attempt_observations")
                if (entry.get("replay_forbidden") is not True
                        or row.get("status") not in INFERENCE_TERMINAL_STATES
                        or type(count) is not int or not 0<=count<=_MAX_EVENTS
                        or not isinstance(notes,list) or len(notes)!=count):
                    _error("execution projection lost inference no-replay boundary")
                for i,note in enumerate(notes,1):
                    if (not isinstance(note,dict) or set(note)!={"attempt","observation"}
                            or type(note["attempt"]) is not int or note["attempt"]!=i
                            or note["observation"] not in _ATTEMPT_OBSERVATIONS):
                        _error("invalid original attempt observation")
            if table in _PREEMPTION_CONTENT:
                fields|={"observation","replay_forbidden"}
                sid=row.get("session_id")
                selected=expected.canonical.session_id
                required="retire" if sid==selected else "retain"
                wanted=set(_RETIRED_KEYS[table])
                if action=="retain":
                    wanted.update(_PREEMPTION_CONTENT[table])
                if (sid not in seen|{selected} or action!=required or set(row)!=wanted
                        or entry.get("replay_forbidden") is not True
                        or entry.get("observation") not in _PREEMPTION_OBSERVATIONS):
                    _error("invalid coordinator projection or replay boundary")
                if table=="run_cancellations":
                    if (row["status"]!="completed" or entry["observation"]!="turn_cancellation_recorded"
                            or not isinstance(row["run_id"],str) or not row["run_id"].startswith(sid+":")):
                        _error("invalid canceled-run projection")
                    _opaque(row["run_id"][len(sid)+1:],"run")
                    for field in ("requested_at","updated_at"):
                        _stamp_time(row[field])
                    if datetime.fromisoformat(row["requested_at"])>datetime.fromisoformat(row["updated_at"]):
                        _error("reversed projected cancellation timestamps")
                    if action=="retain" and (not isinstance(row["reason"],str) or not row["reason"]):
                        _error("invalid retained cancellation reason")
                else:
                    _opaque(row["preemption_id"],"preemption")
                    _opaque(row["call_id"],"model_call")
                    observation=entry["observation"]
                    request=projected_calls.get(row["call_id"])
                    if request is None or request["session_id"]!=sid:
                        _error("projected preemption has no exact inference identity")
                    if (row["status"] not in {"completed","failed"}
                            or type(row["target_changed"]) is not int or row["target_changed"] not in (0,1)
                            or observation=="turn_cancellation_recorded"
                            or row["status"]=="completed" and observation=="no_interruption_recorded"
                            or observation in {"replay_recorded","replay_invalidated"} and
                               (row["status"]!="completed" or row["target_changed"]!=int(observation=="replay_invalidated"))):
                        _error("invalid preemption projection outcome")
                    for field in ("created_at","updated_at"):
                        _stamp_time(row[field])
                    if datetime.fromisoformat(row["created_at"])>datetime.fromisoformat(row["updated_at"]):
                        _error("reversed projected preemption timestamps")
                    if action=="retain" and (not isinstance(row["message"],str) or not row["message"]
                            or not isinstance(row["source"],str) or not row["source"]
                            or row["reply"] is not None and not isinstance(row["reply"],str)):
                        _error("invalid retained preemption payload")
            if set(entry)!=fields:
                _error("execution projection contains unsupported entry fields")


def stage_execution_projection(destination: Path, events: Sequence[HistoryEvent], projection: dict,
                               expected: ExecutionProjectionFence):
    """Write a new quarantined supplemental artifact, never an executable store."""
    if not isinstance(expected,ExecutionProjectionFence):
        raise TypeError("independently reviewed execution projection fence required")
    try:
        _validate_projection_shape(projection,expected)
        raw=_projection_bytes(projection)
    except (ValueError,TypeError,KeyError,RecursionError):
        raise CompositeDeletionError("execution projection shape could not be verified") from None
    if hashlib.sha256(raw).hexdigest()!=expected.projection_sha256:
        _error("execution projection differs from its trusted fence")
    root=Path(destination).absolute()
    if root.parent.resolve()!=root.parent:
        _error("execution projection parent is indirect")
    stage_canonical_deletion_candidate(root,events,expected.canonical)
    _write_new(root/PROJECTION_FILE,[raw])
    _sync_directory(root)
    require_execution_projection(root,expected)


def require_execution_projection(root: Path, expected: ExecutionProjectionFence):
    """Check exact staged bytes against an independently retained fence.

    This admits only this supplemental artifact, not general restoration.
    """
    _read_verified_execution_projection(root,expected)


def _projection_stamps(root, expected):
    sid=expected.canonical.session_id
    if root.resolve()!=root:
        _error("execution projection root is indirect")
    result={root:_file_stamp(root,directory=True),root/sid:_file_stamp(root/sid,directory=True)}
    _require_directory_entries(root,{DELETION_CANDIDATE_MANIFEST,sid,PROJECTION_FILE},"unsupported execution projection root entries")
    _require_directory_entries(root/sid,{"complete_history.jsonl"},"unsupported execution projection session entries")
    for p,n in ((root/DELETION_CANDIDATE_MANIFEST,512*1024),(root/sid/"complete_history.jsonl",_MAX_BYTES),(root/PROJECTION_FILE,_MAX_BYTES)):
        result[p]=_file_stamp(p,directory=False,max_bytes=n)
    return result


def _read_verified_execution_projection(root: Path, expected: ExecutionProjectionFence):
    if not isinstance(expected,ExecutionProjectionFence):
        raise TypeError("independently trusted execution projection fence required")
    root=Path(root).absolute()
    try:
        before=_projection_stamps(root,expected)
        require_canonical_deletion_candidate(root,expected.canonical)
        with (root/PROJECTION_FILE).open("rb") as stream:
            raw=stream.read(_MAX_BYTES+1)
        if hashlib.sha256(raw).hexdigest()!=expected.projection_sha256:
            _error("execution projection differs from its trusted fence")
        payload=json.loads(raw)
        _validate_projection_shape(payload,expected)
        if (raw!=_projection_bytes(payload) or before!=_projection_stamps(root,expected)):
            _error("execution projection is noncanonical or changed during review")
        return payload
    except (OSError,ValueError,TypeError,KeyError,RecursionError):
        raise CompositeDeletionError("execution projection could not be verified") from None
