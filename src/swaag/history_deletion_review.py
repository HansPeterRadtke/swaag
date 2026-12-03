"""Read-only source-bound receipt review for the bounded deletion candidate.

A candidate's own manifest cannot establish completeness of its original
receipt inventory. This compiler checks a closed, separately quiesced
single-session snapshot against exact caller-reviewed original event and
receipt dispositions. It does not authorize or perform deletion. It is
restricted to first-generation candidates whose entire supported receipt
inventory is terminal and explicitly reviewed for retirement.
"""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Sequence

from swaag.control_retirement import (
    RetiredControl, CONTROL_PROJECTION_DIRS, inspect_projection,
    ControlRetirementIncomplete, _MAX_PROJECTION_BYTES,
)
from swaag.events import DELETION_CANDIDATE_MANIFEST
from swaag.history import _CONTROL_ACCEPTANCE_EVENT_TYPES, ACTIVE_RUN_FILE_NAME
from swaag.history_deletion_admission import (
    CompositeDeletionFence, CompositeDeletionError, RetiredControlRecord,
    RetiredOperationRecord, _file_stamp, _checked_snapshot, _MAX_DB_BYTES,
    _MAX_RECEIPTS, _event_row, _fts_row, _require_rows, _schema,
)
from swaag.history_deletion_candidate import (
    EventDisposition, _MAX_BYTES, _MAX_EVENTS, _encoded, _verified_events,
    compile_canonical_deletion_candidate,
)
from swaag.history_privacy import RetiredOperation
from swaag.history_archive import _ARCHIVE_CATALOG_MIGRATIONS
from swaag.sqlite_schema import apply_sqlite_migrations
from swaag.types import HistoryEvent
from swaag.utils import stable_json_dumps, validate_storage_identifier

_HASH = re.compile(r"[0-9a-f]{64}")
_RECEIPT_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,159}")
_CONTROL_KEYS = (
    "control_id","session_id","message","source","created_at","priority",
    "status","processed_at","authority_json","payload_retired",
)
_OPERATION_KEYS = (
    "operation_id","content_sha256","message","status","session_id",
    "result_json","cancel_requested","created","updated","payload_retired",
)


@dataclass(frozen=True, slots=True)
class ReceiptDisposition:
    """Transient exact original-row review; never part of a retained fence.

    The digest binds all original fields, including content. It must not be
    kept as a post-deletion commitment to erased content. Only the explicit
    retirement disposition is supported by this restricted compiler.
    """
    receipt_id: str
    expected_row_sha256: str
    retire: bool

    def __post_init__(self):
        if (not isinstance(self.receipt_id,str) or _RECEIPT_ID.fullmatch(self.receipt_id) is None
                or not isinstance(self.expected_row_sha256,str)
                or _HASH.fullmatch(self.expected_row_sha256) is None
                or type(self.retire) is not bool):
            raise ValueError("invalid original receipt disposition")


def original_receipt_digest(row: dict) -> str:
    """Bind the exact reviewed row, not a decoded subset of its payload."""
    return hashlib.sha256(stable_json_dumps(row).encode("utf-8")).hexdigest()


def _read_original_events(path: Path, session_id: str):
    events = []
    total = 0
    with path.open("rb") as stream:
        while line := stream.readline(_MAX_BYTES - total + 1):
            total += len(line)
            if total > _MAX_BYTES or len(events) >= _MAX_EVENTS:
                raise CompositeDeletionError("original event snapshot exceeds the supported bound")
            event = HistoryEvent(**json.loads(line))
            if line != _encoded(event):
                raise CompositeDeletionError("original event snapshot has noncanonical encoding")
            events.append(event)
    _verified_events(events,session_id)
    return tuple(events)


def _source_stamps(root: Path, sid: str):
    if (root.resolve()!=root or os.path.lexists(root/DELETION_CANDIDATE_MANIFEST)
            or os.path.lexists(root/sid/ACTIVE_RUN_FILE_NAME)):
        raise CompositeDeletionError("original snapshot is indirect, staged or not quiescent")
    # This first-generation compiler deliberately refuses other sessions,
    # archives, and unknown root-level stores. Known per-session projections
    # are not the authority; the original remains untouched outside the new
    # candidate. Their full cross-store retirement is a separate operation.
    paths = {
        root: _file_stamp(root,directory=True),
        root/sid: _file_stamp(root/sid,directory=True),
        root/sid/"complete_history.jsonl": _file_stamp(root/sid/"complete_history.jsonl",
                                                      directory=False,max_bytes=_MAX_BYTES),
    }
    allowed={sid,"archives","history.sqlite3","orchestrator_operations.sqlite3",
             "derived_embeddings.sqlite3"}
    with os.scandir(root) as entries:
        for entry in entries:
            if entry.name not in allowed:
                raise CompositeDeletionError("original root contains unsupported stores or sessions")
    for name in ("history.sqlite3","orchestrator_operations.sqlite3","derived_embeddings.sqlite3"):
        path=root/name
        if name=="derived_embeddings.sqlite3" and not os.path.lexists(path):
            continue
        paths[path]=_file_stamp(path,directory=False,max_bytes=_MAX_DB_BYTES)
    archive=root/"archives"
    if os.path.lexists(archive):
        paths[archive]=_file_stamp(archive,directory=True)
        with os.scandir(archive) as entries:
            for entry in entries:
                if entry.name!="catalog.sqlite3":
                    raise CompositeDeletionError("archived source is outside the supported review scope")
        catalog=archive/"catalog.sqlite3"
        if os.path.lexists(catalog):
            paths[catalog]=_file_stamp(catalog,directory=False,max_bytes=_MAX_DB_BYTES)
    # Legacy inbox/processed files may carry a receipt absent from the SQL
    # ledger. Capture the exact bounded inventory for the subsequent review.
    for name in CONTROL_PROJECTION_DIRS:
        directory=root/sid/name
        if not os.path.lexists(directory):
            continue
        paths[directory]=_file_stamp(directory,directory=True)
        with os.scandir(directory) as entries:
            for count,entry in enumerate(entries,1):
                if count>_MAX_RECEIPTS or not entry.name.endswith(".json"):
                    raise CompositeDeletionError("unsupported legacy control projection inventory")
                path=directory/entry.name
                paths[path]=_file_stamp(path,directory=False,max_bytes=_MAX_PROJECTION_BYTES)
    return paths


def _check_other_supported_stores(root,sid,stamps):
    catalog=root/"archives"/"catalog.sqlite3"
    if catalog in stamps:
        with closing(sqlite3.connect(catalog.as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            with closing(sqlite3.connect(":memory:")) as clean:
                apply_sqlite_migrations(clean,store_name="archive catalog",
                                        migrations=_ARCHIVE_CATALOG_MIGRATIONS)
                _require_rows(db,"SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY type,name",
                              _schema(clean),"original archive schema")
            if db.execute("PRAGMA user_version").fetchone()[0]!=len(_ARCHIVE_CATALOG_MIGRATIONS):
                raise CompositeDeletionError("unsupported original archive catalog")
            if (db.execute("PRAGMA page_count").fetchone()[0]
                    * db.execute("PRAGMA page_size").fetchone()[0]!=catalog.stat().st_size
                    or list(db.execute("PRAGMA integrity_check"))!=[("ok",)]):
                raise CompositeDeletionError("original archive catalog integrity failed")
            _require_rows(db,"SELECT * FROM archived_sessions",(),"original archive inventory")
    embedding=root/"derived_embeddings.sqlite3"
    if embedding in stamps:
        with _checked_snapshot(embedding) as db:
            for table in ("embeddings","indexed_sessions"):
                if db.execute("SELECT 1 FROM "+table+" WHERE session_id<>? LIMIT 1",(sid,)).fetchone():
                    raise CompositeDeletionError("original embedding store contains another session")
            _require_rows(db,"SELECT * FROM excluded_history_sequences",(),"original generation exclusions")


def _check_legacy_projections(root,sid,controls,stamps):
    by_id={row["control_id"]:row for row in controls}
    for path in stamps:
        if path.parent.name not in CONTROL_PROJECTION_DIRS or path.suffix!=".json":
            continue
        row=by_id.get(path.stem)
        if row is None:
            raise CompositeDeletionError("legacy control copy has no reviewed original receipt")
        receipt=RetiredControl(sid,row["control_id"],row["status"])
        inspect_projection(path,receipt,row)


def _reviewed_rows(root: Path, name: str, table: str, keys: tuple[str,...],
                   reviewed: Sequence[ReceiptDisposition], sid: str, original=None):
    if (len(reviewed)>_MAX_RECEIPTS
            or any(not isinstance(item,ReceiptDisposition) or not item.retire for item in reviewed)):
        raise CompositeDeletionError("only explicitly retired terminal receipts are supported")
    by_id={item.receipt_id:item for item in reviewed}
    if len(by_id)!=len(reviewed):
        raise CompositeDeletionError("duplicate original receipt review")
    rows=[]
    total_bytes=0
    # No migration, no sidecar or live writer, and no content-bearing output.
    with _checked_snapshot(root/name) as db:
        if original is not None:
            _require_rows(db,"SELECT * FROM events ORDER BY session_id,sequence",
                          map(_event_row,original),"original event index")
            _require_rows(db,"SELECT session_id,sequence,event_type,content FROM events_fts ORDER BY session_id,sequence",
                          map(_fts_row,original),"original lexical index")
            _require_rows(db,"SELECT * FROM indexed_sessions ORDER BY session_id",
                          [(sid,len(original))],"original history cursor")
        cursor=db.execute("SELECT "+",".join(keys)+" FROM "+table+" ORDER BY "+keys[0])
        for raw in cursor:
            if len(rows)>=_MAX_RECEIPTS:
                raise CompositeDeletionError("original receipt inventory exceeds the supported bound")
            row=dict(zip(keys,raw))
            encoded=stable_json_dumps(row).encode("utf-8")
            total_bytes+=len(encoded)
            if total_bytes>_MAX_BYTES or len(encoded)>_MAX_PROJECTION_BYTES:
                raise CompositeDeletionError("original receipt payload exceeds the review bound")
            identity=row[keys[0]]
            reviewed_row=by_id.pop(identity,None)
            if (reviewed_row is None or row["session_id"]!=sid
                    or row["payload_retired"]!=0 or type(row["payload_retired"]) is not int
                    or reviewed_row.expected_row_sha256!=hashlib.sha256(encoded).hexdigest()):
                raise CompositeDeletionError("original receipt review is incomplete, stale or mixed")
            rows.append(row)
    if by_id:
        raise CompositeDeletionError("reviewed original receipt is absent")
    return rows


def _control_records(rows, events, retired, sid):
    by_id={}
    for event in events:
        if event.event_type not in _CONTROL_ACCEPTANCE_EVENT_TYPES:
            continue
        identity=event.payload.get("control_id")
        if isinstance(identity,str) and identity:
            by_id.setdefault(identity,[]).append(event)
    result=[]
    for row in rows:
        identity=row["control_id"]
        if (not isinstance(row["message"],str) or not isinstance(row["source"],str)
                or not isinstance(row["authority_json"],str)
                or not isinstance(json.loads(row["authority_json"]),list)):
            raise CompositeDeletionError("original control payload structure is unverified")
        receipt=RetiredControl(sid,identity,row["status"])
        record=RetiredControlRecord(receipt,row["created_at"],row["processed_at"],row["priority"])
        matches=by_id.pop(identity,[])
        if receipt.status=="processed":
            if row["source"]=="question_revision":
                valid=(len(matches)==1 and matches[0].event_type in {
                    "agent_question_revised","agent_question_revision_rejected"})
            else:
                valid=(len(matches)==1 and matches[0].event_type=="control_message_processed"
                       and matches[0].payload.get("session_id")==sid
                       and matches[0].payload.get("message")==row["message"])
            if not valid or matches[0].sequence not in retired:
                raise CompositeDeletionError("processed receipt lacks exact retired original acceptance")
        elif matches:
            raise CompositeDeletionError("canceled receipt conflicts with original acceptance")
        result.append(record)
    if by_id:
        raise CompositeDeletionError("original acceptance has no reviewed receipt")
    return tuple(result)


def _operation_records(rows, controls, sid):
    result=[]
    controls_by_id={row["control_id"]:row for row in controls}
    for row in rows:
        if type(row["cancel_requested"]) is not int or row["cancel_requested"] not in (0,1):
            raise CompositeDeletionError("invalid original operation cancellation state")
        record=RetiredOperationRecord(
            RetiredOperation(row["operation_id"],sid,row["status"],bool(row["cancel_requested"])),
            row["created"],row["updated"])
        # An empty digest is the legacy pre-claim canceled receipt, which
        # cannot establish a bound completed request in this narrow format.
        if (not isinstance(row["message"],str) or not isinstance(row["content_sha256"],str)
                or row["content_sha256"]!=hashlib.sha256(row["message"].encode()).hexdigest()):
            raise CompositeDeletionError("original operation content identity is unverified")
        if row["result_json"] is not None:
            json.loads(row["result_json"])
        linked_id="voiceop-"+hashlib.sha256(row["operation_id"].encode()).hexdigest()
        linked=controls_by_id.get(linked_id)
        if linked is not None and linked["message"]!=row["message"]:
            raise CompositeDeletionError("operation and exact linked receipt differ")
        if record.receipt.status=="completed" and (
                linked is None or linked["status"]!="processed" or row["result_json"] is None):
            raise CompositeDeletionError("completed operation lacks its original processed receipt/result")
        result.append(record)
    return tuple(result)


def compile_reviewed_composite_deletion(
    original_snapshot: Path, *, session_id: str, deletion_id: str,
    event_dispositions: Sequence[EventDisposition],
    selected_message_sequences: Sequence[int],
    control_dispositions: Sequence[ReceiptDisposition],
    operation_dispositions: Sequence[ReceiptDisposition],
) -> tuple[tuple[HistoryEvent,...],CompositeDeletionFence]:
    """Compile the supported bundle against its actual reviewed originals.

    All original canonical events and all original rows in both ledgers
    must match the independent exact review. Refuse mixed sessions,
    unretired or missing receipts, and changed source during inspection.
    This is not a concurrent/live snapshot acquisition, semantic closure
    proof, authorization, deletion or a production restore procedure.
    """
    sid=validate_storage_identifier(session_id,label="session_id")
    root=Path(original_snapshot).absolute()
    try:
        before=_source_stamps(root,sid)
        original=_read_original_events(root/sid/"complete_history.jsonl",sid)
        candidate,canonical=compile_canonical_deletion_candidate(
            original,session_id=sid,deletion_id=deletion_id,
            dispositions=event_dispositions,
            selected_message_sequences=selected_message_sequences)
        _check_other_supported_stores(root,sid,before)
        controls=_reviewed_rows(root,"history.sqlite3","control_messages",_CONTROL_KEYS,
                                control_dispositions,sid,original)
        operations=_reviewed_rows(root,"orchestrator_operations.sqlite3","operations",_OPERATION_KEYS,
                                  operation_dispositions,sid)
        reviewed_controls=_control_records(controls,original,set(canonical.gap_sequences),sid)
        _check_legacy_projections(root,sid,controls,before)
        reviewed_operations=_operation_records(operations,controls,sid)
        if before!=_source_stamps(root,sid):
            raise CompositeDeletionError("original snapshot changed during receipt review")
        return candidate,CompositeDeletionFence(canonical,reviewed_controls,reviewed_operations)
    except (OSError,sqlite3.Error,ValueError,TypeError,KeyError,RecursionError,ControlRetirementIncomplete):
        raise CompositeDeletionError("original snapshot or receipt review is unverified") from None
