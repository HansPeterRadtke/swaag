"""Read-only source-bound receipt review for the bounded deletion candidate.

A candidate's own manifest cannot establish completeness of its original
receipt inventory. This compiler checks a closed, separately quiesced
single-session snapshot against exact caller-reviewed original event and
receipt dispositions. It does not authorize or perform deletion. It is
restricted to first-generation candidates whose entire supported receipt
inventory is terminal and explicitly reviewed for retirement or retention.
"""
from __future__ import annotations

from dataclasses import dataclass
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
    _MAX_RECEIPTS, _event_row, _fts_row, _require_rows,
    _CONTROL_KEYS, _OPERATION_KEYS, _receipt_digest, _strict_receipt_json,
    RetainedReceiptCommitment, _validated_retained_row, _check_receipt_references,
)
from swaag.history_deletion_candidate import (
    EventDisposition, _MAX_BYTES, _MAX_EVENTS, _encoded, _verified_events,
    compile_canonical_deletion_candidate, _check_retained,
)
from swaag.history_deletion_embeddings import (
    EmbeddingSourceReview, require_reviewed_embedding_source, require_no_retired_vector_copy,
)
from swaag.history_deletion_projections import (
    ProjectionDisposition, scan_session_sources, require_reviewed_session_projections,
)
from swaag.history_privacy import RetiredOperation, PrivacyRestoreError
from swaag.history_deletion_archive import (
    ArchiveSourceReview, scan_archive_sources, require_reviewed_archive_source,
)
from swaag.session_lock import SESSION_CONTROL_LOCK_DIRECTORY
from swaag.types import HistoryEvent
from swaag.utils import stable_json_dumps, validate_storage_identifier

_HASH = re.compile(r"[0-9a-f]{64}")
_RECEIPT_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,159}")


@dataclass(frozen=True, slots=True)
class ReceiptDisposition:
    """Transient exact original-row review; never part of a retained fence.

    The digest binds all original fields, including content. It must not be
    kept as a post-deletion commitment to erased content. The explicit
    retain disposition is supported only by the mixed review entrypoint.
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
    return _receipt_digest(row)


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


def _source_stamps(root: Path, sid: str, archive_review: ArchiveSourceReview | None = None,
                   *, include_execution: bool = False):
    if (root.resolve()!=root or os.path.lexists(root/DELETION_CANDIDATE_MANIFEST)
            or os.path.lexists(root/sid/ACTIVE_RUN_FILE_NAME)):
        raise CompositeDeletionError("original snapshot is indirect, staged or not quiescent")
    # This first-generation compiler deliberately refuses other sessions,
    # unreviewed archive copies, and unknown root-level stores. Known per-session projections
    # are not the authority; the original remains untouched outside the new
    # candidate. Their full cross-store retirement is a separate operation.
    paths = {
        root: _file_stamp(root,directory=True),
        root/sid: _file_stamp(root/sid,directory=True),
        root/sid/"complete_history.jsonl": _file_stamp(root/sid/"complete_history.jsonl",
                                                      directory=False,max_bytes=_MAX_BYTES),
    }
    allowed={sid,"archives","history.sqlite3","orchestrator_operations.sqlite3",
             "derived_embeddings.sqlite3", SESSION_CONTROL_LOCK_DIRECTORY}
    if include_execution:
        # Exact closed execution-store schemas and row commitments are
        # reviewed by the integrated compiler, not by a generic allowlist.
        execution_names=("workers.sqlite3","inference_requests.sqlite3","model_preemption.sqlite3")
        allowed.update(execution_names)
        for name in execution_names:
            paths[root/name]=_file_stamp(root/name,directory=False,max_bytes=_MAX_DB_BYTES)
    with os.scandir(root) as entries:
        for entry in entries:
            if entry.name not in allowed:
                raise CompositeDeletionError("original root contains unsupported stores or sessions")
    for name in ("history.sqlite3","orchestrator_operations.sqlite3","derived_embeddings.sqlite3"):
        path=root/name
        if name=="derived_embeddings.sqlite3" and not os.path.lexists(path):
            continue
        paths[path]=_file_stamp(path,directory=False,max_bytes=_MAX_DB_BYTES)
    paths.update(scan_archive_sources(root,sid,archive_review))
    # The stable receipt/journal lock is mechanical empty metadata, not
    # history content. Review only the exact private empty lock belonging
    # to this one supported original; reject extra, unsafe or nonempty files.
    locks = root / SESSION_CONTROL_LOCK_DIRECTORY
    if os.path.lexists(locks):
        paths[locks] = _file_stamp(locks, directory=True)
        with os.scandir(locks) as entries:
            for entry in entries:
                if entry.name != sid:
                    raise CompositeDeletionError("original control lock inventory has another session")
                path = locks / entry.name
                paths[path] = _file_stamp(path, directory=False, max_bytes=0)
    # Account for the complete bounded session tree, even for the older
    # receipt-only entrypoints. They still do not prove projection contents.
    paths.update(scan_session_sources(root/sid))
    return paths


def _check_other_supported_stores(root,sid,stamps):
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
                   reviewed: Sequence[ReceiptDisposition], sid: str, original=None,
                   *, allow_retention=False):
    if (len(reviewed)>_MAX_RECEIPTS
            or any(not isinstance(item,ReceiptDisposition)
                   or (not allow_retention and not item.retire) for item in reviewed)):
        raise CompositeDeletionError("unsupported original receipt disposition")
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


def _control_records(rows, events, retired, sid, retained_ids=frozenset()):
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
                or not isinstance(_strict_receipt_json(row["authority_json"]),list)):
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
            if (not valid or (matches[0].sequence in retired) == (identity in retained_ids)):
                raise CompositeDeletionError("processed receipt disposition conflicts with original acceptance")
        elif matches:
            raise CompositeDeletionError("canceled receipt conflicts with original acceptance")
        if identity not in retained_ids:
            result.append(record)
    if by_id:
        raise CompositeDeletionError("original acceptance has no reviewed receipt")
    return tuple(result)


def _operation_records(rows, controls, sid, retained_ids=frozenset(), retained_controls=frozenset()):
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
            _strict_receipt_json(row["result_json"])
        linked_id="voiceop-"+hashlib.sha256(row["operation_id"].encode()).hexdigest()
        linked=controls_by_id.get(linked_id)
        if linked is not None and (
                linked["message"]!=row["message"]
                or (linked_id in retained_controls) != (row["operation_id"] in retained_ids)):
            raise CompositeDeletionError("operation and exact linked receipt differ in payload or disposition")
        if record.receipt.status=="completed" and (
                linked is None or linked["status"]!="processed" or row["result_json"] is None):
            raise CompositeDeletionError("completed operation lacks its original processed receipt/result")
        if row["operation_id"] not in retained_ids:
            result.append(record)
    return tuple(result)


def _retired_receipt_lineage(original, retired, selected, controls, operations,
                             kept_controls, kept_operations, retired_row_hashes):
    """Build transient, conservative evidence of known retired payload copies.

    Include the exact command messages of retired rows, not just the visible
    selected messages. Result/authority JSON is not assumed to be arbitrary
    semantic proof. Check exact raw payload digests and known textual result
    fields, rather than treating every unrelated metadata string as erased.
    """
    texts = {original[seq-1].payload["message"]["content"] for seq in selected}
    hashes = {event.hash for event in original[min(retired)-1:]}
    hashes.update(retired_row_hashes)
    retired_controls = set()
    retired_operations = set()
    for rows, keys, kept, identities, json_field in (
        (controls, _CONTROL_KEYS, kept_controls, retired_controls, "authority_json"),
        (operations, _OPERATION_KEYS, kept_operations, retired_operations, "result_json"),
    ):
        for row in rows:
            identity = row[keys[0]]
            if identity in kept:
                continue
            identities.add(identity)
            if row["message"]:
                texts.add(row["message"])
            raw = row[json_field]
            if raw is not None:
                # The default empty authority is not private payload; it is
                # also the required representation in retired control rows.
                if raw not in ("[]", "{}", "null"):
                    hashes.add(hashlib.sha256(raw.encode("utf-8")).hexdigest())
                decoded = _strict_receipt_json(raw)
                if keys == _OPERATION_KEYS and isinstance(decoded, dict):
                    for key in ("answer", "content", "message", "text"):
                        value = decoded.get(key)
                        if isinstance(value, str) and value:
                            texts.add(value)
    hashes.update(hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts)
    lineage = {"retired":retired, "changed_hashes":hashes,
               "retired_ids":{original[seq-1].id for seq in retired},
               "selected_texts":tuple(sorted(texts))}
    return lineage, retired_controls, retired_operations


def _check_reviewed_retention(value, lineage, retired_controls, retired_operations,
                              vector_signatures=frozenset()):
    _check_retained(value, **lineage)
    _check_receipt_references(value, retired_controls, retired_operations)
    require_no_retired_vector_copy(value, vector_signatures)


def _review_retained(rows, keys, wanted, lineage, retired_controls, retired_operations,
                     vector_signatures=frozenset()):
    """Check both raw and decoded receipt values before committing their digests."""
    retained=[]
    commitments=[]
    for row in rows:
        identity=row[keys[0]]
        if identity not in wanted:
            continue
        _validated_retained_row(row,keys,row["session_id"])
        _check_reviewed_retention(row, lineage, retired_controls, retired_operations,vector_signatures)
        field="authority_json" if keys==_CONTROL_KEYS else "result_json"
        if row[field] is not None:
            _check_reviewed_retention(_strict_receipt_json(row[field]), lineage,
                                      retired_controls, retired_operations,vector_signatures)
        retained.append(dict(row))
        commitments.append(RetainedReceiptCommitment(identity,original_receipt_digest(row)))
    return tuple(retained),tuple(commitments)


def compile_reviewed_composite_deletion(
    original_snapshot: Path, *, session_id: str, deletion_id: str,
    event_dispositions: Sequence[EventDisposition],
    selected_message_sequences: Sequence[int],
    control_dispositions: Sequence[ReceiptDisposition],
    operation_dispositions: Sequence[ReceiptDisposition],
) -> tuple[tuple[HistoryEvent,...],CompositeDeletionFence]:
    """Original v1 all-retired review API, unchanged in scope."""
    events,fence,_,_=_compile_reviewed(original_snapshot,session_id=session_id,
        deletion_id=deletion_id,event_dispositions=event_dispositions,
        selected_message_sequences=selected_message_sequences,
        control_dispositions=control_dispositions,operation_dispositions=operation_dispositions,
        allow_retention=False)
    return events,fence


def compile_reviewed_mixed_deletion(
    original_snapshot: Path, *, session_id: str, deletion_id: str,
    event_dispositions: Sequence[EventDisposition],
    selected_message_sequences: Sequence[int],
    control_dispositions: Sequence[ReceiptDisposition],
    operation_dispositions: Sequence[ReceiptDisposition],
) -> tuple[tuple[HistoryEvent,...],CompositeDeletionFence,tuple[dict,...],tuple[dict,...]]:
    """Return exact reviewed events/fence and transient unrelated receipt rows.

    The caller must protect the returned retained rows as ordinary private
    history. No retired payload/hash is returned as manifest content.
    """
    return _compile_reviewed(original_snapshot,session_id=session_id,
        deletion_id=deletion_id,event_dispositions=event_dispositions,
        selected_message_sequences=selected_message_sequences,
        control_dispositions=control_dispositions,operation_dispositions=operation_dispositions,
        allow_retention=True)


def compile_reviewed_projected_deletion(
    original_snapshot: Path, *, session_id: str, deletion_id: str,
    event_dispositions: Sequence[EventDisposition],
    selected_message_sequences: Sequence[int],
    control_dispositions: Sequence[ReceiptDisposition],
    operation_dispositions: Sequence[ReceiptDisposition],
    projection_dispositions: Sequence[ProjectionDisposition],
    embedding_review: EmbeddingSourceReview | None = None,
    archive_review: ArchiveSourceReview | None = None,
) -> tuple[tuple[HistoryEvent,...],CompositeDeletionFence,tuple[dict,...],tuple[dict,...]]:
    """Mixed review with explicit complete supported per-session file proof.

    A present original semantic index additionally requires an explicit
    file/row/cursor review. One in-root archived copy requires explicit
    exact catalog/shard/prefix review. Original review digests are transient, not
    post-deletion hashes.
    The isolated result keeps canonical surviving records and exact retained
    terminal rows, not executable projections or independent external data.
    """
    if projection_dispositions is None:
        raise TypeError("explicit original projection inventory required")
    return _compile_reviewed(original_snapshot,session_id=session_id,
        deletion_id=deletion_id,event_dispositions=event_dispositions,
        selected_message_sequences=selected_message_sequences,
        control_dispositions=control_dispositions,operation_dispositions=operation_dispositions,
        allow_retention=True,projection_dispositions=projection_dispositions,
        embedding_review=embedding_review,archive_review=archive_review)


def _compile_reviewed(
    original_snapshot: Path, *, session_id: str, deletion_id: str,
    event_dispositions: Sequence[EventDisposition],
    selected_message_sequences: Sequence[int],
    control_dispositions: Sequence[ReceiptDisposition],
    operation_dispositions: Sequence[ReceiptDisposition],
    allow_retention: bool,
    projection_dispositions: Sequence[ProjectionDisposition] | None = None,
    embedding_review: EmbeddingSourceReview | None = None,
    archive_review: ArchiveSourceReview | None = None,
    execution_row_dispositions=None,
):
    """Compile the supported bundle against its actual reviewed originals.

    All original canonical events and all original rows in both ledgers
    must match the independent exact review. Refuse mixed sessions,
    unreviewed or missing receipts, and changed source during inspection.
    This is not a concurrent/live snapshot acquisition, semantic closure
    proof, authorization, deletion or a production restore procedure.
    """
    sid=validate_storage_identifier(session_id,label="session_id")
    root=Path(original_snapshot).absolute()
    include_execution=execution_row_dispositions is not None
    if include_execution and projection_dispositions is None:
        raise TypeError("explicit original projection inventory required for integrated review")
    try:
        before=_source_stamps(root,sid,archive_review,include_execution=include_execution)
        original=_read_original_events(root/sid/"complete_history.jsonl",sid)
        candidate,canonical=compile_canonical_deletion_candidate(
            original,session_id=sid,deletion_id=deletion_id,
            dispositions=event_dispositions,
            selected_message_sequences=selected_message_sequences)
        archive_hashes=require_reviewed_archive_source(root,sid,before,original,archive_review)
        _check_other_supported_stores(root,sid,before)
        controls=_reviewed_rows(root,"history.sqlite3","control_messages",_CONTROL_KEYS,
                                control_dispositions,sid,original,allow_retention=allow_retention)
        operations=_reviewed_rows(root,"orchestrator_operations.sqlite3","operations",_OPERATION_KEYS,
                                  operation_dispositions,sid,allow_retention=allow_retention)
        kept_controls={item.receipt_id for item in control_dispositions if not item.retire}
        kept_operations={item.receipt_id for item in operation_dispositions if not item.retire}
        retired=set(canonical.gap_sequences)
        reviewed_controls=_control_records(controls,original,retired,sid,kept_controls)
        _check_legacy_projections(root,sid,controls,before)
        projection_hashes=set()
        if projection_dispositions is not None:
            projection_hashes=require_reviewed_session_projections(
                root/sid,before,original,projection_dispositions,controls)
        reviewed_operations=_operation_records(operations,controls,sid,kept_operations,kept_controls)
        retired_hashes={item.expected_row_sha256 for item in
                        (*control_dispositions,*operation_dispositions) if item.retire}
        retired_hashes.update(projection_hashes)
        retired_hashes.update(archive_hashes)
        embedding_lineage=None
        if projection_dispositions is not None:
            embedding_lineage=require_reviewed_embedding_source(
                root/"derived_embeddings.sqlite3",before,original,retired,embedding_review)
            retired_hashes.update(embedding_lineage.hashes)
        lineage,retired_controls,retired_operations=_retired_receipt_lineage(
            original,retired,selected_message_sequences,controls,operations,
            kept_controls,kept_operations,retired_hashes)
        vector_signatures=frozenset()
        if embedding_lineage is not None:
            lineage["selected_texts"]=tuple(sorted(set(lineage["selected_texts"])|set(embedding_lineage.texts)))
            vector_signatures=embedding_lineage.vector_signatures
        execution_result=None
        if include_execution:
            # Local import avoids a dependency cycle: the execution reviewer
            # shares the exact canonical journal reader in this module.
            from swaag.history_deletion_execution import (
                _rows, _worker_relationships, _inference_relationships,
                _preemption_relationships, _project, _projection_bytes,
                ExecutionProjectionFence,
            )
            originals={sid:original}
            tables,actions=_rows(root,execution_row_dispositions,True)
            workers=_worker_relationships(tables,originals)
            notes=_inference_relationships(tables,originals,workers)
            preemption=_preemption_relationships(tables,originals)
            records,execution_lineage=_project(tables,actions,originals,sid,candidate,
                                                canonical,workers,notes,preemption)
            # Known retired payloads and references from both reviewers must
            # be checked across the complete retained output, not merely
            # within the individual derivative classes.
            for field in ("changed_hashes","retired_ids"):
                lineage[field].update(execution_lineage[field])
            lineage["selected_texts"]=tuple(sorted(
                set(lineage["selected_texts"])|set(execution_lineage["selected_texts"])))
            for entries in records.values():
                for entry in entries:
                    row=entry["row"]
                    applicable=lineage if entry["action"]!="retire" else dict(lineage,retired=set())
                    _check_reviewed_retention(row,applicable,retired_controls,
                                              retired_operations,vector_signatures)
                    if "payload_json" in row:
                        _check_reviewed_retention(_strict_receipt_json(row["payload_json"]),
                                                  applicable,retired_controls,
                                                  retired_operations,vector_signatures)
            projection={"version":2,"kind":"offline_execution_derivative_projection",
                        "canonical":canonical.to_payload(),"other_journals":[],"records":records}
            execution_result=(projection,ExecutionProjectionFence(
                canonical,hashlib.sha256(_projection_bytes(projection)).hexdigest()))
        # Exact receipt-row lineage applies to surviving canonical records
        # as well as retained ledgers. Rebuilt event hashes are not the
        # original identities and gap markers have no original payload.
        for event in candidate:
            if event.sequence not in retired:
                _check_reviewed_retention(event.payload,lineage,retired_controls,retired_operations,vector_signatures)
                _check_reviewed_retention(event.metadata,lineage,retired_controls,retired_operations,vector_signatures)
        retained_controls,control_commitments=_review_retained(
            controls,_CONTROL_KEYS,kept_controls,lineage,retired_controls,retired_operations,vector_signatures)
        retained_operations,operation_commitments=_review_retained(
            operations,_OPERATION_KEYS,kept_operations,lineage,retired_controls,retired_operations,vector_signatures)
        if before!=_source_stamps(root,sid,archive_review,include_execution=include_execution):
            raise CompositeDeletionError("original snapshot changed during receipt review")
        fence=CompositeDeletionFence(canonical,reviewed_controls,reviewed_operations,
                                     control_commitments,operation_commitments)
        result=(candidate,fence,retained_controls,retained_operations)
        return (*result,*execution_result) if include_execution else result
    except (OSError,sqlite3.Error,ValueError,TypeError,KeyError,RecursionError,ControlRetirementIncomplete,
            PrivacyRestoreError):
        raise CompositeDeletionError("original snapshot or receipt review is unverified") from None
