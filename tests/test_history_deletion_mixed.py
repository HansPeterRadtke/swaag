"""Preserve reviewed unrelated terminal receipts, never activate a staged root."""
from contextlib import closing
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sqlite3

import pytest

from swaag.embedding_index import DerivedEmbeddingIndex
from swaag.history import HistoryStore, HistoryDeletionGapError
from swaag.history_deletion_admission import (
    CompositeDeletionFence, CompositeDeletionError, RetainedReceiptCommitment,
    stage_composite_deletion_candidate, require_composite_deletion_candidate,
)
from swaag.history_deletion_candidate import EventDisposition, DeletionCandidateError
from swaag.history_deletion_review import (
    ReceiptDisposition, original_receipt_digest, compile_reviewed_mixed_deletion,
    compile_reviewed_composite_deletion,
)
from swaag.orchestrator_operations import OrchestratorOperations
from swaag.utils import utc_now_iso

SID="session_mixed_review"
ERASE="SYNTHETIC_DELETE_MIXED_4a2d"
KEEP="SYNTHETIC_RETAIN_MIXED_9c1e"
ERASE_CANCEL="SYNTHETIC_CANCELED_SEPARATE_PAYLOAD"
ERASE_OP="op_erase"
KEEP_OP="op_keep"
ERASE_C="voiceop-"+hashlib.sha256(ERASE_OP.encode()).hexdigest()
KEEP_C="voiceop-"+hashlib.sha256(KEEP_OP.encode()).hexdigest()
TABLES=(("history.sqlite3","control_messages","control_id","control_dispositions"),
        ("orchestrator_operations.sqlite3","operations","operation_id","operation_dispositions"))
KEPT={KEEP_C,KEEP_OP,"canceled_keep","uncertain_keep"}


def tree(root):
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def rows(root, db, table, key):
    with closing(sqlite3.connect((root/db).as_uri()+"?mode=ro&immutable=1",uri=True)) as conn:
        conn.row_factory=sqlite3.Row
        return {r[key]:dict(r) for r in conn.execute("SELECT * FROM "+table+" ORDER BY "+key)}


def review_rows(root, review):
    for db,table,key,arg in TABLES:
        review[arg]=[ReceiptDisposition(k,original_receipt_digest(v),k not in KEPT)
                     for k,v in rows(root,db,table,key).items()]


def mutate(root, db, sql, args=()):
    with closing(sqlite3.connect(root/db)) as conn:
        with conn:
            conn.execute(sql,args)


def build(tmp_path, *, extra_event=None):
    root=tmp_path/"original"
    store=HistoryStore(root)
    state=store.create(config_fingerprint="fixture",model_base_url="http://fixture",session_id=SID)
    ledger=OrchestratorOperations(root)
    removed=[]
    selected=[]
    for text,op,cid in ((ERASE,ERASE_OP,ERASE_C),(KEEP,KEEP_OP,KEEP_C)):
        event=store.record_event(state,"message_added",{"message":{
            "role":"user","content":text,"created_at":utc_now_iso(),"name":None,"metadata":{}}})
        if op==ERASE_OP:
            selected.append(event.sequence)
            removed.append(event.sequence)
        store.enqueue_control_message(SID,text,source="orchestrator_user",control_id=cid,
                                      authority=[{"source_session_id":SID,"message":text}])
        ack=store.record_event(state,"control_message_processed",{
            "control_id":cid,"session_id":SID,"message":text,"decision":{}})
        if op==ERASE_OP:
            removed.append(ack.sequence)
        store.mark_control_message_processed(SID,cid)
        assert ledger.claim(op,text)[0]
        ledger.activate(op,SID)
        ledger.finish(op,"completed",{"answer":text})
    for key,text in (("canceled_erase",ERASE_CANCEL),("canceled_keep",KEEP)):
        store.enqueue_control_message(SID,text,control_id=key)
        assert store.cancel_pending_control_message(SID,key)
    for key,text in (("uncertain_erase",ERASE),("uncertain_keep",KEEP)):
        assert ledger.claim(key,text)[0]
        ledger.activate(key,SID)
        ledger.finish(key,"outcome_unknown")
    if extra_event is not None:
        text=extra_event(rows(root,"history.sqlite3","control_messages","control_id"))
        store.record_event(state,"error",{"operation":"fixture","error_type":"Fixture","error":text})
    events=store.read_history(SID)
    # Exact raw JSON formatting is significant, even where decoded data agree.
    mutate(root,"history.sqlite3","UPDATE control_messages SET authority_json=? WHERE control_id=?",
           (json.dumps([{"source_session_id":SID,"message":KEEP}],indent=2),KEEP_C))
    mutate(root,"orchestrator_operations.sqlite3","UPDATE operations SET result_json=? WHERE operation_id=?",
           (json.dumps({"answer":KEEP},indent=3),KEEP_OP))
    review={"session_id":SID,"deletion_id":"deletion_"+"5a"*16,
            "event_dispositions":[EventDisposition(e.sequence,e.hash,e.sequence in removed) for e in events],
            "selected_message_sequences":selected}
    review_rows(root,review)
    for p in [root,root/SID,root/SID/"complete_history.jsonl",
              root/"history.sqlite3",root/"orchestrator_operations.sqlite3"]:
        p.chmod(0o700 if p.is_dir() else 0o600)
    return root,review,events


def compile_mixed(root,review):
    return compile_reviewed_mixed_deletion(root,**review)


def stage(tmp_path,root,review):
    events,fence,controls,ops=compile_mixed(root,review)
    dest=tmp_path/"candidate"
    stage_composite_deletion_candidate(dest,events,fence,retained_controls=controls,
                                       retained_operations=ops)
    return dest,events,fence,controls,ops


def test_mixed_receipts_preserved_exactly_and_retired_payloads_absent(tmp_path):
    root,review,original=build(tmp_path)
    before=tree(root)
    dest,events,fence,controls,ops=stage(tmp_path,root,review)
    assert tree(root)==before
    assert len(controls)==len(ops)==2
    assert len(fence.controls)==len(fence.operations)==2
    assert fence.to_payload()["version"]==2
    independent=CompositeDeletionFence.from_payload(json.loads(json.dumps(fence.to_payload())))
    assert independent==fence
    assert KEEP not in json.dumps(fence.to_payload()) and ERASE not in json.dumps(fence.to_payload())
    manifest=json.dumps(fence.to_payload())
    for arg in ("control_dispositions","operation_dispositions"):
        for decision in review[arg]:
            assert (decision.expected_row_sha256 in manifest)==(not decision.retire)
    for db,table,key,arg in TABLES:
        src=rows(root,db,table,key)
        actual=rows(dest,db,table,key)
        assert actual.keys()==src.keys()
        for identity,old in src.items():
            if identity in KEPT:
                assert actual[identity]==old
            else:
                new=actual[identity]
                assert new["payload_retired"]==1 and new["message"]==""
                for field in ("status","session_id","created_at","created","updated","processed_at",
                              "priority","cancel_requested"):
                    if field in old:assert new[field]==old[field]
                if table=="control_messages":
                    assert new["source"]=="" and new["authority_json"]=="[]"
                else:
                    assert new["content_sha256"]=="" and new["result_json"] is None
    for old,new in zip(original,events):
        if old.sequence not in fence.canonical.gap_sequences:
            assert (old.id,old.type,old.payload,old.metadata)==(new.id,new.type,new.payload,new.metadata)
    assert all(not any(marker.encode() in p.read_bytes() for marker in (ERASE,ERASE_CANCEL))
               for p in dest.rglob("*") if p.is_file())
    snapshot=tree(dest)
    require_composite_deletion_candidate(dest,independent)
    assert tree(dest)==snapshot
    # Ordinary direct APIs cannot silently open/initialize the quarantined
    # derivative stores or create a new command, even for an unrelated row.
    class Provider:
        def embed(self,texts):
            raise AssertionError("no embedding provider call")
    for action in (lambda: OrchestratorOperations(dest),lambda: DerivedEmbeddingIndex(dest,Provider())):
        with pytest.raises(RuntimeError,match="quarantined"):action()
    assert tree(dest)==snapshot
    reader=HistoryStore(dest)
    assert reader.read_history(SID)==list(events)
    with pytest.raises(HistoryDeletionGapError):
        reader.enqueue_control_message(SID,"Never execute",control_id=KEEP_C)


@pytest.mark.parametrize("damage",[
    "missing","extra","duplicate","stale","retired_as_kept","kept_as_retired",
    "operation_link","selected_text","escaped_selected_text","selected_digest",
    "retired_hash","retired_row_hash","stale_range","duplicate_authority","duplicate_result",
    "nonfinite_result","pending","unsupported_revision","orphan_projection",
])
def test_original_mixed_review_fails_closed(tmp_path,damage):
    root,review,events=build(tmp_path)
    control=review["control_dispositions"]
    ops=review["operation_dispositions"]
    if damage=="missing":
        control.pop()
    elif damage=="extra":
        ops.append(ReceiptDisposition("nonexistent","a"*64,False))
    elif damage=="duplicate":
        control.append(control[0])
    elif damage=="stale":
        idx=next(i for i,d in enumerate(ops) if d.receipt_id==KEEP_OP)
        ops[idx]=replace(ops[idx],expected_row_sha256="b"*64)
    elif damage in {"retired_as_kept","kept_as_retired","operation_link"}:
        items=ops if damage=="operation_link" else control
        key=KEEP_OP if damage=="operation_link" else ERASE_C if damage=="retired_as_kept" else KEEP_C
        idx=next(i for i,d in enumerate(items) if d.receipt_id==key)
        items[idx]=replace(items[idx],retire=not items[idx].retire)
    elif damage=="orphan_projection":
        (root/SID/"control_inbox"/"unknown.json").write_text("{}")
    elif damage=="pending":
        mutate(root,"history.sqlite3","UPDATE control_messages SET status='pending' WHERE control_id='canceled_keep'")
        review_rows(root,review)
    elif damage=="unsupported_revision":
        mutate(root,"history.sqlite3","UPDATE control_messages SET source='question_revision' WHERE control_id='canceled_keep'")
        review_rows(root,review)
    elif damage=="duplicate_authority":
        mutate(root,"history.sqlite3","UPDATE control_messages SET authority_json=? WHERE control_id='canceled_keep'",
               ('[{"value":"'+ERASE+'","value":"'+KEEP+'"}]',))
        review_rows(root,review)
    else:
        selected=review["selected_message_sequences"][0]
        payload={
            "selected_text":json.dumps({"answer":ERASE}),
            "escaped_selected_text":'{"answer":"'+"".join("\\u%04x"%ord(c) for c in ERASE)+'"}',
            "selected_digest":json.dumps({"digest":hashlib.sha256(ERASE.encode()).hexdigest()}),
            "retired_hash":json.dumps({"source_event_hash":events[selected-1].hash}),
            "retired_row_hash":json.dumps({"source_row":next(d.expected_row_sha256 for d in control if d.retire)}),
            "stale_range":json.dumps({"start_sequence":selected,"end_sequence":selected+1}),
            "duplicate_result":'{"answer":"'+ERASE+'","answer":"'+KEEP+'"}',
            "nonfinite_result":'{"answer":1e9999}',
        }[damage]
        mutate(root,"orchestrator_operations.sqlite3","UPDATE operations SET result_json=? WHERE operation_id=?",(payload,KEEP_OP))
        review_rows(root,review)
    before=tree(root)
    with pytest.raises(DeletionCandidateError):compile_mixed(root,review)
    assert tree(root)==before
    assert not (tmp_path/"candidate").exists()


@pytest.mark.parametrize("damage",["missing_input","changed_input","extra_input","wrong_manifest",
                                  "retained_missing","retained_changed","extra_row","old_store"])
def test_mixed_stage_or_restore_rejects_mismatched_inventory(tmp_path,damage):
    root,review,original=build(tmp_path)
    events,fence,controls,ops=compile_mixed(root,review)
    dest=tmp_path/"candidate"
    if damage in {"missing_input","changed_input","extra_input","wrong_manifest"}:
        if damage=="missing_input":controls=controls[1:]
        elif damage=="changed_input":
            controls=({**controls[0],"priority":12},*controls[1:])
        elif damage=="extra_input":ops=(*ops,ops[0])
        else:fence=replace(fence,retained_controls=())
        with pytest.raises(CompositeDeletionError):
            stage_composite_deletion_candidate(dest,events,fence,retained_controls=controls,
                                               retained_operations=ops)
        assert not dest.exists()
        return
    stage_composite_deletion_candidate(dest,events,fence,retained_controls=controls,
                                       retained_operations=ops)
    if damage=="retained_missing":
        mutate(dest,"history.sqlite3","DELETE FROM control_messages WHERE control_id=?",(KEEP_C,))
    elif damage=="retained_changed":
        mutate(dest,"orchestrator_operations.sqlite3","UPDATE operations SET result_json=? WHERE operation_id=?",
               (json.dumps({"answer":ERASE}),KEEP_OP))
    elif damage=="extra_row":
        mutate(dest,"history.sqlite3","INSERT INTO control_messages(control_id,session_id,message,source,created_at,status) VALUES('unknown',?,'old','cli','2026-01-01T00:00:00+00:00','canceled')",(SID,))
    else:
        with closing(sqlite3.connect(root/"history.sqlite3")) as src, closing(sqlite3.connect(dest/"history.sqlite3")) as dst:
            src.backup(dst)
    before=tree(dest)
    with pytest.raises(DeletionCandidateError):require_composite_deletion_candidate(dest,fence)
    assert tree(dest)==before


def test_v2_manifest_strict_shape_and_v1_compatibility(tmp_path):
    root,review,_=build(tmp_path)
    _,fence,_,_=compile_mixed(root,review)
    payload=fence.to_payload()
    bad=[
        {**payload,"version":1},
        {**payload,"version":True},
        {**payload,"version":3},
        {**payload,"retained_controls":[],"retained_operations":[]},
        {**payload,"retained_controls":payload["retained_controls"]*2},
        {**payload,"retained_operations":[{"receipt_id":ERASE_OP,"row_sha256":"a"*64}]},
        {**payload,"retained_controls":[{"receipt_id":"../unsafe","row_sha256":"a"*64}]},
        {**payload,"retained_controls":[{**payload["retained_controls"][0],"message":ERASE}]},
    ]
    for item in bad:
        with pytest.raises(ValueError):CompositeDeletionFence.from_payload(item)
    # The v1 all-retired entrypoint must not silently accept new mixed input.
    with pytest.raises(DeletionCandidateError):compile_reviewed_composite_deletion(root,**review)
    v1=replace(fence,retained_controls=(),retained_operations=())
    assert v1.to_payload()["version"]==1
    assert CompositeDeletionFence.from_payload(v1.to_payload())==v1


@pytest.mark.parametrize("damage",[
    "retired_command_text","retired_command_digest","retired_control_ref","retired_operation_ref",
    "foreign_authority","malformed_authority","canonical_row_hash",
])
def test_mixed_review_refuses_unaccounted_retired_receipt_lineage(tmp_path,damage):
    root,review,_=build(tmp_path,extra_event=(
        lambda controls: original_receipt_digest(controls["canceled_erase"])
        if damage=="canonical_row_hash" else KEEP
    ))
    if damage in {"foreign_authority","malformed_authority"}:
        authority=([{"message":KEEP,"source_session_id":"other_session"}]
                   if damage=="foreign_authority" else [{"message":KEEP}])
        mutate(root,"history.sqlite3","UPDATE control_messages SET authority_json=? WHERE control_id='canceled_keep'",
               (json.dumps(authority),))
    elif damage!="canonical_row_hash":
        value={
            "retired_command_text":{"answer":ERASE_CANCEL},
            "retired_command_digest":{"digest":hashlib.sha256(ERASE_CANCEL.encode()).hexdigest()},
            "retired_control_ref":{"source_control_id":"canceled_erase"},
            "retired_operation_ref":{"source_operation_id":"uncertain_erase"},
        }[damage]
        mutate(root,"orchestrator_operations.sqlite3","UPDATE operations SET result_json=? WHERE operation_id=?",
               (json.dumps(value),KEEP_OP))
    review_rows(root,review)
    before=tree(root)
    with pytest.raises(DeletionCandidateError):
        compile_mixed(root,review)
    assert tree(root)==before and not (tmp_path/"candidate").exists()


@pytest.mark.parametrize("damage",["foreign","malformed"])
def test_direct_stage_rejects_malformed_or_foreign_retained_authority(tmp_path,damage):
    root,review,_=build(tmp_path)
    events,fence,controls,ops=compile_mixed(root,review)
    controls=[dict(row) for row in controls]
    target=next(row for row in controls if row["control_id"]=="canceled_keep")
    target["authority_json"]=json.dumps([{"message":KEEP,**({"source_session_id":"other_session"} if damage=="foreign" else {})}])
    commitments=tuple(RetainedReceiptCommitment(row["control_id"],original_receipt_digest(row)) for row in controls)
    altered=replace(fence,retained_controls=commitments)
    with pytest.raises(CompositeDeletionError):
        stage_composite_deletion_candidate(tmp_path/"candidate",events,altered,
                                           retained_controls=controls,retained_operations=ops)
    assert not (tmp_path/"candidate").exists()
