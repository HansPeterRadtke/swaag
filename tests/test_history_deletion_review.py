"""Source-bound complete receipt review; disposable originals only."""
from dataclasses import asdict,replace
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import pytest

from swaag.history import HistoryStore
from swaag.history_deletion_candidate import EventDisposition,DeletionCandidateError
from swaag.history_deletion_admission import (
    CompositeDeletionError,stage_composite_deletion_candidate,require_composite_deletion_candidate,
)
from swaag.history_deletion_review import (
    ReceiptDisposition,original_receipt_digest,compile_reviewed_composite_deletion,
)
from swaag.orchestrator_operations import OrchestratorOperations
from swaag.utils import utc_now_iso

SID="session_original_review"
OPID="operation_original_review"
CID="voiceop-"+hashlib.sha256(OPID.encode()).hexdigest()
ERASE="SYNTHETIC_DELETE_SOURCE_REVIEW_66171"
KEEP="SYNTHETIC_INDEPENDENT_KEEP_66171"


def digest_tree(root):
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def build_original(tmp_path):
    root=tmp_path/"original"
    store=HistoryStore(root)
    state=store.create(config_fingerprint="fixture",model_base_url="http://fixture",session_id=SID)
    def message(text):
        return store.record_event(state,"message_added",{"message":{
            "role":"user","content":text,"created_at":utc_now_iso(),"name":None,"metadata":{}}})
    keep=message(KEEP)
    selected=message(ERASE)
    store.enqueue_control_message(SID,ERASE,source="orchestrator_user",control_id=CID)
    ack=store.record_event(state,"control_message_processed",{
        "control_id":CID,"session_id":SID,"message":ERASE,"decision":{}})
    store.mark_control_message_processed(SID,CID)
    store.enqueue_control_message(SID,ERASE,control_id="canceled_fixture")
    assert store.cancel_pending_control_message(SID,"canceled_fixture")
    ledger=OrchestratorOperations(root)
    assert ledger.claim(OPID,ERASE)[0]
    ledger.activate(OPID,SID)
    ledger.finish(OPID,"completed",{"answer":ERASE})
    assert ledger.claim("uncertain_fixture",ERASE)[0]
    ledger.activate("uncertain_fixture",SID)
    ledger.finish("uncertain_fixture","outcome_unknown")
    events=store.read_history(SID)
    reviewed={"session_id":SID,"deletion_id":"deletion_"+"71"*16,
              "event_dispositions":[EventDisposition(e.sequence,e.hash,e.sequence in {
                  selected.sequence,ack.sequence}) for e in events],
              "selected_message_sequences":[selected.sequence]}
    # Original review is against exact raw rows, not their projected subset.
    for name,table,key,arg in (
        ("history.sqlite3","control_messages","control_id","control_dispositions"),
        ("orchestrator_operations.sqlite3","operations","operation_id","operation_dispositions"),
    ):
        with sqlite3.connect(root/name) as db:
            db.row_factory=sqlite3.Row
            reviewed[arg]=[ReceiptDisposition(row[key],original_receipt_digest(dict(row)),True)
                           for row in db.execute("SELECT * FROM "+table+" ORDER BY "+key)]
        db.close()
    # Restrict the fixture to private owned source paths; production source
    # acquisition/quiescence is a separate caller obligation.
    for p in [root,root/SID,root/SID/"complete_history.jsonl",
              root/"history.sqlite3",root/"orchestrator_operations.sqlite3"]:
        p.chmod(0o700 if p.is_dir() else 0o600)
    return root,reviewed,events,selected,ack


def test_exact_complete_original_review_builds_content_free_candidate(tmp_path):
    root,review,events,selected,ack=build_original(tmp_path)
    original=digest_tree(root)
    candidate,fence=compile_reviewed_composite_deletion(root,**review)
    assert len(candidate)==len(events)
    assert fence.canonical.gap_sequences==(selected.sequence,ack.sequence)
    assert len(fence.controls)==len(fence.operations)==2
    assert {r.receipt.status for r in fence.controls}=={"processed","canceled"}
    assert {r.receipt.status for r in fence.operations}=={"completed","outcome_unknown"}
    encoded=json.dumps(fence.to_payload())
    assert ERASE not in encoded
    for d in review["control_dispositions"]+review["operation_dispositions"]:
        assert d.expected_row_sha256 not in encoded
    assert all(ERASE not in json.dumps(asdict(e)) for e in candidate)
    stage_composite_deletion_candidate(tmp_path/"candidate",candidate,fence)
    require_composite_deletion_candidate(tmp_path/"candidate",fence)
    assert digest_tree(root)==original


@pytest.mark.parametrize("damage",[
    "missing_control","missing_operation","extra_control","duplicate_operation",
    "stale_control","stale_operation","retained_control","retained_operation",
    "stale_event","retained_ack","new_control","new_operation","mixed_control",
    "pending_control","unverified_operation","missing_linked_control","bad_operation_digest",
    "active_run","wal","hardlink","symlink","raw_duplicate_field",
    "other_session","other_root_store","original_index_missing","legacy_orphan","legacy_conflict",
])
def test_incomplete_or_stale_original_review_is_refused_without_mutation(tmp_path,damage):
    root,review,events,selected,ack=build_original(tmp_path)
    controls=review["control_dispositions"]
    ops=review["operation_dispositions"]
    if damage=="missing_control":controls.pop()
    elif damage=="missing_operation":ops.pop()
    elif damage=="extra_control":
        controls.append(ReceiptDisposition("nonexistent","a"*64,True))
    elif damage=="duplicate_operation":ops.append(ops[0])
    elif damage=="stale_control":controls[0]=replace(controls[0],expected_row_sha256="b"*64)
    elif damage=="stale_operation":ops[0]=replace(ops[0],expected_row_sha256="c"*64)
    elif damage=="retained_control":controls[0]=replace(controls[0],retire=False)
    elif damage=="retained_operation":ops[0]=replace(ops[0],retire=False)
    elif damage=="stale_event":
        d=review["event_dispositions"][0]
        review["event_dispositions"][0]=replace(d,expected_hash="d"*64)
    elif damage=="retained_ack":
        # Exact selected text also catches this payload in the canonical review.
        d=review["event_dispositions"][ack.sequence-1]
        review["event_dispositions"][ack.sequence-1]=replace(d,retire=False)
    elif damage in {"new_control","mixed_control","pending_control","missing_linked_control"}:
        with sqlite3.connect(root/"history.sqlite3") as db:
            db.row_factory=sqlite3.Row
            if damage=="new_control":
                db.execute("INSERT INTO control_messages(control_id,session_id,message,source,created_at,status) VALUES('new',?,'unreviewed','cli','2026-01-01T00:00:00+00:00','canceled')",(SID,))
            elif damage=="mixed_control":
                db.execute("UPDATE control_messages SET session_id='other_session' WHERE control_id='canceled_fixture'")
            elif damage=="pending_control":
                db.execute("UPDATE control_messages SET status='pending' WHERE control_id='canceled_fixture'")
            else:
                db.execute("DELETE FROM control_messages WHERE control_id=?",(CID,))
            if damage!="new_control":
                review["control_dispositions"]=[ReceiptDisposition(row["control_id"],original_receipt_digest(dict(row)),True)
                    for row in db.execute("SELECT * FROM control_messages")]
        db.close()
    elif damage in {"new_operation","unverified_operation","bad_operation_digest"}:
        with sqlite3.connect(root/"orchestrator_operations.sqlite3") as db:
            db.row_factory=sqlite3.Row
            if damage=="new_operation":
                db.execute("INSERT INTO operations(operation_id,content_sha256,message,status,session_id,created,updated) VALUES('new','',?,'outcome_unknown',?,1,1)",(ERASE,SID))
            elif damage=="unverified_operation":
                db.execute("UPDATE operations SET status='running' WHERE operation_id=?",(OPID,))
            else:
                db.execute("UPDATE operations SET content_sha256='wrong' WHERE operation_id=?",(OPID,))
            if damage!="new_operation":
                review["operation_dispositions"]=[ReceiptDisposition(row["operation_id"],original_receipt_digest(dict(row)),True)
                    for row in db.execute("SELECT * FROM operations")]
        db.close()
    elif damage=="other_session":
        (root/"session_other").mkdir()
    elif damage=="other_root_store":
        (root/"communication.sqlite3").write_bytes(b"fixture")
    elif damage=="original_index_missing":
        with sqlite3.connect(root/"history.sqlite3") as db:
            db.execute("DELETE FROM events WHERE sequence=1")
        db.close()
    elif damage=="legacy_orphan":
        inbox=root/SID/"control_inbox"
        inbox.mkdir(exist_ok=True)
        (inbox/"unknown.json").write_text(json.dumps({"control_id":"unknown","message":ERASE}))
    elif damage=="legacy_conflict":
        path=root/SID/"control_processed"/(CID+".json")
        payload=json.loads(path.read_text())
        payload["message"]="different content"
        path.write_text(json.dumps(payload))
    elif damage=="active_run":(root/SID/"active_run.json").write_text("{}")
    elif damage=="wal":(root/"history.sqlite3-wal").write_bytes(b"synthetic stale sidecar")
    elif damage in {"hardlink","symlink"}:
        path=root/"orchestrator_operations.sqlite3"
        outside=tmp_path/"original-copy.sqlite3"
        path.rename(outside)
        if damage=="hardlink":os.link(outside,path)
        else:path.symlink_to(outside)
    else:
        path=root/SID/"complete_history.jsonl"
        raw=path.read_bytes().splitlines(keepends=True)
        raw[-1]=b'{"payload":{"hidden":"'+ERASE.encode()+b'"},'+raw[-1][1:]
        path.write_bytes(b"".join(raw))
    before=digest_tree(root)
    with pytest.raises(DeletionCandidateError):
        compile_reviewed_composite_deletion(root,**review)
    assert digest_tree(root)==before
    assert not (tmp_path/"candidate").exists()


def test_changed_original_snapshot_is_refused_after_exact_review(tmp_path,monkeypatch):
    from swaag import history_deletion_review as module
    root,review,events,selected,ack=build_original(tmp_path)
    real=module._reviewed_rows
    modified=[]
    def changed(*args,**kwargs):
        rows=real(*args,**kwargs)
        if args[2]=="operations":
            # Simulate the quiescence assumption being violated after row
            # review. The admission itself performs no repair or mutation.
            path=root/SID/"complete_history.jsonl"
            path.write_bytes(path.read_bytes()+b"\n")
            modified.append(path)
        return rows
    monkeypatch.setattr(module,"_reviewed_rows",changed)
    with pytest.raises(CompositeDeletionError,match="changed during receipt review"):
        compile_reviewed_composite_deletion(root,**review)
    assert modified and not (tmp_path/"candidate").exists()


@pytest.mark.parametrize("damage",["archive_inventory","archive_shard","foreign_embedding","prior_exclusion"])
def test_other_source_generations_and_stores_are_not_silently_discarded(tmp_path,damage):
    from swaag.history_archive import HistoryArchiveStore
    from swaag.embedding_index import DerivedEmbeddingIndex
    root,review,events,selected,ack=build_original(tmp_path)
    if damage.startswith("archive_"):
        archive=HistoryArchiveStore(root)
        if damage=="archive_inventory":
            with sqlite3.connect(archive.catalog_path) as db:
                db.execute("INSERT INTO archived_sessions VALUES('other_session','fixture','old.sqlite3',1,'2026-01-01T00:00:00+00:00')")
            db.close()
        else:
            (archive.archive_root/"unreviewed.sqlite3").write_bytes(b"fixture")
    else:
        class LocalVectors:
            def embed(self,texts):
                return [[1.,0.] for _ in texts]
        index=DerivedEmbeddingIndex(root,LocalVectors())
        if damage=="foreign_embedding":
            assert index.upsert("other_session",1,"reason",KEEP)
        else:
            index.purge_deleted_sequences(SID,[selected.sequence])
    before=digest_tree(root)
    with pytest.raises(DeletionCandidateError):
        compile_reviewed_composite_deletion(root,**review)
    assert digest_tree(root)==before
    assert not (tmp_path/"candidate").exists()
