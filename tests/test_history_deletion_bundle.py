"""One real closed synthetic original, cross-store known-copy review and quarantine."""
from contextlib import closing
from dataclasses import replace
import hashlib
import json
import shutil
import sqlite3

import pytest

from swaag.history import HistoryStore, HistoryDeletionGapError
from swaag.history_deletion_candidate import EventDisposition, DeletionCandidateError
from swaag.history_deletion_admission import CompositeDeletionError
from swaag.history_deletion_archive import ArchiveSourceReview
from swaag.history_deletion_bundle import (
    IntegratedDeletionFence, compile_reviewed_integrated_deletion,
    stage_integrated_deletion_candidate, require_integrated_deletion_candidate,
)
from swaag.history_deletion_execution import ExecutionProjectionFence, ExecutionRowReview, PROJECTION_FILE
from swaag.history_deletion_review import compile_reviewed_projected_deletion
from swaag.inference import InferenceRequestCoordinator
from swaag.preemption import ModelPreemptionCoordinator
from swaag.workers import WorkerStore
from swaag.utils import utc_now_iso
from tests.test_history_deletion_embedding_review import build_index, original_index_review
from tests.test_history_deletion_mixed import (
    SID, ERASE, ERASE_CANCEL, KEEP, review_rows, rows, KEEP_C, KEEP_OP,
)
from tests.test_history_deletion_projection_review import inventory
from tests.test_history_deletion_execution import read_rows, snapshot, digest
from tests.test_history_deletion_preemption_review import coordinator_rows

WORKER_SECRET="SYNTHETIC_INTEGRATED_WORKER_9E3D"
CANCEL_SECRET="SYNTHETIC_INTEGRATED_CANCEL_REASON_89A1"
TURN_SECRET="SYNTHETIC_INTEGRATED_VISIBLE_TURN_8A2C"
ERROR_SECRET="SYNTHETIC_INTEGRATED_CANCEL_ERROR_127F"


def build(tmp_path,damage=None):
    root,review,previous,erased,kept=build_index(tmp_path)
    history=HistoryStore(root)
    state=history.rebuild_from_history(SID,prefer_checkpoint=False)
    worker=WorkerStore(root)
    preemption=ModelPreemptionCoordinator(root)
    inference=InferenceRequestCoordinator(root,backend_key="fixture-backend",
                                          capacity_resolver=lambda:(1,"fixture"))
    wid=worker.create(SID,WORKER_SECRET).worker_id
    worker.transition(wid,"queued",expected={"created"},event_type="worker_queued")
    worker.transition(wid,"working",expected={"queued"},increment_run_count=True,event_type="worker_started")
    run=SID+":run_"+"a"*12
    rec=lambda kind,payload:history.record_event(state,kind,payload)
    rec("turn_started",{"run_id":run,"turn_index":1,"user_text":TURN_SECRET})
    selected=rec("message_added",{"message":{"role":"user","content":TURN_SECRET,
                "created_at":utc_now_iso(),"name":None,"metadata":{}}})
    req=inference.enqueue(session_id=SID,run_id=run,call_id="model_call_"+"b"*12,
                          call_kind="action",priority=0,source="worker:"+wid)
    wire={"prompt":TURN_SECRET}
    active=preemption.register_active(SID,req.call_id,"action",wire)
    base={"request_id":req.request_id,"call_id":req.call_id,"kind":"action"}
    model={"call_id":req.call_id,"kind":"action","prompt_mode":"standard","attempt":1}
    rec("inference_request_queued",{**base,"source":req.source,"priority":0,
        "backend_key":req.backend_key,"fair_weight":1.0})
    running=inference.acquire(req.request_id)
    rec("inference_request_started",{**base,"source":req.source,"priority":0,
        "attempt":running.attempt_count,"queue_wait_seconds":running.queue_wait_seconds,
        "backend_capacity":running.backend_capacity,"capacity_source":running.capacity_source})
    rec("model_request_sent",{**model,"request":wire,"budget_report":{}})
    preemption.request_run_cancellation(SID,run,reason=CANCEL_SECRET)
    rec("model_call_preempted",{**model,"preemption_id":"run_cancellation:"+run,
        "request_sha256":active.request_sha256,"reason":"run_cancellation_requested"})
    final=inference.cancel(req.request_id,reason=ERROR_SECRET)
    rec("inference_request_finished",{**base,"status":final.status,"attempt":final.attempt_count,
        "error":final.error or ""})
    rec("turn_cancelled",{"run_id":run,"reason":"local canceled turn fixture"})
    preemption.complete_run_cancellation(SID,run)
    preemption.clear_active(SID,req.call_id)
    worker.transition(wid,"canceled",expected={"working"},event_type="worker_canceled")
    if damage in {"receipt_copy","operation_copy","worker_copy"}:
        text=WORKER_SECRET if damage=="worker_copy" else CANCEL_SECRET
        if damage=="operation_copy":
            from swaag.orchestrator_operations import OrchestratorOperations
            ledger=OrchestratorOperations(root)
            assert ledger.claim("cross_keep",text)[0]
            ledger.activate("cross_keep",SID)
            ledger.finish("cross_keep","outcome_unknown")
        else:
            history.enqueue_control_message(SID,text,control_id="cross_keep")
            assert history.cancel_pending_control_message(SID,"cross_keep")
    if damage in {"retired_control_copy","retired_vector_copy","retired_receipt_reference"}:
        value=({"diagnostic":ERASE_CANCEL} if damage=="retired_control_copy" else
               {"diagnostic":[0.732159,-0.431875]} if damage=="retired_vector_copy" else
               {"control_id":"canceled_erase"})
        worker.append_event(wid,"worker_diagnostic",value)
    original=history.read_history(SID)
    worker.sync_history_references(wid,SID,original)
    retired={e.sequence for e in review["event_dispositions"] if e.retire}
    retired.update(e.sequence for e in original if e.sequence>len(previous))
    review["event_dispositions"]=[EventDisposition(e.sequence,e.hash,e.sequence in retired) for e in original]
    review["selected_message_sequences"]=[*review["selected_message_sequences"],selected.sequence]
    review_rows(root,review)
    for name in ("control_dispositions","operation_dispositions"):
        review[name]=[replace(x,retire=False) if x.receipt_id=="cross_keep" else x for x in review[name]]
    table_rows=read_rows(root);table_rows.update(coordinator_rows(root))
    row_reviews=[]
    for table,rs in table_rows.items():
        for key,row in rs.items():
            action="retire"
            if table in {"worker_history_cursors","inference_fair_state"}:
                action="retain"
            elif table=="worker_history_links" or table=="worker_events" and row["event_type"]=="worker_history_event":
                seq=(json.loads(row["payload_json"])["history_sequence"] if table=="worker_events" else row["history_sequence"])
                action="retire" if seq in retired else ("rebind" if seq>=min(retired) else "retain")
            elif table=="worker_events" and row["event_type"]=="worker_diagnostic":
                action="retain"
            row_reviews.append(ExecutionRowReview(table,key,digest(row),action))
    # Exercise the already-supported archive and vector sources on the
    # very same original, without staging them through separate copies.
    entry=history.archive_session(SID,remove_active=False)
    from pathlib import Path
    shard=Path(entry["shard_path"]);catalog=root/"archives/catalog.sqlite3"
    catalog.parent.chmod(0o700);shard.parent.chmod(0o700)
    catalog.chmod(0o600);shard.chmod(0o400)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    review.update(projection_dispositions=inventory(root,original),
        embedding_review=original_index_review(root),
        archive_review=ArchiveSourceReview(shard.parent.name,len(original),sha(catalog),sha(shard)),
        execution_row_dispositions=row_reviews)
    return root,review,original


def stage(tmp_path,root,review):
    events,composite,controls,ops,projection,execution=compile_reviewed_integrated_deletion(root,**review)
    dest=tmp_path/"integrated"
    fence=stage_integrated_deletion_candidate(dest,events,composite,projection,execution,
        retained_controls=controls,retained_operations=ops)
    return dest,fence,events,projection,composite,execution,controls,ops


def test_integrated_generation_exact_relocation_and_no_execution(tmp_path):
    root,review,original=build(tmp_path)
    before=snapshot(root)
    dest,fence,events,projection,*_=stage(tmp_path,root,review)
    assert snapshot(root)==before
    assert projection["version"]==2 and not projection["other_journals"]
    assert projection["records"]["run_cancellations"][0]["replay_forbidden"] is True
    assert projection["records"]["inference_requests"][0]["attempt_observations"]==[
        {"attempt":1,"observation":"preempted_original"}]
    assert projection["records"]["workers"][0]["row"]["status"]=="canceled"
    assert fence.composite.composite.canonical==fence.execution.canonical
    trusted=IntegratedDeletionFence.from_payload(json.loads(json.dumps(fence.to_payload())))
    assert trusted==fence
    assert len(fence.composite.files)==5
    copy=tmp_path/"exact-copy"
    shutil.copytree(dest,copy)
    copied=snapshot(copy)
    require_integrated_deletion_candidate(copy,trusted)
    assert snapshot(copy)==copied
    assert all(t.encode() not in p.read_bytes() for t in (ERASE,ERASE_CANCEL,WORKER_SECRET,CANCEL_SECRET,TURN_SECRET,ERROR_SECRET)
               for p in copy.rglob("*") if p.is_file())
    assert (copy/"history"/SID/"complete_history.jsonl").read_bytes()==(copy/"execution"/SID/"complete_history.jsonl").read_bytes()
    reader=HistoryStore(copy/"history")
    assert reader.read_history(SID)==list(events)
    assert KEEP in json.dumps(reader.query_history_details(SID,KEEP)["matches"])
    for directory in (copy,copy/"history",copy/"execution"):
        assert HistoryStore(directory).is_deletion_candidate()
        with pytest.raises(RuntimeError,match="quarantined"):WorkerStore(directory)
        with pytest.raises(RuntimeError,match="quarantined"):ModelPreemptionCoordinator(directory)
    with pytest.raises(HistoryDeletionGapError):reader.rebuild_from_history(SID)
    assert snapshot(copy)==copied and snapshot(root)==before


@pytest.mark.parametrize("damage",["receipt_copy","operation_copy","worker_copy",
    "retired_control_copy","retired_vector_copy","retired_receipt_reference",
    "unknown_store","missing_execution_row","missing_coordinator","sidecar"])
def test_integrated_review_refuses_cross_store_residue_and_incomplete_inventory(tmp_path,damage):
    root,review,_=build(tmp_path,damage)
    if damage=="unknown_store":
        (root/"unknown.sqlite3").write_text("unreviewed copy")
    elif damage=="missing_execution_row":
        review["execution_row_dispositions"]=[r for r in review["execution_row_dispositions"] if r.table!="run_cancellations"]
    elif damage=="missing_coordinator":
        (root/"model_preemption.sqlite3").rename(tmp_path/"outside.sqlite3")
    elif damage=="sidecar":
        (root/"model_preemption.sqlite3-wal").touch()
    before=snapshot(root)
    with pytest.raises(DeletionCandidateError):
        compile_reviewed_integrated_deletion(root,**review)
    assert snapshot(root)==before and not (tmp_path/"integrated").exists()


@pytest.mark.parametrize("damage",["outer_extra","outer_marker","missing_child","old_history_store",
    "changed_execution","extra_execution","sidecar","indirect_child"])
def test_integrated_readback_refuses_incomplete_changed_or_mixed_bytes(tmp_path,damage):
    root,review,_=build(tmp_path)
    before=snapshot(root)
    dest,fence,*_=stage(tmp_path,root,review)
    if damage=="outer_extra":
        (dest/"old-copy").write_text(ERASE)
    elif damage=="outer_marker":
        (dest/"history_deletion_candidate.json").write_text("{}")
    elif damage=="missing_child":
        (dest/"execution").rename(tmp_path/"old-execution")
    elif damage=="old_history_store":
        shutil.copyfile(root/"history.sqlite3",dest/"history/history.sqlite3")
    elif damage=="changed_execution":
        p=dest/"execution"/PROJECTION_FILE
        p.write_bytes(p.read_bytes()+b" ")
    elif damage=="extra_execution":
        (dest/"execution/model_preemption.sqlite3").write_text(CANCEL_SECRET)
    elif damage=="sidecar":
        (dest/"history/history.sqlite3-wal").touch()
    else:
        child=dest/"execution";target=tmp_path/"indirect"
        child.rename(target);child.symlink_to(target,target_is_directory=True)
    with pytest.raises(DeletionCandidateError):require_integrated_deletion_candidate(dest,fence)
    assert snapshot(root)==before


def test_integrated_stage_refuses_existing_destination_and_v1_or_mixed_fence(tmp_path):
    root,review,_=build(tmp_path)
    dest,fence,events,projection,composite,execution,controls,ops=stage(tmp_path,root,review)
    before=snapshot(dest)
    with pytest.raises(FileExistsError):
        stage_integrated_deletion_candidate(dest,events,composite,projection,execution,
            retained_controls=controls,retained_operations=ops)
    legacy=json.loads(json.dumps(projection))
    legacy["version"]=1
    for table in ("active_calls","preemptions","run_cancellations"):
        del legacy["records"][table]
    raw=(json.dumps(legacy,sort_keys=True,ensure_ascii=True,separators=(",",":"))+"\n").encode()
    limited=ExecutionProjectionFence(execution.canonical,hashlib.sha256(raw).hexdigest())
    with pytest.raises(DeletionCandidateError):
        stage_integrated_deletion_candidate(tmp_path/"legacy",events,composite,legacy,limited,
            retained_controls=controls,retained_operations=ops)
    assert not (tmp_path/"legacy").exists()
    mixed=replace(execution,canonical=replace(execution.canonical,deletion_id="deletion_"+"f"*32))
    with pytest.raises(ValueError):IntegratedDeletionFence(fence.composite,mixed)
    with pytest.raises(DeletionCandidateError):
        stage_integrated_deletion_candidate(tmp_path/"mixed",events,composite,projection,mixed)
    assert not (tmp_path/"mixed").exists() and snapshot(dest)==before


def test_legacy_composite_review_still_refuses_added_execution_stores(tmp_path):
    root,review,_=build(tmp_path)
    legacy=dict(review);legacy.pop("execution_row_dispositions")
    before=snapshot(root)
    with pytest.raises(DeletionCandidateError,match="unsupported stores"):
        compile_reviewed_projected_deletion(root,**legacy)
    assert snapshot(root)==before
