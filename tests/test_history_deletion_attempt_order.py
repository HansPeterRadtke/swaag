"""Review local attempt chronology, without executing or restoring a removed task."""
from pathlib import Path
import json

import pytest

from swaag.history import HistoryStore
from swaag.history_deletion_candidate import EventDisposition, DeletionCandidateError
from swaag.history_deletion_execution import (
    ExecutionProjectionFence, ExecutionRowReview, JournalReview, PROJECTION_FILE,
    compile_reviewed_execution_projection, require_execution_projection,
    stage_execution_projection,
)
from swaag.inference import InferenceRequestCoordinator
from swaag.workers import WorkerStore
from swaag.utils import utc_now_iso
from tests.test_history_deletion_execution import read_rows, snapshot, digest, DELETION

SID="session_attempt_fixture"
SECRET="SYNTHETIC_ATTEMPT_PRIVATE_PAYLOAD_8E2A"


def review_snapshot(root, sid, wid, events):
    rows=read_rows(root)
    dispositions=[]
    for table, records in rows.items():
        for key,row in records.items():
            owned=row.get("session_id")==sid or (
                table=="worker_events" and row["worker_id"]==wid)
            action="retire" if owned and table not in {
                "worker_history_cursors","inference_fair_state"} else "retain"
            dispositions.append(ExecutionRowReview(table,key,digest(row),action))
    return dict(journals=[JournalReview(sid,len(events),events[-1].hash)],
                selected_session_id=sid,deletion_id=DELETION,
                event_dispositions=[EventDisposition(e.sequence,e.hash,e.sequence>1) for e in events],
                selected_message_sequences=[e.sequence for e in events if e.type=="message_added"
                    and e.payload["message"]["role"] in {"user","assistant"}
                    and not e.payload["message"].get("metadata",{}).get("internal_action")],
                row_dispositions=dispositions)


def build(tmp_path,case):
    root=tmp_path/"original"
    store=HistoryStore(root)
    state=store.create(config_fingerprint="fixture",model_base_url="http://fixture",session_id=SID)
    workers=WorkerStore(root)
    wid=workers.create(SID,SECRET).worker_id
    workers.transition(wid,"queued",expected={"created"},event_type="worker_queued")
    workers.transition(wid,"working",expected={"queued"},increment_run_count=True,event_type="worker_started")
    def record(kind,payload):
        return store.record_event(state,kind,payload)
    record("message_added",{"message":{"role":"user","content":SECRET,"created_at":utc_now_iso(),"name":None,"metadata":{}}})
    coordinator=InferenceRequestCoordinator(root,backend_key="fixture-backend",
                                           capacity_resolver=lambda:(1,"fixture"))
    req=coordinator.enqueue(session_id=SID,run_id=SID+":run_"+"1"*12,
        call_id="model_call_"+"2"*12,call_kind="action",priority=0,source="worker:"+wid)
    base={"request_id":req.request_id,"call_id":req.call_id,"kind":req.call_kind}
    model={"call_id":req.call_id,"kind":req.call_kind,"prompt_mode":"standard"}
    record("inference_request_queued",{**base,"source":req.source,"priority":0,
                "backend_key":req.backend_key,"fair_weight":1.0})
    def start():
        r=coordinator.acquire(req.request_id)
        record("inference_request_started",{**base,"source":req.source,"priority":0,
             "attempt":r.attempt_count,"queue_wait_seconds":r.queue_wait_seconds,
             "backend_capacity":r.backend_capacity,"capacity_source":r.capacity_source})
    def sent(a):
        record("model_request_sent",{**model,"attempt":a,"request":{"prompt":SECRET},"budget_report":{}})
    def response(a):
        record("model_response_received",{**model,"attempt":a,"completion":{"text":SECRET}})
    def failure(a):
        record("model_call_failed",{**model,"attempt":a,"error":SECRET,"error_type":"FixtureUnknown",
                 "model_http_request_sent":"unknown","provider_effect_uncertain":True})
    def progress(a):
        record("model_token_progress",{**model,"attempt":a,"elapsed_seconds":1.0,
             "completion_tokens":1,"tokens_per_second":1.0,"first_token_seconds":0.5,
             "token_timeout_seconds":60})
    def preempt(a):
        record("model_call_preempted",{**model,"attempt":a,"preemption_id":"fixture_preemption",
             "request_sha256":"a"*64,"reason":"run_cancellation_requested"})
    def finish(status):
        if status=="completed":
            r=coordinator.complete(req.request_id)
        elif status=="cancelled":
            r=coordinator.cancel(req.request_id,reason="fixture cancellation")
        else:
            r=coordinator.fail(req.request_id,error=SECRET)
        record("inference_request_finished",{**base,"status":r.status,"attempt":r.attempt_count,
                                          "error":r.error or ""})
    status="completed"
    if case=="queued_cancel":
        preempt(1)
        status="cancelled"
        finish(status)
    else:
        start()
        if case!="progress_without_dispatch":
            sent(1)
        if case=="completed_before_finish":
            response(1);finish(status)
        elif case=="completed_after_finish":
            finish(status);response(1)
        elif case=="completed_without_response":
            finish(status)
        elif case=="canceled":
            progress(1);preempt(1);status="cancelled";finish(status)
        elif case=="canceled_response":
            status="cancelled";finish(status);response(1)
        elif case=="failed_late":
            status="failed";finish(status);failure(1)
        elif case=="completed_failure":
            failure(1);finish(status)
        elif case=="preempt_then_response":
            preempt(1);finish(status);response(1)
        elif case=="progress_after_finish":
            status="cancelled";finish(status);progress(1)
        elif case=="progress_without_dispatch":
            progress(1);status="failed";finish(status)
        elif case=="progress_after_preemption":
            preempt(1);progress(1);status="cancelled";finish(status)
        elif case=="duplicate_preemption":
            preempt(1);preempt(1);status="cancelled";finish(status)
        elif case in {"older_response","older_failure","valid_retry","wrong_requeue"}:
            preempt(1)
            r=coordinator.requeue(req.request_id,reason="fixture retry")
            record("inference_request_requeued",{**base,"reason":"fixture retry",
                    "attempt":2 if case=="wrong_requeue" else r.attempt_count})
            start();sent(2)
            if case=="older_response":response(1)
            if case=="older_failure":failure(1)
            finish(status);response(2)
        else:
            raise AssertionError(case)
    worker_status={"completed":"completed","failed":"failed","cancelled":"canceled"}[status]
    workers.transition(wid,worker_status,expected={"working"},event_type="worker_"+worker_status,
                       result=SECRET if worker_status=="completed" else None,
                       error=SECRET if worker_status=="failed" else None)
    events=store.read_history(SID)
    workers.sync_history_references(wid,SID,events)
    return root,review_snapshot(root,SID,wid,events)


@pytest.mark.parametrize("case",["canceled_response","failed_late","completed_failure",
    "preempt_then_response","progress_after_finish","progress_without_dispatch",
    "progress_after_preemption","duplicate_preemption","older_response","older_failure","wrong_requeue"])
def test_contradictory_attempt_history_is_refused_without_source_change(tmp_path,case):
    root,review=build(tmp_path,case)
    before=snapshot(root)
    with pytest.raises(DeletionCandidateError):
        compile_reviewed_execution_projection(root,**review)
    assert snapshot(root)==before


@pytest.mark.parametrize("case,notes",[
    ("completed_before_finish",["response_recorded"]),
    ("completed_after_finish",["response_recorded"]),
    ("completed_without_response",["unresolved_original"]),
    ("queued_cancel",[]),
    ("canceled",["preempted_original"]),
    ("valid_retry",["preempted_original","response_recorded"]),
])
def test_review_preserves_ordered_local_observations_without_replay(tmp_path,case,notes):
    root,review=build(tmp_path,case)
    before=snapshot(root)
    events,projection,fence=compile_reviewed_execution_projection(root,**review)
    entry=projection["records"]["inference_requests"][0]
    assert entry["attempt_observations"]==[
        {"attempt":i,"observation":note} for i,note in enumerate(notes,1)]
    assert entry["replay_forbidden"] is True
    dest=tmp_path/"projection"
    stage_execution_projection(dest,events,projection,fence)
    exact=snapshot(dest)
    require_execution_projection(dest,ExecutionProjectionFence.from_payload(
        json.loads(json.dumps(fence.to_payload()))))
    assert snapshot(dest)==exact and snapshot(root)==before
    assert all(SECRET.encode() not in p.read_bytes() for p in dest.rglob("*") if p.is_file())
    with pytest.raises(RuntimeError,match="quarantined"):WorkerStore(dest)
    with pytest.raises(RuntimeError,match="quarantined"):
        InferenceRequestCoordinator(dest,backend_key="fixture",capacity_resolver=lambda:(1,"fixture"))
    assert snapshot(dest)==exact
