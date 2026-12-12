"""Bounded closed coordinator review with real local stores; no provider effects."""
from contextlib import closing
from dataclasses import replace
import hashlib
import json
import sqlite3

import pytest

from swaag.history import HistoryStore
from swaag.history_deletion_candidate import EventDisposition, DeletionCandidateError
from swaag.history_deletion_execution import (
    ExecutionProjectionFence, ExecutionRowReview, JournalReview, PROJECTION_FILE,
    compile_reviewed_execution_projection, require_execution_projection,
    stage_execution_projection,
)
from swaag.inference import InferenceRequestCoordinator
from swaag.preemption import ModelPreemptionCoordinator
from swaag.workers import WorkerStore
from swaag.utils import utc_now_iso
from tests.test_history_deletion_execution import read_rows, snapshot, digest, DELETION

SID="session_preemption_selected"
OTHER="session_preemption_unrelated"
SECRET="SYNTHETIC_SELECTED_TURN_729E"
REASON="SYNTHETIC_CANCEL_REASON_791B"
MESSAGE="SYNTHETIC_PREEMPT_MESSAGE_6A8C"
REPLY="SYNTHETIC_PREEMPT_REPLY_3C1D"
KEEP="SYNTHETIC_UNRELATED_TURN_72BB"
TABLES={"active_calls":("session_id",),"preemptions":("preemption_id",),
        "run_cancellations":("session_id","run_id")}


def coordinator_rows(root):
    with closing(sqlite3.connect((root/"model_preemption.sqlite3").as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        db.row_factory=sqlite3.Row
        return {t:{tuple(r[k] for k in ks):dict(r)
                   for r in db.execute("SELECT * FROM "+t+" ORDER BY "+",".join(ks))}
                for t,ks in TABLES.items()}


def build_review(root, sessions, selected=SID, *, include=True):
    rows=read_rows(root)
    if include:rows.update(coordinator_rows(root))
    selected_wid=next(r["worker_id"] for r in rows["workers"].values() if r["session_id"]==selected)
    dispositions=[]
    for t,rs in rows.items():
        for key,row in rs.items():
            owned=row.get("session_id")==selected or (t=="worker_events" and row["worker_id"]==selected_wid)
            action="retire" if owned and t not in {"worker_history_cursors","inference_fair_state"} else "retain"
            dispositions.append(ExecutionRowReview(t,key,digest(row),action))
    ev=sessions[selected]
    review=dict(journals=[JournalReview(s,len(es),es[-1].hash) for s,es in sessions.items()],
        selected_session_id=selected,deletion_id=DELETION,
        event_dispositions=[EventDisposition(e.sequence,e.hash,e.sequence>1) for e in ev],
        selected_message_sequences=[e.sequence for e in ev if e.type=="message_added"
            and e.payload["message"]["role"] in {"user","assistant"}
            and not e.payload["message"].get("metadata",{}).get("internal_action")],
        row_dispositions=dispositions)
    if include:review["include_preemption"]=True
    return review


def build(tmp_path,case="cancel",damage=None):
    root=tmp_path/"original"
    store=HistoryStore(root)
    workers=WorkerStore(root)
    coordinator=InferenceRequestCoordinator(root,backend_key="fixture-backend",
                                           capacity_resolver=lambda:(1,"fixture"))
    pre=ModelPreemptionCoordinator(root)
    sessions={}
    for i,(sid,text) in enumerate(((SID,SECRET),(OTHER,KEEP))):
        mode=case if sid==SID else "cancel"
        state=store.create(config_fingerprint="fixture",model_base_url="http://fixture",session_id=sid)
        wid=workers.create(sid,text).worker_id
        workers.transition(wid,"queued",expected={"created"},event_type="worker_queued")
        workers.transition(wid,"working",expected={"queued"},increment_run_count=True,event_type="worker_started")
        run=sid+":run_"+"1"*12
        def rec(kind,payload):return store.record_event(state,kind,payload)
        rec("turn_started",{"run_id":run,"turn_index":1,"user_text":text})
        rec("message_added",{"message":{"role":"user","content":text,
            "created_at":utc_now_iso(),"name":None,"metadata":{}}})
        req=coordinator.enqueue(session_id=sid,run_id=run,call_id="model_call_"+str(i+1)*12,
            call_kind="action",priority=0,source="worker:"+wid)
        base={"request_id":req.request_id,"call_id":req.call_id,"kind":"action"}
        model={"call_id":req.call_id,"kind":"action","prompt_mode":"standard"}
        request={"prompt":text}
        active=pre.register_active(sid,req.call_id,"action",request)
        rec("inference_request_queued",{**base,"source":req.source,"priority":0,
            "backend_key":req.backend_key,"fair_weight":1.0})
        def start():
            r=coordinator.acquire(req.request_id)
            rec("inference_request_started",{**base,"source":req.source,"priority":0,
                "attempt":r.attempt_count,"queue_wait_seconds":r.queue_wait_seconds,
                "backend_capacity":r.backend_capacity,"capacity_source":r.capacity_source})
            rec("model_request_sent",{**model,"attempt":r.attempt_count,
                "request":request,"budget_report":{}})
        start()
        if mode=="cancel":
            reason=REASON if sid==SID or damage=="cross_reason" else KEEP+" cancellation"
            pre.request_run_cancellation(sid,run,reason=reason)
            rec("model_call_preempted",{**model,"attempt":1,
                "preemption_id":"run_cancellation:"+run,
                "reason":"run_cancellation_requested","request_sha256":active.request_sha256})
            final=coordinator.cancel(req.request_id,reason="local cancellation: "+sid)
            worker_status="canceled"
        else:
            p=pre.request_preemption(sid,MESSAGE,source="communication")
            assert p is not None
            if mode!="failed_before":
                rec("model_call_preempted",{**model,"attempt":1,"preemption_id":p.preemption_id,
                    "request_sha256":active.request_sha256})
                pre.mark_interrupted(p.preemption_id)
            if mode in ("failed_before","failed_after"):
                pre.fail(p.preemption_id,REPLY)
                final=coordinator.fail(req.request_id,error="local failure")
                worker_status="failed"
            elif mode=="invalidated":
                pre.complete(p.preemption_id,target_changed=True,reply=REPLY)
                rec("model_call_replay_invalidated",{**base,"preemption_id":p.preemption_id,
                    "request_sha256":active.request_sha256})
                final=coordinator.supersede(req.request_id,reason="local supersession")
                worker_status="failed"
            elif mode=="replayed":
                pre.complete(p.preemption_id,target_changed=False,reply=REPLY)
                q=coordinator.requeue(req.request_id,reason="fixture historic retry")
                rec("inference_request_requeued",{**base,"attempt":q.attempt_count,
                    "reason":"fixture historic retry"})
                rec("model_call_replayed",{**base,"preemption_id":p.preemption_id,
                    "request_sha256":active.request_sha256,"request":request,
                    "request_json":active.request_json if damage!="replay_bytes" else '{"wrong":"bytes"}'})
                start()
                rec("model_response_received",{**model,"attempt":2,"completion":{"text":text}})
                final=coordinator.complete(req.request_id)
                worker_status="completed"
            else:raise AssertionError(mode)
        rec("inference_request_finished",{**base,"status":final.status,"attempt":final.attempt_count,
            "error":final.error or ""})
        if mode=="cancel":
            if not (sid==SID and damage=="missing_turn"):
                rec("turn_cancelled",{"run_id":run,"reason":"local cancellation: "+sid})
            if not (sid==SID and damage=="pending_cancel"):
                pre.complete_run_cancellation(sid,run)
        elif worker_status=="completed":
            rec("turn_finished",{"run_id":run,"turn_index":1,"assistant_text":text,
                "tool_steps":[],"budget_reports":[]})
        if not (sid==SID and damage=="active"):
            pre.clear_active(sid,req.call_id)
        workers.transition(wid,worker_status,expected={"working"},event_type="worker_"+worker_status,
            result=text if worker_status=="completed" else None,
            error=text if worker_status=="failed" else None)
        if sid==OTHER and damage=="cross_journal":
            rec("error",{"operation":"fixture","error_type":"Fixture","error":REASON})
        sessions[sid]=store.read_history(sid)
        workers.sync_history_references(wid,sid,sessions[sid])
    return root,sessions


def check_projection(tmp_path,root,sessions,expected_table,expected_observation):
    review=build_review(root,sessions)
    before=snapshot(root)
    events,projection,fence=compile_reviewed_execution_projection(root,**review)
    assert projection["version"]==2 and set(projection["records"])==set(read_rows(root))|set(TABLES)
    assert projection["records"]["active_calls"]==[]
    records=projection["records"][expected_table]
    item=next(x for x in records if x["row"]["session_id"]==SID)
    assert item["action"]=="retire" and item["replay_forbidden"] is True
    assert item["observation"]==expected_observation
    assert not set(item["row"])&{"message","reply","source","reason"}
    other=next(x for x in projection["records"]["run_cancellations"] if x["row"]["session_id"]==OTHER)
    raw=coordinator_rows(root)["run_cancellations"]
    assert other["action"]=="retain" and other["row"]==raw[(OTHER,OTHER+":run_"+"1"*12)]
    dest=tmp_path/"projection"
    stage_execution_projection(dest,events,projection,fence)
    exact=snapshot(dest)
    require_execution_projection(dest,ExecutionProjectionFence.from_payload(json.loads(json.dumps(fence.to_payload()))))
    assert snapshot(dest)==exact and snapshot(root)==before
    assert all(t.encode() not in f.read_bytes() for t in (SECRET,REASON,MESSAGE,REPLY)
               for f in dest.rglob("*") if f.is_file())
    assert KEEP in (dest/PROJECTION_FILE).read_text()
    with pytest.raises(RuntimeError,match="quarantined"):ModelPreemptionCoordinator(dest)
    assert snapshot(dest)==exact
    return events,projection,fence


def test_v1_explicitly_limited_coordinator_coverage(tmp_path):
    root,sessions=build(tmp_path)
    before=snapshot(root)
    events,projection,fence=compile_reviewed_execution_projection(root,**build_review(root,sessions,include=False))
    assert projection["version"]==1 and not (set(projection["records"])&set(TABLES))
    assert REASON.encode() in (root/"model_preemption.sqlite3").read_bytes()
    dest=tmp_path/"legacy-projection"
    stage_execution_projection(dest,events,projection,fence)
    require_execution_projection(dest,fence)
    assert snapshot(root)==before


@pytest.mark.parametrize("case,table,observation",[
    ("cancel","run_cancellations","turn_cancellation_recorded"),
    ("failed_before","preemptions","no_interruption_recorded"),
    ("failed_after","preemptions","interruption_recorded"),
    ("invalidated","preemptions","replay_invalidated"),
    ("replayed","preemptions","replay_recorded"),
])
def test_reviewed_coordinator_rows_preserve_only_observed_outcome(tmp_path,case,table,observation):
    root,sessions=build(tmp_path,case)
    check_projection(tmp_path,root,sessions,table,observation)


@pytest.mark.parametrize("damage",["active","pending_cancel","missing_turn","cross_reason",
    "cross_journal","missing_row","stale_review","retain_selected","sidecar","unknown_schema",
    "reversed_time","unknown_session","wrong_run","replay_bytes"])
def test_coordinator_review_refuses_unverified_or_residual_source(tmp_path,damage):
    root,sessions=build(tmp_path,"replayed" if damage=="replay_bytes" else "cancel",damage)
    review=build_review(root,sessions)
    key=(SID,SID+":run_"+"1"*12)
    if damage=="missing_row":
        review["row_dispositions"]=[r for r in review["row_dispositions"] if r.table!="run_cancellations" or r.key!=key]
    elif damage=="retain_selected":
        review["row_dispositions"]=[replace(r,action="retain") if r.table=="run_cancellations" and r.key==key else r for r in review["row_dispositions"]]
    elif damage=="sidecar":
        (root/"model_preemption.sqlite3-wal").touch()
    elif damage in {"stale_review","unknown_schema","reversed_time","unknown_session","wrong_run"}:
        with closing(sqlite3.connect(root/"model_preemption.sqlite3")) as db,db:
            if damage=="stale_review":
                db.execute("UPDATE run_cancellations SET reason='different review' WHERE session_id=?",(SID,))
            elif damage=="unknown_schema":
                db.execute("CREATE TABLE unexpected_extra(payload TEXT)")
            elif damage=="reversed_time":
                db.execute("UPDATE run_cancellations SET updated_at='2000-01-01T00:00:00+00:00' WHERE session_id=?",(SID,))
            elif damage=="unknown_session":
                db.execute("UPDATE run_cancellations SET session_id='session_unreviewed' WHERE session_id=?",(SID,))
            else:
                db.execute("UPDATE run_cancellations SET run_id=? WHERE session_id=?",(SID+":run_"+"f"*12,SID))
        if damage!="stale_review":review=build_review(root,sessions)
    before=snapshot(root)
    with pytest.raises(DeletionCandidateError):
        compile_reviewed_execution_projection(root,**review)
    assert snapshot(root)==before


@pytest.mark.parametrize("damage",["missing_replay_guard","retired_reason","active_row",
    "false_observation","reversed_timestamp","downgrade","unrelated_retired"])
def test_even_new_fence_cannot_admit_invalid_coordinator_shape(tmp_path,damage):
    root,sessions=build(tmp_path)
    events,projection,fence=compile_reviewed_execution_projection(root,**build_review(root,sessions))
    item=next(x for x in projection["records"]["run_cancellations"] if x["row"]["session_id"]==SID)
    if damage=="missing_replay_guard":item.pop("replay_forbidden")
    elif damage=="retired_reason":item["row"]["reason"]=REASON
    elif damage=="active_row":projection["records"]["active_calls"]=[{"action":"retain","row":{"session_id":SID}}]
    elif damage=="false_observation":item["observation"]="replay_recorded"
    elif damage=="reversed_timestamp":item["row"]["updated_at"]="2000-01-01T00:00:00+00:00"
    elif damage=="downgrade":projection["version"]=1
    else:
        other=next(x for x in projection["records"]["run_cancellations"] if x["row"]["session_id"]==OTHER)
        other["action"]="retire";other["row"].pop("reason")
    raw=(json.dumps(projection,sort_keys=True,ensure_ascii=True,separators=(",",":"))+"\n").encode()
    forged=ExecutionProjectionFence(fence.canonical,hashlib.sha256(raw).hexdigest())
    dest=tmp_path/"bad-projection"
    with pytest.raises(DeletionCandidateError):stage_execution_projection(dest,events,projection,forged)
    assert not dest.exists()
