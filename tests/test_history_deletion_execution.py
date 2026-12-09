"""Real SQLite/journal fixtures; no model, external calls or actual user deletion."""
from contextlib import closing
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sqlite3

import pytest

from swaag.history import HistoryStore, HistoryDeletionGapError
from swaag.history_deletion_candidate import EventDisposition, DeletionCandidateError
from swaag.history_deletion_execution import (
    ExecutionProjectionFence, ExecutionRowReview, JournalReview, PROJECTION_FILE,
    compile_reviewed_execution_projection, require_execution_projection, stage_execution_projection,
)
from swaag.inference import InferenceRequestCoordinator
from swaag.workers import WorkerStore
from swaag.utils import utc_now_iso

SID="session_selected"
OTHER="session_independent"
ERASE="SYNTHETIC_SELECTED_PRIVATE_OBJECTIVE_73C1"
ERROR="SYNTHETIC_SELECTED_PRIVATE_ERROR_B972"
KEEP="SYNTHETIC_UNRELATED_RECORD_E23B"
DELETION="deletion_"+"ae"*16
TABLES={
    "workers.sqlite3":{"workers":("worker_id",),"worker_events":("worker_id","sequence"),
        "worker_history_cursors":("worker_id",),"worker_history_links":("worker_id","session_id","history_sequence")},
    "inference_requests.sqlite3":{"inference_requests":("request_id",),"inference_fair_state":("backend_key","source")},
}


def digest(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True,ensure_ascii=True,separators=(",",":")).encode()).hexdigest()


def snapshot(root):
    return {str(p.relative_to(root)):(p.stat().st_mode,p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ctime_ns,
            hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None)
            for p in (root,*root.rglob("*"))}


def read_rows(root):
    output={}
    for filename,tables in TABLES.items():
        with closing(sqlite3.connect((root/filename).as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
            db.row_factory=sqlite3.Row
            for table,keys in tables.items():
                output[table]={tuple(r[k] for k in keys):dict(r)
                               for r in db.execute("SELECT * FROM "+table+" ORDER BY "+",".join(keys))}
    return output


def build(tmp_path, *, cross_copy=None, unresolved=False, no_dispatch=False, explicit_no_send=False):
    root=tmp_path/"original"
    store=HistoryStore(root)
    workers=WorkerStore(root)
    coordinator=InferenceRequestCoordinator(root,backend_key="fixture-backend",
                                             capacity_resolver=lambda:(1,"fixture"))
    source={}
    wids={}
    removed=set()
    selected=None
    for i,(sid,text) in enumerate(((SID,ERASE),(OTHER,KEEP))):
        state=store.create(config_fingerprint="fixture",model_base_url="http://fixture",session_id=sid)
        worker=workers.create(sid,text)
        wid=worker.worker_id
        wids[sid]=wid
        workers.transition(wid,"queued",expected={"created"},event_type="worker_queued")
        workers.transition(wid,"working",expected={"queued"},increment_run_count=True,event_type="worker_started")
        def record(kind,payload,retire=False):
            event=store.record_event(state,kind,payload)
            if sid==SID and retire:
                removed.add(event.sequence)
            return event
        def status(text,retire=False,metadata=None):
            return record("agent_status",{"action_index":1,"situation":text,"action":text,
                         "reason":text,"importance":"normal","importance_rank":1,**(metadata or {})},retire)
        status("Independent prefix.")
        msg=record("message_added",{"message":{"role":"user","content":text,"created_at":utc_now_iso(),
                    "name":None,"metadata":{}}},True)
        if sid==SID:selected=msg.sequence
        status(text,True)
        status("Unrelated later observation.")
        request=coordinator.enqueue(session_id=sid,run_id=sid+":run_"+"1"*12,
            call_id="model_call_"+str(i+1)*12,call_kind="action",priority=0,
            source="worker:"+wid)
        base={"request_id":request.request_id,"call_id":request.call_id,"kind":request.call_kind}
        record("inference_request_queued",{**base,"source":request.source,"priority":0,
                     "backend_key":request.backend_key,"fair_weight":1.0})
        running=coordinator.acquire(request.request_id)
        record("inference_request_started",{**base,"source":request.source,"priority":0,
             "attempt":running.attempt_count,"queue_wait_seconds":running.queue_wait_seconds,
             "backend_capacity":running.backend_capacity,"capacity_source":running.capacity_source})
        if sid!=SID or not no_dispatch:
            record("model_request_sent",{"call_id":request.call_id,"kind":"action","prompt_mode":"standard",
                     "attempt":1,"request":{"prompt":text},"budget_report":{}},True)
        if sid==SID:
            if not unresolved and not no_dispatch:
                record("model_call_failed",{"call_id":request.call_id,"kind":"action","prompt_mode":"standard",
                    "attempt":1,"error":ERROR,"error_type":"FixtureUnknown",
                    "model_http_request_sent":False if explicit_no_send else "unknown",
                    "provider_effect_uncertain":not explicit_no_send,
                    "automatic_retry_suppressed":not explicit_no_send},True)
            terminal=coordinator.fail(request.request_id,error=ERROR)
            workers.transition(wid,"failed",expected={"working"},error=ERROR,event_type="worker_failed")
        else:
            record("model_response_received",{"call_id":request.call_id,"kind":"action","prompt_mode":"standard",
                   "attempt":1,"completion":{"text":KEEP}},True)
            terminal=coordinator.complete(request.request_id)
            workers.transition(wid,"completed",expected={"working"},result=KEEP,event_type="worker_completed")
        record("inference_request_finished",{**base,"status":terminal.status,
                   "attempt":terminal.attempt_count,"error":ERROR if sid==SID else ""},True)
        if sid==OTHER and cross_copy=="text":
            record("error",{"operation":"fixture","error_type":"Fixture","error":ERASE})
        if sid==OTHER and cross_copy=="structured":
            record("error",{"operation":"fixture","error_type":"Fixture","error":"cross-session",
                   "details":{"session_id":SID,"history_sequence":selected}})
        if sid==OTHER and cross_copy=="derivative":
            workers.append_event(wid,"worker_diagnostic",{"error":ERROR})
        source[sid]=store.read_history(sid)
        workers.sync_history_references(wid,sid,source[sid])
    # Original journal and DB connections were closed by actual store APIs.
    rows=read_rows(root)
    def action(table,row):
        if table=="inference_fair_state":return "retain"
        sid=row.get("session_id")
        if table=="worker_events":
            sid=SID if row["worker_id"]==wids[SID] else OTHER
        if sid!=SID:return "retain"
        if table in {"workers","inference_requests"}:return "retire"
        if table=="worker_history_cursors":return "retain"
        if table=="worker_history_links":
            seq=row["history_sequence"]
        elif row["event_type"]=="worker_history_event":
            seq=json.loads(row["payload_json"])["history_sequence"]
        else:
            return "retire" if row["event_type"] in {"worker_created","worker_failed"} else "retain"
        return "retire" if seq in removed else ("rebind" if seq>=min(removed) else "retain")
    dispositions=[ExecutionRowReview(table,key,digest(row),action(table,row))
                  for table,records in rows.items() for key,row in records.items()]
    review={"journals":[JournalReview(sid,len(events),events[-1].hash) for sid,events in source.items()],
            "selected_session_id":SID,"deletion_id":DELETION,
            "event_dispositions":[EventDisposition(e.sequence,e.hash,e.sequence in removed) for e in source[SID]],
            "selected_message_sequences":[selected],"row_dispositions":dispositions}
    return root,review,rows,source,wids


def refresh_rows(root,review):
    rows=read_rows(root)
    review["row_dispositions"]=[replace(r,expected_sha256=digest(rows[r.table][r.key]))
        for r in review["row_dispositions"] if r.key in rows[r.table]]
    return rows


@pytest.mark.parametrize("unresolved",[False,True])
def test_reviewed_projection_retains_unrelated_rows_and_preserves_no_replay(tmp_path,unresolved):
    root,review,rows,source,wids=build(tmp_path,unresolved=unresolved)
    before=snapshot(root)
    events,projection,fence=compile_reviewed_execution_projection(root,**review)
    assert snapshot(root)==before
    dest=tmp_path/"projection"
    stage_execution_projection(dest,events,projection,fence)
    actual=json.loads((dest/PROJECTION_FILE).read_bytes())
    independent=ExecutionProjectionFence.from_payload(json.loads(json.dumps(fence.to_payload())))
    assert actual==projection and independent==fence
    assert actual["other_journals"]==[{"session_id":OTHER,"event_count":len(source[OTHER]),"tail_sha256":source[OTHER][-1].hash}]
    for table,records in rows.items():
        keys=next(t[table] for t in TABLES.values() if table in t)
        projected={tuple(e["row"][k] for k in keys):e for e in actual["records"][table]}
        assert projected.keys()==records.keys()
        for key,row in records.items():
            disposition=next(d for d in review["row_dispositions"] if d.table==table and d.key==key)
            item=projected[key]
            assert item["action"]==disposition.action
            if disposition.action=="retain":
                assert item["row"]==row
            elif disposition.action=="rebind":
                seq=row["history_sequence"] if table=="worker_history_links" else json.loads(row["payload_json"])["history_sequence"]
                event=events[seq-1]
                assert event.hash!=source[SID][seq-1].hash
                new=item["row"] if table=="worker_history_links" else json.loads(item["row"]["payload_json"])
                assert new["history_event_hash"]==event.hash and new["history_event_id"]==event.id
            else:
                assert disposition.expected_sha256 not in (dest/PROJECTION_FILE).read_text()
    worker=next(x for x in actual["records"]["workers"] if x["row"]["worker_id"]==wids[SID])
    assert worker["row"]["status"]=="failed" and worker["row"]["run_count"]==1
    assert {"objective","result","error"}.isdisjoint(worker["row"])
    request=next(x for x in actual["records"]["inference_requests"] if x["row"]["session_id"]==SID)
    original=next(r for r in rows["inference_requests"].values() if r["session_id"]==SID)
    assert request["row"]["call_id"]==original["call_id"] and request["row"]["status"]=="failed"
    assert request["replay_forbidden"] is True
    assert request["attempt_observations"]==[{"attempt":1,"observation":
        "unresolved_original" if unresolved else "failure_requiring_conservative_reconciliation"}]
    assert "error" not in request["row"]
    for path in dest.rglob("*"):
        if path.is_file():
            assert ERASE.encode() not in path.read_bytes() and ERROR.encode() not in path.read_bytes()
    staged=snapshot(dest)
    require_execution_projection(dest,independent)
    assert snapshot(dest)==staged and snapshot(root)==before
    with pytest.raises(RuntimeError,match="quarantined"):WorkerStore(dest)
    with pytest.raises(RuntimeError,match="quarantined"):
        InferenceRequestCoordinator(dest,backend_key="fixture",capacity_resolver=lambda:(1,"fixture"))
    with pytest.raises(HistoryDeletionGapError):HistoryStore(dest).rebuild_from_history(SID)
    assert snapshot(dest)==staged


@pytest.mark.parametrize("damage",[
    "missing_row","duplicate_row","stale_row","missing_journal","stale_journal",
    "unrelated_retire","shared_retire","missing_rebind","missing_gap",
    "link_hash","cursor","worker_outcome","inference_outcome","extra_schema",
    "sidecar","active_run","orphan_reference","hidden_journal",
    "worker_route","worker_modes","worker_weight","inference_error","inference_worker",
])
def test_review_refuses_incomplete_or_inconsistent_originals(tmp_path,damage):
    root,review,rows,source,wids=build(tmp_path)
    items=review["row_dispositions"]
    if damage=="missing_row":items.pop()
    elif damage=="duplicate_row":items.append(items[0])
    elif damage=="stale_row":items[0]=replace(items[0],expected_sha256="0"*64)
    elif damage=="missing_journal":review["journals"].pop()
    elif damage=="stale_journal":review["journals"][0]=replace(review["journals"][0],tail_sha256="0"*64)
    elif damage in {"unrelated_retire","shared_retire","missing_rebind","missing_gap"}:
        if damage=="unrelated_retire":predicate=lambda r:r.table=="workers" and r.key==(wids[OTHER],)
        elif damage=="shared_retire":predicate=lambda r:r.table=="inference_fair_state"
        elif damage=="missing_rebind":predicate=lambda r:r.table=="worker_history_links" and r.action=="rebind"
        else:predicate=lambda r:r.table=="worker_history_links" and r.action=="retire"
        i=next(i for i,r in enumerate(items) if predicate(r))
        items[i]=replace(items[i],action="retire" if damage.endswith("retire") else "retain")
    elif damage=="sidecar":(root/"workers.sqlite3-wal").touch()
    elif damage=="active_run":(root/SID/"active_run.json").write_text("{}")
    elif damage=="hidden_journal":
        HistoryStore(root).create(config_fingerprint="fixture",model_base_url="http://fixture",session_id="hidden_conversation")
    else:
        db_name="inference_requests.sqlite3" if damage in {"inference_outcome","inference_error","inference_worker"} else "workers.sqlite3"
        with closing(sqlite3.connect(root/db_name)) as db,db:
            if damage=="link_hash":db.execute("UPDATE worker_history_links SET history_event_hash=?",("f"*64,))
            elif damage=="cursor":db.execute("DELETE FROM worker_history_links WHERE worker_id=?",(wids[SID],))
            elif damage=="worker_outcome":db.execute("UPDATE workers SET result='inconsistent' WHERE worker_id=?",(wids[SID],))
            elif damage=="inference_outcome":db.execute("UPDATE inference_requests SET status='completed' WHERE session_id=?",(SID,))
            elif damage=="extra_schema":db.execute("CREATE TABLE unknown_payload(content TEXT)")
            elif damage=="orphan_reference":db.execute("DELETE FROM worker_events WHERE event_type='worker_history_event'")
            elif damage=="worker_route":db.execute("UPDATE workers SET model_key='wrong' WHERE worker_id=?",(wids[SID],))
            elif damage=="worker_modes":db.execute("UPDATE workers SET presentation_modes_json='[true]' WHERE worker_id=?",(wids[SID],))
            elif damage=="worker_weight":db.execute("UPDATE workers SET inference_weight=2 WHERE worker_id=?",(wids[SID],))
            elif damage=="inference_error":db.execute("UPDATE inference_requests SET error='inconsistent' WHERE session_id=?",(SID,))
            elif damage=="inference_worker":db.execute("UPDATE inference_requests SET source=? WHERE session_id=?",("worker:"+wids[OTHER],SID))
        refresh_rows(root,review)
    before=snapshot(root)
    with pytest.raises(DeletionCandidateError):compile_reviewed_execution_projection(root,**review)
    assert snapshot(root)==before


@pytest.mark.parametrize("mode",["text","structured","derivative"])
def test_known_cross_session_copies_are_not_silently_discarded(tmp_path,mode):
    root,review,*_=build(tmp_path,cross_copy=mode)
    before=snapshot(root)
    with pytest.raises(DeletionCandidateError):compile_reviewed_execution_projection(root,**review)
    assert snapshot(root)==before


@pytest.mark.parametrize("damage",["edited","extra_file","missing_file","old_journal","hardlink"])
def test_projection_readback_refuses_rollback_or_extra_content(tmp_path,damage):
    root,review,*_=build(tmp_path)
    events,projection,fence=compile_reviewed_execution_projection(root,**review)
    dest=tmp_path/"projection"
    stage_execution_projection(dest,events,projection,fence)
    path=dest/PROJECTION_FILE
    if damage=="edited":path.write_text(path.read_text().replace('"status":"failed"','"status":"completed"'))
    elif damage=="extra_file":(dest/"workers.sqlite3").write_text(ERASE)
    elif damage=="missing_file":path.unlink()
    elif damage=="old_journal":(dest/SID/"complete_history.jsonl").write_bytes((root/SID/"complete_history.jsonl").read_bytes())
    else:
        import os
        os.link(path,tmp_path/"external-copy")
    before=snapshot(dest)
    with pytest.raises(DeletionCandidateError):require_execution_projection(dest,fence)
    assert snapshot(dest)==before


def test_started_without_dispatch_record_is_not_proof_of_no_effect(tmp_path):
    root,review,*_=build(tmp_path,no_dispatch=True)
    _,projection,_=compile_reviewed_execution_projection(root,**review)
    entry=next(x for x in projection["records"]["inference_requests"] if x["row"]["session_id"]==SID)
    assert entry["attempt_observations"]==[{"attempt":1,"observation":"no_dispatch_recorded"}]
    assert entry["replay_forbidden"] is True and entry["row"]["status"]=="failed"


def test_explicit_no_send_is_distinct_from_unknown_effect(tmp_path):
    root,review,*_=build(tmp_path,explicit_no_send=True)
    _,projection,_=compile_reviewed_execution_projection(root,**review)
    entry=next(x for x in projection["records"]["inference_requests"] if x["row"]["session_id"]==SID)
    assert entry["attempt_observations"]==[{"attempt":1,"observation":"explicit_no_send_failure"}]
    assert entry["replay_forbidden"] is True


def test_actual_worker_runtime_journals_support_complete_review(tmp_path,make_config):
    """Actual controller and worker lifecycle, with deterministic local model clients."""
    from swaag.model import ModelInferenceEffectUncertainError
    from swaag.runtime import AgentRuntime
    from swaag.workers import WorkerManager
    from tests.test_workers import _WorkerClient, _action
    class Client(_WorkerClient):
        def __init__(self):self.calls=[]
        def send_completion(self,payload,**kwargs):
            if ERASE in payload["prompt"]:
                self.calls.append("selected")
                raise ModelInferenceEffectUncertainError(ERROR)
            self.calls.append("independent")
            return self.result(payload,_action(KEEP))
    root=tmp_path/"runtime-original"
    cfg=make_config(sessions__root=root,model__context_limit=32_000,model__max_retries=0)
    client=Client()
    runtime=AgentRuntime(cfg,model_client=client)
    manager=WorkerManager(runtime,max_workers=1)
    records=[]
    try:
        for text,expected in ((ERASE,"failed"),(KEEP,"completed")):
            worker=manager.create(text)
            manager.start(worker.worker_id)
            terminal=manager.wait(worker.worker_id,timeout_seconds=15)
            assert terminal.status==expected
            manager.events(worker.worker_id)
            records.append(terminal)
    finally:
        manager.shutdown(wait=True)
    assert client.calls==["selected","independent"]
    selected,independent=records
    sources={w.session_id:runtime.history.read_history(w.session_id) for w in records}
    original=sources[selected.session_id]
    # The fixture has exactly one selected synthetic turn. Its entire
    # generated derivative chain is deliberately reviewed for retirement.
    retired={e.sequence for e in original if e.sequence>1}
    selected_messages=[e.sequence for e in original if e.sequence in retired and e.type=="message_added"
        and e.payload["message"]["role"] in {"user","assistant"}
        and not e.payload["message"].get("metadata",{}).get("internal_action")]
    assert len(selected_messages)==1
    rows=read_rows(root)
    review=[]
    for table,values in rows.items():
        for key,row in values.items():
            owned=row.get("session_id")==selected.session_id or (
                table=="worker_events" and row["worker_id"]==selected.worker_id)
            action="retire" if owned and table not in {"worker_history_cursors","inference_fair_state"} else "retain"
            review.append(ExecutionRowReview(table,key,digest(row),action))
    before=snapshot(root)
    events,projection,fence=compile_reviewed_execution_projection(root,
        journals=[JournalReview(sid,len(e),e[-1].hash) for sid,e in sources.items()],
        selected_session_id=selected.session_id,deletion_id=DELETION,
        event_dispositions=[EventDisposition(e.sequence,e.hash,e.sequence in retired) for e in original],
        selected_message_sequences=selected_messages,row_dispositions=review)
    dest=tmp_path/"runtime-projection"
    stage_execution_projection(dest,events,projection,fence)
    actual=json.loads((dest/PROJECTION_FILE).read_bytes())
    for item in actual["records"]["inference_requests"]:
        assert item["replay_forbidden"] is True
        assert item["row"]["status"]==("failed" if item["row"]["session_id"]==selected.session_id else "completed")
    assert snapshot(root)==before and client.calls==["selected","independent"]
    assert ERASE.encode() not in (dest/PROJECTION_FILE).read_bytes()
    assert KEEP.encode() in (dest/PROJECTION_FILE).read_bytes()
    require_execution_projection(dest,fence)


@pytest.mark.parametrize("damage",["retired_payload","missing_no_replay","invalid_attempt","extra_entry","retired_shared"])
def test_even_new_local_fence_cannot_admit_unsupported_projection_shape(tmp_path,damage):
    root,review,*_=build(tmp_path)
    events,projection,fence=compile_reviewed_execution_projection(root,**review)
    selected=next(x for x in projection["records"]["inference_requests"] if x["row"]["session_id"]==SID)
    if damage=="retired_payload":selected["row"]["error"]=ERROR
    elif damage=="missing_no_replay":selected.pop("replay_forbidden")
    elif damage=="invalid_attempt":selected["attempt_observations"][0]["attempt"]=True
    elif damage=="extra_entry":selected["unreviewed"]=ERASE
    else:projection["records"]["inference_fair_state"][0]["action"]="retire"
    raw=(json.dumps(projection,sort_keys=True,ensure_ascii=True,separators=(",",":"))+"\n").encode()
    forged=ExecutionProjectionFence(fence.canonical,hashlib.sha256(raw).hexdigest())
    dest=tmp_path/"projection"
    with pytest.raises(DeletionCandidateError):stage_execution_projection(dest,events,projection,forged)
    assert not dest.exists()


def test_excessive_original_attempt_count_is_refused_before_allocation(tmp_path):
    root,review,*_=build(tmp_path)
    with closing(sqlite3.connect(root/"inference_requests.sqlite3")) as db,db:
        db.execute("UPDATE inference_requests SET attempt_count=9223372036854775807 WHERE session_id=?",(SID,))
    refresh_rows(root,review)
    before=snapshot(root)
    with pytest.raises(DeletionCandidateError):compile_reviewed_execution_projection(root,**review)
    assert snapshot(root)==before
