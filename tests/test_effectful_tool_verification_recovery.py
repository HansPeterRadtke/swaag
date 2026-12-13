"""A returned negative verifier does not authorize another state-changing action."""
import pytest

from swaag.history import HistoryStore
from swaag.runtime import AgentRuntime
from swaag.tools.builtin import CalculatorTool
from swaag.tools.registry import ToolRegistry
from swaag.workers import WorkerManager
from tests.test_agent_action_loop import FakeModelClient, _action
from tests.test_effectful_tool_deadline import config_for
from tests.test_effectful_tool_dispatch_recovery import AppendFixture, InterruptedReceipt

LINE=b"one actual private fixture effect\n"

class UnverifiedAppend(AppendFixture):
    def __init__(self,path,mode="negative"):
        super().__init__(path,kind="side_effect")
        self.mode=mode

    def verify_effect(self,result,environment):
        if self.mode=="exception":
            raise OSError("fixture verification unavailable")
        return {"negative":False,"truthy":"not a verified boolean",
                "success":True}[self.mode], {"observation":"fixture verifier result"}

def make_runtime(make_config,tool,*,cfg=None,responses=None):
    if responses is None:
        responses=[
            _action(message="I will perform the isolated fixture.",
                    tool_calls=[(tool.name,{}),("calculator",{"expression":"20+22"})],
                    continue_loop=True),
            _action(message="Fixture continuation completed."),
        ]
    client=FakeModelClient(responses)
    return AgentRuntime(cfg or config_for(make_config,tool),model_client=client,
                        tool_registry=ToolRegistry([tool,CalculatorTool()])),client

@pytest.mark.parametrize("mode",["negative","exception","truthy"])
def test_negative_verifier_stops_later_tool_and_model(make_config,tmp_path,mode):
    tool=UnverifiedAppend(tmp_path/"effect.txt",mode)
    rt,client=make_runtime(make_config,tool)
    result=rt.run_turn("Perform private fixture calls.")
    assert tool.path.read_bytes()==LINE and tool.calls==1
    assert result.termination_reason=="tool_effect_outcome_unknown"
    assert result.tool_results==[] and len(client.requests)==1
    assert "deadline" not in result.assistant_text
    es=rt.history.read_history(result.session_id)
    select=lambda t:[e for e in es if e.type==t]
    called,intent,failed,error=(select(t)[0] for t in
        ("tool_called","tool_dispatch_intent","tool_effect_verification_failed","tool_error"))
    assert len(select("tool_called"))==1
    assert called.sequence<intent.sequence<failed.sequence<error.sequence
    assert len({e.payload["call_id"] for e in (called,intent,failed,error)})==1
    assert failed.payload["tool_effect_outcome_uncertain"] is True
    assert error.payload["tool_effect_outcome_uncertain"] is True
    assert error.payload["error_type"]=="ToolEffectVerificationError"
    assert failed.payload["evidence"]==error.payload["evidence"]
    assert not select("tool_result") and not select("tool_invocation_failed_recoverably")
    assert select("turn_finished")[0].payload["status"]=="failed"
    sid=result.session_id;before=rt.history.history_path(sid).read_bytes()
    fresh,fc=make_runtime(make_config,tool,cfg=rt.config,responses=[])
    assert fresh.history.has_unresolved_tool_effect(sid)
    assert not fresh.history.has_unresolved_tool_deadline(sid)
    with pytest.raises(ValueError,match="uncertain original tool effect"):
        fresh.execute_tool_once("calculator",{"expression":"1+1"},session_id=sid)
    with pytest.raises(ValueError,match="uncertain original tool effect"):
        fresh.run_turn("Inspect",session_id=sid)
    assert not fc.requests and fresh.history.history_path(sid).read_bytes()==before
    assert tool.calls==1 and tool.path.read_bytes()==LINE

def test_successful_verifier_preserves_normal_continuation(make_config,tmp_path):
    tool=UnverifiedAppend(tmp_path/"effect.txt","success")
    rt,client=make_runtime(make_config,tool)
    result=rt.run_turn("Perform private fixture calls.")
    assert result.termination_reason is None and len(client.requests)==2
    assert [r.tool_name for r in result.tool_results]==[tool.name,"calculator"]
    assert result.tool_results[1].output["result"]==42
    assert not rt.history.has_unresolved_tool_effect(result.session_id)
    assert tool.path.read_bytes()==LINE and tool.calls==1

def test_failed_verifier_event_is_durable_before_error_receipt(make_config,tmp_path,monkeypatch):
    tool=UnverifiedAppend(tmp_path/"effect.txt")
    rt,_=make_runtime(make_config,tool,responses=[])
    sid=rt.create_or_load_session().session_id
    original=rt.history.record_event
    def interrupt(state,event_type,payload,**kwargs):
        if event_type=="tool_error":
            raise InterruptedReceipt("error receipt interrupted")
        return original(state,event_type,payload,**kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(rt.history,"record_event",interrupt)
        with pytest.raises(InterruptedReceipt,match="error receipt"):
            rt.execute_tool_once(tool.name,{},session_id=sid)
    before=rt.history.history_path(sid).read_bytes()
    es=rt.history.read_history(sid)
    assert es[-1].type=="tool_effect_verification_failed"
    assert es[-1].payload["tool_effect_outcome_uncertain"] is True
    assert tool.path.read_bytes()==LINE and tool.calls==1
    fresh,fc=make_runtime(make_config,tool,cfg=rt.config,responses=[])
    assert fresh.history.has_unresolved_tool_effect(sid)
    with pytest.raises(ValueError,match="uncertain original tool effect"):
        fresh.execute_tool_once("calculator",{"expression":"1+1"},session_id=sid)
    assert not fc.requests and fresh.history.history_path(sid).read_bytes()==before

@pytest.mark.parametrize("later",["error","result"])
def test_prior_threaded_negative_verifier_is_not_cleared_by_receipt(make_config,later):
    cfg=make_config();h=HistoryStore(cfg.sessions.root)
    s=h.create(config_fingerprint="fixture",model_base_url="http://fixture")
    p={"call_id":"tool_call_fixture","tool_name":"fixture"}
    h.record_event(s,"tool_called",{**p,"tool_input":{}})
    h.record_event(s,"tool_dispatch_intent",{**p,"tool_kind":"side_effect"})
    # Older, already persisted explicit negative verifier with no flag.
    h.record_event(s,"tool_effect_verification_failed",{**p,"evidence":{"reason":"fixture mismatch"}})
    if later=="error":
        h.record_event(s,"tool_error",{**p,"tool_input":{},"error":"mismatch","error_type":"ToolEffectVerificationError"})
    else:
        h.record_event(s,"tool_result",{**p,"raw_input":{},"validated_input":{},"output":{"ok":True}})
    before=h.history_path(s.session_id).read_bytes()
    # Derived index is not the authority.
    with h._sqlite_connect() as db:
        db.execute("DELETE FROM events WHERE session_id=? AND event_type='tool_effect_verification_failed'",(s.session_id,))
        db.commit()
    assert HistoryStore(cfg.sessions.root).has_unresolved_tool_effect(s.session_id)
    assert h.history_path(s.session_id).read_bytes()==before

def test_worker_negative_verifier_preserves_pending_control(make_config,tmp_path):
    tool=UnverifiedAppend(tmp_path/"effect.txt")
    rt,client=make_runtime(make_config,tool)
    tool.on_execute=lambda context:rt.history.enqueue_control_message(
        context.session_state.session_id,"Pending distinct direction.",
        control_id="verify_pending",source="worker_control")
    mgr=WorkerManager(rt,max_workers=1)
    w=mgr.create("Perform private fixture calls.")
    try:
        mgr.start(w.worker_id)
        final=mgr.wait(w.worker_id,timeout_seconds=15)
        assert final.status=="failed" and final.run_count==1
        assert final.error=="Incomplete bounded agent turn: tool_effect_outcome_unknown"
        assert len(client.requests)==1 and tool.calls==1
        assert [x["control_id"] for x in rt.history.list_pending_control_messages(w.session_id)]==["verify_pending"]
        assert not any(e.event_type=="worker_control_continuation_started" for e in mgr.events(w.worker_id))
    finally:mgr.shutdown(wait=True)
    fresh,fc=make_runtime(make_config,tool,cfg=rt.config,responses=[])
    mgr=WorkerManager(fresh,max_workers=1)
    try:
        before=fresh.history.history_path(w.session_id).read_bytes()
        with pytest.raises(ValueError,match="uncertain original tool effect"):mgr.resume(w.worker_id)
        assert not fc.requests and tool.calls==1 and tool.path.read_bytes()==LINE
        assert fresh.history.history_path(w.session_id).read_bytes()==before
    finally:mgr.shutdown(wait=True)

def test_orchestrator_does_not_advance_plans_after_failed_effect(make_config,tmp_path,monkeypatch):
    from swaag.communication import CommunicationService
    tool=UnverifiedAppend(tmp_path/"effect.txt")
    rt,client=make_runtime(make_config,tool)
    rt.config.communication.fast_initial_reply=False
    rt.config.communication.early_tool_acknowledgement=False
    service=CommunicationService(rt,orchestrator_runtime=rt)
    advances=[]
    monkeypatch.setattr(service.orchestration,"advance_active_plans",lambda:advances.append(tool.calls))
    try:
        reply=service.orchestrator_message("Perform private fixture calls.")
        assert "could not be verified" in reply["answer"]
        assert advances==[0] and tool.calls==1 and len(client.requests)==1
        assert tool.path.read_bytes()==LINE
        assert rt.history.has_unresolved_tool_effect(reply["session_id"])
    finally:service.close()
