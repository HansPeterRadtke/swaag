"""Private in-process adapter fixture; never a real provider or network action."""
from dataclasses import replace
import os

import pytest

from swaag.history import HistoryStore
from swaag.runtime import AgentRuntime
from swaag.external_tools import RuntimeExternalToolError, RuntimeExternalToolManager
from swaag.tools.builtin import CalculatorTool
from swaag.tools.registry import ToolRegistry
from tests.test_external_tools import DummyRuntimeAdapter
from tests.test_agent_action_loop import FakeModelClient, _action
from tests.test_effectful_tool_dispatch_recovery import InterruptedReceipt

NAME = "dummy_runtime_lookup"
PROVIDER = "dummy:provider"
LINE = b"one isolated adapter fixture effect\n"


class Adapter(DummyRuntimeAdapter):
    def __init__(self,path,mode):
        super().__init__()
        self.path=path
        self.mode=mode
        self.calls=0
        self.on_call=None

    def call(self,tool_name,arguments):
        self.calls+=1
        if self.on_call is not None:
            self.on_call()
        with self.path.open("ab") as f:
            f.write(LINE);f.flush();os.fsync(f.fileno())
        result=super().call(tool_name,arguments)
        if self.mode=="exception":
            raise RuntimeExternalToolError("private adapter failure",evidence={"fixture":"retained"})
        if self.mode=="provider_error":
            return replace(result,is_error=True)
        if self.mode=="wrong_provider":
            return replace(result,provider_id="different:provider")
        if self.mode=="wrong_tool":
            return replace(result,tool_name="different_tool")
        if self.mode=="malformed":
            return replace(result,is_error=0)
        return result


def runtime_for(make_config,adapter,cfg=None,responses=None):
    if responses is None:
        responses=[
            _action(tool_calls=[(NAME,{"key":"alpha"}),("calculator",{"expression":"20+22"})],continue_loop=True),
            _action(message="Fixture completed."),
        ]
    client=FakeModelClient(responses)
    cfg=cfg or make_config(tools__enabled=["calculator"],tools__staged_discovery=False,
        model__context_limit=32000,model__max_retries=0,runtime__completion_evaluation_enabled=False)
    rt=AgentRuntime(cfg,model_client=client,tool_registry=ToolRegistry([CalculatorTool()]))
    rt.runtime_external_tools=RuntimeExternalToolManager([adapter])
    return rt,client


@pytest.mark.parametrize("mode",["exception","provider_error","wrong_provider","wrong_tool","malformed"])
def test_uncertain_external_outcome_stops_further_dispatch(make_config,tmp_path,mode):
    adapter=Adapter(tmp_path/"effect.txt",mode)
    rt,client=runtime_for(make_config,adapter)
    result=rt.run_turn("Perform private fixture calls.")
    assert adapter.path.read_bytes()==LINE and adapter.calls==1
    assert result.termination_reason=="tool_effect_outcome_unknown"
    assert result.tool_results==[] and len(client.requests)==1
    es=rt.history.read_history(result.session_id)
    select=lambda t:[e for e in es if e.type==t]
    call,intent,error=(select(t)[0] for t in ("tool_called","tool_dispatch_intent","tool_error"))
    assert len(select("tool_called"))==1
    assert call.sequence<intent.sequence<error.sequence
    assert len({e.payload["call_id"] for e in (call,intent,error)})==1
    assert all(e.payload["external_provider_id"]==PROVIDER for e in (call,intent,error))
    assert intent.payload["tool_kind"]=="external"
    assert error.payload["tool_effect_outcome_uncertain"] is True
    assert error.payload["error_type"]=="RuntimeExternalToolError"
    if mode=="exception":assert error.payload["evidence"]=={"fixture":"retained"}
    if mode=="wrong_provider":assert error.payload["evidence"]["returned_provider_id"]=="different:provider"
    if mode=="wrong_tool":assert error.payload["evidence"]["returned_tool_name"]=="different_tool"
    assert not select("tool_result")
    assert select("turn_finished")[0].payload["status"]=="failed"
    sid=result.session_id;before=rt.history.history_path(sid).read_bytes()
    fresh,fc=runtime_for(make_config,adapter,cfg=rt.config,responses=[])
    assert fresh.history.has_unresolved_tool_effect(sid)
    assert not fresh.history.has_unresolved_tool_deadline(sid)
    with pytest.raises(ValueError,match="uncertain original tool effect"):
        fresh.run_turn("Inspect",session_id=sid)
    state=fresh.history.rebuild_from_history(sid,write_projections=False)
    with pytest.raises(ValueError,match="uncertain original tool effect"):
        fresh._execute_runtime_external_tool(state,spec=fresh.runtime_external_tools.specs()[0],arguments={"key":"alpha"})
    assert not fc.requests and fresh.history.history_path(sid).read_bytes()==before
    assert adapter.calls==1 and adapter.path.read_bytes()==LINE


def test_success_external_receipt_matches_exact_intent_and_continues(make_config,tmp_path):
    adapter=Adapter(tmp_path/"effect.txt","success")
    rt,client=runtime_for(make_config,adapter)
    result=rt.run_turn("Perform private fixture calls.")
    assert result.termination_reason is None and len(client.requests)==2
    assert [r.tool_name for r in result.tool_results]==[NAME,"calculator"]
    assert adapter.path.read_bytes()==LINE and adapter.calls==1
    es=rt.history.read_history(result.session_id)
    intent=next(e for e in es if e.type=="tool_dispatch_intent")
    receipt=next(e for e in es if e.type=="tool_result" and e.payload["tool_name"]==NAME)
    assert intent.sequence<receipt.sequence
    assert intent.payload["call_id"]==receipt.payload["call_id"]
    assert intent.payload["external_provider_id"]==receipt.payload["external_provider_id"]==PROVIDER
    assert not rt.history.has_unresolved_tool_effect(result.session_id)


def test_external_intent_precedes_adapter_and_missing_receipt_fences(make_config,tmp_path,monkeypatch):
    adapter=Adapter(tmp_path/"effect.txt","success")
    rt,_=runtime_for(make_config,adapter,responses=[])
    state=rt.create_or_load_session()
    sid=state.session_id
    original=rt.history.record_event
    def before_call():
        es=rt.history.read_history(sid)
        assert es[-1].type=="tool_dispatch_intent"
        assert es[-1].payload["external_provider_id"]==PROVIDER
    adapter.on_call=before_call
    def interrupt(state,event_type,payload,**kwargs):
        if event_type=="tool_result":
            raise InterruptedReceipt("external result append interrupted")
        return original(state,event_type,payload,**kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(rt.history,"record_event",interrupt)
        with pytest.raises(InterruptedReceipt):
            rt._execute_runtime_external_tool(state,spec=rt.runtime_external_tools.specs()[0],arguments={"key":"alpha"})
    assert adapter.path.read_bytes()==LINE and adapter.calls==1
    before=rt.history.history_path(sid).read_bytes()
    fresh,fc=runtime_for(make_config,adapter,cfg=rt.config,responses=[])
    assert fresh.history.has_unresolved_tool_effect(sid)
    with pytest.raises(ValueError,match="uncertain original tool effect"):
        fresh.run_turn("Inspect",session_id=sid)
    assert not fc.requests and fresh.history.history_path(sid).read_bytes()==before


@pytest.mark.parametrize("mode",["missing","wrong_provider","wrong_executor","error","success","legacy"])
def test_canonical_external_receipt_identity(make_config,mode):
    h=HistoryStore(make_config().sessions.root);s=h.create(config_fingerprint="fixture",model_base_url="http://fixture")
    p={"call_id":"tool_call_fixture","tool_name":NAME,"external_provider_id":PROVIDER,"executor":"external_runtime"}
    h.record_event(s,"tool_called",{**p,"tool_input":{}})
    if mode!="legacy":
        h.record_event(s,"tool_dispatch_intent",{**p,"tool_kind":"external"})
    if mode in {"success","wrong_provider","wrong_executor"}:
        r={**p,"raw_input":{},"validated_input":{},"output":{}}
        if mode=="wrong_provider":r["external_provider_id"]="wrong:provider"
        if mode=="wrong_executor":r["executor"]="different"
        h.record_event(s,"tool_result",r)
    elif mode=="error":
        h.record_event(s,"tool_error",{**p,"tool_input":{},"error":"unknown","error_type":"FixtureError"})
    before=h.history_path(s.session_id).read_bytes()
    with h._sqlite_connect() as db:
        db.execute("DELETE FROM events WHERE session_id=? AND event_type='tool_dispatch_intent'",(s.session_id,))
        db.commit()
    assert HistoryStore(h.root).has_unresolved_tool_effect(s.session_id) is (mode not in {"success","legacy"})
    assert h.history_path(s.session_id).read_bytes()==before


def test_changed_catalog_rejected_before_dispatch(make_config,tmp_path):
    adapter=Adapter(tmp_path/"effect.txt","success")
    rt,_=runtime_for(make_config,adapter,responses=[])
    state=rt.create_or_load_session()
    spec=rt.runtime_external_tools.specs()[0]
    stale=replace(spec,metadata={**spec.metadata,"external_provider_id":"wrong:provider"})
    before=rt.history.history_path(state.session_id).read_bytes()
    with pytest.raises(ValueError,match="catalog binding changed"):
        rt._execute_runtime_external_tool(state,spec=stale,arguments={"key":"alpha"})
    assert not adapter.path.exists() and adapter.calls==0
    assert rt.history.history_path(state.session_id).read_bytes()==before
