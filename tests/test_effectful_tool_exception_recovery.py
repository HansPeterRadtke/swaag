"""Returned errors after actual local side effects do not authorize replay."""
from concurrent.futures import Future
from dataclasses import replace

import pytest

from swaag.runtime import AgentRuntime
from swaag.tools.base import ToolDeadlineExceeded, ToolExecutionError, ToolValidationError
from swaag.tools.builtin import CalculatorTool
from swaag.tools.registry import ToolRegistry
from tests.test_agent_action_loop import FakeModelClient, _action
from tests.test_effectful_tool_deadline import config_for
from tests.test_effectful_tool_dispatch_recovery import AppendFixture

LINE = b"one actual private fixture effect\n"
REASON = "exception_after_side_effect_dispatch_intent"


class EffectThenFailure(AppendFixture):
    output_schema = {"type":"object","properties":{"ok":{"type":"boolean"}},
                     "required":["ok"],"additionalProperties":False}

    def __init__(self,path,mode,*,kind="side_effect"):
        super().__init__(path,kind=kind)
        self.mode=mode

    def validate(self,raw_input):
        if self.mode=="prevalidation":
            raise ToolValidationError("fixture refused before dispatch")
        return super().validate(raw_input)

    def execute(self,validated_input,context):
        result=super().execute(validated_input,context)
        if self.mode=="oserror":
            raise OSError("fixture error after actual private effect")
        if self.mode=="timeout":
            raise TimeoutError("fixture tool-origin timeout after effect")
        if self.mode=="structured":
            raise ToolExecutionError("fixture structured failure after effect",
                error_type="FixtureError",evidence={"private_observation":"retained"})
        if self.mode=="invalid_result":
            return {"ok":True}
        if self.mode=="invalid_output":
            return replace(result,output={"ok":"not boolean"})
        if self.mode=="callable_deadline":
            # The callable is not the waiting controller. Its exception
            # cannot establish that Future.cancel() succeeded before start.
            raise ToolDeadlineExceeded(self.name,timeout_seconds=1,
                 tool_kind="side_effect",canceled_before_start=True)
        return result


def make_runtime(make_config,tool,*,cfg=None,responses=None):
    if responses is None:
        responses=[
            _action(message="I will perform private fixture calls.",
                    tool_calls=[(tool.name,{}),("calculator",{"expression":"20+22"})],
                    continue_loop=True),
            _action(message="Fixture continuation completed."),
        ]
    client=FakeModelClient(responses)
    return AgentRuntime(cfg or config_for(make_config,tool),model_client=client,
                        tool_registry=ToolRegistry([tool,CalculatorTool()])),client


@pytest.mark.parametrize("mode,error_type",[
    ("oserror","OSError"),("timeout","TimeoutError"),("structured","FixtureError"),
    ("invalid_result","TypeError"),("invalid_output","ToolValidationError"),
    ("callable_deadline","ToolDeadlineExceeded"),
])
def test_exception_after_effect_blocks_further_dispatch(make_config,tmp_path,mode,error_type):
    tool=EffectThenFailure(tmp_path/"effect.txt",mode)
    rt,client=make_runtime(make_config,tool)
    result=rt.run_turn("Perform private fixture calls.")
    assert tool.path.read_bytes()==LINE and tool.calls==1
    assert result.termination_reason=="tool_effect_outcome_unknown"
    assert result.tool_results==[] and len(client.requests)==1
    assert "deadline" not in result.assistant_text
    es=rt.history.read_history(result.session_id)
    select=lambda t:[e for e in es if e.type==t]
    call,intent,error=(select(t)[0] for t in ("tool_called","tool_dispatch_intent","tool_error"))
    assert len(select("tool_called"))==1
    assert call.sequence<intent.sequence<error.sequence
    assert len({e.payload["call_id"] for e in (call,intent,error)})==1
    assert error.payload["error_type"]==error_type
    assert error.payload["tool_effect_outcome_uncertain"] is True
    assert error.payload["tool_effect_outcome_reason"]==REASON
    if mode=="structured":assert error.payload["evidence"]=={"private_observation":"retained"}
    if mode=="callable_deadline":assert not error.payload["evidence"].get("controller_deadline_exceeded")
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


def test_prevalidation_refusal_remains_recoverable(make_config,tmp_path):
    tool=EffectThenFailure(tmp_path/"effect.txt","prevalidation")
    rt,client=make_runtime(make_config,tool)
    result=rt.run_turn("Perform private fixture calls.")
    assert result.termination_reason is None and len(client.requests)==2
    # Invalid arguments reject the whole proposed action before any
    # callable starts. A subsequent model action may still complete.
    assert result.tool_results==[]
    assert not tool.path.exists() and tool.calls==0
    es=rt.history.read_history(result.session_id)
    assert not any(e.type in {"tool_called","tool_dispatch_intent"} for e in es)
    rejected=next(e for e in es if e.type=="agent_action_rejected")
    assert "fixture refused before dispatch" in rejected.payload["reason"]
    assert not rt.history.has_unresolved_tool_effect(result.session_id)
    # The direct invocation boundary separately records the validation error.
    direct=rt.execute_tool_once(tool.name,{},session_id=result.session_id)
    assert direct.error["error_type"]=="ToolValidationError"
    assert not direct.error.get("tool_effect_outcome_uncertain")
    assert not any(e.type=="tool_dispatch_intent" for e in rt.history.read_history(result.session_id))
    assert not rt.history.has_unresolved_tool_effect(result.session_id)
    assert not tool.path.exists() and tool.calls==0


def test_confirmed_controller_cancellation_before_start_remains_safe(make_config,tmp_path,monkeypatch):
    tool=EffectThenFailure(tmp_path/"effect.txt","success")
    tool.timeout=0.005
    rt,_=make_runtime(make_config,tool,responses=[])
    future=Future()
    class QueueOnly:
        def __init__(self,**kwargs):pass
        def submit(self,*args,**kwargs):return future
        def shutdown(self,**kwargs):assert kwargs=={"wait":False,"cancel_futures":True}
    import swaag.tools.registry as module
    monkeypatch.setattr(module,"ThreadPoolExecutor",QueueOnly)
    result=rt.execute_tool_once(tool.name,{})
    assert result.tool_result is None and future.cancelled()
    assert result.error["error_type"]=="ToolDeadlineExceeded"
    assert result.error["evidence"]["canceled_before_start"] is True
    assert result.error["tool_effect_outcome_uncertain"] is False
    assert not rt.history.has_unresolved_tool_effect(result.session_id)
    assert not tool.path.exists() and tool.calls==0


def test_positive_side_effect_receipt_remains_normal(make_config,tmp_path):
    tool=EffectThenFailure(tmp_path/"effect.txt","success")
    rt,client=make_runtime(make_config,tool)
    result=rt.run_turn("Perform private fixture calls.")
    assert result.termination_reason is None and len(client.requests)==2
    assert [r.tool_name for r in result.tool_results]==[tool.name,"calculator"]
    assert tool.path.read_bytes()==LINE and tool.calls==1
    assert not rt.history.has_unresolved_tool_effect(result.session_id)
