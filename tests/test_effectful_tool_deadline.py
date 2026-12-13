"""Actual local executor deadlines and durable no-replay; no external effects."""
from concurrent.futures import Future
import threading

import pytest

from swaag.history import HistoryStore
from swaag.runtime import AgentRuntime
from swaag.tools.base import Tool
from swaag.tools.builtin import CalculatorTool
from swaag.tools.registry import ToolRegistry
from swaag.types import ToolExecutionResult
from swaag.workers import WorkerManager
from tests.test_agent_action_loop import FakeModelClient, _action


class DeadlineFixture(Tool):
    name = "deadline_fixture"
    description = "Private deterministic test invocation, gated until released."
    input_schema = {"type":"object","properties":{},"required":[],
                    "additionalProperties":False}

    def __init__(self, *, kind="stateful", timeout=0.15, gated=False,
                 internal_timeout=False):
        self.kind = kind
        self.timeout = timeout
        self.gated = gated
        self.internal_timeout = internal_timeout
        self.started = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()
        self.calls = 0
        self.effects = []
        self.on_start = None

    def validate(self, raw_input):
        return {}

    def execution_timeout_seconds(self, context):
        return self.timeout

    def execute(self, validated_input, context):
        self.calls += 1
        self.started.set()
        try:
            if self.on_start is not None:
                self.on_start(context)
            if self.internal_timeout:
                raise TimeoutError("fixture tool-origin timeout")
            if self.gated:
                assert self.release.wait(8), "fixture release missing"
            self.effects.append("private fixture result")
            return ToolExecutionResult(self.name, {"ok":True}, "fixture done")
        finally:
            self.finished.set()

    def close(self):
        self.release.set()
        if self.started.is_set():
            assert self.finished.wait(5)


def config_for(make_config, tool):
    return make_config(
        tools__enabled=[tool.name,"calculator"], tools__allow_stateful_tools=True,
        tools__allow_side_effect_tools=True, model__context_limit=32_000,
        model__max_retries=0, runtime__max_turn_actions=4,
        runtime__completion_evaluation_enabled=False,
    )


def runtime_for(make_config, tool):
    client=FakeModelClient([
        _action(message="I will perform the fixture calls.",
                tool_calls=[(tool.name,{}),("calculator",{"expression":"20 + 22"})],
                continue_loop=True),
        _action(message="Fixture continuation completed."),
    ])
    runtime=AgentRuntime(config_for(make_config,tool),model_client=client,
                         tool_registry=ToolRegistry([tool,CalculatorTool()]))
    return runtime,client


@pytest.mark.parametrize("timeout",[0,-1,float("nan"),float("inf"),True])
def test_invalid_deadline_does_not_submit_invocation(make_config,timeout):
    tool=DeadlineFixture(timeout=timeout)
    cfg=config_for(make_config,tool)
    state=HistoryStore(cfg.sessions.root).create(config_fingerprint="fixture",model_base_url="http://fixture")
    try:
        with pytest.raises(ValueError):
            ToolRegistry([tool]).dispatch(tool.name,{},cfg,state)
        assert tool.calls==0 and not tool.started.is_set() and tool.effects==[]
    finally:tool.close()


def test_completed_tool_origin_timeout_is_not_controller_deadline(make_config):
    tool=DeadlineFixture(kind="pure",internal_timeout=True)
    cfg=config_for(make_config,tool)
    state=HistoryStore(cfg.sessions.root).create(config_fingerprint="fixture",model_base_url="http://fixture")
    with pytest.raises(TimeoutError) as error:
        ToolRegistry([tool]).dispatch(tool.name,{},cfg,state)
    assert type(error.value) is TimeoutError
    assert str(error.value)=="fixture tool-origin timeout"
    assert tool.calls==1 and tool.finished.is_set()


@pytest.mark.parametrize("kind",["stateful","side_effect"])
def test_effectful_deadline_stops_current_action_and_model_loop(make_config,kind):
    tool=DeadlineFixture(kind=kind,gated=True)
    runtime,client=runtime_for(make_config,tool)
    try:
        result=runtime.run_turn("Perform the private fixture calls.")
        assert tool.started.is_set() and not tool.finished.is_set()
        assert result.termination_reason=="tool_deadline_outcome_unknown"
        assert result.tool_results==[] and len(client.requests)==1
        events=runtime.history.read_history(result.session_id)
        calls=[e for e in events if e.type=="tool_called"]
        errors=[e for e in events if e.type=="tool_error"]
        assert len(calls)==len(errors)==1 and calls[0].payload["tool_name"]==tool.name
        assert calls[0].payload["call_id"]==errors[0].payload["call_id"]
        assert errors[0].payload["error_type"]=="ToolDeadlineExceeded"
        assert errors[0].payload["tool_effect_outcome_uncertain"] is True
        assert errors[0].payload["evidence"]=={
            "controller_deadline_exceeded":True,"timeout_seconds":0.15,
            "tool_kind":kind,"canceled_before_start":False,
            "completion_verified":False,"execution_may_continue":True,
            "tool_effect_outcome_uncertain":True}
        assert not any(e.type in ("tool_result","tool_invocation_failed_recoverably") for e in events)
        terminal=[e for e in events if e.type=="turn_finished"]
        assert len(terminal)==1 and terminal[0].payload["status"]=="failed"
        assert terminal[0].payload["termination_reason"]==result.termination_reason
        assert runtime.history.has_unresolved_tool_deadline(result.session_id)
        before=runtime.history.history_path(result.session_id).read_bytes()
        tool.close()
        assert tool.effects==["private fixture result"]
        # The late callable return is not a recorded successful tool receipt.
        fresh=AgentRuntime(runtime.config,model_client=FakeModelClient([]),
                           tool_registry=ToolRegistry([tool,CalculatorTool()]))
        assert fresh.history.has_unresolved_tool_deadline(result.session_id)
        with pytest.raises(ValueError,match="uncertain original tool effect"):
            fresh.run_turn("Continue",session_id=result.session_id)
        with pytest.raises(ValueError,match="uncertain original tool effect"):
            fresh.execute_tool_once("calculator",{"expression":"1+1"},session_id=result.session_id)
        assert fresh.history.history_path(result.session_id).read_bytes()==before
        assert tool.calls==1 and len(client.requests)==1
    finally:tool.close()


def test_pure_deadline_remains_an_ordinary_recoverable_error(make_config):
    tool=DeadlineFixture(kind="pure",gated=True)
    runtime,client=runtime_for(make_config,tool)
    try:
        result=runtime.run_turn("Perform private fixture calls.")
        assert result.termination_reason is None and len(client.requests)==2
        assert [x.output["result"] for x in result.tool_results]==[42]
        events=runtime.history.read_history(result.session_id)
        e=next(e for e in events if e.type=="tool_error")
        assert e.payload["error_type"]=="ToolDeadlineExceeded"
        assert e.payload["tool_effect_outcome_uncertain"] is False
        assert e.payload["evidence"]["execution_may_continue"] is True
        assert not runtime.history.has_unresolved_tool_deadline(result.session_id)
    finally:tool.close()


def test_queued_cancel_before_start_has_no_effect_uncertainty(make_config,monkeypatch):
    tool=DeadlineFixture(timeout=0.005)
    cfg=config_for(make_config,tool)
    state=HistoryStore(cfg.sessions.root).create(config_fingerprint="fixture",model_base_url="http://fixture")
    future=Future()
    class QueueOnly:
        def __init__(self,**kwargs):pass
        def submit(self,*args,**kwargs):return future
        def shutdown(self,**kwargs):assert kwargs=={"wait":False,"cancel_futures":True}
    import swaag.tools.registry as module
    monkeypatch.setattr(module,"ThreadPoolExecutor",QueueOnly)
    with pytest.raises(TimeoutError) as e:
        ToolRegistry([tool]).dispatch(tool.name,{},cfg,state)
    assert type(e.value).__name__=="ToolDeadlineExceeded"
    assert e.value.evidence["canceled_before_start"] is True
    assert e.value.evidence["execution_may_continue"] is False
    assert e.value.effect_outcome_uncertain is False
    assert future.cancelled() and tool.calls==0


def test_direct_tool_timeout_is_durable_even_if_derived_index_omits_error(make_config):
    tool=DeadlineFixture(kind="side_effect",gated=True)
    runtime,_=runtime_for(make_config,tool)
    try:
        result=runtime.execute_tool_once(tool.name,{})
        assert result.tool_result is None and result.error["tool_effect_outcome_uncertain"] is True
        assert not tool.finished.is_set()
        sid=result.session_id;path=runtime.history.history_path(sid);before=path.read_bytes()
        tool.close()
        with runtime.history._sqlite_connect() as db:
            db.execute("DELETE FROM events WHERE session_id=? AND event_type='tool_error'",(sid,))
            db.commit()
        fresh=AgentRuntime(runtime.config,model_client=FakeModelClient([]),
                           tool_registry=ToolRegistry([tool,CalculatorTool()]))
        assert fresh.history.has_unresolved_tool_deadline(sid)
        with pytest.raises(ValueError,match="uncertain original tool effect"):
            fresh.execute_tool_once(tool.name,{},session_id=sid)
        assert path.read_bytes()==before and tool.calls==1
    finally:tool.close()


def test_worker_deadline_leaves_pending_control_unconsumed_and_refuses_reentry(make_config):
    tool=DeadlineFixture(kind="stateful",gated=True)
    runtime,client=runtime_for(make_config,tool)
    def queue(context):
        runtime.history.enqueue_control_message(context.session_state.session_id,
            "A distinct pending direction.",control_id="pending_fixture",source="worker_control")
    tool.on_start=queue
    manager=WorkerManager(runtime,max_workers=1)
    worker=manager.create("Perform private fixture calls.")
    try:
        manager.start(worker.worker_id)
        final=manager.wait(worker.worker_id,timeout_seconds=15)
        assert final.status=="failed" and final.run_count==1
        assert final.error=="Incomplete bounded agent turn: tool_deadline_outcome_unknown"
        assert len(client.requests)==1 and tool.calls==1 and not tool.finished.is_set()
        assert [x["control_id"] for x in runtime.history.list_pending_control_messages(worker.session_id)]==["pending_fixture"]
        assert not any(e.event_type=="worker_control_continuation_started" for e in manager.events(worker.worker_id))
        tool.close()
    finally:
        tool.close()
        manager.shutdown(wait=True)
    fresh_client=FakeModelClient([])
    fresh=AgentRuntime(runtime.config,model_client=fresh_client,
                       tool_registry=ToolRegistry([tool,CalculatorTool()]))
    reopened=WorkerManager(fresh,max_workers=1)
    try:
        before=fresh.history.history_path(worker.session_id).read_bytes()
        for attempt in (lambda:reopened.resume(worker.worker_id),
                        lambda:reopened.message(worker.worker_id,"New direction",resume_if_idle=False),
                        lambda:reopened.dispatch_pending_controls_for_session(worker.session_id)):
            with pytest.raises(ValueError,match="uncertain original tool effect"):attempt()
        assert fresh.history.history_path(worker.session_id).read_bytes()==before
        assert [x["control_id"] for x in fresh.history.list_pending_control_messages(worker.session_id)]==["pending_fixture"]
        # A queued lifecycle revived by another controller must still fail
        # before starting model or tool work.
        reopened.store.transition(worker.worker_id,"queued",expected={"failed"},event_type="worker_resumed")
        reopened._submit(worker.worker_id)
        final=reopened.wait(worker.worker_id,timeout_seconds=12)
        assert final.status=="failed" and final.run_count==1
        assert any(e.event_type=="worker_original_tool_replay_blocked" for e in reopened.events(worker.worker_id))
        assert not fresh_client.requests and tool.calls==1
        assert fresh.history.history_path(worker.session_id).read_bytes()==before
    finally:reopened.shutdown(wait=True)


def test_orchestrator_fast_reply_and_plan_advance_do_not_bypass_deadline(make_config):
    from tests.test_fast_foreground_reply import setup,fast
    service,runtime,client=setup(make_config,[fast("answer","must not dispatch")])
    try:
        receipt=service._receive_orchestrator_message("Pending direction",control_id="deadline_pending")
        state=runtime.history.rebuild_from_history(receipt["session_id"],write_projections=False)
        runtime.history.record_event(state,"tool_error",{
            "call_id":"fixture_deadline","tool_name":"fixture","tool_input":{},
            "error":"Unverified original","error_type":"ToolDeadlineExceeded",
            "tool_effect_outcome_uncertain":True})
        before=runtime.history.history_path(state.session_id).read_bytes()
        with pytest.raises(ValueError,match="uncertain original tool effect"):
            service._orchestrator_message_locked(receipt)
        assert not client.requests
        assert runtime.history.history_path(state.session_id).read_bytes()==before
        assert [x["control_id"] for x in runtime.history.list_pending_control_messages(state.session_id)]==["deadline_pending"]
    finally:service.close()
